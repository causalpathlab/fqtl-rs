//! SuSiE on summary statistics by IBSS, as susieR's `susie_rss`: the
//! z-scores are projected into the eigen-space of the LD reference
//! ([`RssSvd`]), where they follow a regression on the projected design with
//! unit residual variance.

use crate::engine::candle_core::Device;
use crate::linalg::traits::ConvertMatOps;
use crate::summary_stats::pipeline::{BlockFitResult, ElboMean, RssBlockFitter, RssParams};
use crate::summary_stats::rss::{fittable_groups, ObservedGroup, RssEigenBasis, RssSvd};
use crate::susie::ibss::{fit_susie_ibss_traits, IbssParams, IbssResponse};
use crate::susie::prs::ibss_block_result;
use anyhow::Result;
use nalgebra::DMatrix;

/// IBSS SuSiE on summary statistics (deterministic: the seed is unused).
pub struct IbssRss {
    /// IBSS settings; the response is set to [`IbssResponse::Rss`] and the
    /// starting prior variance to [`RssParams::start_prior_var`] here.
    pub params: IbssParams,
}

impl RssBlockFitter for IbssRss {
    fn fit_block(
        &self,
        x_block: &DMatrix<f32>,
        z_block: &DMatrix<f32>,
        basis: Option<RssEigenBasis>,
        rss_params: &RssParams,
        _seed: u64,
    ) -> Result<BlockFitResult> {
        let mut params = IbssParams {
            response: IbssResponse::Rss,
            ..self.params.clone()
        };
        fit_rss_groups(
            x_block,
            z_block,
            basis,
            rss_params,
            self.params.num_components,
            |x_obs, svd, y, group, prior_var| {
                params.prior_variance = prior_var.into();
                let design = svd.x_design().to_tensor(&Device::Cpu)?;
                let fits = fit_susie_ibss_traits(&design, &y.map(f64::from), &params)?;
                Ok(ibss_block_result(fits, x_obs, &group.cols))
            },
        )
    }

    fn method_name(&self) -> &str {
        "IBSS"
    }
}

/// Fit a block's traits group by group. The traits observing the same
/// variants share one LD eigen-decomposition ([`RssSvd`]) of those variants'
/// genotypes `x_obs` (from the cached `basis` for the traits observing every
/// variant, if given); `fit(x_obs, svd, y, group, prior_var)` fits the
/// group's z-scores projected into the eigen-space, `y` (eigen-dimensions ×
/// the group's traits), starting each of its `num_components` effects at
/// `prior_var` ([`RssParams::start_prior_var`]), and returns its result with
/// the number of traits its ELBO averages over. Results go back to the
/// block's variants and traits (a trait's missing variants stay zero), and
/// the block ELBO is the mean over those traits (NaN if none).
pub(crate) fn fit_rss_groups<F>(
    x_block: &DMatrix<f32>,
    z_block: &DMatrix<f32>,
    mut basis: Option<RssEigenBasis>,
    rss: &RssParams,
    num_components: usize,
    mut fit: F,
) -> Result<BlockFitResult>
where
    F: FnMut(
        &DMatrix<f32>,
        &RssSvd,
        &DMatrix<f32>,
        &ObservedGroup,
        f32,
    ) -> Result<(BlockFitResult, usize)>,
{
    let (p, t) = z_block.shape();
    let mut out = BlockFitResult::zeros(p, t, 0.0);
    let mut elbo = ElboMean::default();
    for group in fittable_groups(z_block) {
        let (x_obs, z_obs) = group.subset(x_block, z_block)?;
        // the cached basis is of every variant: only the full group's
        let cached = basis.take_if(|_| group.rows.len() == p);
        let svd = RssSvd::from_basis_or_genotypes(cached, &x_obs, rss.max_rank, rss.lambda)?;
        let prior_var = rss.start_prior_var(&svd, &z_obs, x_obs.nrows(), num_components);
        log::debug!(
            "{} traits on {} variants: prior_var {prior_var}",
            group.cols.len(),
            x_obs.ncols()
        );
        let y = svd.project_zscores_ldsc(&z_obs, rss.ldsc_intercept);
        let (fit, counted) = fit(&x_obs, &svd, &y, &group, prior_var)?;
        elbo.add(fit.avg_elbo, counted);
        out.absorb(fit, &group.rows, &group.cols);
    }
    out.avg_elbo = elbo.mean();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::dmatrix::{subset_columns, subset_rows};
    use crate::linalg::traits::MatOps;
    use rand::prelude::*;
    use rand_distr::StandardNormal;

    /// Genotypes with LD between neighbours, and z-scores of two traits, both
    /// driven by variant 7.
    fn data(n: usize, p: usize) -> (DMatrix<f32>, DMatrix<f32>) {
        let mut rng = StdRng::seed_from_u64(5);
        let u = DMatrix::<f32>::from_fn(n, p + 1, |_, _| rng.sample(StandardNormal));
        let x = DMatrix::from_fn(n, p, |i, j| u[(i, j)] + 0.7 * u[(i, j + 1)]);
        let y = DMatrix::<f32>::from_fn(n, 2, |i, _| {
            0.3 * x[(i, 7)] + rng.sample::<f32, _>(StandardNormal)
        });
        let mut xs = x.clone();
        xs.scale_columns_inplace();
        let z = xs.transpose() * &y / (n as f32).sqrt();
        (xs, z)
    }

    fn fitter() -> IbssRss {
        IbssRss {
            params: IbssParams {
                num_components: 3,
                tol: 1e-6,
                ..IbssParams::default()
            },
        }
    }

    fn rss(n: usize) -> RssParams {
        RssParams {
            max_rank: n,
            lambda: 0.1 / n as f64,
            ldsc_intercept: false,
            // z-scale: the causal z is about 0.3 sqrt(n)
            prior_var: Some(25.0),
            prior_scale: n as f32,
        }
    }

    #[test]
    fn finds_the_causal_variant_in_one_credible_set() {
        let (x, z) = data(400, 20);
        let fit = fitter().fit_block(&x, &z, None, &rss(400), 0).unwrap();
        for t in 0..2 {
            let top = fit.pip.column(t).iamax();
            assert_eq!(top, 7, "trait {t}");
            assert!(fit.pip[(top, t)] > 0.9);
            let sets = &fit.credible_sets[t];
            assert_eq!(sets.len(), 1, "trait {t}: {sets:?}");
            assert!(sets[0].members.iter().any(|&(j, _)| j == 7));
        }
    }

    #[test]
    fn a_cached_basis_stands_in_for_the_svd_of_the_genotypes() {
        let (x, mut z) = data(300, 15);
        // trait 1 misses a variant: its group still takes an SVD of its own
        z[(4, 1)] = f32::NAN;
        let rss = rss(300);
        let computed = fitter().fit_block(&x, &z, None, &rss, 0).unwrap();
        let basis = RssEigenBasis::from_genotypes(&x, rss.max_rank).unwrap();
        let cached = fitter().fit_block(&x, &z, Some(basis), &rss, 0).unwrap();
        assert_eq!(computed.pip, cached.pip);
        assert_eq!(computed.posterior_mean, cached.posterior_mean);
        // the basis is what the full group uses: another one changes its fit
        // and leaves the other group's
        let (other, _) = data(300, 15);
        let shifted = DMatrix::from_fn(300, 15, |i, j| other[((i + 7) % 300, j)]);
        let wrong = RssEigenBasis::from_genotypes(&shifted, rss.max_rank).unwrap();
        let used = fitter().fit_block(&x, &z, Some(wrong), &rss, 0).unwrap();
        assert_ne!(used.pip.column(0), computed.pip.column(0));
        assert_eq!(used.pip.column(1), computed.pip.column(1));
    }

    #[test]
    fn missing_z_equal_a_fit_on_the_observed_variants() {
        let (x, mut z) = data(300, 15);
        let missing = [2, 11];
        for &j in &missing {
            z[(j, 1)] = f32::NAN;
        }
        let both = fitter().fit_block(&x, &z, None, &rss(300), 0).unwrap();
        let obs: Vec<usize> = (0..15).filter(|j| !missing.contains(j)).collect();
        let x_obs = subset_columns(&x, obs.iter().copied()).unwrap();
        let z_obs = subset_rows(&z.columns(1, 1).into_owned(), obs.iter().copied()).unwrap();
        let alone = fitter()
            .fit_block(&x_obs, &z_obs, None, &rss(300), 0)
            .unwrap();
        for (r, &j) in obs.iter().enumerate() {
            assert_eq!(both.pip[(j, 1)], alone.pip[(r, 0)]);
            assert_eq!(both.posterior_mean[(j, 1)], alone.posterior_mean[(r, 0)]);
        }
        for &j in &missing {
            assert_eq!(both.pip[(j, 1)], 0.0);
        }
    }
}
