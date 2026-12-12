//! SuSiE on summary statistics by IBSS, as susieR's `susie_rss`: the
//! z-scores are projected into the eigen-space of the LD reference
//! ([`RssSvd`]), where they follow a regression on the projected design with
//! unit residual variance.
//!
//! Also the block runner every RSS fitter shares: [`RssBlockFitter`] fits one
//! block, [`run_blocks`] fits the selected blocks of a [`SumstatInput`], and
//! [`write_sumstat_output`] writes the shared fine-mapping output.

use crate::finemap::blocks::fit_blocks;
use crate::finemap::output::{report_top_hits, write_fine_mapping};
use crate::finemap::result::{observed_results, BlockFitResult, ElboMean};
use crate::linalg::traits::ConvertMatOps;
use crate::summary_stats::input::SumstatInput;
use crate::summary_stats::ld_block::block_genotypes;
use crate::summary_stats::rss::{fittable_groups, LdscFit, ObservedGroup, RssEigenBasis, RssSvd};
use crate::susie::ibss::{fit_susie_ibss_traits, IbssParams, IbssResponse};
use crate::susie::prs::ibss_block_result;
use anyhow::Result;
use candle_core::Device;
use log::info;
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
        // one rotation and one LDSC fit per group, for the prior and the
        // rescaling; the prior's h² is of the z-scores the fit sees
        let vt_z = svd.rotate(&z_obs);
        let ldsc = svd.ldsc(&vt_z);
        let rescaled = rss.ldsc_intercept.then(|| ldsc.rescaled());
        let seen = rescaled.as_ref().unwrap_or(&ldsc);
        let prior_var = rss.start_prior_var(seen, x_obs.ncols(), num_components);
        log::debug!(
            "{} traits on {} variants: prior_var {prior_var}",
            group.cols.len(),
            x_obs.ncols()
        );
        if rss.ldsc_intercept {
            for (tt, c) in ldsc
                .intercepts
                .iter()
                .enumerate()
                .filter(|(_, &c)| c > 1.01)
            {
                log::info!("    LDSC trait {}: intercept {c:.3}", group.cols[tt]);
            }
        }
        let intercepts = rss.ldsc_intercept.then_some(ldsc.intercepts.as_slice());
        let y = svd.project_rotated(&vt_z, intercepts);
        let (fit, counted) = fit(&x_obs, &svd, &y, &group, prior_var)?;
        elbo.add(fit.avg_elbo, counted);
        out.absorb(fit, &group.rows, &group.cols);
    }
    out.avg_elbo = elbo.mean();
    Ok(out)
}

/// RSS-specific parameters for per-block fitting.
#[derive(Debug, Clone)]
pub struct RssParams {
    pub max_rank: usize,
    pub lambda: f64,
    pub ldsc_intercept: bool,
    /// Each effect's starting prior variance; `None`: from the block's own
    /// LDSC h² ([`Self::start_prior_var`]), one per group of traits observing
    /// the same variants, so no block depends on another.
    pub prior_var: Option<f32>,
    /// The scale of a prior variance: n (the GWAS sample size) for z-scores,
    /// 1 for phenotypes.
    pub prior_scale: f32,
    /// The GWAS sample size the z-scores come from (the median over
    /// variants), for the LDSC h².
    pub num_samples: f32,
}

impl RssParams {
    /// The starting prior variance of one effect in a block of
    /// `num_variants` variants whose z-scores have the LDSC fit `ldsc`
    /// ([`RssSvd::ldsc`]): the given value, else h²/L ×
    /// [`Self::prior_scale`], with h² the block's LDSC estimate (from
    /// [`Self::num_samples`]) averaged over the traits.
    pub fn start_prior_var(
        &self,
        ldsc: &LdscFit,
        num_variants: usize,
        num_components: usize,
    ) -> f32 {
        self.prior_var.unwrap_or_else(|| {
            let h2 = ldsc.h2(num_variants, self.num_samples);
            compute_block_prior_var(&h2, num_components, self.prior_scale)
        })
    }
}

/// Prior variance of one effect: `h2 / num_components`, with `h2` the mean of
/// one LD block's per-trait heritabilities (each block has its own effects),
/// at least 1e-4 so that a zero h² estimate leaves the effects a prior.
/// `scale` is n on the z-score scale, 1 on the phenotype scale.
pub fn compute_block_prior_var(h2: &[f32], num_components: usize, scale: f32) -> f32 {
    let mean = h2.iter().sum::<f32>() / h2.len().max(1) as f32;
    (mean / num_components as f32).max(1e-4) * scale
}

/// Settings for running a fitter over LD blocks.
#[derive(Debug, Clone)]
pub struct RssRunParams {
    /// Number of sparse components L.
    pub num_components: usize,
    /// SVD regularization (default: 0.1 / max_rank).
    pub lambda: Option<f64>,
    /// Apply the per-block LDSC intercept correction.
    pub ldsc_intercept: bool,
    /// Each effect's starting prior variance; `None`: from each block's own
    /// LDSC h² (per group of traits observing the same variants).
    pub prior_var: Option<f32>,
    /// Base seed; block `b` uses `seed + b`.
    pub seed: u64,
    /// Number of parallel block-fitting jobs.
    pub num_jobs: usize,
}

impl RssRunParams {
    /// Per-block RSS settings for `input`'s reference panel and GWAS.
    pub fn rss_params(&self, input: &SumstatInput) -> RssParams {
        RssParams {
            max_rank: input.max_rank,
            lambda: rss_lambda(self.lambda, input.max_rank),
            ldsc_intercept: self.ldsc_intercept,
            prior_var: self.prior_var,
            prior_scale: input.median_n as f32,
            num_samples: input.median_n as f32,
        }
    }
}

/// Per-block fine-mapping fitter, generic over inference method.
pub trait RssBlockFitter: Sync {
    /// Fit a single LD block. Returns per-SNP PIPs and effect estimates.
    ///
    /// # Arguments
    /// * `x_block` - Standardized genotypes, shape (n, p_block).
    /// * `z_block` - Z-scores for this block, shape (p_block, T).
    /// * `basis` - The block's cached LD eigen basis, if any: used for the
    ///   traits observing every variant, instead of an SVD of `x_block`.
    /// * `rss_params` - RSS SVD parameters (max_rank, lambda, ldsc_intercept).
    /// * `seed` - Per-block RNG seed.
    fn fit_block(
        &self,
        x_block: &DMatrix<f32>,
        z_block: &DMatrix<f32>,
        basis: Option<RssEigenBasis>,
        rss_params: &RssParams,
        seed: u64,
    ) -> Result<BlockFitResult>;

    /// Method name for logging and output JSON.
    fn method_name(&self) -> &str;
}

/// SVD regularization λ for the RSS likelihood: `lambda`, or `0.1 / max_rank`.
pub fn rss_lambda(lambda: Option<f64>, max_rank: usize) -> f64 {
    lambda.unwrap_or(0.1 / max_rank as f64)
}

/// Run an RSS fitter over the LD blocks `selected` (indices into
/// `input.blocks`), report top hits, and return sorted results.
pub fn run_blocks<F: RssBlockFitter>(
    input: &SumstatInput,
    selected: &[usize],
    fitter: &F,
    run: &RssRunParams,
) -> Result<Vec<(usize, BlockFitResult)>> {
    let t = input.zscores.ncols();
    info!(
        "Fitting {} models for {} of {} blocks ({} jobs)",
        fitter.method_name(),
        selected.len(),
        input.blocks.len(),
        run.num_jobs,
    );
    let rss_params = run.rss_params(input);
    let block_results = fit_blocks(
        &input.blocks,
        selected,
        t,
        run.num_jobs,
        |block_idx, block| {
            let x_block = block_genotypes(&input.geno, block);
            let z_block = input
                .zscores
                .rows(block.snp_start, block.num_snps())
                .clone_owned();
            let seed = run.seed.wrapping_add(block_idx as u64);
            let basis = input.cached_basis(block_idx)?;
            fitter.fit_block(&x_block, &z_block, basis, &rss_params, seed)
        },
    )?;

    input.report_top_hits(&block_results);
    Ok(block_results)
}

/// Write `{output}.results.parquet` and `{output}.credible_sets.parquet` for
/// an RSS run; returns its summary (sizes, the median sample size, the LD
/// rank and λ) for the parameters file.
pub fn write_sumstat_output(
    input: &SumstatInput,
    block_results: &[(usize, BlockFitResult)],
    run: &RssRunParams,
    output: &str,
) -> Result<serde_json::Value> {
    write_fine_mapping(
        output,
        &observed_results(block_results, &input.blocks, &input.zscores),
        &input.blocks,
        &input.trait_names,
        &[],
        &input.geno,
    )?;

    Ok(serde_json::json!({
        "num_individuals": input.geno.num_individuals(),
        "num_snps": input.geno.num_snps(),
        "traits": &input.trait_names,
        "median_n": input.median_n,
        "num_blocks": input.blocks.len(),
        "max_rank": input.max_rank,
        "lambda": rss_lambda(run.lambda, input.max_rank),
    }))
}

impl SumstatInput {
    /// [`report_top_hits`] for an RSS run's results over every trait.
    pub fn report_top_hits(&self, results: &[(usize, BlockFitResult)]) {
        report_top_hits(
            &observed_results(results, &self.blocks, &self.zscores),
            &self.blocks,
            &self.trait_names,
            &self.geno,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::genotype::test_genotypes;
    use crate::linalg::dmatrix::{
        concatenate_horizontal, concatenate_vertical, subset_columns, subset_rows,
    };
    use crate::linalg::traits::MatOps;
    use crate::summary_stats::ld_block::test_block;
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
            num_samples: n as f32,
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

    #[test]
    fn block_prior_var_is_mean_h2_per_effect() {
        // mean h² / L, on the z-score scale times n, floored at 1e-4 per effect
        assert!((compute_block_prior_var(&[0.2, 0.4], 10, 1.0) - 0.03).abs() < 1e-7);
        assert!((compute_block_prior_var(&[0.3], 10, 1000.0) - 30.0).abs() < 1e-4);
        assert!((compute_block_prior_var(&[1e-6], 10, 1.0) - 1e-4).abs() < 1e-9);
        assert!((compute_block_prior_var(&[], 10, 1.0) - 1e-4).abs() < 1e-9);
    }

    /// Genotypes in LD and z-scores of `t` traits driven by variant `causal`
    /// (none when `causal` is None), seeded by `seed`.
    fn block_data(
        n: usize,
        m: usize,
        t: usize,
        causal: Option<usize>,
        seed: u64,
    ) -> (DMatrix<f32>, DMatrix<f32>) {
        use rand::prelude::*;
        let mut rng = StdRng::seed_from_u64(seed);
        let u = DMatrix::<f32>::from_fn(n, m + 1, |_, _| rng.sample(rand_distr::StandardNormal));
        let g = DMatrix::from_fn(n, m, |i, j| u[(i, j)] + 0.7 * u[(i, j + 1)]);
        let x = g.scale_columns();
        let y = DMatrix::<f32>::from_fn(n, t, |i, _| {
            causal.map_or(0.0, |c| 0.3 * x[(i, c)])
                + rng.sample::<f32, _>(rand_distr::StandardNormal)
        });
        let z = x.transpose() * &y / (n as f32).sqrt();
        (g, z)
    }

    /// One input holding the given (genotypes, z-scores) blocks side by side.
    fn input_of(blocks: &[&(DMatrix<f32>, DMatrix<f32>)]) -> SumstatInput {
        let n = blocks[0].0.nrows();
        let g: Vec<_> = blocks.iter().map(|b| b.0.clone()).collect();
        let z: Vec<_> = blocks.iter().map(|b| b.1.clone()).collect();
        let mut start = 0;
        let lds = blocks
            .iter()
            .enumerate()
            .map(|(c, b)| {
                start += b.0.ncols();
                test_block(c, start - b.0.ncols(), b.0.ncols())
            })
            .collect();
        SumstatInput {
            geno: test_genotypes(concatenate_horizontal(&g).unwrap()),
            zscores: concatenate_vertical(&z).unwrap(),
            trait_names: (0..blocks[0].1.ncols())
                .map(|t| format!("t{t}").into())
                .collect(),
            blocks: lds,
            median_n: n as u64,
            max_rank: n,
            ld_svd: None,
        }
    }

    fn run_params() -> RssRunParams {
        RssRunParams {
            num_components: 3,
            lambda: None,
            ldsc_intercept: true,
            prior_var: None,
            seed: 1,
            num_jobs: 1,
        }
    }

    /// A shard fits some blocks alone: each block's fit, its starting prior
    /// variance included, must not depend on the other blocks.
    #[test]
    fn a_blocks_fit_does_not_depend_on_the_other_blocks() {
        use crate::susie::ibss::IbssParams;
        use crate::susie::rss::IbssRss;
        let signal = block_data(300, 15, 2, Some(7), 5);
        let null = block_data(300, 20, 2, None, 6);
        let fitter = IbssRss {
            params: IbssParams {
                num_components: 3,
                ..IbssParams::default()
            },
        };
        let alone = run_blocks(&input_of(&[&signal]), &[0], &fitter, &run_params()).unwrap();
        let both_input = input_of(&[&null, &signal]);
        let both = run_blocks(&both_input, &[0, 1], &fitter, &run_params()).unwrap();
        let second = run_blocks(&both_input, &[1], &fitter, &run_params()).unwrap();
        assert_eq!(alone[0].1.pip, both[1].1.pip);
        assert_eq!(alone[0].1.posterior_mean, both[1].1.posterior_mean);
        assert_eq!(alone[0].1.pip.column(0).iamax(), 7);
        // fitted on its own, the second block keeps its index and its fit
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].0, 1);
        assert_eq!(second[0].1.pip, both[1].1.pip);
    }

    #[test]
    fn the_starting_prior_comes_from_the_blocks_own_h2_unless_given() {
        let input = input_of(&[&block_data(300, 15, 2, Some(7), 5)]);
        let x = block_genotypes(&input.geno, &input.blocks[0]);
        let svd = RssSvd::from_genotypes(&x, input.max_rank, 0.1 / 300.0).unwrap();
        let null_z = block_data(300, 15, 2, None, 6).1;
        let rss = run_params().rss_params(&input);
        let (signal, null) = (
            svd.ldsc(&svd.rotate(&input.zscores)),
            svd.ldsc(&svd.rotate(&null_z)),
        );
        let with_signal = rss.start_prior_var(&signal, 15, 3);
        let without = rss.start_prior_var(&null, 15, 3);
        assert!(with_signal > 10.0 * without, "{with_signal} vs {without}");
        // h² / L on the z-score scale: 300 × h² / 3
        let h2 = signal.h2(15, 300.0);
        let mean = h2.iter().sum::<f32>() / 2.0;
        assert!((with_signal - 100.0 * mean).abs() < 1e-4 * with_signal);
        let given = RssParams {
            prior_var: Some(0.5),
            ..rss
        };
        assert_eq!(given.start_prior_var(&signal, 15, 3), 0.5);
    }
}
