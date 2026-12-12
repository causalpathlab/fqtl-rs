//! SuSiE-style sparse regression on summary statistics fit by MCMC.

pub mod gibbs;

use crate::finemap::result::BlockFitResult;
use crate::summary_stats::rss::RssEigenBasis;
use crate::susie::rss::{fit_rss_groups, RssBlockFitter, RssParams};
use crate::susie::susie_credible_sets;
use anyhow::Result;
use gibbs::{fit_susie_gibbs, GibbsParams, GibbsSample};
use nalgebra::DMatrix;

/// Configuration for MCMC block fitting: SuSiE's model, each component picking
/// one variant. The effect-size prior variance, shared by the components, is
/// sampled (conjugate inverse-gamma Gibbs step), starting from
/// [`RssParams::start_prior_var`].
#[derive(Debug, Clone)]
pub struct McmcFitParams {
    pub num_components: usize,
    pub num_samples: usize,
    pub warmup: usize,
    pub thin: usize,
}

/// MCMC per-block fitter: SuSiE's Gibbs sampler ([`gibbs`]) in the LD
/// eigen-space.
pub struct McmcSampler {
    pub config: McmcFitParams,
}

impl McmcSampler {
    pub fn new(config: McmcFitParams) -> Self {
        Self { config }
    }
}

/// A component on in fewer than this share of the draws gets no credible set:
/// its effect is more likely absent than present (IBSS's analogue is an
/// effect whose prior variance is estimated at 0).
const MIN_ON_SHARE: f32 = 0.5;

/// Each component's share of the draws picking each of the `p` variants,
/// among the draws in which it is on: as SuSiE's alpha, conditional on the
/// effect being present. Components on in fewer than [`MIN_ON_SHARE`] of the
/// draws are left out. The components of a draw are first matched
/// to those of the running counts (greedily, by how often each already picked
/// the draw's variant; on a tie, a component keeps its own label), so a draw
/// whose components switched labels, through being off, adds to the right
/// ones.
fn mean_alphas(samples: &[GibbsSample], p: usize) -> Vec<Vec<f32>> {
    let num_components = samples.first().map_or(0, |s| s.selected.len());
    let mut counts = vec![vec![0.0f32; p]; num_components];
    for s in samples {
        // (count, component, draw's component, its variant) for the effects on
        let mut pairs: Vec<(f32, usize, usize, usize)> = counts
            .iter()
            .enumerate()
            .flat_map(|(l, m)| {
                s.selected
                    .iter()
                    .enumerate()
                    .filter_map(move |(c, &j)| j.map(|j| (m[j], l, c, j)))
            })
            .collect();
        // most counts first; on a tie (a variant no component has yet), an
        // effect stays in its own component
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then((b.1 == b.2).cmp(&(a.1 == a.2))));
        let (mut used_l, mut used_c) = (vec![false; num_components], vec![false; num_components]);
        for (_, l, c, j) in pairs {
            if !used_l[l] && !used_c[c] {
                (used_l[l], used_c[c]) = (true, true);
                counts[l][j] += 1.0;
            }
        }
    }
    let min_on = MIN_ON_SHARE * samples.len() as f32;
    counts
        .into_iter()
        .filter_map(|mut m| {
            let on: f32 = m.iter().sum();
            (on > 0.0 && on >= min_on).then(|| {
                m.iter_mut().for_each(|v| *v /= on);
                m
            })
        })
        .collect()
}

impl RssBlockFitter for McmcSampler {
    fn fit_block(
        &self,
        x_block: &DMatrix<f32>,
        z_block: &DMatrix<f32>,
        basis: Option<RssEigenBasis>,
        rss_params: &RssParams,
        seed: u64,
    ) -> Result<BlockFitResult> {
        let cfg = &self.config;
        let l = cfg.num_components;
        fit_rss_groups(
            x_block,
            z_block,
            basis,
            rss_params,
            l,
            |x_obs, svd, y, group, prior_var| {
                // y is in the eigen-space, with unit residual variance; the
                // results are per observed variant
                let (p_obs, t_obs) = (x_obs.ncols(), group.cols.len());
                let design = svd.x_design();
                let xtx = design.tr_mul(design);
                let xty = design.tr_mul(y);
                let mut fit = BlockFitResult::zeros(p_obs, t_obs, f32::NAN);
                // each trait on its own, seeded by its index in the block
                for (c, &tt) in group.cols.iter().enumerate() {
                    let gibbs = GibbsParams {
                        num_samples: cfg.num_samples,
                        warmup: cfg.warmup,
                        thin: cfg.thin,
                        seed: seed.wrapping_add(tt as u64),
                    };
                    let result = fit_susie_gibbs(
                        &xtx,
                        &xty.column(c).into_owned(),
                        &gibbs,
                        cfg.num_components,
                        prior_var,
                    )?;
                    fit.pip.column_mut(c).copy_from_slice(&result.pip);
                    fit.posterior_mean
                        .column_mut(c)
                        .copy_from_slice(&result.posterior_mean_beta);
                    fit.posterior_se
                        .column_mut(c)
                        .copy_from_slice(&result.posterior_std_beta);
                    let alphas = mean_alphas(&result.samples, p_obs);
                    fit.credible_sets[c] = susie_credible_sets(&alphas, None, x_obs);
                }
                // no ELBO
                Ok((fit, 0))
            },
        )
    }

    fn method_name(&self) -> &str {
        "MCMC"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::dmatrix::{subset_columns, subset_rows};
    use rand::prelude::*;
    use rand_distr::StandardNormal;

    fn draw(selected: Vec<Option<usize>>) -> GibbsSample {
        GibbsSample {
            selected,
            betas: vec![0.0; 2],
        }
    }

    #[test]
    fn mean_alphas_align_switched_components() {
        let samples = [
            draw(vec![Some(0), Some(2)]),
            draw(vec![Some(2), Some(0)]),
            draw(vec![Some(0), Some(2)]),
        ];
        let (a, b) = (vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0]);
        assert_eq!(mean_alphas(&samples, 3), vec![a, b]);
    }

    #[test]
    fn mean_alphas_keep_a_new_variant_in_its_own_component() {
        // the second effect moves over 5, 6 and 7; at 7 first while the first
        // is off: a tie at zero counts, which must not move it to the first
        let samples = [
            draw(vec![Some(0), Some(5)]),
            draw(vec![Some(0), Some(6)]),
            draw(vec![None, Some(7)]),
            draw(vec![Some(0), Some(7)]),
        ];
        let mut a = vec![0.0; 8];
        a[0] = 1.0;
        let mut b = vec![0.0; 8];
        (b[5], b[6], b[7]) = (0.25, 0.25, 0.5);
        assert_eq!(mean_alphas(&samples, 8), vec![a, b]);
    }

    #[test]
    fn mean_alphas_condition_on_the_component_being_on() {
        let samples = [
            draw(vec![Some(0), None]),
            draw(vec![None, Some(1)]),
            draw(vec![Some(1), None]),
        ];
        // the first is on at 0 once; then 1 under the second label, then 1
        // under the first: a switch, matched to the second, on in 2 of 3;
        // the first, on in 1 of 3, gets no set
        assert_eq!(mean_alphas(&samples, 2), vec![vec![0.0, 1.0]]);
    }

    #[test]
    fn missing_z_equal_a_fit_on_the_observed_variants() {
        let (n, p) = (200, 12);
        let mut rng = StdRng::seed_from_u64(3);
        let x = DMatrix::<f32>::from_fn(n, p, |_, _| rng.sample(StandardNormal));
        let y = DMatrix::<f32>::from_fn(n, 2, |i, _| {
            0.5 * x[(i, 4)] + rng.sample::<f32, _>(StandardNormal)
        });
        let mut z = x.transpose() * &y / (n as f32).sqrt();
        let missing = [2, 7];
        for &j in &missing {
            z[(j, 1)] = f32::NAN;
        }
        let sampler = McmcSampler::new(McmcFitParams {
            num_components: 2,
            // a short chain: the check is equality, not convergence
            num_samples: 10,
            warmup: 5,
            thin: 1,
        });
        let rss = RssParams {
            max_rank: 10,
            lambda: 0.1,
            ldsc_intercept: false,
            prior_var: Some(0.1),
            prior_scale: n as f32,
            num_samples: n as f32,
        };
        let seed = 9;
        let both = sampler.fit_block(&x, &z, None, &rss, seed).unwrap();

        let full = sampler
            .fit_block(&x, &z.columns(0, 1).into_owned(), None, &rss, seed)
            .unwrap();
        assert_eq!(both.pip.column(0), full.pip.column(0));

        let obs: Vec<usize> = (0..p).filter(|j| !missing.contains(j)).collect();
        let x_obs = subset_columns(&x, obs.iter().copied()).unwrap();
        let z_obs = subset_rows(&z.columns(1, 1).into_owned(), obs.iter().copied()).unwrap();
        // the second trait is fitted with seed + 1
        let alone = sampler
            .fit_block(&x_obs, &z_obs, None, &rss, seed + 1)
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
