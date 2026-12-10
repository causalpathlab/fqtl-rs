//! SuSiE-style sparse regression on summary statistics fit by MCMC.

use crate::engine::mcmc::sampler::McmcParams;
use crate::engine::mcmc::sparse_regression::{
    compute_posterior_std_beta, fit_sparse_regression_mcmc, SoftmaxNormalPrior,
    SparseRegressionParams, SparseSample,
};
use crate::summary_stats::pipeline::{BlockFitResult, RssBlockFitter, RssParams};
use crate::susie::rss::fit_rss_groups;
use crate::susie::susie_credible_sets;
use anyhow::Result;
use nalgebra::DMatrix;

/// Configuration for MCMC block fitting (SuSiE prior: a softmax over the
/// variables per component). The effect-size prior variance, shared by the
/// components, is sampled (conjugate inverse-gamma Gibbs step), starting from
/// `prior_var`.
#[derive(Debug, Clone)]
pub struct McmcFitParams {
    pub num_components: usize,
    pub prior_var: f32,
    pub logit_var: f32,
    pub num_samples: usize,
    pub warmup: usize,
    pub thin: usize,
}

/// MCMC per-block fitter using the elliptical-slice sparse regression in `engine::mcmc`.
pub struct McmcSampler {
    pub config: McmcFitParams,
}

impl McmcSampler {
    pub fn new(config: McmcFitParams) -> Self {
        Self { config }
    }
}

/// Each component's inclusion probabilities averaged over the draws. The
/// components of a draw are first matched to those of the running sum
/// (greedily, by overlap), so a draw whose components switched labels adds
/// to the right ones.
fn mean_alphas(samples: &[SparseSample]) -> Vec<Vec<f32>> {
    let Some(first) = samples.first() else {
        return Vec::new();
    };
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let mut sum = first.alphas.clone();
    for s in &samples[1..] {
        let mut pairs: Vec<(f32, usize, usize)> = sum
            .iter()
            .enumerate()
            .flat_map(|(l, m)| {
                s.alphas
                    .iter()
                    .enumerate()
                    .map(move |(c, a)| (dot(m, a), l, c))
            })
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut used_l, mut used_c) = (vec![false; sum.len()], vec![false; s.alphas.len()]);
        for (_, l, c) in pairs {
            if !used_l[l] && !used_c[c] {
                used_l[l] = true;
                used_c[c] = true;
                for (m, &v) in sum[l].iter_mut().zip(&s.alphas[c]) {
                    *m += v;
                }
            }
        }
    }
    let w = 1.0 / samples.len() as f32;
    for m in sum.iter_mut().flatten() {
        *m *= w;
    }
    sum
}

impl RssBlockFitter for McmcSampler {
    fn fit_block(
        &self,
        x_block: &DMatrix<f32>,
        z_block: &DMatrix<f32>,
        rss_params: &RssParams,
        seed: u64,
    ) -> Result<BlockFitResult> {
        let cfg = &self.config;
        let reg = SparseRegressionParams {
            estimate_residual_var: false,
            residual_var: 1.0, // fixed for RSS eigenspace
            estimate_effect_var: true,
        };

        let prior = SoftmaxNormalPrior::new(cfg.logit_var, cfg.prior_var);
        fit_rss_groups(x_block, z_block, rss_params, |x_obs, svd, y, group| {
            // y is in the eigen-space; the results are per observed variant
            let (p_obs, t_obs) = (x_obs.ncols(), group.cols.len());
            let mut fit = BlockFitResult::zeros(p_obs, t_obs, f32::NAN);
            // each trait on its own, seeded by its index in the block
            for (c, &tt) in group.cols.iter().enumerate() {
                let mcmc_config = McmcParams {
                    num_samples: cfg.num_samples,
                    warmup: cfg.warmup,
                    thin: cfg.thin,
                    seed: seed.wrapping_add(tt as u64),
                };
                let result = fit_sparse_regression_mcmc(
                    svd.x_design(),
                    &y.column(c).into_owned(),
                    &prior,
                    &mcmc_config,
                    cfg.num_components,
                    &reg,
                );
                let std_beta = compute_posterior_std_beta(&result.samples, p_obs);
                fit.pip.column_mut(c).copy_from_slice(&result.pip);
                fit.posterior_mean
                    .column_mut(c)
                    .copy_from_slice(&result.posterior_mean_beta);
                fit.posterior_se.column_mut(c).copy_from_slice(&std_beta);
                fit.credible_sets[c] = susie_credible_sets(&mean_alphas(&result.samples), x_obs);
            }
            // no ELBO
            Ok((fit, 0))
        })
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

    fn draw(alphas: Vec<Vec<f32>>) -> SparseSample {
        SparseSample {
            alphas,
            betas: vec![0.0; 2],
            sigma2_eps: 1.0,
        }
    }

    #[test]
    fn mean_alphas_align_switched_components() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 0.0, 1.0];
        let samples = [
            draw(vec![a.clone(), b.clone()]),
            draw(vec![b.clone(), a.clone()]),
            draw(vec![a.clone(), b.clone()]),
        ];
        assert_eq!(mean_alphas(&samples), vec![a, b]);
    }

    #[test]
    fn prior_variance_is_sampled_from_a_poor_start() {
        // z ≈ 7 at variant 4; a fixed prior variance of 1e-4 would shrink its
        // effect to about 0.02
        let (n, p) = (200, 12);
        let mut rng = StdRng::seed_from_u64(5);
        let x = DMatrix::<f32>::from_fn(n, p, |_, _| rng.sample(StandardNormal));
        let y = DMatrix::<f32>::from_fn(n, 1, |i, _| {
            0.5 * x[(i, 4)] + rng.sample::<f32, _>(StandardNormal)
        });
        let z = x.transpose() * &y / (n as f32).sqrt();
        let sampler = McmcSampler::new(McmcFitParams {
            num_components: 2,
            prior_var: 1e-4,
            logit_var: 1.0,
            num_samples: 200,
            warmup: 100,
            thin: 1,
        });
        let rss = RssParams {
            max_rank: 10,
            lambda: 0.1,
            ldsc_intercept: false,
        };
        let fit = sampler.fit_block(&x, &z, &rss, 1).unwrap();
        let effect = fit.posterior_mean[(4, 0)];
        assert!(effect > 3.0, "posterior mean {effect}");
        let top = (0..p).max_by(|&a, &b| fit.pip[(a, 0)].total_cmp(&fit.pip[(b, 0)]));
        assert_eq!(top, Some(4));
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
            prior_var: 0.1,
            logit_var: 1.0,
            num_samples: 60,
            warmup: 30,
            thin: 1,
        });
        let rss = RssParams {
            max_rank: 10,
            lambda: 0.1,
            ldsc_intercept: false,
        };
        let seed = 9;
        let both = sampler.fit_block(&x, &z, &rss, seed).unwrap();

        let full = sampler
            .fit_block(&x, &z.columns(0, 1).into_owned(), &rss, seed)
            .unwrap();
        assert_eq!(both.pip.column(0), full.pip.column(0));

        let obs: Vec<usize> = (0..p).filter(|j| !missing.contains(j)).collect();
        let x_obs = subset_columns(&x, obs.iter().copied()).unwrap();
        let z_obs = subset_rows(&z.columns(1, 1).into_owned(), obs.iter().copied()).unwrap();
        // the second trait is fitted with seed + 1
        let alone = sampler.fit_block(&x_obs, &z_obs, &rss, seed + 1).unwrap();
        for (r, &j) in obs.iter().enumerate() {
            assert_eq!(both.pip[(j, 1)], alone.pip[(r, 0)]);
            assert_eq!(both.posterior_mean[(j, 1)], alone.posterior_mean[(r, 0)]);
        }
        for &j in &missing {
            assert_eq!(both.pip[(j, 1)], 0.0);
        }
    }
}
