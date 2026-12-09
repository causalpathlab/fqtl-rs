//! SuSiE-style sparse regression on summary statistics fit by MCMC.

use crate::engine::mcmc::sampler::McmcParams;
use crate::engine::mcmc::sparse_regression::{
    fit_sparse_regression_mcmc, BernoulliNormalPrior, SoftmaxNormalPrior, SparseRegressionParams,
    SparseSample,
};
use crate::summary_stats::pipeline::{BlockFitResult, RssBlockFitter, RssParams};
use crate::summary_stats::rss::{fittable_groups, RssSvd};
use crate::susie::susie_credible_sets;
use anyhow::Result;
use nalgebra::DMatrix;

/// MCMC prior type for sparse regression.
#[derive(Debug, Clone, Copy)]
pub enum McmcPriorType {
    Susie,
    SpikeSlab,
}

/// Configuration for MCMC block fitting.
#[derive(Debug, Clone)]
pub struct McmcFitParams {
    pub prior_type: McmcPriorType,
    pub num_components: usize,
    pub prior_var: f32,
    pub logit_var: f32,
    pub num_samples: usize,
    pub warmup: usize,
    pub thin: usize,
    pub estimate_effect_var: bool,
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
        let (p, t) = z_block.shape();
        let cfg = &self.config;
        let reg = SparseRegressionParams {
            estimate_residual_var: false,
            residual_var: 1.0, // fixed for RSS eigenspace
            estimate_effect_var: cfg.estimate_effect_var,
        };

        let mut pip_mat = DMatrix::<f32>::zeros(p, t);
        let mut eff_mean_mat = DMatrix::<f32>::zeros(p, t);
        let mut eff_std_mat = DMatrix::<f32>::zeros(p, t);
        let mut credible_sets = vec![Vec::new(); t];

        // Traits observing the same variants share one SVD; a trait's missing
        // variants are left out of its fit and get zero results.
        for group in fittable_groups(z_block) {
            let (x_obs, z_obs) = group.subset(x_block, z_block)?;
            let (p_obs, t_obs) = z_obs.shape();
            let mut pip = DMatrix::<f32>::zeros(p_obs, t_obs);
            let mut eff_mean = DMatrix::<f32>::zeros(p_obs, t_obs);
            let mut eff_std = DMatrix::<f32>::zeros(p_obs, t_obs);

            // RSS SVD projection into eigenspace
            let svd = RssSvd::from_genotypes(&x_obs, rss_params.max_rank, rss_params.lambda)?;
            // LDSC intercept correction, then projection into the eigenspace
            let y_tilde = svd.project_zscores_ldsc(&z_obs, rss_params.ldsc_intercept);
            let x_tilde = svd.x_design();

            // Fit each trait independently
            for (c, &tt) in group.cols.iter().enumerate() {
                let y_t = y_tilde.column(c).into_owned();

                let mcmc_config = McmcParams {
                    num_samples: cfg.num_samples,
                    warmup: cfg.warmup,
                    thin: cfg.thin,
                    seed: seed.wrapping_add(tt as u64),
                };

                let result = match cfg.prior_type {
                    McmcPriorType::Susie => {
                        let prior = SoftmaxNormalPrior::new(cfg.logit_var, cfg.prior_var);
                        fit_sparse_regression_mcmc(
                            x_tilde,
                            &y_t,
                            &prior,
                            &mcmc_config,
                            cfg.num_components,
                            &reg,
                        )
                    }
                    McmcPriorType::SpikeSlab => {
                        let prior = BernoulliNormalPrior::new(cfg.logit_var, cfg.prior_var);
                        fit_sparse_regression_mcmc(
                            x_tilde,
                            &y_t,
                            &prior,
                            &mcmc_config,
                            cfg.num_components,
                            &reg,
                        )
                    }
                };

                let std_beta = crate::engine::mcmc::sparse_regression::compute_posterior_std_beta(
                    &result.samples,
                    p_obs,
                );

                pip.column_mut(c).copy_from_slice(&result.pip);
                eff_mean
                    .column_mut(c)
                    .copy_from_slice(&result.posterior_mean_beta);
                eff_std.column_mut(c).copy_from_slice(&std_beta);
                if matches!(cfg.prior_type, McmcPriorType::Susie) {
                    let sets = susie_credible_sets(&mean_alphas(&result.samples), &x_obs);
                    credible_sets[tt] = group.scatter_sets(&sets);
                }
            }
            group.scatter(&pip, &mut pip_mat);
            group.scatter(&eff_mean, &mut eff_mean_mat);
            group.scatter(&eff_std, &mut eff_std_mat);
        }

        Ok(BlockFitResult {
            pip: pip_mat,
            posterior_mean: eff_mean_mat,
            posterior_se: eff_std_mat,
            avg_elbo: f32::NAN,
            credible_sets,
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
            prior_type: McmcPriorType::Susie,
            num_components: 2,
            prior_var: 0.1,
            logit_var: 1.0,
            num_samples: 60,
            warmup: 30,
            thin: 1,
            estimate_effect_var: false,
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
