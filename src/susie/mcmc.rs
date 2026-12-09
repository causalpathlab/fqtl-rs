//! SuSiE-style sparse regression on summary statistics fit by MCMC.

use crate::engine::mcmc::sampler::McmcParams;
use crate::engine::mcmc::sparse_regression::{
    fit_sparse_regression_mcmc, BernoulliNormalPrior, SoftmaxNormalPrior, SparseRegressionParams,
};
use crate::summary_stats::pipeline::{BlockFitResult, RssBlockFitter, RssParams};
use crate::summary_stats::rss::RssSvd;
use anyhow::Result;
use nalgebra::DMatrix;

/// MCMC prior type for sparse regression.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum McmcPriorType {
    Susie,
    #[value(alias = "spikeslab", alias = "ss")]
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

impl RssBlockFitter for McmcSampler {
    fn fit_block(
        &self,
        x_block: &DMatrix<f32>,
        z_block: &DMatrix<f32>,
        rss_params: &RssParams,
        seed: u64,
    ) -> Result<BlockFitResult> {
        let t = z_block.ncols();
        let p = x_block.ncols();
        let cfg = &self.config;

        // RSS SVD projection into eigenspace
        let svd = RssSvd::from_genotypes(x_block, rss_params.max_rank, rss_params.lambda)?;

        // LDSC intercept correction, then projection into the eigenspace
        let y_tilde = svd.project_zscores_ldsc(z_block, rss_params.ldsc_intercept);
        let x_tilde = svd.x_design();

        let reg = SparseRegressionParams {
            estimate_residual_var: false,
            residual_var: 1.0, // fixed for RSS eigenspace
            estimate_effect_var: cfg.estimate_effect_var,
        };

        let mut pip_mat = DMatrix::<f32>::zeros(p, t);
        let mut eff_mean_mat = DMatrix::<f32>::zeros(p, t);
        let mut eff_std_mat = DMatrix::<f32>::zeros(p, t);

        // Fit each trait independently
        for tt in 0..t {
            let y_t = y_tilde.column(tt).into_owned();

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
                p,
            );

            for j in 0..p {
                pip_mat[(j, tt)] = result.pip[j];
                eff_mean_mat[(j, tt)] = result.posterior_mean_beta[j];
                eff_std_mat[(j, tt)] = std_beta[j];
            }
        }

        Ok(BlockFitResult {
            pip: pip_mat,
            effect_mean: eff_mean_mat,
            effect_std: eff_std_mat,
            avg_elbo: f32::NAN,
        })
    }

    fn method_name(&self) -> &str {
        "MCMC"
    }
}
