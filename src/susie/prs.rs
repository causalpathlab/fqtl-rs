//! Per-block fine-mapping for the ridge-PRS route: runs CAVI SuSiE (`susie::cavi`) on
//! every trait of an LD block at once and returns a `BlockFitResult`.

use crate::engine::candle_core::Device;
use crate::linalg::traits::ConvertMatOps;
use crate::stats::mixture_mean_se;
use crate::summary_stats::pipeline::BlockFitResult;
use crate::susie::cavi::{fit_susie_cavi_traits, CaviSusieParams};
use crate::susie::susie_credible_sets;
use anyhow::Result;
use log::warn;
use nalgebra::DMatrix;

/// Median of a prior-variance grid (the upper middle value for an even count), or
/// `None` for an empty grid. Single-prior fitters (CAVI, MCMC) take this value.
pub fn median_prior_var(prior_vars: &[f32]) -> Option<f32> {
    let mut sorted = prior_vars.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted.get(sorted.len() / 2).copied()
}

/// Fit a single block using CAVI SuSiE on individual-level data: every column of
/// `y_block` (NaN = missing) at once, sharing the work on `x_block`. A column that
/// cannot be fitted gets zero PIPs and effects, with a warning.
///
/// Uses median of `prior_vars` grid (CAVI is deterministic, no grid search needed).
pub fn fit_block_cavi(
    x_block: &DMatrix<f32>,
    y_block: &DMatrix<f32>,
    num_components: usize,
    max_iter: usize,
    tol: f64,
    prior_vars: &[f32],
) -> Result<BlockFitResult> {
    let p = x_block.ncols();
    let t = y_block.ncols();
    let device = Device::Cpu;

    let x_tensor = x_block.to_tensor(&device)?;

    let prior_var = median_prior_var(prior_vars).unwrap_or(0.2) as f64;

    let params = CaviSusieParams {
        num_components,
        max_iter,
        tol,
        prior_variance: prior_var,
        estimate_residual_variance: true,
        prior_weights: None,
    };

    let mut pip_mat = DMatrix::<f32>::zeros(p, t);
    let mut eff_mean_mat = DMatrix::<f32>::zeros(p, t);
    let mut eff_std_mat = DMatrix::<f32>::zeros(p, t);
    let mut credible_sets = vec![Vec::new(); t];
    let mut total_elbo = 0.0f32;
    let mut num_fitted = 0;

    let y = y_block.map(f64::from);
    for (tt, result) in fit_susie_cavi_traits(&x_tensor, &y, &params)?
        .into_iter()
        .enumerate()
    {
        let result = match result {
            Ok(r) => r,
            Err(e) => {
                warn!("CAVI: trait {tt} skipped: {e}");
                continue;
            }
        };
        let sd: Vec<Vec<f64>> = result
            .s2
            .iter()
            .map(|s| s.iter().map(|v| v.sqrt()).collect())
            .collect();
        let (mean, se) = mixture_mean_se(p, &result.alpha, &result.mu, &sd);
        for j in 0..p {
            pip_mat[(j, tt)] = result.pip[j] as f32;
            eff_mean_mat[(j, tt)] = mean[j] as f32;
            eff_std_mat[(j, tt)] = se[j] as f32;
        }
        let alpha: Vec<Vec<f32>> = result
            .alpha
            .iter()
            .map(|a| a.iter().map(|&v| v as f32).collect())
            .collect();
        credible_sets[tt] = susie_credible_sets(&alpha, x_block);
        if let Some(&last_elbo) = result.elbo_trace.last() {
            total_elbo += last_elbo as f32;
            num_fitted += 1;
        }
    }

    Ok(BlockFitResult {
        pip: pip_mat,
        posterior_mean: eff_mean_mat,
        posterior_se: eff_std_mat,
        avg_elbo: total_elbo / num_fitted.max(1) as f32,
        credible_sets,
    })
}
