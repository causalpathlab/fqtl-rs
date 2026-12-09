//! Per-block fine-mapping for the ridge-PRS route: runs CAVI SuSiE (`susie::cavi`) on
//! every trait of an LD block at once and returns a `BlockFitResult`.

use crate::engine::candle_core::Device;
use crate::linalg::traits::ConvertMatOps;
use crate::stats::mixture_mean_se;
use crate::summary_stats::pipeline::BlockFitResult;
use crate::susie::cavi::{fit_susie_cavi_traits, CaviResponse, CaviSusieParams, CaviSusieResult};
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
    let params = CaviSusieParams {
        num_components,
        max_iter,
        tol,
        prior_variance: median_prior_var(prior_vars).unwrap_or(0.2) as f64,
        response: CaviResponse::Individual,
        prior_weights: None,
        estimate_prior_variance: true,
    };
    let x = x_block.to_tensor(&Device::Cpu)?;
    let fits = fit_susie_cavi_traits(&x, &y_block.map(f64::from), &params)?;
    Ok(cavi_block_result(fits, x_block).0)
}

/// Per-trait CAVI fits (a failed trait gets zero results, with a warning) as
/// one block result, with credible sets pure in `x` (the genotypes of the
/// fitted variants), and the number of traits fitted. The ELBO is the mean
/// over the fitted traits.
pub(crate) fn cavi_block_result(
    fits: Vec<Result<CaviSusieResult>>,
    x: &DMatrix<f32>,
) -> (BlockFitResult, usize) {
    let (p, t) = (x.ncols(), fits.len());
    let mut out = BlockFitResult::zeros(p, t, 0.0);
    let mut num_fitted = 0;
    for (tt, result) in fits.into_iter().enumerate() {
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
            out.pip[(j, tt)] = result.pip[j] as f32;
            out.posterior_mean[(j, tt)] = mean[j] as f32;
            out.posterior_se[(j, tt)] = se[j] as f32;
        }
        // an inactive effect (prior variance 0) has no set
        let alpha: Vec<Vec<f32>> = (result.alpha.iter().zip(&result.prior_variance))
            .map(|(a, &v)| match v > 0.0 {
                true => a.iter().map(|&w| w as f32).collect(),
                false => Vec::new(),
            })
            .collect();
        out.credible_sets[tt] = susie_credible_sets(&alpha, x);
        if let Some(&last_elbo) = result.elbo_trace.last() {
            out.avg_elbo += last_elbo as f32;
            num_fitted += 1;
        }
    }
    out.avg_elbo /= num_fitted.max(1) as f32;
    (out, num_fitted)
}
