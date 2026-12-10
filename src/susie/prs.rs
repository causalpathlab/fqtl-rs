//! Per-block fine-mapping for the ridge-PRS route: runs CAVI SuSiE (`susie::cavi`) on
//! every trait of an LD block at once and returns a `BlockFitResult`.

use crate::engine::candle_core::Device;
use crate::linalg::traits::ConvertMatOps;
use crate::summary_stats::pipeline::BlockFitResult;
use crate::susie::cavi::{fit_susie_cavi_traits, CaviSusieParams, CaviSusieResult};
use crate::susie::{susie_credible_sets, SUSIE_PRIOR_TOL};
use anyhow::Result;
use log::warn;
use nalgebra::DMatrix;

/// Fit a single block using CAVI SuSiE on individual-level data: every column of
/// `y_block` (NaN = missing) at once, sharing the work on `x_block`. A column that
/// cannot be fitted gets zero PIPs and effects, with a warning.
///
pub fn fit_block_cavi(
    x_block: &DMatrix<f32>,
    y_block: &DMatrix<f32>,
    params: &CaviSusieParams,
) -> Result<BlockFitResult> {
    let x = x_block.to_tensor(&Device::Cpu)?;
    let fits = fit_susie_cavi_traits(&x, &y_block.map(f64::from), params)?;
    let traits: Vec<usize> = (0..y_block.ncols()).collect();
    Ok(cavi_block_result(fits, x_block, &vec![1.0; x_block.ncols()], &traits).0)
}

/// Per-trait CAVI fits (a failed trait gets zero results, with a warning) as
/// one block result, with credible sets pure in `x` (the genotypes of the
/// fitted variants), and the number of traits fitted. The ELBO is the mean
/// over the fitted traits. Posterior means and sds are susieR's
/// (`coef`, `susie_get_posterior_sd`) per unit of each variable before it
/// was scaled by `scale` (its sd; 1 for a design used as it is). `traits`
/// names each fit's trait (its column in the caller's block) in warnings.
pub(crate) fn cavi_block_result(
    fits: Vec<Result<CaviSusieResult>>,
    x: &DMatrix<f32>,
    scale: &[f64],
    traits: &[usize],
) -> (BlockFitResult, usize) {
    let (p, t) = (x.ncols(), fits.len());
    let mut out = BlockFitResult::zeros(p, t, 0.0);
    let mut num_fitted = 0;
    for (tt, result) in fits.into_iter().enumerate() {
        let result = match result {
            Ok(r) => r,
            Err(e) => {
                warn!("CAVI: trait {} skipped: {e}", traits[tt]);
                continue;
            }
        };
        let (mean, sd) = (result.beta_mean(), result.beta_sd());
        for j in 0..p {
            out.pip[(j, tt)] = result.pip[j] as f32;
            out.posterior_mean[(j, tt)] = (mean[j] / scale[j]) as f32;
            out.posterior_se[(j, tt)] = (sd[j] / scale[j]) as f32;
        }
        let alpha: Vec<Vec<f32>> = result
            .alpha
            .iter()
            .map(|a| a.iter().map(|&w| w as f32).collect())
            .collect();
        let active: Vec<bool> = result
            .prior_variance
            .iter()
            .map(|&v| v > SUSIE_PRIOR_TOL)
            .collect();
        out.credible_sets[tt] = susie_credible_sets(&alpha, &active, x);
        if let Some(&last_elbo) = result.elbo_trace.last() {
            out.avg_elbo += last_elbo as f32;
            num_fitted += 1;
        }
    }
    out.avg_elbo /= num_fitted.max(1) as f32;
    (out, num_fitted)
}
