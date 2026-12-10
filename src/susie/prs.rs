//! Per-block fine-mapping for the ridge-PRS route: runs IBSS SuSiE (`susie::ibss`) on
//! every trait of an LD block at once and returns a `BlockFitResult`.

use crate::engine::candle_core::Device;
use crate::linalg::traits::ConvertMatOps;
use crate::summary_stats::pipeline::BlockFitResult;
use crate::susie::ibss::{fit_susie_ibss_traits, IbssParams, IbssResult};
use crate::susie::susie_credible_sets;
use anyhow::Result;
use log::warn;
use nalgebra::DMatrix;

/// Fit a single block using IBSS SuSiE on individual-level data: every column of
/// `y_block` (NaN = missing) at once, sharing the work on `x_block`. A column that
/// cannot be fitted gets zero PIPs and effects, with a warning.
///
pub fn fit_block_ibss(
    x_block: &DMatrix<f32>,
    y_block: &DMatrix<f32>,
    params: &IbssParams,
) -> Result<BlockFitResult> {
    let x = x_block.to_tensor(&Device::Cpu)?;
    let fits = fit_susie_ibss_traits(&x, &y_block.map(f64::from), params)?;
    let traits: Vec<usize> = (0..y_block.ncols()).collect();
    Ok(ibss_block_result(fits, x_block, &traits).0)
}

/// Per-trait IBSS fits (a failed trait gets zero results, with a warning) as
/// one block result, with credible sets pure in `x` (the genotypes of the
/// fitted variants), and the number of traits fitted. The ELBO is the mean
/// over the fitted traits. Posterior means and sds are susieR's
/// (`coef`, `susie_get_posterior_sd`) per unit of the design's columns.
/// `traits` names each fit's trait (its column in the caller's block) in
/// warnings.
pub(crate) fn ibss_block_result(
    fits: Vec<Result<IbssResult>>,
    x: &DMatrix<f32>,
    traits: &[usize],
) -> (BlockFitResult, usize) {
    let (p, t) = (x.ncols(), fits.len());
    let mut out = BlockFitResult::zeros(p, t, 0.0);
    let mut num_fitted = 0;
    for (tt, result) in fits.into_iter().enumerate() {
        let result = match result {
            Ok(r) => r,
            Err(e) => {
                warn!("IBSS: trait {} skipped: {e}", traits[tt]);
                continue;
            }
        };
        let (mean, sd) = (result.beta_mean(), result.beta_sd());
        for j in 0..p {
            out.pip[(j, tt)] = result.pip[j] as f32;
            out.posterior_mean[(j, tt)] = mean[j] as f32;
            out.posterior_se[(j, tt)] = sd[j] as f32;
        }
        let alpha: Vec<Vec<f32>> = result
            .alpha
            .iter()
            .map(|a| a.iter().map(|&w| w as f32).collect())
            .collect();
        out.credible_sets[tt] = susie_credible_sets(&alpha, Some(&result.active()), x);
        if let Some(&last_elbo) = result.elbo_trace.last() {
            out.avg_elbo += last_elbo as f32;
            num_fitted += 1;
        }
    }
    out.avg_elbo /= num_fitted.max(1) as f32;
    (out, num_fitted)
}
