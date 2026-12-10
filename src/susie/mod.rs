//! Sum of single effects (SuSiE) fine-mapping.
//!
//! - `cavi`: coordinate-ascent SuSiE (IBSS).
//! - `prs`: per-block CAVI fit on individual-level data (fit-susie and the
//!   ridge-PRS route).
//! - `rss`: CAVI fit on summary statistics, in the LD eigen-space.
//! - `mcmc`: MCMC fit on summary statistics (`mcmc::gibbs`: SuSiE's Gibbs
//!   sampler).
pub mod cavi;
pub mod mcmc;
pub mod prs;
pub mod rss;

// The per-block result and RSS settings these fitters take and return.
pub use crate::summary_stats::pipeline::{BlockFitResult, RssParams};
pub use mcmc::{McmcFitParams, McmcSampler};
pub use prs::fit_block_cavi;
pub use rss::CaviRss;

use crate::stats::{credible_sets, CredibleSet};
use nalgebra::DMatrix;

/// Coverage of a SuSiE credible set.
pub const SUSIE_COVERAGE: f32 = 0.95;
/// A SuSiE credible set whose members' smallest absolute correlation is
/// below this is not reported (susieR's `min_abs_corr`).
pub const SUSIE_MIN_PURITY: f32 = 0.5;

/// The SuSiE credible sets of one trait's single effects `alpha[l][j]`, pure
/// in `x` (the genotypes of the fitted variants).
pub(crate) fn susie_credible_sets(alpha: &[Vec<f32>], x: &DMatrix<f32>) -> Vec<CredibleSet> {
    credible_sets(alpha, SUSIE_COVERAGE, Some((x, SUSIE_MIN_PURITY)))
}
