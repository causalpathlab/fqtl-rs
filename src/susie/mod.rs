//! Sum of single effects (SuSiE) fine-mapping.
//!
//! - `cavi`: coordinate-ascent SuSiE on individual-level data.
//! - `sgvb`: SGVB fit on individual-level data, and the model settings shared with `rss`.
//! - `rss`: SGVB fit on summary statistics, plus high-PIP refinement.
//! - `mcmc`: MCMC fit on summary statistics.
//! - `prs`: per-block CAVI fit used by the ridge-PRS route.
pub mod cavi;
pub mod mcmc;
pub mod prs;
pub mod rss;
pub mod sgvb;

// The per-block result and RSS settings these fitters take and return.
pub use crate::summary_stats::pipeline::{BlockFitResult, RssParams};
pub use mcmc::{McmcFitParams, McmcPriorType, McmcSampler};
pub use prs::{fit_block_cavi, median_prior_var};
pub use rss::{fit_block_rss, refine_high_pip_variants, RefinementInput, RefinementParams};
pub use sgvb::{fit_block_sgvb, ModelType, PerPriorFitResult, PriorType, SgvbFitParams};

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
