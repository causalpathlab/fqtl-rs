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
pub use prs::fit_block_cavi;
pub use rss::{fit_block_rss, refine_high_pip_variants, RefinementInput, RefinementParams};
pub use sgvb::{
    fit_block_sgvb, BlockFitResultDetailed, ComputeDevice, ModelType, PriorType, SgvbFitParams,
};
