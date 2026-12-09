//! Small numerical helpers shared by the fine-mapping methods and simulators.
//! Each is generic over `f32`/`f64` so one implementation serves every caller.

pub mod credible_set;
pub mod log_weights;
pub mod pip;
pub mod sigmoid;
pub mod standardize;

pub use credible_set::credible_set;
pub use log_weights::normalize_log_weights;
pub use pip::pip;
pub use sigmoid::sigmoid;
pub use standardize::{is_degenerate, mean_sd, standardize};
