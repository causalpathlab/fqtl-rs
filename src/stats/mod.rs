//! Small numerical helpers shared by the fine-mapping methods and simulators.
//! Each is generic over `f32`/`f64` so one implementation serves every caller.

pub mod brent;
pub mod credible_set;
pub mod log_weights;
pub mod mixture;
pub mod multi_trait;
pub mod normal;
pub mod pip;
pub mod sigmoid;
pub mod single_effect;
pub mod standardize;

pub use brent::brent_fmin;
pub use credible_set::{credible_set, set_of_each_variable, CredibleSet};
pub use log_weights::{log_sum_exp, log_sum_exp_extended, normalize_log_weights, sum_extended};
pub use mixture::mixture_mean_se;
pub use normal::{chi2_2df_to_z, t_to_z};
pub use pip::pip;
pub use sigmoid::sigmoid;
pub use single_effect::{ser_log_bf, ser_posterior};
pub use standardize::{is_degenerate, mean_sd, mean_sd_sample, standardize};
