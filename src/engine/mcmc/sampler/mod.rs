//! MCMC engine: the generic runner a model plugs into.

mod model;
mod runner;

pub use model::McmcModel;
pub use runner::{run_mcmc, McmcParams};
