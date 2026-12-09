//! Semi-parametric causal fine-mapping of 0/1/2 dosages (NATTO).
//!
//! See [`rounds::natto`] for the algorithm.

pub mod abf;
pub mod ipw;
pub mod logistic;
pub mod pcs;
pub mod rounds;

pub use pcs::genotype_pcs;
pub use rounds::{natto, NattoParams, NattoResult, RoundStats};
