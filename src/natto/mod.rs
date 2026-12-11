//! Semi-parametric causal fine-mapping of 0/1/2 dosages (NATTO).
//!
//! See [`rounds::fit_natto`] for the algorithm.

pub mod abf;
pub mod dosages;
pub mod expected;
pub mod history;
pub mod ipw;
pub mod logistic;
pub mod pcs;
pub mod rounds;

pub use pcs::{compute_genotype_pcs, compute_pcs, PcScores};
pub use rounds::{
    fit_natto, fit_natto_traits, Estimator, NattoParams, NattoResult, RoundStats, TraitFit,
};
