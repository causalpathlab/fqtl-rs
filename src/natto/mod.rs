//! Semi-parametric causal fine-mapping of 0/1/2 dosages (NATTO).
//!
//! See [`fit_natto`] for the algorithm.

pub(crate) mod abf;
pub(crate) mod dosages;
pub(crate) mod expected;
pub(crate) mod history;
pub(crate) mod ipw;
pub(crate) mod logistic;
pub(crate) mod pcs;
pub(crate) mod rounds;

pub use dosages::block_dosages;
pub use history::write_history;
pub use logistic::LogitParams;
pub use pcs::{compute_ancestry_pcs, compute_genotype_pcs, compute_pcs, PcScores};
pub use rounds::{
    bonferroni_cutoff, fit_natto, fit_natto_traits, Estimator, NattoParams, NattoResult,
    RoundStats, TraitFit,
};
