//! Semi-parametric causal fine-mapping of 0/1/2 dosages (NATTO).
//!
//! [`fit_mt_natto`] runs the algorithm on several traits together,
//! [`fit_natto`] on one; the `multi_trait` module describes it.

pub(crate) mod abf;
pub(crate) mod contrast;
pub(crate) mod dosages;
pub(crate) mod effects;
pub(crate) mod expected;
pub(crate) mod history;
pub(crate) mod logistic;
pub(crate) mod multi_trait;
pub(crate) mod nested;
pub(crate) mod pcs;
pub(crate) mod rounds;
pub(crate) mod single_trait;

pub use dosages::block_dosages;
pub use effects::write_effects;
pub use history::write_history;
pub use logistic::LogitParams;
pub use multi_trait::{
    fit_mt_natto, joint_test_inflation, CopyEffects, EffectShape, MtNattoParams, MtNattoResult,
};
pub use pcs::{compute_ancestry_pcs, compute_genotype_pcs, compute_pcs, PcScores};
pub use rounds::{
    bonferroni_cutoff, unusable_outcomes, Estimator, NattoParams, NattoTraits, PipModel, RoundStats,
};
pub use single_trait::{fit_natto, fit_natto_traits, NattoResult, TraitEffect, TraitFit};
