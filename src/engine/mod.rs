//! Inference engines shared by the fine-mapping methods: stochastic-gradient
//! variational Bayes (`sgvb`) and MCMC (`mcmc`).
pub use candle_core;
pub use candle_nn;

pub mod mcmc;
pub mod sgvb;
