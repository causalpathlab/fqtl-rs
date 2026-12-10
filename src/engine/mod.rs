//! Inference engines shared by the methods: stochastic-gradient variational
//! Bayes (`sgvb`). SuSiE's own samplers live with SuSiE (`susie::mcmc`).
pub use candle_core;
pub use candle_nn;

pub mod sgvb;
