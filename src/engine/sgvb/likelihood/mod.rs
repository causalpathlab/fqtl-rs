//! Likelihood functions for SGVB inference.
mod gaussian;
mod negbinom;
mod poisson;

pub use gaussian::GaussianLikelihood;
pub use negbinom::NegativeBinomialLikelihood;
pub use poisson::PoissonLikelihood;
