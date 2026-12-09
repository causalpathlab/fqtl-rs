//! Likelihood functions for SGVB inference.
mod gaussian;
mod negbinom;
mod poisson;

pub use gaussian::GaussianLikelihood;
pub use negbinom::{lgamma_approx, NegativeBinomialLikelihood};
pub use poisson::PoissonLikelihood;
