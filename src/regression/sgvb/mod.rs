//! Stochastic gradient variational Bayes for fit-regression: the
//! variational families of the coefficients, their Gaussian prior, the
//! likelihoods, and the model sampled by local reparameterization.
mod gaussian_prior;
mod likelihood;
mod model;
mod ops;
mod traits;
mod variational_gaussian;
mod variational_susie;

use gaussian_prior::GaussianPrior;
pub(super) use likelihood::{GaussianLikelihood, NegativeBinomialLikelihood, PoissonLikelihood};
pub use model::{write_intercepts, RegressionSgvb};
pub(super) use traits::BlackBoxLikelihood;

/// Starting log-SD of every variational coefficient: SD 0.05. Started at 1,
/// the sampled linear predictor's variance is about p, exp(η) of a count
/// likelihood swamps the gradient, and a fit of a few hundred steps stops
/// with SDs several times too wide. Posterior SDs of fitted coefficients are
/// usually well below 1, so the optimum is closer from a small start.
const INIT_LN_STD: f64 = -3.0;
