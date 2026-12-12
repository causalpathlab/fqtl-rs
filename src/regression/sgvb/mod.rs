//! Stochastic gradient variational Bayes for fit-regression: the
//! variational families of the coefficients, their Gaussian prior, the
//! likelihoods, and the local-reparameterization model and loss.
mod gaussian_prior;
mod likelihood;
mod loss;
mod model;
mod traits;
mod variational_gaussian;
mod variational_io;
mod variational_susie;

pub(super) use gaussian_prior::GaussianPrior;
pub(super) use likelihood::{GaussianLikelihood, NegativeBinomialLikelihood, PoissonLikelihood};
pub(super) use loss::samples_local_reparam_loss;
pub use model::RegressionSgvb;
pub(super) use traits::BlackBoxLikelihood;
pub(super) use variational_susie::SusieVar;

/// Starting log-SD of every variational coefficient: SD 0.05. Started at 1,
/// the sampled linear predictor's variance is about p, exp(η) of a count
/// likelihood swamps the gradient, and a fit of a few hundred steps stops
/// with SDs several times too wide. Posterior SDs of fitted coefficients are
/// usually well below 1, so the optimum is closer from a small start.
const INIT_LN_STD: f64 = -3.0;
