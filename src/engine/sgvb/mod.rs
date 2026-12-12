//! Stochastic gradient variational Bayes (SGVB): variational families, priors, likelihoods.
mod gaussian_prior;
mod likelihood;
mod loss;
mod regression_linear;
mod traits;
mod variational_gaussian;
mod variational_io;
mod variational_susie;

pub use gaussian_prior::GaussianPrior;
pub use likelihood::{GaussianLikelihood, NegativeBinomialLikelihood, PoissonLikelihood};
pub use loss::samples_local_reparam_loss;
pub use regression_linear::{GaussianRegressionSgvb, RegressionSgvb};
pub use traits::{
    AnalyticalKL, BlackBoxLikelihood, LocalReparamModel, LocalReparamMoments, LocalReparamSample,
    VariationalDistribution,
};
pub use variational_gaussian::GaussianVar;
pub use variational_io::VariationalOutput;
pub use variational_susie::SusieVar;

/// Starting log-SD of every variational coefficient: SD 0.05. Started at 1,
/// the sampled linear predictor's variance is about p, exp(η) of a count
/// likelihood swamps the gradient, and a fit of a few hundred steps stops
/// with SDs several times too wide. Posterior SDs of fitted coefficients are
/// usually well below 1, so the optimum is closer from a small start.
const INIT_LN_STD: f64 = -3.0;
