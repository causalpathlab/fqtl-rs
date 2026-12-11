//! Stochastic gradient variational Bayes (SGVB): variational families, priors, likelihoods.
mod categorical;
mod composite_model;
mod gaussian_prior;
pub mod likelihood;
mod loss;
mod regression_linear;
mod traits;
mod variational_gaussian;
mod variational_io;
mod variational_susie;

pub use composite_model::{
    composite_local_reparam_loss, samples_local_reparam_loss, CompositeModel,
};
pub use gaussian_prior::GaussianPrior;
pub use likelihood::{
    lgamma_approx, GaussianLikelihood, NegativeBinomialLikelihood, PoissonLikelihood,
};
pub use loss::{antithetic_epsilon, generic_local_reparam_loss, local_reparam_loss, SgvbParams};
pub use regression_linear::{GaussianRegressionSgvb, RegressionSgvb};
pub use traits::{
    AnalyticalKL, BlackBoxLikelihood, LocalReparamModel, LocalReparamSample, Prior,
    VariationalDistribution,
};
pub use variational_gaussian::GaussianVar;
pub use variational_io::VariationalOutput;
pub use variational_susie::SusieVar;

/// Starting log-SD of every variational coefficient: SD 0.05.
///
/// The local reparameterization samples the linear predictor with variance
/// Σ_j x_ij² σ_j², about p at the start if every σ_j were 1. A Poisson or
/// negative-binomial likelihood then sees exp(η) at that variance, and AdamW
/// at learning rate 0.01 lowers ln σ by about 0.01 a step, so at the default
/// 500 steps the fit had not yet reached the posterior: Poisson coefficients
/// were off by up to 1 and the reported SDs were 8 to 30 times too wide, for
/// a Gaussian likelihood too. Starting small lets σ grow to the posterior
/// SD instead, in fewer steps than it took to shrink.
pub const INIT_LN_STD: f64 = -3.0;
