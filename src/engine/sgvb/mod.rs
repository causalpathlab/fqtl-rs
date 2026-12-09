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

pub use categorical::pip_from_alpha;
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
    AnalyticalKL, BlackBoxLikelihood, IndependentGateVariational, LocalReparamModel,
    LocalReparamSample, Prior, VariationalDistribution,
};
pub use variational_gaussian::GaussianVar;
pub use variational_io::VariationalOutput;
pub use variational_susie::SusieVar;
