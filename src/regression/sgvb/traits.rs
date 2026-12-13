use candle_core::{Result, Tensor};

use super::ops::Design;
use super::GaussianPrior;

/// log p(y | η₁, η₂, …), evaluated on sampled linear predictors.
pub trait BlackBoxLikelihood {
    /// `etas`, each (S, n, k) for S draws, give the log-likelihood of each
    /// draw summed over the data, (S,).
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor>;

    /// The linear predictors with no features, one (1, k) per η in the
    /// order of `etas`, each within its clamp: where a model's intercepts
    /// start.
    fn null_etas(&self) -> Result<Vec<Tensor>>;
}

/// A variational family q(θ) of (p, k) coefficients.
pub trait VariationalDistribution {
    /// The mean of θ under q, (p, k)
    fn mean(&self) -> Result<Tensor>;

    /// The variance of θ under q, (p, k)
    fn var(&self) -> Result<Tensor>;

    /// The moments of η = Xθ for the design X (n, p), and KL(q || prior). Each q works these out from its
    /// own form: treating θ as Gaussian with `mean` and `var` is exact only
    /// for a mean-field Gaussian q.
    fn local_reparam(&self, design: &Design, prior: &GaussianPrior) -> Result<LocalReparamMoments>;

    /// Statistics of the posterior beyond its mean and SD, by name, each
    /// (p, k).
    fn extra_stats(&self) -> Result<Vec<(&'static str, Tensor)>> {
        Ok(vec![])
    }
}

/// What the local reparameterization trick needs from q: η = Xθ's mean and
/// variance, each (n, k), and KL(q || prior), a scalar.
pub struct LocalReparamMoments {
    pub eta_mean: Tensor,
    pub eta_var: Tensor,
    pub kl: Tensor,
}
