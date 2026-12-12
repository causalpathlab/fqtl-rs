use candle_core::{Result, Tensor};

use super::GaussianPrior;

/// log p(y | η₁, η₂, …), evaluated on sampled linear predictors.
pub trait BlackBoxLikelihood {
    /// `etas`, each (S, n, k) for S draws, give the log-likelihood of each
    /// draw summed over the data, (S,).
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor>;
}

/// A variational family q(θ) of (p, k) coefficients.
pub trait VariationalDistribution {
    /// The mean of θ under q, (p, k)
    fn mean(&self) -> Result<Tensor>;

    /// The variance of θ under q, (p, k)
    fn var(&self) -> Result<Tensor>;

    /// The moments of η = Xθ for the design `x` (n, p), whose elementwise
    /// square is `x_sq`, and KL(q || prior). Each q works these out from its
    /// own form: treating θ as Gaussian with `mean` and `var` is exact only
    /// for a mean-field Gaussian q.
    fn local_reparam(
        &self,
        x: &Tensor,
        x_sq: &Tensor,
        prior: &GaussianPrior,
    ) -> Result<LocalReparamMoments>;

    /// The posterior's statistics by name, each (p, k): `mean`, `std`, and
    /// any the family adds.
    fn stats(&self) -> Result<Vec<(&'static str, Tensor)>>;
}

/// What the local reparameterization trick needs from q: η = Xθ's mean and
/// variance, each (n, k), and KL(q || prior), a scalar.
pub struct LocalReparamMoments {
    pub eta_mean: Tensor,
    pub eta_var: Tensor,
    pub kl: Tensor,
}

/// Draws of η, (S, n, k), and KL(q || prior), a scalar.
pub struct LocalReparamSample {
    pub eta: Tensor,
    pub kl: Tensor,
}
