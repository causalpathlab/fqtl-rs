use candle_core::{Result, Tensor};

/// Black-box likelihood trait.
/// The likelihood function is treated as a black box - no gradients flow through it.
pub trait BlackBoxLikelihood {
    /// Evaluate log p(y|η) - NO gradients through this
    ///
    /// # Arguments
    /// * `etas` - Slice of linear predictor tensors, each shape (S, n, k) for S samples
    ///
    /// # Returns
    /// Log-likelihood values, shape (S,) summed over observations, or (S, n) per observation
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor>;
}

/// Variational distribution trait for local reparameterization.
pub trait VariationalDistribution {
    /// Get the variational mean μ.
    ///
    /// # Returns
    /// Mean tensor, shape (p, k)
    fn mean(&self) -> Result<Tensor>;

    /// Get the variational variance σ².
    ///
    /// # Returns
    /// Variance tensor, shape (p, k)
    fn var(&self) -> Result<Tensor>;

    /// The moments of η = Xθ for the design `x` (n, p), whose elementwise
    /// square is `x_sq`, and KL(q || prior). Each q works these out from its
    /// own form: treating θ as Gaussian with `mean` and `var` is exact only
    /// for a mean-field Gaussian q.
    fn local_reparam(
        &self,
        x: &Tensor,
        x_sq: &Tensor,
        prior: &dyn AnalyticalKL,
    ) -> Result<LocalReparamMoments>;
}

/// What the local reparameterization trick needs from q: η = Xθ's mean and
/// variance, each (n, k), and KL(q || prior), a scalar.
pub struct LocalReparamMoments {
    pub eta_mean: Tensor,
    pub eta_var: Tensor,
    pub kl: Tensor,
}

/// Prior distribution trait.
pub trait Prior {
    /// Compute log p(θ) under the prior.
    ///
    /// # Arguments
    /// * `theta` - Parameter samples, shape (S, p, k)
    ///
    /// # Returns
    /// Log prior probability, shape (S,) summed over parameter dimensions
    fn log_prob(&self, theta: &Tensor) -> Result<Tensor>;
}

/// Trait for priors that support analytical KL divergence from a Gaussian q.
///
/// Used by the local reparameterization trick to avoid sampling in p-space.
pub trait AnalyticalKL {
    /// KL(N(mean, var) || prior) of each element, the shape of `mean` and `var`
    /// (the variational mean and variance), over which the prior broadcasts.
    fn kl_elements(&self, mean: &Tensor, var: &Tensor) -> Result<Tensor>;
}

/// Trait for models that support local reparameterization sampling.
pub trait LocalReparamModel {
    /// Sample η in n-space using the local reparameterization trick.
    fn forward(&self, num_samples: usize) -> Result<LocalReparamSample>;
}

/// Sample output from local reparameterization (sampling in n-space, not p-space).
pub struct LocalReparamSample {
    /// Linear predictor samples, shape (S, n, k) — sampled in n-space
    pub eta: Tensor,
    /// Analytical KL divergence, scalar
    pub kl: Tensor,
}
