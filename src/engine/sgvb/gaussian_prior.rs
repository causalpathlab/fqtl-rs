use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::traits::AnalyticalKL;

/// Maximum value for ln(τ) to prevent numerical overflow.
/// ln(100) ≈ 4.6, so τ is capped at ~100.
const MAX_LN_TAU: f64 = 4.6;

/// Learnable Gaussian prior p(θ) = N(0, τ²I)
///
/// The prior scale τ is a learnable parameter stored as ln(τ).
/// τ is capped at exp(MAX_LN_TAU) ≈ 100 to prevent numerical issues.
pub struct GaussianPrior {
    /// Log scale parameter ln(τ)
    ln_tau: Tensor,
}

impl GaussianPrior {
    /// Create a new Gaussian prior with learnable scale.
    ///
    /// # Arguments
    /// * `vb` - VarBuilder for creating trainable parameters
    /// * `init_tau` - Initial value for τ (will be stored as ln(τ))
    ///
    /// # Returns
    /// Initialized GaussianPrior
    pub fn new(vb: VarBuilder, init_tau: f32) -> Result<Self> {
        let ln_tau_init = init_tau.ln();
        let ln_tau = vb.get_with_hints((), "ln_tau", candle_nn::Init::Const(ln_tau_init as f64))?;
        Ok(Self { ln_tau })
    }
}

impl AnalyticalKL for GaussianPrior {
    /// KL(N(μ, σ²) ‖ N(0, τ²)) = ln(τ/σ) + (σ² + μ²)/(2τ²) − 0.5 per element
    fn kl_elements(&self, mean: &Tensor, var: &Tensor) -> Result<Tensor> {
        let dtype = mean.dtype();

        let ln_tau_clamped = self
            .ln_tau
            .clamp(-MAX_LN_TAU, MAX_LN_TAU)?
            .to_dtype(dtype)?;
        let tau = ln_tau_clamped.exp()?;
        let tau_sq = tau.sqr()?;

        // ln(τ) - 0.5·ln(var)
        let ln_var = (var + 1e-8)?.log()?;
        let log_term = ln_tau_clamped.broadcast_sub(&(ln_var * 0.5)?)?;

        // (var + mean²) / (2τ²)
        let quad_term = ((var + mean.sqr()?)?.broadcast_div(&tau_sq)? * 0.5)?;

        // KL per element = ln(τ/σ) + (σ² + μ²)/(2τ²) - 0.5
        (log_term + quad_term)? - 0.5
    }
}
