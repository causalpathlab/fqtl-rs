use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::traits::AnalyticalKL;

/// ln τ is clamped to ±4.6, so τ stays within [0.01, 100].
const MAX_LN_TAU: f64 = 4.6;

/// p(θ) = N(0, τ²I), with τ learned (as ln τ).
pub struct GaussianPrior {
    ln_tau: Tensor,
}

impl GaussianPrior {
    pub fn new(vb: VarBuilder, init_tau: f32) -> Result<Self> {
        let init = candle_nn::Init::Const(f64::from(init_tau.ln()));
        Ok(Self {
            ln_tau: vb.get_with_hints((), "ln_tau", init)?,
        })
    }
}

impl AnalyticalKL for GaussianPrior {
    /// KL(N(μ, σ²) ‖ N(0, τ²)) = ln(τ/σ) + (σ² + μ²)/(2τ²) − ½ per element.
    fn kl_elements(&self, mean: &Tensor, var: &Tensor) -> Result<Tensor> {
        let ln_tau = self
            .ln_tau
            .clamp(-MAX_LN_TAU, MAX_LN_TAU)?
            .to_dtype(mean.dtype())?;
        let tau_sq = (&ln_tau * 2.0)?.exp()?;
        let log_term = ln_tau.broadcast_sub(&((var + 1e-8)?.log()? * 0.5)?)?;
        let quad_term = ((var + mean.sqr()?)?.broadcast_div(&tau_sq)? * 0.5)?;
        (log_term + quad_term)? - 0.5
    }
}
