use candle_core::{Result, Tensor};

use super::super::ops::clamp;
use super::super::traits::BlackBoxLikelihood;

/// y ~ N(η₁, exp(η₂)): η₁ the mean, η₂ the log-variance, clamped to
/// [−10, 10].
pub struct GaussianLikelihood {
    y: Tensor,
}

impl GaussianLikelihood {
    pub fn new(y: Tensor) -> Self {
        Self { y }
    }
}

impl BlackBoxLikelihood for GaussianLikelihood {
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
        let [mu, log_var] = etas else {
            candle_core::bail!("the Gaussian likelihood needs a mean and a log-variance");
        };
        let log_var = clamp(log_var, -10.0, 10.0)?;
        let scaled_sq = (mu.broadcast_sub(&self.y)?.sqr()? / log_var.exp()?)?;
        // −½ Σ [(y − μ)² / σ² + log σ² + log 2π], the constant added once
        let ln_2pi_total = self.y.elem_count() as f64 * (2.0 * std::f64::consts::PI).ln();
        ((scaled_sq + log_var)?.sum((1, 2))? + ln_2pi_total)? * -0.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn a_perfect_fit_at_unit_variance_is_minus_half_n_log_2pi() -> Result<()> {
        let y = Tensor::new(&[[0f32], [1.], [2.]], &Device::Cpu)?;
        let mu = y.unsqueeze(0)?;
        let log_var = mu.zeros_like()?;
        let ll: f32 = GaussianLikelihood::new(y)
            .log_likelihood(&[&mu, &log_var])?
            .get(0)?
            .to_scalar()?;
        assert!((ll + 2.756_815_6).abs() < 1e-5, "{ll}");
        Ok(())
    }
}
