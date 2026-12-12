use std::sync::Arc;

use candle_core::{Result, Tensor};

use super::super::ops::{clamp, clamp_factor, fused_log_likelihood, observed, Term};
use super::super::traits::BlackBoxLikelihood;

/// y ~ N(η₁, exp(η₂)): η₁ the mean, η₂ the log-variance, clamped to
/// [−10, 10].
pub struct GaussianLikelihood {
    y: Tensor,
    observed: Option<Arc<Vec<f32>>>,
}

impl GaussianLikelihood {
    pub fn new(y: Tensor) -> Result<Self> {
        Ok(Self {
            observed: observed(&y)?,
            y,
        })
    }

    fn candle_ops(&self, mu: &Tensor, log_var: &Tensor) -> Result<Tensor> {
        let log_var = clamp(log_var, -10.0, 10.0)?;
        let scaled_sq = (mu.broadcast_sub(&self.y)?.sqr()? / log_var.exp()?)?;
        // −½ Σ [(y − μ)² / σ² + log σ² + log 2π], the constant added once
        let ln_2pi_total = self.y.elem_count() as f64 * LN_2PI as f64;
        ((scaled_sq + log_var)?.sum((1, 2))? + ln_2pi_total)? * -0.5
    }
}

const LN_2PI: f32 = 1.837_877_1;

#[derive(Clone)]
struct GaussianTerm;

impl Term for GaussianTerm {
    fn value(&self, y: f32, mu: f32, log_var: f32) -> f32 {
        let log_var = log_var.clamp(-10.0, 10.0);
        let r = y - mu;
        -0.5 * (r * r * (-log_var).exp() + log_var + LN_2PI)
    }

    fn grad(&self, y: f32, mu: f32, log_var_raw: f32) -> [f32; 2] {
        let log_var = log_var_raw.clamp(-10.0, 10.0);
        let r = y - mu;
        let scaled = r * (-log_var).exp();
        [
            scaled,
            0.5 * (r * scaled - 1.0) * clamp_factor(log_var_raw, -10.0, 10.0),
        ]
    }
}

impl BlackBoxLikelihood for GaussianLikelihood {
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
        let [mu, log_var] = etas else {
            candle_core::bail!("the Gaussian likelihood needs a mean and a log-variance");
        };
        match fused_log_likelihood(&GaussianTerm, self.observed.as_ref(), etas)? {
            Some(ll) => Ok(ll),
            None => self.candle_ops(mu, log_var),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::sgvb::ops::tests::agree_all;
    use candle_core::{Device, Var};

    #[test]
    fn a_perfect_fit_at_unit_variance_is_minus_half_n_log_2pi() -> Result<()> {
        let y = Tensor::new(&[[0f32], [1.], [2.]], &Device::Cpu)?;
        let mu = y.unsqueeze(0)?;
        let log_var = mu.zeros_like()?;
        let ll: f32 = GaussianLikelihood::new(y)?
            .log_likelihood(&[&mu, &log_var])?
            .get(0)?
            .to_scalar()?;
        assert!((ll + 2.756_815_6).abs() < 1e-5, "{ll}");
        Ok(())
    }

    #[test]
    fn the_fused_likelihood_matches_candles_ops() -> Result<()> {
        let dev = Device::Cpu;
        let likelihood = GaussianLikelihood::new(Tensor::randn(0f32, 2., (40, 2), &dev)?)?;
        let mu = Var::from_tensor(&Tensor::randn(0f32, 1., (3, 40, 2), &dev)?)?;
        // some log-variances beyond the clamp
        let log_var = Var::from_tensor(&Tensor::randn(0f32, 6., (3, 40, 2), &dev)?)?;
        agree_all(
            &[&mu, &log_var],
            |t| likelihood.log_likelihood(t),
            |t| likelihood.candle_ops(t[0], t[1]),
            1e-4,
        )
    }
}
