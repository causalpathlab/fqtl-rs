use candle_core::{Result, Tensor};

use super::super::ops::{clamp, lgamma};
use super::super::traits::BlackBoxLikelihood;

/// y ~ NB(μ, r), μ = exp(η₁) the mean and r = exp(η₂) the dispersion, both
/// log-scales clamped to [−10, 10]; Var(y) = μ + μ²/r.
///
/// ```text
/// log P(y | μ, r) = lgamma(y + r) − lgamma(r) − lgamma(y + 1)
///                 + r log r + y log μ − (r + y) log(r + μ)
/// ```
pub struct NegativeBinomialLikelihood {
    y: Tensor,
    /// Σ lgamma(y + 1), which does not depend on η
    lgamma_y_plus_1: Tensor,
}

impl NegativeBinomialLikelihood {
    pub fn new(y: Tensor) -> Result<Self> {
        let lgamma_y_plus_1 = lgamma(&(&y + 1.0)?)?.sum_all()?;
        Ok(Self { y, lgamma_y_plus_1 })
    }
}

impl BlackBoxLikelihood for NegativeBinomialLikelihood {
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
        let [log_mu, log_r] = etas else {
            candle_core::bail!("the negative binomial needs a log-mean and a log-dispersion");
        };
        let log_mu = clamp(log_mu, -10.0, 10.0)?;
        let log_r = clamp(log_r, -10.0, 10.0)?;
        let r = log_r.exp()?;
        let y_plus_r = self.y.broadcast_add(&r)?;
        let log_r_plus_mu = (&r + log_mu.exp()?)?.log()?;
        let log_prob = (((lgamma(&y_plus_r)? - lgamma(&r)?)? + (&r * &log_r)?)?
            + self.y.broadcast_mul(&log_mu)?)?
            - (y_plus_r * log_r_plus_mu)?;
        log_prob?.sum((1, 2))?.broadcast_sub(&self.lgamma_y_plus_1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn matches_the_exact_log_likelihood() -> Result<()> {
        let y = Tensor::new(&[[1f32], [2.], [5.]], &Device::Cpu)?;
        let log_mu = Tensor::new(&[[[0f32], [0.5], [1.5]]], &Device::Cpu)?;
        let log_r = log_mu.ones_like()?;
        let ll: f32 = NegativeBinomialLikelihood::new(y)?
            .log_likelihood(&[&log_mu, &log_r])?
            .get(0)?
            .to_scalar()?;
        // with the exact lgamma (Python's math.lgamma)
        assert!((ll + 5.073_995).abs() < 0.01, "{ll}");
        Ok(())
    }
}
