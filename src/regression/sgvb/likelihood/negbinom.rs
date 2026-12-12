use std::sync::Arc;

use candle_core::{Result, Tensor};

use super::super::ops::{
    clamp, clamp_factor, fused_log_likelihood, lgamma, lgamma_deriv, lgamma_value, observed, Term,
};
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
    observed: Option<Arc<Vec<f32>>>,
    /// Σ lgamma(y + 1), which does not depend on η
    lgamma_y_plus_1: Tensor,
}

impl NegativeBinomialLikelihood {
    pub fn new(y: Tensor) -> Result<Self> {
        let lgamma_y_plus_1 = lgamma(&(&y + 1.0)?)?.sum_all()?;
        Ok(Self {
            observed: observed(&y)?,
            y,
            lgamma_y_plus_1,
        })
    }

    /// Without the constant Σ lgamma(y + 1)
    fn candle_ops(&self, log_mu: &Tensor, log_r: &Tensor) -> Result<Tensor> {
        let log_mu = clamp(log_mu, -10.0, 10.0)?;
        let log_r = clamp(log_r, -10.0, 10.0)?;
        let r = log_r.exp()?;
        let y_plus_r = self.y.broadcast_add(&r)?;
        let log_r_plus_mu = (&r + log_mu.exp()?)?.log()?;
        let log_prob = (((lgamma(&y_plus_r)? - lgamma(&r)?)? + (&r * &log_r)?)?
            + self.y.broadcast_mul(&log_mu)?)?
            - (y_plus_r * log_r_plus_mu)?;
        log_prob?.sum((1, 2))
    }
}

/// One element's term, without lgamma(y + 1).
#[derive(Clone)]
struct NegbinTerm;

impl Term for NegbinTerm {
    fn value(&self, y: f32, log_mu: f32, log_r: f32) -> f32 {
        let (log_mu, log_r) = (log_mu.clamp(-10.0, 10.0), log_r.clamp(-10.0, 10.0));
        let r = log_r.exp();
        lgamma_value(y + r) - lgamma_value(r) + r * log_r + y * log_mu
            - (y + r) * (r + log_mu.exp()).ln()
    }

    /// ∂/∂log μ = y − (y + r) μ / (r + μ);
    /// ∂/∂log r = r [ψ(y + r) − ψ(r) + log r + 1 − log(r + μ) − (y + r)/(r + μ)],
    /// ψ the derivative of the lgamma approximation.
    fn grad(&self, y: f32, log_mu_raw: f32, log_r_raw: f32) -> [f32; 2] {
        let log_mu = log_mu_raw.clamp(-10.0, 10.0);
        let log_r = log_r_raw.clamp(-10.0, 10.0);
        let (mu, r) = (log_mu.exp(), log_r.exp());
        let ratio = (y + r) / (r + mu);
        [
            (y - ratio * mu) * clamp_factor(log_mu_raw, -10.0, 10.0),
            r * (lgamma_deriv(y + r) - lgamma_deriv(r) + log_r + 1.0 - (r + mu).ln() - ratio)
                * clamp_factor(log_r_raw, -10.0, 10.0),
        ]
    }
}

impl BlackBoxLikelihood for NegativeBinomialLikelihood {
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
        let [log_mu, log_r] = etas else {
            candle_core::bail!("the negative binomial needs a log-mean and a log-dispersion");
        };
        let ll = match fused_log_likelihood(&NegbinTerm, self.observed.as_ref(), etas)? {
            Some(ll) => ll,
            None => self.candle_ops(log_mu, log_r)?,
        };
        ll.broadcast_sub(&self.lgamma_y_plus_1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::sgvb::ops::tests::agree_all;
    use candle_core::{Device, Var};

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

    #[test]
    fn the_fused_likelihood_matches_candles_ops() -> Result<()> {
        let dev = Device::Cpu;
        let y = Tensor::rand(0f32, 30., (40, 2), &dev)?.floor()?;
        let likelihood = NegativeBinomialLikelihood::new(y)?;
        // some log-means and log-dispersions beyond the clamp
        let log_mu = Var::from_tensor(&Tensor::randn(0f32, 5., (3, 40, 2), &dev)?)?;
        let log_r = Var::from_tensor(&Tensor::randn(0f32, 5., (3, 40, 2), &dev)?)?;
        agree_all(
            &[&log_mu, &log_r],
            |t| {
                likelihood
                    .log_likelihood(t)?
                    .broadcast_add(&likelihood.lgamma_y_plus_1)
            },
            |t| likelihood.candle_ops(t[0], t[1]),
            1e-3,
        )
    }
}
