use candle_core::{Result, Tensor};

use super::super::traits::BlackBoxLikelihood;

/// Paul Mineiro's fast lgamma, for x > 0:
/// −2.081061466 − x + 0.0833333/(x+3) − log(x(1+x)(2+x)) + (2.5+x) log(x+3).
fn lgamma_approx(x: &Tensor) -> Result<Tensor> {
    let xp3 = (x + 3.0)?;
    let logterm = ((x * (x + 1.0)?)? * (x + 2.0)?)?.log()?;
    let mult_term = ((x + 2.5)? * xp3.log()?)?;
    ((((xp3.recip()? * 0.0833333)? - 2.081061466)? - x)? - logterm)? + mult_term
}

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
        let lgamma_y_plus_1 = lgamma_approx(&(&y + 1.0)?)?.sum_all()?;
        Ok(Self { y, lgamma_y_plus_1 })
    }
}

impl BlackBoxLikelihood for NegativeBinomialLikelihood {
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
        let [log_mu, log_r] = etas else {
            candle_core::bail!("the negative binomial needs a log-mean and a log-dispersion");
        };
        let log_mu = log_mu.clamp(-10.0, 10.0)?;
        let log_r = log_r.clamp(-10.0, 10.0)?;
        let r = log_r.exp()?;
        let y_plus_r = self.y.broadcast_add(&r)?;
        let log_r_plus_mu = (&r + log_mu.exp()?)?.log()?;
        let log_prob = (((lgamma_approx(&y_plus_r)? - lgamma_approx(&r)?)? + (&r * &log_r)?)?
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

    #[test]
    fn lgamma_approx_is_close() -> Result<()> {
        let x = Tensor::new(&[1f32, 2., 5., 10.], &Device::Cpu)?;
        let vals: Vec<f32> = lgamma_approx(&x)?.to_vec1()?;
        for (v, exact) in vals.iter().zip([0.0, 0.0, 3.178_054, 12.801_827]) {
            assert!((v - exact).abs() < 1e-3, "{v} vs {exact}");
        }
        Ok(())
    }
}
