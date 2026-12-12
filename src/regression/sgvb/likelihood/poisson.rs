use std::sync::Arc;

use candle_core::{Result, Tensor};

use super::super::ops::{fused_log_likelihood, observed, Term};
use super::super::traits::BlackBoxLikelihood;

/// y ~ Poisson(exp(η)): log p = yη − exp(η), without log y!, which does
/// not depend on η.
pub struct PoissonLikelihood {
    y: Tensor,
    observed: Option<Arc<Vec<f32>>>,
}

impl PoissonLikelihood {
    pub fn new(y: Tensor) -> Result<Self> {
        Ok(Self {
            observed: observed(&y)?,
            y,
        })
    }

    fn candle_ops(&self, eta: &Tensor) -> Result<Tensor> {
        (eta.broadcast_mul(&self.y)? - eta.exp()?)?.sum((1, 2))
    }
}

#[derive(Clone)]
struct PoissonTerm;

impl Term for PoissonTerm {
    fn value(&self, y: f32, eta: f32, _: f32) -> f32 {
        y * eta - eta.exp()
    }

    fn grad(&self, y: f32, eta: f32, _: f32) -> [f32; 2] {
        [y - eta.exp(), 0.0]
    }
}

impl BlackBoxLikelihood for PoissonLikelihood {
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
        let [eta] = etas else {
            candle_core::bail!("the Poisson likelihood takes one linear predictor");
        };
        match fused_log_likelihood(&PoissonTerm, self.observed.as_ref(), etas)? {
            Some(ll) => Ok(ll),
            None => self.candle_ops(eta),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::sgvb::ops::tests::agree_all;
    use candle_core::{Device, Var};

    #[test]
    fn matches_y_eta_minus_exp_eta() -> Result<()> {
        let y = Tensor::new(&[[1f32], [2.], [3.]], &Device::Cpu)?;
        let eta = Tensor::new(&[[[0f32], [0.5], [1.]]], &Device::Cpu)?;
        let ll: f32 = PoissonLikelihood::new(y)?
            .log_likelihood(&[&eta])?
            .get(0)?
            .to_scalar()?;
        assert!((ll + 1.367_003).abs() < 1e-5, "{ll}");
        Ok(())
    }

    #[test]
    fn the_fused_likelihood_matches_candles_ops() -> Result<()> {
        let dev = Device::Cpu;
        let y = Tensor::rand(0f32, 10., (40, 2), &dev)?.floor()?;
        let likelihood = PoissonLikelihood::new(y)?;
        let eta = Var::from_tensor(&Tensor::randn(0f32, 1., (3, 40, 2), &dev)?)?;
        agree_all(
            &[&eta],
            |t| likelihood.log_likelihood(t),
            |t| likelihood.candle_ops(t[0]),
            1e-4,
        )
    }
}
