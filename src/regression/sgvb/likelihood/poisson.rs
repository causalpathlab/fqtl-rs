use candle_core::{Result, Tensor};

use super::super::ops::{fused_log_likelihood, Term};
use super::super::traits::BlackBoxLikelihood;
use super::clamped_log;

/// y ~ Poisson(exp(η)): log p = yη − exp(η), without log y!, which does
/// not depend on η.
pub struct PoissonLikelihood {
    y: Tensor,
}

impl PoissonLikelihood {
    pub fn new(y: Tensor) -> Self {
        Self { y }
    }

    fn candle_ops(&self, eta: &Tensor) -> Result<Tensor> {
        (eta.broadcast_mul(&self.y)? - eta.exp()?)?.sum((1, 2))
    }
}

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
        fused_log_likelihood(PoissonTerm, &self.y, etas, || self.candle_ops(eta))
    }

    /// The log of each output's mean.
    fn null_etas(&self) -> Result<Vec<Tensor>> {
        Ok(vec![clamped_log(&self.y.mean_keepdim(0)?)?])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::sgvb::ops::tests::agree_all;
    use candle_core::{DType, Device, Var};

    #[test]
    fn matches_y_eta_minus_exp_eta() -> Result<()> {
        let y = Tensor::new(&[[1f32], [2.], [3.]], &Device::Cpu)?;
        let eta = Tensor::new(&[[[0f32], [0.5], [1.]]], &Device::Cpu)?;
        let ll: f32 = PoissonLikelihood::new(y)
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
        let likelihood = PoissonLikelihood::new(y);
        let eta = Var::from_tensor(&Tensor::randn(0f32, 1., (3, 40, 2), &dev)?)?;
        agree_all(
            &[&eta],
            |t| likelihood.log_likelihood(t),
            |t| likelihood.candle_ops(t[0]),
            1e-4,
        )?;
        // η transposed against y is candle's broadcast error, not a wrong sum
        let eta_t = Tensor::zeros((3, 2, 40), DType::F32, &dev)?;
        assert!(likelihood.log_likelihood(&[&eta_t]).is_err());
        // no data: candle's ops, a zero sum per draw
        let empty = PoissonLikelihood::new(Tensor::zeros((0, 2), DType::F32, &dev)?);
        let ll = empty.log_likelihood(&[&Tensor::zeros((3, 0, 2), DType::F32, &dev)?])?;
        assert_eq!(ll.to_vec1::<f32>()?, [0.0; 3]);
        Ok(())
    }
}
