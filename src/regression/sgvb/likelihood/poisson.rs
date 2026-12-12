use candle_core::{Result, Tensor};

use super::super::traits::BlackBoxLikelihood;

/// y ~ Poisson(exp(η)): log p = yη − exp(η), without log y!, which does
/// not depend on η.
pub struct PoissonLikelihood {
    y: Tensor,
}

impl PoissonLikelihood {
    pub fn new(y: Tensor) -> Self {
        Self { y }
    }
}

impl BlackBoxLikelihood for PoissonLikelihood {
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
        let [eta] = etas else {
            candle_core::bail!("the Poisson likelihood takes one linear predictor");
        };
        (eta.broadcast_mul(&self.y)? - eta.exp()?)?.sum((1, 2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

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
}
