use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::traits::{
    AnalyticalKL, LocalReparamModel, LocalReparamMoments, LocalReparamSample,
    VariationalDistribution,
};
use super::variational_gaussian::GaussianVar;

/// η = Xθ, θ ~ q(θ) of variational family `V`, with prior `P`.
pub struct RegressionSgvb<V, P> {
    pub(crate) variational: V,
    prior: P,
    /// X, (n, p)
    x_design: Tensor,
    /// X ⊙ X, for the variance of η
    x_sq: Tensor,
}

impl<V: VariationalDistribution, P: AnalyticalKL> RegressionSgvb<V, P> {
    /// The model of q `variational` for the design `x_design` (n, p).
    pub fn from_variational(variational: V, x_design: Tensor, prior: P) -> Result<Self> {
        Ok(Self {
            variational,
            prior,
            x_sq: x_design.sqr()?,
            x_design,
        })
    }

    /// Posterior mean of the coefficients, (p, k).
    pub fn coef_mean(&self) -> Result<Tensor> {
        self.variational.mean()
    }

    /// Posterior variance of the coefficients, (p, k).
    pub fn coef_var(&self) -> Result<Tensor> {
        self.variational.var()
    }
}

impl<V: VariationalDistribution, P: AnalyticalKL> LocalReparamModel for RegressionSgvb<V, P> {
    /// The local reparameterization trick: η is drawn in n-space from its
    /// moments under q, η = E[η] ± √V[η] ⊙ ε, instead of drawing θ in
    /// p-space. Draws come in antithetic pairs (ε, −ε), so the noise of an
    /// even number of draws has mean exactly zero; an odd count adds one
    /// unpaired draw.
    fn forward(&self, num_samples: usize) -> Result<LocalReparamSample> {
        if num_samples == 0 {
            candle_core::bail!("forward needs at least one Monte Carlo sample");
        }
        let LocalReparamMoments {
            eta_mean,
            eta_var,
            kl,
        } = self
            .variational
            .local_reparam(&self.x_design, &self.x_sq, &self.prior)?;
        let (n, k) = eta_mean.dims2()?;
        let eta_std = (eta_var + 1e-8)?.sqrt()?.unsqueeze(0)?;
        let eta_mean = eta_mean.unsqueeze(0)?;
        let noise = |s: usize| -> Result<Tensor> {
            Tensor::randn(0f32, 1f32, (s, n, k), eta_mean.device())?
                .to_dtype(eta_mean.dtype())?
                .broadcast_mul(&eta_std)
        };
        let mut draws = Vec::with_capacity(3);
        if num_samples >= 2 {
            let half = noise(num_samples / 2)?;
            draws.push(eta_mean.broadcast_add(&half)?);
            draws.push(eta_mean.broadcast_sub(&half)?);
        }
        if num_samples % 2 == 1 {
            draws.push(eta_mean.broadcast_add(&noise(1)?)?);
        }
        Ok(LocalReparamSample {
            eta: Tensor::cat(&draws, 0)?,
            kl,
        })
    }
}

/// The model of a mean-field Gaussian q.
pub type GaussianRegressionSgvb<P> = RegressionSgvb<GaussianVar, P>;

impl<P: AnalyticalKL> GaussianRegressionSgvb<P> {
    /// A mean-field Gaussian q of (p, k) coefficients for `x_design` (n, p).
    pub fn new(vb: VarBuilder, x_design: Tensor, k: usize, prior: P) -> Result<Self> {
        let variational = GaussianVar::new(vb, x_design.dim(1)?, k)?;
        Self::from_variational(variational, x_design, prior)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sgvb::{GaussianPrior, SusieVar};
    use candle_core::{DType, Device};
    use candle_nn::{VarBuilder, VarMap};

    /// Coefficients are (p, k) and a forward pass gives S samples of η, (n, k)
    /// each, for a mean-field Gaussian and a SuSiE q alike.
    #[test]
    fn coefficients_and_samples_have_their_shapes() -> Result<()> {
        let (n, p, k, l, s) = (50, 20, 2, 3, 7);
        let device = Device::Cpu;
        let x = Tensor::randn(0f32, 1f32, (n, p), &device)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);

        let gauss = GaussianRegressionSgvb::new(
            vb.pp("gauss"),
            x.clone(),
            k,
            GaussianPrior::new(vb.pp("prior_gauss"), 1.0)?,
        )?;
        let susie = RegressionSgvb::from_variational(
            SusieVar::new(vb.pp("susie"), l, p, k)?,
            x,
            GaussianPrior::new(vb.pp("prior_susie"), 1.0)?,
        )?;
        for (mean, var, eta) in [
            (gauss.coef_mean()?, gauss.coef_var()?, gauss.forward(s)?.eta),
            (susie.coef_mean()?, susie.coef_var()?, susie.forward(s)?.eta),
        ] {
            assert_eq!(mean.dims(), &[p, k]);
            assert_eq!(var.dims(), &[p, k]);
            assert_eq!(eta.dims(), &[s, n, k]);
        }
        assert_eq!(susie.variational.pip()?.dims(), &[p, k]);
        Ok(())
    }
}
