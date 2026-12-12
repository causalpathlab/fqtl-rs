use candle_core::Tensor;
use candle_nn::VarBuilder;

use super::traits::{LocalReparamMoments, LocalReparamSample, VariationalDistribution};
use super::variational_gaussian::GaussianVar;
use super::variational_io::write_melted;
use super::GaussianPrior;

/// A fitted linear model η = Xθ: θ ~ q(θ), a (features × outputs) posterior
/// of one variational family, under a Gaussian prior.
pub struct RegressionSgvb {
    q: Box<dyn VariationalDistribution>,
    prior: GaussianPrior,
    /// X, (n, p)
    x_design: Tensor,
    /// X ⊙ X, for the variance of η
    x_sq: Tensor,
}

impl RegressionSgvb {
    /// The model of q for the design `x_design` (n, p).
    pub(crate) fn new(
        q: impl VariationalDistribution + 'static,
        x_design: Tensor,
        prior: GaussianPrior,
    ) -> candle_core::Result<Self> {
        Ok(Self {
            q: Box::new(q),
            prior,
            x_sq: x_design.sqr()?,
            x_design,
        })
    }

    /// The model of a mean-field Gaussian q of (p, k) coefficients.
    pub(crate) fn gaussian(
        vb: VarBuilder,
        x_design: Tensor,
        k: usize,
        prior: GaussianPrior,
    ) -> candle_core::Result<Self> {
        let q = GaussianVar::new(vb, x_design.dim(1)?, k)?;
        Self::new(q, x_design, prior)
    }

    /// Posterior mean of the coefficients, (p, k).
    pub fn coef_mean(&self) -> anyhow::Result<Tensor> {
        Ok(self.q.mean()?)
    }

    /// Posterior SD of the coefficients, (p, k).
    pub fn coef_sd(&self) -> anyhow::Result<Tensor> {
        Ok(self.q.var()?.sqrt()?)
    }

    /// Write the posterior as a long parquet table: one row per
    /// coefficient, by feature (`row`) and output (`column`), with its
    /// `mean`, `std` and the family's further statistics (SuSiE: `pip`).
    pub fn write_parquet(
        &self,
        path: &str,
        feature_names: Option<&[Box<str>]>,
        output_names: Option<&[Box<str>]>,
    ) -> anyhow::Result<()> {
        write_melted(path, feature_names, output_names, &self.q.stats()?)
    }

    /// The local reparameterization trick: η is drawn in n-space from its
    /// moments under q, η = E[η] ± √V[η] ⊙ ε, instead of drawing θ in
    /// p-space. Draws come in antithetic pairs (ε, −ε), so the noise of an
    /// even number of draws has mean exactly zero; an odd count adds one
    /// unpaired draw.
    pub(crate) fn forward(&self, num_samples: usize) -> candle_core::Result<LocalReparamSample> {
        if num_samples == 0 {
            candle_core::bail!("forward needs at least one Monte Carlo sample");
        }
        let LocalReparamMoments {
            eta_mean,
            eta_var,
            kl,
        } = self
            .q
            .local_reparam(&self.x_design, &self.x_sq, &self.prior)?;
        let (n, k) = eta_mean.dims2()?;
        let eta_std = (eta_var + 1e-8)?.sqrt()?.unsqueeze(0)?;
        let eta_mean = eta_mean.unsqueeze(0)?;
        let noise = |s: usize| -> candle_core::Result<Tensor> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::sgvb::SusieVar;
    use candle_core::{DType, Device};
    use candle_nn::VarMap;

    /// Coefficients are (p, k) and a forward pass gives S samples of η, (n, k)
    /// each, for a mean-field Gaussian and a SuSiE q alike.
    #[test]
    fn coefficients_and_samples_have_their_shapes() -> anyhow::Result<()> {
        let (n, p, k, l, s) = (50, 20, 2, 3, 7);
        let device = Device::Cpu;
        let x = Tensor::randn(0f32, 1f32, (n, p), &device)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let prior = |name: &str| GaussianPrior::new(vb.pp(name), 1.0);

        let gauss = RegressionSgvb::gaussian(vb.pp("gauss"), x.clone(), k, prior("prior_gauss")?)?;
        let susie = RegressionSgvb::new(
            SusieVar::new(vb.pp("susie"), l, p, k)?,
            x,
            prior("prior_susie")?,
        )?;
        for model in [gauss, susie] {
            assert_eq!(model.coef_mean()?.dims(), &[p, k]);
            assert_eq!(model.coef_sd()?.dims(), &[p, k]);
            assert_eq!(model.forward(s)?.eta.dims(), &[s, n, k]);
        }
        assert!(RegressionSgvb::gaussian(
            vb.pp("g0"),
            Tensor::zeros((n, p), DType::F32, &device)?,
            k,
            prior("p0")?
        )?
        .forward(0)
        .is_err());
        Ok(())
    }
}
