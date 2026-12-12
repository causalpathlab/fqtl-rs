use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::traits::{LocalReparamMoments, VariationalDistribution};
use super::GaussianPrior;

/// Mean-field Gaussian q(θ) = N(μ, diag σ²), each (p, k), σ stored as ln σ.
pub struct GaussianVar {
    mean: Tensor,
    ln_std: Tensor,
}

impl GaussianVar {
    /// p × k coefficients, started near 0 with a small SD (`INIT_LN_STD`).
    pub fn new(vb: VarBuilder, p: usize, k: usize) -> Result<Self> {
        let mean = vb.get_with_hints(
            (p, k),
            "mean",
            candle_nn::Init::Randn {
                mean: 0.0,
                stdev: 0.01,
            },
        )?;
        let ln_std =
            vb.get_with_hints((p, k), "ln_std", candle_nn::Init::Const(super::INIT_LN_STD))?;
        Ok(Self { mean, ln_std })
    }
}

impl VariationalDistribution for GaussianVar {
    fn mean(&self) -> Result<Tensor> {
        Ok(self.mean.clone())
    }

    fn var(&self) -> Result<Tensor> {
        (&self.ln_std * 2.0)?.exp()
    }

    /// E[η] = X μ, V[η] = (X⊙X) σ², and the elementwise Gaussian KL.
    fn local_reparam(
        &self,
        x: &Tensor,
        x_sq: &Tensor,
        prior: &GaussianPrior,
    ) -> Result<LocalReparamMoments> {
        let var = self.var()?;
        Ok(LocalReparamMoments {
            eta_mean: x.matmul(&self.mean)?,
            eta_var: x_sq.matmul(&var)?,
            kl: prior.kl_elements(&self.mean, &var)?.sum_all()?,
        })
    }

    fn stats(&self) -> Result<Vec<(&'static str, Tensor)>> {
        Ok(vec![
            ("mean", self.mean.clone()),
            ("std", self.ln_std.exp()?),
        ])
    }
}
