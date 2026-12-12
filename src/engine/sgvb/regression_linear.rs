use candle_core::{DType, Result, Tensor};
use candle_nn::VarBuilder;

use super::traits::{
    AnalyticalKL, LocalReparamModel, LocalReparamMoments, LocalReparamSample,
    VariationalDistribution,
};
use super::variational_gaussian::GaussianVar;

/// Generic linear model SGVB: η = X * θ where θ ~ q(θ)
///
/// This is a generic wrapper that works with any variational distribution:
/// - V: VariationalDistribution for the regression coefficients
/// - P: Prior distribution for coefficients
pub struct RegressionSgvb<V, P> {
    /// Variational distribution for coefficients θ
    pub(crate) variational: V,
    /// Prior distribution p(θ)
    prior: P,
    /// Design matrix X: (n, p)
    x_design: Tensor,
    /// X ⊙ X, for the variance of η
    x_sq: Tensor,
}

impl<V: VariationalDistribution, P: AnalyticalKL> RegressionSgvb<V, P> {
    /// Create a new linear model with a given variational distribution.
    ///
    /// # Arguments
    /// * `variational` - Variational distribution for θ
    /// * `x_design` - Design matrix X, shape (n, p)
    /// * `prior` - Prior distribution
    pub fn from_variational(variational: V, x_design: Tensor, prior: P) -> Result<Self> {
        Ok(Self {
            variational,
            prior,
            x_sq: x_design.sqr()?,
            x_design,
        })
    }

    /// Get the variational mean of coefficients μ_θ
    pub fn coef_mean(&self) -> Result<Tensor> {
        self.variational.mean()
    }

    /// Get the variational variance of coefficients
    pub fn coef_var(&self) -> Result<Tensor> {
        self.variational.var()
    }
}

impl<V: VariationalDistribution, P: AnalyticalKL> LocalReparamModel for RegressionSgvb<V, P> {
    /// Sample in n-space using the local reparameterization trick.
    ///
    /// Instead of sampling θ (p-dimensional) and computing η = Xθ,
    /// we directly sample η in n-space, from its moments under q
    /// ([`VariationalDistribution::local_reparam`]):
    ///   η = E[η] + √V[η] ⊙ ε,  ε ~ N(0, I)
    ///
    /// Uses antithetic sampling by default: pairs each ε with −ε so the
    /// empirical mean of noise is exactly zero. This strictly reduces
    /// variance of the MC log-likelihood estimate with no hyperparameters.
    fn forward(&self, num_samples: usize) -> Result<LocalReparamSample> {
        let LocalReparamMoments {
            eta_mean,
            eta_var,
            kl,
        } = self
            .variational
            .local_reparam(&self.x_design, &self.x_sq, &self.prior)?;

        let (n, k) = eta_mean.dims2()?;
        let device = eta_mean.device();
        let dtype = eta_mean.dtype();

        let epsilon = antithetic_epsilon(num_samples, n, k, device, dtype)?;

        // η = E[η] + √V[η] ⊙ ε
        let eta_std = (eta_var + 1e-8)?.sqrt()?; // (n, k)
        let eta = eta_mean
            .unsqueeze(0)?
            .broadcast_add(&epsilon.broadcast_mul(&eta_std.unsqueeze(0)?)?)?; // (S, n, k)

        Ok(LocalReparamSample { eta, kl })
    }
}

/// Linear regression SGVB model with Gaussian variational distribution.
pub type GaussianRegressionSgvb<P> = RegressionSgvb<GaussianVar, P>;

impl<P: AnalyticalKL> GaussianRegressionSgvb<P> {
    /// Create a new linear regression SGVB model with Gaussian variational distribution.
    ///
    /// # Arguments
    /// * `vb` - VarBuilder for creating trainable parameters
    /// * `x_design` - Design matrix X, shape (n, p)
    /// * `k` - Number of output dimensions
    /// * `prior` - Prior distribution
    pub fn new(vb: VarBuilder, x_design: Tensor, k: usize, prior: P) -> Result<Self> {
        let p = x_design.dim(1)?;
        let variational = GaussianVar::new(vb, p, k)?;
        Self::from_variational(variational, x_design, prior)
    }
}

/// Antithetic sampling for variance reduction in the local reparameterization trick.
///
/// Draws S/2 noise vectors epsilon, pairs each with its mirror -epsilon so the empirical
/// mean of noise is exactly zero. This strictly reduces variance of the MC
/// log likelihood estimate with no hyperparameters to tune.
///
/// # References
///
/// - Hammersley, J. M. & Morton, K. W. (1956). A new Monte Carlo technique:
///   antithetic variates. *Math. Proc. Cambridge Phil. Soc.*, 52(3), 449-475.
/// - Kucukelbir, A., Tran, D., Ranganath, R., Gelman, A. & Blei, D. M. (2017).
///   Automatic differentiation variational inference. *JMLR*, 18(14), 1-45.
/// - Ruiz, F. R., Titsias, M. K. & Blei, D. M. (2016). The generalized
///   reparameterization gradient. *NeurIPS*.
/// - Roeder, G., Wu, Y. & Duvenaud, D. (2017). Sticking the landing: simple,
///   lower-variance gradient estimators for variational inference. *NeurIPS*.
///
/// Returns epsilon of shape (num_samples, n, k).
fn antithetic_epsilon(
    num_samples: usize,
    n: usize,
    k: usize,
    device: &candle_core::Device,
    dtype: DType,
) -> Result<Tensor> {
    let half_s = num_samples / 2;
    if half_s > 0 {
        let eps_half = Tensor::randn(0f32, 1f32, (half_s, n, k), device)?.to_dtype(dtype)?;
        let eps_neg = eps_half.neg()?;
        if num_samples % 2 == 1 {
            let eps_extra = Tensor::randn(0f32, 1f32, (1, n, k), device)?.to_dtype(dtype)?;
            Tensor::cat(&[eps_half, eps_neg, eps_extra], 0)
        } else {
            Tensor::cat(&[eps_half, eps_neg], 0)
        }
    } else {
        Tensor::randn(0f32, 1f32, (1, n, k), device)?.to_dtype(dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sgvb::{GaussianPrior, SusieVar};
    use candle_core::Device;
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
        assert_eq!(susie.variational.alpha()?.dims(), &[l, p, k]);
        assert_eq!(susie.variational.pip()?.dims(), &[p, k]);
        Ok(())
    }
}
