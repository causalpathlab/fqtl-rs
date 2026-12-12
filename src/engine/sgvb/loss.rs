use candle_core::{Result, Tensor};

use super::traits::{BlackBoxLikelihood, LocalReparamSample};

/// The negative ELBO of modules sampled with the local reparameterization
/// trick, each giving one η of the likelihood (a mean, and optionally a
/// scale): −(E[log p(y | η₁, η₂, …)] − Σ KL), the expectation averaged over
/// the samples.
pub fn samples_local_reparam_loss<L>(
    samples: &[LocalReparamSample],
    likelihood: &L,
) -> Result<Tensor>
where
    L: BlackBoxLikelihood + ?Sized,
{
    let Some((first, rest)) = samples.split_first() else {
        candle_core::bail!("the loss needs at least one module's samples");
    };
    let etas: Vec<&Tensor> = samples.iter().map(|s| &s.eta).collect();
    let llik = likelihood.log_likelihood(&etas)?;
    let kl = rest.iter().try_fold(first.kl.clone(), |kl, s| kl + &s.kl)?;
    (llik.mean(0)? - kl)?.neg()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sgvb::{
        GaussianLikelihood, GaussianPrior, GaussianRegressionSgvb, LocalReparamModel,
    };
    use candle_core::{DType, Device};
    use candle_nn::{Optimizer, VarBuilder, VarMap};

    /// Two modules, one per η of y ~ N(η₁, exp(η₂)), each from its own
    /// design, trained together through one loss: each recovers its effect.
    #[test]
    fn a_mean_and_a_scale_module_train_together() -> Result<()> {
        let device = Device::Cpu;
        let (n, k) = (1000, 1);
        let x_mean = Tensor::randn(0f32, 1f32, (n, 5), &device)?;
        let x_var = Tensor::randn(0f32, 1f32, (n, 3), &device)?;
        // mean 2 x_mean[:, 0]; log-variance x_var[:, 0]
        let mean = (x_mean.narrow(1, 0, 1)? * 2.0)?;
        let sd = (x_var.narrow(1, 0, 1)? * 0.5)?.exp()?;
        let y = (mean + (Tensor::randn(0f32, 1f32, (n, k), &device)? * sd)?)?;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let module = |name: &str, x: Tensor| -> Result<GaussianRegressionSgvb<GaussianPrior>> {
            let prior = GaussianPrior::new(vb.pp(format!("prior_{name}")), 1.0)?;
            GaussianRegressionSgvb::new(vb.pp(name), x, k, prior)
        };
        let model_mean = module("mean", x_mean)?;
        let model_var = module("var", x_var)?;
        let likelihood = GaussianLikelihood::new(y);
        let mut optimizer = candle_nn::AdamW::new_lr(varmap.all_vars(), 0.01)?;
        for _ in 0..500 {
            let samples = [model_mean.forward(10)?, model_var.forward(10)?];
            let loss = samples_local_reparam_loss(&samples, &likelihood)?;
            optimizer.backward_step(&loss)?;
        }
        for (model, truth) in [
            (&model_mean, [2.0, 0., 0., 0., 0.]),
            (&model_var, [1.0, 0., 0., 0., 0.]),
        ] {
            let coef: Vec<f32> = model.coef_mean()?.flatten_all()?.to_vec1()?;
            for (c, t) in coef.iter().zip(truth) {
                assert!(
                    (c - t).abs() < 0.25,
                    "coefficients {coef:?}, true {truth:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn no_samples_is_an_error() {
        let likelihood =
            GaussianLikelihood::new(Tensor::zeros((1, 1), DType::F32, &Device::Cpu).unwrap());
        assert!(samples_local_reparam_loss(&[], &likelihood).is_err());
    }
}
