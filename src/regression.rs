//! Generic regression by stochastic gradient variational Bayes (SGVB):
//! `fit-regression`.
//!
//! The mean (log-mean for Poisson and negative binomial) is `X β`, with a
//! mean-field Gaussian or a sum-of-single-effects (SuSiE) posterior for β. The
//! Gaussian and negative-binomial likelihoods also model their scale (the
//! log-variance or log-dispersion) as `X_scale γ`, with a mean-field Gaussian
//! posterior for γ; `X_scale` defaults to an intercept. Every model is fitted
//! by AdamW on the local-reparameterization ELBO.

use crate::engine::candle_core::{DType, Tensor};
use crate::engine::candle_nn::{AdamW, Optimizer, VarBuilder, VarMap};
use crate::engine::sgvb::{
    samples_local_reparam_loss, BlackBoxLikelihood, GaussianLikelihood, GaussianPrior,
    GaussianRegressionSgvb, LocalReparamSample, NegativeBinomialLikelihood, PoissonLikelihood,
    RegressionSgvb, SgvbParams, SusieVar, VariationalOutput,
};
use anyhow::{ensure, Result};
use log::info;

/// Likelihood of the response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Likelihood {
    /// `y ~ N(X β, exp(X_scale γ))`
    Gaussian,
    /// `y ~ Poisson(exp(X β))`
    Poisson,
    /// `y ~ NB(exp(X β), exp(X_scale γ))`
    Negbin,
}

impl Likelihood {
    /// Name of the scale model (`var` or `disp`), or None for Poisson,
    /// which has none.
    pub fn scale_name(self) -> Option<&'static str> {
        match self {
            Likelihood::Gaussian => Some("var"),
            Likelihood::Poisson => None,
            Likelihood::Negbin => Some("disp"),
        }
    }
}

/// Posterior family of the mean's coefficients β.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoefPrior {
    /// Mean-field Gaussian.
    Gaussian,
    /// Sum of `num_components` single effects.
    Susie { num_components: usize },
}

/// Settings of [`fit_regression`].
#[derive(Clone, Debug)]
pub struct RegressionParams {
    pub likelihood: Likelihood,
    pub coef_prior: CoefPrior,
    /// AdamW steps.
    pub num_iterations: usize,
    pub learning_rate: f64,
    /// Monte Carlo samples per step.
    pub num_mc_samples: usize,
}

/// The model of the mean: β with a Gaussian or a SuSiE posterior.
pub enum CoefModel {
    Gaussian(GaussianRegressionSgvb<GaussianPrior>),
    Susie(RegressionSgvb<SusieVar, GaussianPrior>),
}

impl CoefModel {
    fn forward(&self, num_samples: usize) -> Result<LocalReparamSample> {
        Ok(match self {
            CoefModel::Gaussian(m) => m.forward(num_samples)?,
            CoefModel::Susie(m) => m.forward(num_samples)?,
        })
    }

    /// Posterior mean of β, shape (features, outputs).
    pub fn coef_mean(&self) -> Result<Tensor> {
        Ok(match self {
            CoefModel::Gaussian(m) => m.coef_mean()?,
            CoefModel::Susie(m) => m.coef_mean()?,
        })
    }

    /// Write the posterior of β as a melted parquet table.
    pub fn write_parquet(
        &self,
        path: &str,
        feature_names: Option<&[Box<str>]>,
        output_names: Option<&[Box<str>]>,
    ) -> Result<()> {
        let names = ((feature_names, None), (output_names, None));
        match self {
            CoefModel::Gaussian(m) => m.variational.to_melted_parquet(path, names.0, names.1),
            CoefModel::Susie(m) => m.variational.to_melted_parquet(path, names.0, names.1),
        }
    }
}

/// A fitted regression.
pub struct RegressionFit {
    /// The model of the mean (`X β`).
    pub mean: CoefModel,
    /// The model of the scale (`X_scale γ`), named by
    /// [`Likelihood::scale_name`]; None for Poisson.
    pub scale: Option<GaussianRegressionSgvb<GaussianPrior>>,
}

/// `num_iterations` AdamW steps on the negative ELBO of the mean and scale
/// models, logging every 50th.
fn train<L: BlackBoxLikelihood>(
    (mean, scale): (&CoefModel, Option<&GaussianRegressionSgvb<GaussianPrior>>),
    likelihood: &L,
    optimizer: &mut AdamW,
    (num_iterations, config): (usize, &SgvbParams),
) -> Result<()> {
    info!("Training for {num_iterations} iterations");
    for i in 0..num_iterations {
        let mut samples = vec![mean.forward(config.num_samples)?];
        if let Some(scale) = scale {
            samples.push(scale.forward(config.num_samples)?);
        }
        let loss = samples_local_reparam_loss(&samples, likelihood, config.kl_weight)?;
        optimizer.backward_step(&loss)?;
        if i % 50 == 0 || i + 1 == num_iterations {
            let loss: f32 = loss.to_scalar()?;
            info!("iter {i:4}: loss = {loss:10.4}, ELBO = {:10.4}", -loss);
        }
    }
    Ok(())
}

/// Fit `y` (samples × outputs) on `x` (samples × features), and the scale on
/// `x_scale` (default: an intercept; Poisson takes none). Every tensor is
/// f32, on one device.
pub fn fit_regression(
    x: Tensor,
    y: Tensor,
    x_scale: Option<Tensor>,
    params: &RegressionParams,
) -> Result<RegressionFit> {
    let (n, p, k) = (x.dim(0)?, x.dim(1)?, y.dim(1)?);
    ensure!(y.dim(0)? == n, "X and Y must have the same number of rows");
    let scale_name = params.likelihood.scale_name();
    ensure!(
        scale_name.is_some() || x_scale.is_none(),
        "a scale design is not used with the Poisson likelihood"
    );

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, x.device());
    let config = SgvbParams::new(params.num_mc_samples);

    let mean = match params.coef_prior {
        CoefPrior::Gaussian => {
            info!("Mean module: {p} features");
            CoefModel::Gaussian(GaussianRegressionSgvb::new(
                vb.pp("mean"),
                x,
                k,
                GaussianPrior::new(vb.pp("prior_mean"), 1.0)?,
                config.clone(),
            )?)
        }
        CoefPrior::Susie { num_components } => {
            ensure!(num_components > 0, "SuSiE needs at least one component");
            info!("Mean module: {p} features, Susie(L={num_components})");
            let susie = SusieVar::new(vb.pp("susie_mean"), num_components, p, k)?;
            CoefModel::Susie(RegressionSgvb::from_variational(
                susie,
                x,
                GaussianPrior::new(vb.pp("prior_mean"), 1.0)?,
                config.clone(),
            )?)
        }
    };
    let scale = match scale_name {
        Some(name) => {
            let x_scale = match x_scale {
                Some(x_scale) => {
                    ensure!(
                        x_scale.dim(0)? == n,
                        "the scale design must have as many rows as X"
                    );
                    x_scale
                }
                None => {
                    info!("Using intercept-only for the {name} module");
                    Tensor::ones((n, 1), DType::F32, y.device())?
                }
            };
            info!("{name} module: {} features", x_scale.dim(1)?);
            Some(GaussianRegressionSgvb::new(
                vb.pp(name),
                x_scale,
                k,
                GaussianPrior::new(vb.pp(format!("prior_{name}")), 1.0)?,
                config.clone(),
            )?)
        }
        None => None,
    };

    // the optimizer is created after the models, so it holds all their variables
    let mut optimizer = AdamW::new_lr(varmap.all_vars(), params.learning_rate)?;
    let models = (&mean, scale.as_ref());
    let steps = (params.num_iterations, &config);
    match params.likelihood {
        Likelihood::Gaussian => train(models, &GaussianLikelihood::new(y), &mut optimizer, steps)?,
        Likelihood::Poisson => train(models, &PoissonLikelihood::new(y), &mut optimizer, steps)?,
        Likelihood::Negbin => train(
            models,
            &NegativeBinomialLikelihood::new(y),
            &mut optimizer,
            steps,
        )?,
    }

    info!("Mean coefficients shape: {:?}", mean.coef_mean()?.dims());
    if let (Some(scale), Some(name)) = (&scale, scale_name) {
        info!("{name} coefficients shape: {:?}", scale.coef_mean()?.dims());
    }
    Ok(RegressionFit { mean, scale })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::candle_core::Device;
    use rand::prelude::*;
    use rand_distr::{Normal, Poisson, StandardNormal};

    /// `n` samples of `p` standard normal features, and the linear predictor
    /// `X β` of the given effects.
    fn design(n: usize, p: usize, beta: &[f32], seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut rng = StdRng::seed_from_u64(seed);
        let x: Vec<f32> = (0..n * p).map(|_| rng.sample(StandardNormal)).collect();
        let eta = (0..n)
            .map(|i| (0..p).map(|j| x[i * p + j] * beta[j]).sum())
            .collect();
        (x, eta)
    }

    fn params(likelihood: Likelihood, coef_prior: CoefPrior) -> RegressionParams {
        RegressionParams {
            likelihood,
            coef_prior,
            num_iterations: 400,
            learning_rate: 0.05,
            num_mc_samples: 10,
        }
    }

    fn fit(
        x: &[f32],
        y: &[f32],
        n: usize,
        p: usize,
        params: &RegressionParams,
    ) -> Result<RegressionFit> {
        let x = Tensor::from_slice(x, (n, p), &Device::Cpu)?;
        let y = Tensor::from_slice(y, (n, 1), &Device::Cpu)?;
        fit_regression(x, y, None, params)
    }

    fn coefs(fit: &RegressionFit) -> Vec<f32> {
        fit.mean
            .coef_mean()
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    #[test]
    fn gaussian_and_poisson_recover_their_coefficients() {
        let (n, beta) = (400, [0.8f32, -0.5, 0.0]);
        let (x, eta) = design(n, 3, &beta, 1);
        let mut rng = StdRng::seed_from_u64(2);
        let noise = Normal::new(0.0f32, 0.5).unwrap();
        let y: Vec<f32> = eta.iter().map(|e| e + rng.sample(noise)).collect();
        let gauss = fit(
            &x,
            &y,
            n,
            3,
            &params(Likelihood::Gaussian, CoefPrior::Gaussian),
        )
        .unwrap();
        assert!(gauss.scale.is_some());
        let counts: Vec<f32> = eta
            .iter()
            .map(|e| rng.sample(Poisson::new((0.5 * e).exp() as f64).unwrap()) as f32)
            .collect();
        let pois = fit(
            &x,
            &counts,
            n,
            3,
            &params(Likelihood::Poisson, CoefPrior::Gaussian),
        )
        .unwrap();
        assert!(pois.scale.is_none());
        for (got, scale) in [(coefs(&gauss), 1.0), (coefs(&pois), 0.5)] {
            for (b, want) in got.iter().zip(beta) {
                assert!(
                    (b - scale * want).abs() < 0.12,
                    "{got:?} vs {beta:?} × {scale}"
                );
            }
        }
    }

    #[test]
    fn susie_puts_its_largest_effect_on_the_causal_feature() {
        let (n, p) = (400, 8);
        let mut beta = vec![0.0f32; p];
        beta[5] = 0.7;
        let (x, eta) = design(n, p, &beta, 3);
        let mut rng = StdRng::seed_from_u64(4);
        let susie = CoefPrior::Susie { num_components: 2 };
        // log-mean 1 + 0.7 x_5: counts with dispersion
        let counts: Vec<f32> = eta
            .iter()
            .map(|e| {
                let mu = (1.0 + e).exp() as f64;
                let gamma = rand_distr::Gamma::new(5.0, mu / 5.0).unwrap();
                let rate: f64 = rng.sample(gamma);
                rng.sample(Poisson::new(rate.max(1e-6)).unwrap()) as f32
            })
            .collect();
        let x_ones: Vec<f32> = x
            .chunks(p)
            .flat_map(|row| row.iter().copied().chain([1.0]))
            .collect();
        let negbin = fit(
            &x_ones,
            &counts,
            n,
            p + 1,
            &params(Likelihood::Negbin, susie),
        )
        .unwrap();
        let b = coefs(&negbin);
        let top = (0..p)
            .max_by(|&i, &j| b[i].abs().total_cmp(&b[j].abs()))
            .unwrap();
        assert_eq!(top, 5, "{b:?}");
        assert!(negbin.scale.is_some());
    }

    #[test]
    fn poisson_takes_no_scale_design_and_shapes_must_agree() {
        let x = Tensor::zeros((5, 2), DType::F32, &Device::Cpu).unwrap();
        let y = Tensor::zeros((5, 1), DType::F32, &Device::Cpu).unwrap();
        let p = params(Likelihood::Poisson, CoefPrior::Gaussian);
        let err = fit_regression(x.clone(), y.clone(), Some(x.clone()), &p);
        assert!(err.is_err());
        let short = Tensor::zeros((4, 1), DType::F32, &Device::Cpu).unwrap();
        assert!(fit_regression(x, short, None, &p).is_err());
    }
}
