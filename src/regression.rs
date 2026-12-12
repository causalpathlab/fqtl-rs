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
    GaussianRegressionSgvb, LocalReparamModel, NegativeBinomialLikelihood, PoissonLikelihood,
    RegressionSgvb, SgvbParams, SusieVar, VariationalDistribution, VariationalOutput,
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
    fn scale_name(self) -> Option<&'static str> {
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

/// A fitted linear model's coefficients (features × outputs).
pub trait CoefPosterior: LocalReparamModel {
    /// Posterior mean of the coefficients.
    fn coef_mean(&self) -> Result<Tensor>;

    /// Posterior SD of the coefficients.
    fn coef_sd(&self) -> Result<Tensor>;

    /// Write the posterior as a melted parquet table.
    fn write_parquet(
        &self,
        path: &str,
        feature_names: Option<&[Box<str>]>,
        output_names: Option<&[Box<str>]>,
    ) -> Result<()>;
}

impl<V> CoefPosterior for RegressionSgvb<V, GaussianPrior>
where
    V: VariationalDistribution + VariationalOutput,
{
    fn coef_mean(&self) -> Result<Tensor> {
        Ok(RegressionSgvb::coef_mean(self)?)
    }

    fn coef_sd(&self) -> Result<Tensor> {
        Ok(self.coef_var()?.sqrt()?)
    }

    fn write_parquet(
        &self,
        path: &str,
        feature_names: Option<&[Box<str>]>,
        output_names: Option<&[Box<str>]>,
    ) -> Result<()> {
        self.variational
            .to_melted_parquet(path, (feature_names, None), (output_names, None))
    }
}

/// The scale's model, by its name: `var` (Gaussian) or `disp` (negative
/// binomial).
pub struct ScaleFit {
    pub name: &'static str,
    pub model: Box<dyn CoefPosterior>,
}

/// A fitted regression.
pub struct RegressionFit {
    /// The model of the mean (`X β`).
    pub mean: Box<dyn CoefPosterior>,
    /// The model of the scale (`X_scale γ`); None for Poisson.
    pub scale: Option<ScaleFit>,
}

/// `num_iterations` AdamW steps on the negative ELBO of `models`, logging
/// every 50th.
fn train(
    models: &[&dyn CoefPosterior],
    likelihood: &dyn BlackBoxLikelihood,
    optimizer: &mut AdamW,
    num_iterations: usize,
    config: &SgvbParams,
) -> Result<()> {
    info!("Training for {num_iterations} iterations");
    for i in 0..num_iterations {
        let samples = models
            .iter()
            .map(|m| m.forward(config.num_samples))
            .collect::<candle_core::Result<Vec<_>>>()?;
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

    let mean: Box<dyn CoefPosterior> = match params.coef_prior {
        CoefPrior::Gaussian => {
            info!("Mean module: {p} features");
            Box::new(GaussianRegressionSgvb::new(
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
            Box::new(RegressionSgvb::from_variational(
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
                Some(x_scale) => x_scale,
                None => Tensor::ones((n, 1), DType::F32, y.device())?,
            };
            ensure!(
                x_scale.dim(0)? == n,
                "the scale design must have as many rows as X"
            );
            info!("{name} module: {} features", x_scale.dim(1)?);
            let model = GaussianRegressionSgvb::new(
                vb.pp(name),
                x_scale,
                k,
                GaussianPrior::new(vb.pp(format!("prior_{name}")), 1.0)?,
                config.clone(),
            )?;
            Some(ScaleFit {
                name,
                model: Box::new(model),
            })
        }
        None => None,
    };

    let likelihood: Box<dyn BlackBoxLikelihood> = match params.likelihood {
        Likelihood::Gaussian => Box::new(GaussianLikelihood::new(y)),
        Likelihood::Poisson => Box::new(PoissonLikelihood::new(y)),
        Likelihood::Negbin => Box::new(NegativeBinomialLikelihood::new(y)),
    };
    let mut models = vec![mean.as_ref()];
    models.extend(scale.as_ref().map(|s| s.model.as_ref()));
    // the optimizer is created after the models, so it holds all their variables
    let mut optimizer = AdamW::new_lr(varmap.all_vars(), params.learning_rate)?;
    train(
        &models,
        likelihood.as_ref(),
        &mut optimizer,
        params.num_iterations,
        &config,
    )?;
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
            num_mc_samples: 5,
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
        to_vec(fit.mean.coef_mean())
    }

    fn coef_sds(fit: &RegressionFit) -> Vec<f32> {
        to_vec(fit.mean.coef_sd())
    }

    fn to_vec(t: Result<Tensor>) -> Vec<f32> {
        t.unwrap().flatten_all().unwrap().to_vec1().unwrap()
    }

    #[test]
    fn gaussian_and_poisson_recover_their_coefficients() {
        let (n, beta) = (250, [0.8f32, -0.5, 0.0]);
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
        assert_eq!(gauss.scale.as_ref().map(|s| s.name), Some("var"));
        let counts: Vec<f32> = eta
            .iter()
            .map(|e| rng.sample(Poisson::new(e.exp() as f64).unwrap()) as f32)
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
        for got in [coefs(&gauss), coefs(&pois)] {
            for (b, want) in got.iter().zip(beta) {
                assert!((b - want).abs() < 0.12, "{got:?} vs {beta:?}");
            }
        }
    }

    /// Poisson regression's maximum-likelihood fit by IRLS: coefficients and
    /// their standard errors.
    fn poisson_mle(x: &[f32], y: &[f32], n: usize, p: usize) -> (Vec<f64>, Vec<f64>) {
        use nalgebra::{DMatrix, DVector};
        let x = DMatrix::from_row_iterator(n, p, x.iter().map(|&v| v as f64));
        let y = DVector::from_iterator(n, y.iter().map(|&v| v as f64));
        // the mean exp(X b), and the Fisher information X' diag(mean) X
        let fisher = |b: &DVector<f64>| {
            let mu = (&x * b).map(f64::exp);
            let mut wx = x.clone();
            for (mut row, m) in wx.row_iter_mut().zip(mu.iter()) {
                row *= *m;
            }
            (mu, (x.transpose() * wx).cholesky().unwrap())
        };
        let mut b = DVector::zeros(p);
        loop {
            let (mu, info) = fisher(&b);
            let step = info.solve(&(x.transpose() * (&y - &mu)));
            b += &step;
            if step.amax() < 1e-10 {
                break;
            }
        }
        let cov = fisher(&b).1.inverse();
        let se = (0..p).map(|j| cov[(j, j)].sqrt()).collect();
        (b.iter().copied().collect(), se)
    }

    /// At fit-regression's default steps and learning rate (500, 0.01), a
    /// Poisson fit lands on the maximum-likelihood estimate and reports
    /// about its standard errors. With every variational SD starting at 1,
    /// the fit was still far from both when it stopped: coefficients off by
    /// up to 1 and SDs 30 times too wide.
    #[test]
    fn poisson_at_the_default_steps_reaches_the_mle_and_its_standard_errors() {
        let (n, p) = (1000, 6);
        let beta = [0.5f32, 0.4, -0.3, 0.2, 0.0, 0.0];
        let (mut x, _) = design(n, p, &beta, 7);
        x.chunks_mut(p).for_each(|row| row[0] = 1.0); // intercept
        let mut rng = StdRng::seed_from_u64(8);
        let y: Vec<f32> = x
            .chunks(p)
            .map(|row| {
                let eta: f32 = row.iter().zip(beta).map(|(x, b)| x * b).sum();
                rng.sample(Poisson::new(eta.exp() as f64).unwrap()) as f32
            })
            .collect();
        // fit-regression's default steps and learning rate
        // (src/cli/fit_regression.rs); 10 draws, not 50, fail and pass the same
        let defaults = RegressionParams {
            num_iterations: 500,
            learning_rate: 0.01,
            num_mc_samples: 10,
            ..params(Likelihood::Poisson, CoefPrior::Gaussian)
        };
        let got = fit(&x, &y, n, p, &defaults).unwrap();
        let (b, sd) = (coefs(&got), coef_sds(&got));
        let (mle, se) = poisson_mle(&x, &y, n, p);
        for j in 0..p {
            assert!(
                (b[j] as f64 - mle[j]).abs() < 0.03,
                "coefficient {j}: {b:?} vs the MLE {mle:?}"
            );
            let ratio = sd[j] as f64 / se[j];
            assert!(
                (0.7..1.4).contains(&ratio),
                "SD {j}: {sd:?} vs the MLE's SE {se:?}"
            );
        }
    }

    #[test]
    fn susie_puts_its_largest_effect_on_the_causal_feature() {
        let (n, p) = (250, 6);
        let mut beta = vec![0.0f32; p];
        beta[4] = 0.7;
        let (x, eta) = design(n, p, &beta, 3);
        let mut rng = StdRng::seed_from_u64(4);
        let susie = CoefPrior::Susie { num_components: 2 };
        // log-mean 1 + 0.7 x_4: counts with dispersion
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
        assert_eq!(top, 4, "{b:?}");
        assert_eq!(negbin.scale.as_ref().map(|s| s.name), Some("disp"));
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
