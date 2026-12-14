//! Generic regression by stochastic gradient variational Bayes (SGVB):
//! `fit-regression`.
//!
//! The mean (log-mean for Poisson and negative binomial) is `b + X β`, with
//! a per-output intercept b, a point estimate as in a GLM, and a mean-field
//! Gaussian or a sum-of-single-effects (SuSiE) posterior for β. The
//! Gaussian and negative-binomial likelihoods also model their scale (the
//! log-variance or log-dispersion) as `c + X_scale γ`, with a per-output
//! intercept c, a point estimate too, and a mean-field Gaussian posterior
//! for γ; without `X_scale`, the intercept alone. Every intercept starts at
//! the fit with no features. Every model is fitted by AdamW, without
//! weight decay, on the local-reparameterization ELBO.

mod sgvb;

use crate::progress::Progress;
use anyhow::{ensure, Context, Result};
use candle_core::{DType, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use log::info;
pub use sgvb::{write_intercepts, RegressionSgvb};
use sgvb::{BlackBoxLikelihood, GaussianLikelihood, NegativeBinomialLikelihood, PoissonLikelihood};

/// Likelihood of the response.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Likelihood {
    /// `y ~ N(b + X β, exp(c + X_scale γ))`
    Gaussian,
    /// `y ~ Poisson(exp(b + X β))`
    Poisson,
    /// `y ~ NB(exp(b + X β), exp(c + X_scale γ))`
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

/// The scale's model, by its name: `var` (Gaussian) or `disp` (negative
/// binomial).
pub struct ScaleFit {
    pub name: &'static str,
    pub model: RegressionSgvb,
}

/// A fitted regression.
pub struct RegressionFit {
    /// The model of the mean (`b + X β`).
    pub mean: RegressionSgvb,
    /// The model of the scale (`c + X_scale γ`); None for Poisson.
    pub scale: Option<ScaleFit>,
}

impl RegressionFit {
    /// The intercepts by name, each (1, k): the mean's `intercept`, and the
    /// scale's `var_intercept` or `disp_intercept`.
    pub fn intercepts(&self) -> Result<Vec<(String, Tensor)>> {
        let mut out = vec![("intercept".to_owned(), self.mean.intercept()?)];
        if let Some(scale) = &self.scale {
            out.push((
                format!("{}_intercept", scale.name),
                scale.model.intercept()?,
            ));
        }
        Ok(out)
    }
}

/// `num_iterations` AdamW steps on the negative ELBO of `models`, one per
/// linear predictor of the likelihood, logging every 50th: KL(q || prior)
/// of every model less E_q[log p(y | η₁, η₂, …)], averaged over the draws.
fn train(
    models: &[&RegressionSgvb],
    likelihood: &dyn BlackBoxLikelihood,
    optimizer: &mut AdamW,
    num_iterations: usize,
    num_mc_samples: usize,
) -> Result<()> {
    info!("Training for {num_iterations} iterations");
    let progress = Progress::new("trained", num_iterations, "iterations");
    for i in 0..num_iterations {
        let (etas, kls): (Vec<_>, Vec<_>) = models
            .iter()
            .map(|m| m.forward(num_mc_samples))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let llik = likelihood.log_likelihood(&etas.iter().collect::<Vec<_>>())?;
        let loss = (Tensor::stack(&kls, 0)?.sum_all()? - llik.mean(0)?)?;
        optimizer.backward_step(&loss)?;
        if i % 50 == 0 || i + 1 == num_iterations {
            let loss: f32 = loss.to_scalar()?;
            info!("iter {i:4}: loss = {loss:10.4}, ELBO = {:10.4}", -loss);
        }
        progress.tick();
    }
    Ok(())
}

/// Fit `y` (samples × outputs) on `x` (samples × features), and the scale
/// on `x_scale` if given (Poisson takes none), each with a per-output
/// intercept. Every tensor is f32, on one device.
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
    ensure_no_constant_column(&x, DesignKind::Mean)?;

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, x.device());
    let device = y.device().clone();
    let likelihood: Box<dyn BlackBoxLikelihood> = match params.likelihood {
        Likelihood::Gaussian => Box::new(GaussianLikelihood::new(y)),
        Likelihood::Poisson => Box::new(PoissonLikelihood::new(y)),
        Likelihood::Negbin => Box::new(NegativeBinomialLikelihood::new(y)?),
    };
    // every intercept starts at the fit with no features
    let mut starts = likelihood.null_etas()?.into_iter();
    let mut start = || starts.next().context("a linear predictor with no start");

    let mean = RegressionSgvb::new(vb.pp("mean"), x, k, params.coef_prior, start()?)?;
    match params.coef_prior {
        CoefPrior::Gaussian => info!("Mean module: {p} features"),
        CoefPrior::Susie { num_components } => {
            info!("Mean module: {p} features, Susie(L={num_components})")
        }
    }
    let scale = match scale_name {
        Some(name) => {
            let x_scale = match x_scale {
                Some(x_scale) => {
                    ensure!(
                        x_scale.dim(0)? == n,
                        "the scale design must have as many rows as X"
                    );
                    ensure_no_constant_column(&x_scale, DesignKind::Scale)?;
                    x_scale
                }
                None => Tensor::zeros((n, 0), DType::F32, &device)?,
            };
            info!("{name} module: {} features", x_scale.dim(1)?);
            let model =
                RegressionSgvb::new(vb.pp(name), x_scale, k, CoefPrior::Gaussian, start()?)?;
            Some(ScaleFit { name, model })
        }
        None => None,
    };

    let mut models = vec![&mean];
    models.extend(scale.as_ref().map(|s| &s.model));
    // the optimizer is created after the models, so it holds all their variables
    // no weight decay: it would pull every parameter to 0, a prior of its own
    let adam = ParamsAdamW {
        lr: params.learning_rate,
        weight_decay: 0.0,
        ..ParamsAdamW::default()
    };
    let mut optimizer = AdamW::new(varmap.all_vars(), adam)?;
    train(
        &models,
        likelihood.as_ref(),
        &mut optimizer,
        params.num_iterations,
        params.num_mc_samples,
    )?;
    Ok(RegressionFit { mean, scale })
}

/// Which design of [`fit_regression`] a column belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesignKind {
    /// X, of the mean
    Mean,
    /// X_scale, of the scale
    Scale,
}

/// A column of a design that is constant but not zero: it would duplicate
/// the model's own intercept. (A column of zeros, such as a monomorphic
/// variant, carries no information but duplicates nothing.)
#[derive(Debug)]
pub struct ConstantColumn {
    pub design: DesignKind,
    pub column: usize,
}

impl std::fmt::Display for ConstantColumn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let design = match self.design {
            DesignKind::Mean => "X",
            DesignKind::Scale => "the scale design",
        };
        write!(
            f,
            "column {} of {design} is constant: the model has an intercept of its own, \
             so leave that column out",
            self.column
        )
    }
}

impl std::error::Error for ConstantColumn {}

/// Refuse a [`ConstantColumn`] of `x` (with two rows or more), found on its
/// device: only a flag per column comes to the host.
fn ensure_no_constant_column(x: &Tensor, design: DesignKind) -> Result<()> {
    if x.dim(0)? < 2 || x.dim(1)? == 0 {
        return Ok(());
    }
    let max = x.max_keepdim(0)?;
    let constant = (max.eq(&x.min_keepdim(0)?)? * max.ne(0.0)?)?;
    let flags = constant.flatten_all()?.to_vec1::<u8>()?;
    match flags.iter().position(|&c| c != 0) {
        Some(column) => Err(ConstantColumn { design, column }.into()),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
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

    /// fit-regression's default steps and learning rate
    /// (src/cli/fit_regression.rs), with 10 draws.
    fn default_params(likelihood: Likelihood, coef_prior: CoefPrior) -> RegressionParams {
        RegressionParams {
            num_iterations: 500,
            learning_rate: 0.01,
            num_mc_samples: 10,
            ..params(likelihood, coef_prior)
        }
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

    /// The mean has a per-output intercept outside the coefficients' prior,
    /// so effects on a baseline far from 0 (a Gaussian mean of 3, a Poisson
    /// log-rate of 1) come out unbiased, with the baseline as the intercept.
    #[test]
    fn an_offset_baseline_is_the_intercept_not_the_effects() -> Result<()> {
        let (n, beta) = (2000, [0.25f32, -0.25, 0.0]);
        let (x, eta) = design(n, 3, &beta, 11);
        let mut rng = StdRng::seed_from_u64(12);
        let gauss: Vec<f32> = eta
            .iter()
            .map(|e| 3.0 + e + rng.sample::<f32, _>(StandardNormal))
            .collect();
        let counts: Vec<f32> = eta
            .iter()
            .map(|e| rng.sample(Poisson::new((1.0 + e).exp() as f64).unwrap()) as f32)
            .collect();
        for (likelihood, y, baseline) in [
            (Likelihood::Gaussian, gauss, 3.0),
            (Likelihood::Poisson, counts, 1.0),
        ] {
            let fit = fit(&x, &y, n, 3, &params(likelihood, CoefPrior::Gaussian))?;
            let got = coefs(&fit);
            for (b, want) in got.iter().zip(beta) {
                assert!(
                    (b - want).abs() < 0.06,
                    "{likelihood:?}: {got:?} vs {beta:?}"
                );
            }
            let intercept = to_vec(fit.mean.intercept());
            assert!(
                (intercept[0] - baseline).abs() < 0.06,
                "{likelihood:?}: intercept {intercept:?}, true {baseline}"
            );
        }
        Ok(())
    }

    /// The scale has a per-output intercept of its own, like the mean's:
    /// the baseline log-variance, with the scale design's effects as its
    /// coefficients.
    #[test]
    fn the_scale_has_its_own_intercept() -> Result<()> {
        let n = 1000;
        let (x, eta) = design(n, 2, &[1.0, 0.0], 13);
        let (x_scale, log_var) = design(n, 1, &[0.5], 14);
        let mut rng = StdRng::seed_from_u64(15);
        // log-variance 1 + 0.5 x_scale
        let y: Vec<f32> = eta
            .iter()
            .zip(&log_var)
            .map(|(m, v)| m + (0.5 * (1.0 + v)).exp() * rng.sample::<f32, _>(StandardNormal))
            .collect();
        let fit = fit_regression(
            Tensor::from_slice(&x, (n, 2), &Device::Cpu)?,
            Tensor::from_slice(&y, (n, 1), &Device::Cpu)?,
            Some(Tensor::from_slice(&x_scale, (n, 1), &Device::Cpu)?),
            &params(Likelihood::Gaussian, CoefPrior::Gaussian),
        )?;
        let scale = fit.scale.unwrap().model;
        let gamma = to_vec(scale.coef_mean());
        assert_eq!(gamma.len(), 1, "{gamma:?}");
        assert!((gamma[0] - 0.5).abs() < 0.15, "{gamma:?}");
        let baseline = to_vec(scale.intercept())[0];
        assert!((baseline - 1.0).abs() < 0.15, "{baseline}");
        Ok(())
    }

    /// At fit-regression's default steps and learning rate, log-variances
    /// far from 0 (here 8) and log-dispersions are fitted: each scale
    /// intercept starts at the fit with no features, and no weight decay
    /// pulls parameters to 0. Started at 0 with AdamW's default decay, a
    /// log-variance of 8 stopped near 2.4.
    #[test]
    fn a_large_scale_is_reached_at_the_default_steps() -> Result<()> {
        let n = 1000;
        let (x, eta) = design(n, 1, &[1.0], 17);
        let mut rng = StdRng::seed_from_u64(18);
        let gauss: Vec<f32> = eta
            .iter()
            .map(|m| m + 4f32.exp() * rng.sample::<f32, _>(StandardNormal))
            .collect();
        // NB with mean e^(3 + x) and dispersion 2: log-dispersion ln 2
        let counts: Vec<f32> = eta
            .iter()
            .map(|e| {
                let mu = (3.0 + e).exp() as f64;
                let rate: f64 = rng.sample(rand_distr::Gamma::new(2.0, mu / 2.0).unwrap());
                rng.sample(Poisson::new(rate.max(1e-6)).unwrap()) as f32
            })
            .collect();
        let defaults = |likelihood| default_params(likelihood, CoefPrior::Gaussian);
        for (likelihood, y, want) in [
            (Likelihood::Gaussian, gauss, 8.0),
            (Likelihood::Negbin, counts, 2f32.ln()),
        ] {
            let fit = fit(&x, &y, n, 1, &defaults(likelihood))?;
            let got = to_vec(fit.scale.unwrap().model.intercept())[0];
            assert!((got - want).abs() < 0.2, "{likelihood:?}: {got} vs {want}");
        }
        Ok(())
    }

    /// The mean and the log-variance each recover their effect from their
    /// own design, trained together through one ELBO.
    #[test]
    fn the_mean_and_the_scale_recover_their_effects() -> Result<()> {
        let n = 1000;
        let (x, eta) = design(n, 5, &[2.0, 0., 0., 0., 0.], 3);
        let (x_scale, log_var) = design(n, 3, &[1.0, 0., 0.], 4);
        let mut rng = StdRng::seed_from_u64(5);
        let y: Vec<f32> = eta
            .iter()
            .zip(&log_var)
            .map(|(m, v)| m + (0.5 * v).exp() * rng.sample::<f32, _>(StandardNormal))
            .collect();
        let params = default_params(Likelihood::Gaussian, CoefPrior::Gaussian);
        let fit = fit_regression(
            Tensor::from_slice(&x, (n, 5), &Device::Cpu)?,
            Tensor::from_slice(&y, (n, 1), &Device::Cpu)?,
            Some(Tensor::from_slice(&x_scale, (n, 3), &Device::Cpu)?),
            &params,
        )?;
        let scale = &fit.scale.as_ref().unwrap().model;
        for (coef, truth) in [
            (coefs(&fit), &[2.0, 0., 0., 0., 0.][..]),
            (to_vec(scale.coef_mean()), &[1.0, 0., 0.][..]),
        ] {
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
    /// Poisson fit lands on the maximum-likelihood estimate (its intercept
    /// on the MLE's) and reports about its standard errors. With every
    /// variational SD starting at 1, the fit was still far from both when it
    /// stopped: coefficients off by up to 1 and SDs 30 times too wide.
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
        // 10 draws, not 50, fail and pass the same
        let defaults = default_params(Likelihood::Poisson, CoefPrior::Gaussian);
        // the model's own intercept in place of X's column of ones
        let features: Vec<f32> = x.chunks(p).flat_map(|row| row[1..].to_vec()).collect();
        let got = fit(&features, &y, n, p - 1, &defaults).unwrap();
        let (mle, se) = poisson_mle(&x, &y, n, p);
        let intercept = to_vec(got.mean.intercept())[0];
        assert!(
            (intercept as f64 - mle[0]).abs() < 0.03,
            "intercept {intercept} vs the MLE {}",
            mle[0]
        );
        let (b, sd) = (coefs(&got), coef_sds(&got));
        let (mle, se) = (&mle[1..], &se[1..]);
        for j in 0..p - 1 {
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
        // the model's intercept takes the baseline 1
        let negbin = fit(&x, &counts, n, p, &params(Likelihood::Negbin, susie)).unwrap();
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

    /// A constant column of X or of the scale design, but zeros, would
    /// duplicate the intercept: refused, with its design and index.
    #[test]
    fn a_constant_column_is_refused() -> Result<()> {
        let n = 20;
        let (x, _) = design(n, 2, &[0.0, 0.0], 16);
        let mut with_ones = x.clone();
        with_ones.chunks_mut(2).for_each(|row| row[1] = 1.0);
        let t = |v: &[f32]| Tensor::from_slice(v, (n, 2), &Device::Cpu);
        let y = Tensor::ones((n, 1), DType::F32, &Device::Cpu)?;
        let p = params(Likelihood::Gaussian, CoefPrior::Gaussian);
        let refused = |x, x_scale| {
            let err = fit_regression(x, y.clone(), x_scale, &p).err().unwrap();
            let c = err.downcast::<ConstantColumn>().unwrap();
            (c.design, c.column)
        };
        assert_eq!(refused(t(&with_ones)?, None), (DesignKind::Mean, 1));
        assert_eq!(
            refused(t(&x)?, Some(t(&with_ones)?)),
            (DesignKind::Scale, 1)
        );
        // a column of zeros (a monomorphic variant) duplicates nothing
        let mut with_zeros = x.clone();
        with_zeros.chunks_mut(2).for_each(|row| row[1] = 0.0);
        fit_regression(t(&with_zeros)?, y.clone(), Some(t(&with_zeros)?), &p)?;
        Ok(())
    }
}
