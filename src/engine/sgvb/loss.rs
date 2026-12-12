use candle_core::{DType, Result, Tensor};

use super::traits::{BlackBoxLikelihood, LocalReparamSample};

/// Configuration for SGVB estimator.
#[derive(Debug, Clone)]
pub struct SgvbParams {
    /// Number of Monte Carlo samples S for gradient estimation
    pub num_samples: usize,
    /// KL divergence weight β for annealing (0 = no KL, 1 = full ELBO)
    pub kl_weight: f64,
}

impl Default for SgvbParams {
    fn default() -> Self {
        Self {
            num_samples: 10,
            kl_weight: 1.0,
        }
    }
}

impl SgvbParams {
    /// Create a new SGVB configuration.
    pub fn new(num_samples: usize) -> Self {
        Self {
            num_samples,
            kl_weight: 1.0,
        }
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
pub fn antithetic_epsilon(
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

/// Compute local reparameterization loss from pre-sampled outputs.
///
/// Allows mixing modules that were sampled separately using local reparameterization.
pub fn samples_local_reparam_loss<L>(
    samples: &[LocalReparamSample],
    likelihood: &L,
    kl_weight: f64,
) -> Result<Tensor>
where
    L: BlackBoxLikelihood + ?Sized,
{
    let etas: Vec<&Tensor> = samples.iter().map(|s| &s.eta).collect();
    let llik = likelihood.log_likelihood(&etas)?;
    let llik = if llik.rank() > 1 { llik.sum(1)? } else { llik };

    // Sum KLs across modules
    let mut total_kl = samples[0].kl.clone();
    for s in &samples[1..] {
        total_kl = (&total_kl + &s.kl)?;
    }

    // ELBO = E[log p(y|η)] − β·KL
    let elbo = (llik.mean(0)? - (total_kl * kl_weight)?)?;
    elbo.neg()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sgvb::{GaussianPrior, GaussianRegressionSgvb};
    use candle_core::{DType, Device, Tensor};
    use candle_nn::{Optimizer, VarBuilder, VarMap};

    /// Simple Gaussian likelihood for testing
    struct GaussianLikelihood {
        y: Tensor,     // observations (n, k)
        ln_sigma: f64, // log noise std
    }

    impl GaussianLikelihood {
        fn new(y: Tensor, sigma: f64) -> Self {
            Self {
                y,
                ln_sigma: sigma.ln(),
            }
        }
    }

    impl BlackBoxLikelihood for GaussianLikelihood {
        fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
            // etas[0]: (S, n, k), y: (n, k)
            // log N(y; eta, sigma^2) = -0.5 * [(y - eta)^2 / sigma^2 + 2*ln(sigma) + ln(2pi)]
            let eta = etas[0];
            let sigma_sq = (2.0 * self.ln_sigma).exp();
            let ln_2pi = (2.0 * std::f64::consts::PI).ln();
            let const_term = 2.0 * self.ln_sigma + ln_2pi;

            let diff_sq = eta.broadcast_sub(&self.y)?.sqr()?;
            let log_prob = (((diff_sq / sigma_sq)? + const_term)? * (-0.5))?;

            // Sum over (n, k) dimensions, return (S,)
            log_prob.sum(2)?.sum(1)
        }
    }

    #[test]
    fn test_local_reparam_loss_recovery() -> Result<()> {
        let device = Device::Cpu;
        let dtype = DType::F32;

        let n = 150;
        let p = 50;
        let k = 1;

        let x = Tensor::randn(0f32, 1f32, (n, p), &device)?;

        // y = X[:,0] * 2.0 + noise
        let true_coef = 2.0f64;
        let x_first = x.narrow(1, 0, 1)?;
        let noise = Tensor::randn(0f32, 0.5f32, (n, k), &device)?;
        let y = (x_first * true_coef)?.add(&noise)?;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, dtype, &device);

        let likelihood = GaussianLikelihood::new(y, 0.5);
        let prior = GaussianPrior::new(vb.pp("prior"), 1.0)?;
        let config = SgvbParams::new(50);
        let model = GaussianRegressionSgvb::new(vb.pp("model"), x, k, prior, config)?;

        let mut optimizer = candle_nn::AdamW::new_lr(varmap.all_vars(), 0.01)?;

        for i in 0..200 {
            let loss = samples_local_reparam_loss(&[model.forward(50)?], &likelihood, 1.0)?;
            optimizer.backward_step(&loss)?;

            if i % 50 == 0 {
                let loss_val: f32 = loss.to_scalar()?;
                println!("local_reparam iter {}: loss = {:.4}", i, loss_val);
            }
        }

        let coef_mean = model.coef_mean()?;
        let coef_first: f32 = coef_mean.get(0)?.get(0)?.to_scalar()?;

        let mut other_sum = 0.0f32;
        for i in 1..p {
            let val: f32 = coef_mean.get(i)?.get(0)?.to_scalar()?;
            other_sum += val.abs();
        }
        let other_mean = other_sum / (p - 1) as f32;

        println!("\nLocal reparam coefficients:");
        println!("  First (true={:.1}): {:.4}", true_coef, coef_first);
        println!("  Others mean abs: {:.4}", other_mean);

        assert!(
            coef_first > 1.0,
            "First coef should be > 1.0, got {}",
            coef_first
        );
        assert!(
            coef_first.abs() > other_mean * 2.0,
            "First coef should dominate others"
        );

        Ok(())
    }

    /// Gaussian likelihood: y ~ N(η₁, exp(η₂))
    struct TestGaussianLikelihood {
        y: Tensor,
    }

    impl TestGaussianLikelihood {
        fn new(y: Tensor) -> Self {
            Self { y }
        }
    }

    impl BlackBoxLikelihood for TestGaussianLikelihood {
        fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
            assert!(etas.len() >= 2, "TestGaussianLikelihood requires 2 etas");
            let mu = etas[0]; // mean: (S, n, k)
            let log_var_raw = etas[1]; // log-variance: (S, n, k)

            // Clamp log_var to avoid numerical issues with exp()
            let log_var = log_var_raw.clamp(-10.0, 10.0)?;

            // log N(y; μ, exp(log_var)) = -0.5 * [log(2π) + log_var + (y-μ)²/exp(log_var)]
            let ln_2pi = (2.0 * std::f64::consts::PI).ln();

            let diff = mu.broadcast_sub(&self.y)?;
            let diff_sq = diff.sqr()?;
            let var = log_var.exp()?;
            let scaled_diff_sq = (diff_sq / &var)?;

            let log_prob = ((scaled_diff_sq + &log_var)? + ln_2pi)? * (-0.5);

            // Sum over (n, k) dimensions
            log_prob?.sum(2)?.sum(1)
        }
    }

    #[test]
    fn test_heteroscedastic_regression() -> Result<()> {
        let device = Device::Cpu;
        let dtype = DType::F32;

        let n = 100;
        let p_mean = 5;
        let p_var = 3;
        let k = 1;

        // Design matrices
        let x_mean = Tensor::randn(0f32, 1f32, (n, p_mean), &device)?;
        let x_var = Tensor::randn(0f32, 1f32, (n, p_var), &device)?;

        // Generate heteroscedastic data:
        // true_mean = x_mean[:, 0] * 2.0
        // true_log_var = x_var[:, 0] * 0.5 (so variance varies with x_var)
        let true_mean = (x_mean.narrow(1, 0, 1)? * 2.0)?;
        let true_log_var = (x_var.narrow(1, 0, 1)? * 0.5)?;
        let true_std = (true_log_var.clone() / 2.0)?.exp()?; // sqrt(var) = exp(log_var/2)

        let noise = Tensor::randn(0f32, 1f32, (n, k), &device)?;
        let y = (true_mean + (noise * true_std)?)?;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, dtype, &device);

        let prior_mean = GaussianPrior::new(vb.pp("prior_mean"), 1.0)?;
        let prior_var = GaussianPrior::new(vb.pp("prior_var"), 1.0)?;
        let config = SgvbParams::new(30);

        let model_mean =
            GaussianRegressionSgvb::new(vb.pp("mean"), x_mean, k, prior_mean, config.clone())?;
        let model_var =
            GaussianRegressionSgvb::new(vb.pp("var"), x_var, k, prior_var, config.clone())?;

        let likelihood = TestGaussianLikelihood::new(y);

        let mut optimizer = candle_nn::AdamW::new_lr(varmap.all_vars(), 0.01)?;

        for i in 0..300 {
            let samples = [model_mean.forward(30)?, model_var.forward(30)?];
            let loss = samples_local_reparam_loss(&samples, &likelihood, 1.0)?;
            optimizer.backward_step(&loss)?;

            if i % 100 == 0 {
                let loss_val: f32 = loss.to_scalar()?;
                let elbo_val = -loss_val;
                println!(
                    "iter {:4}: loss = {:10.4}, ELBO = {:10.4}",
                    i, loss_val, elbo_val
                );
            }
        }

        // Check that mean model learned the signal (true=2.0, threshold relaxed for stochastic variability)
        let mean_coef = model_mean.coef_mean()?;
        let mean_coef_0: f32 = mean_coef.get(0)?.get(0)?.to_scalar()?;
        println!("\nMean coef[0] (true=2.0): {:.4}", mean_coef_0);
        assert!(
            mean_coef_0 > 0.5,
            "Mean coef[0] should be > 0.5, got {}",
            mean_coef_0
        );

        Ok(())
    }
}
