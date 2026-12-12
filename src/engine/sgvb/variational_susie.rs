use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::categorical::pip_from_alpha;
use super::traits::{AnalyticalKL, LocalReparamMoments, VariationalDistribution};

/// Susie (Sum of Single Effects) variational distribution.
///
/// θ = Σ_l α_l ⊙ β_l where:
/// - α_l = softmax(logits_l, dim=p) - selection probabilities, shape (p, k)
/// - β_l ~ N(μ_l, σ_l²) - effect sizes, shape (p, k)
///
/// Each output dimension k has its own independent feature selection.
/// This can be used with RegressionSgvb for Susie regression.
pub struct SusieVar {
    /// Selection logits, shape (L, p, k)
    logits: Tensor,
    /// Effect size means, shape (L, p, k)
    beta_mean: Tensor,
    /// Effect size log-stds, shape (L, p, k)
    beta_ln_std: Tensor,
}

impl SusieVar {
    /// Create a new Susie variational distribution.
    pub fn new(vb: VarBuilder, num_components: usize, p: usize, k: usize) -> Result<Self> {
        let logits = vb.get_with_hints(
            (num_components, p, k),
            "logits",
            candle_nn::Init::Const(0.0),
        )?;

        let beta_mean = vb.get_with_hints(
            (num_components, p, k),
            "beta_mean",
            candle_nn::Init::Randn {
                mean: 0.0,
                stdev: 0.01,
            },
        )?;

        let beta_ln_std = vb.get_with_hints(
            (num_components, p, k),
            "beta_ln_std",
            candle_nn::Init::Const(super::INIT_LN_STD),
        )?;

        Ok(Self {
            logits,
            beta_mean,
            beta_ln_std,
        })
    }

    fn log_alpha(&self) -> Result<Tensor> {
        candle_nn::ops::log_softmax(&self.logits, 1)
    }

    /// Selection probabilities α = softmax(logits, dim=p), shape (L, p, k).
    pub fn alpha(&self) -> Result<Tensor> {
        self.log_alpha()?.exp()
    }

    fn effect_moments(&self) -> Result<EffectMoments> {
        let log_alpha = self.log_alpha()?;
        let alpha = log_alpha.exp()?;
        let var = (&self.beta_ln_std * 2.0)?.exp()?;
        let first = (&alpha * &self.beta_mean)?;
        let second = (&alpha * (&var + self.beta_mean.sqr()?)?)?;
        Ok(EffectMoments {
            log_alpha,
            alpha,
            var,
            first,
            second,
        })
    }

    /// Get the posterior inclusion probabilities (PIPs) for each feature and output.
    /// PIP_{j,k} = 1 - Π_l (1 - α_{l,j,k})
    ///
    /// # Returns
    /// PIPs, shape (p, k)
    pub fn pip(&self) -> Result<Tensor> {
        pip_from_alpha(&self.alpha()?)
    }
}

/// Per-effect quantities, each (L, p, k).
struct EffectMoments {
    log_alpha: Tensor,
    alpha: Tensor,
    /// σ² of each effect size
    var: Tensor,
    /// E[θ_l] = α μ
    first: Tensor,
    /// E[θ_l²] = α (σ² + μ²)
    second: Tensor,
}

impl VariationalDistribution for SusieVar {
    /// Get the mean of θ: E[θ] = Σ_l (α_l ⊙ μ_l)
    fn mean(&self) -> Result<Tensor> {
        self.effect_moments()?.first.sum(0)
    }

    /// Get the variance of θ. The effects are independent, so
    /// Var[θ_{j,k}] = Σ_l [α_{l,j,k} (σ²_{l,j,k} + μ²_{l,j,k}) − (α_{l,j,k} μ_{l,j,k})²]
    fn var(&self) -> Result<Tensor> {
        let m = self.effect_moments()?;
        (m.second - m.first.sqr()?)?
            .sum(0)?
            .clamp(1e-8, f64::INFINITY)
    }

    /// Exact moments of η = Xθ: each effect puts β_l on one feature drawn from
    /// α_l, so Var[x_i·θ_l] = Σ_j α x²_ij (σ² + μ²) − (Σ_j α x_ij μ)², summed over
    /// the independent effects. The KL is SuSiE's (Wang et al. 2020), summed over
    /// effects l and outputs k: KL(q(γ_l) || uniform) + Σ_j α_lj KL(N(μ_lj, σ²_lj) || prior).
    fn local_reparam(
        &self,
        x: &Tensor,
        x_sq: &Tensor,
        prior: &dyn AnalyticalKL,
    ) -> Result<LocalReparamMoments> {
        let m = self.effect_moments()?;
        let (l, p, k) = m.first.dims3()?;
        // E[x·θ_l] for every effect in one product: (p, L·k) → (n, L, k)
        let first = m.first.permute((1, 0, 2))?.reshape((p, l * k))?;
        let eta_l = x.matmul(&first)?.reshape((x.dim(0)?, l, k))?;
        let eta_var =
            (x_sq.matmul(&m.second.sum(0)?)? - eta_l.sqr()?.sum(1)?)?.clamp(0.0, f64::INFINITY)?;

        // Σ_j α log(α / (1/p))
        let kl_select = (&m.alpha * (m.log_alpha + (p as f64).ln())?)?.sum_all()?;
        let kl_effects = (m.alpha * prior.kl_elements(&self.beta_mean, &m.var)?)?.sum_all()?;
        Ok(LocalReparamMoments {
            eta_mean: eta_l.sum(1)?,
            eta_var,
            kl: (kl_select + kl_effects)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::sgvb::GaussianPrior;
    use candle_core::DType;
    use candle_core::Device;
    use candle_nn::{VarBuilder, VarMap};

    /// A SuSiE variational distribution with the given (L, p, k) parameters.
    fn susie_from(
        logits: &[f64],
        mean: &[f64],
        ln_std: &[f64],
        shape: (usize, usize, usize),
    ) -> Result<SusieVar> {
        let dev = Device::Cpu;
        let ts = [
            ("logits", logits),
            ("beta_mean", mean),
            ("beta_ln_std", ln_std),
        ]
        .into_iter()
        .map(|(name, v)| Ok((name.to_string(), Tensor::from_slice(v, shape, &dev)?)))
        .collect::<Result<std::collections::HashMap<_, _>>>()?;
        SusieVar::new(
            VarBuilder::from_tensors(ts, DType::F64, &dev),
            shape.0,
            shape.1,
            shape.2,
        )
    }

    fn prior(tau: f32) -> Result<GaussianPrior> {
        let varmap = VarMap::new();
        GaussianPrior::new(
            VarBuilder::from_varmap(&varmap, DType::F64, &Device::Cpu),
            tau,
        )
    }

    /// A 2 × p design with distinct entries.
    fn design(p: usize) -> Result<Tensor> {
        let v: Vec<f64> = (0..2 * p).map(|i| (i as f64 * 0.37).sin() * 2.0).collect();
        Tensor::from_slice(&v, (2, p), &Device::Cpu)
    }

    /// Parameters of a (2, 3, 1) SuSiE q, with both effects weighting feature 0.
    fn two_effects() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        (
            vec![2.0, 0.0, -1.0, 1.5, -0.5, 0.3],
            vec![1.0, -0.4, 0.2, -0.8, 0.6, 0.1],
            vec![-0.7, -0.2, 0.1, -1.1, 0.0, -0.3],
        )
    }

    /// α, μ and s² of effect l (k = 1).
    fn effect(
        logits: &[f64],
        mean: &[f64],
        ln_std: &[f64],
        l: usize,
        p: usize,
    ) -> Vec<(f64, f64, f64)> {
        let r = l * p..(l + 1) * p;
        let lse = logits[r.clone()].iter().map(|v| v.exp()).sum::<f64>().ln();
        r.map(|i| ((logits[i] - lse).exp(), mean[i], (2.0 * ln_std[i]).exp()))
            .collect()
    }

    #[test]
    fn var_sums_each_effects_variance() -> Result<()> {
        // effects are independent: Var[θ_j] = Σ_l [α(s² + μ²) − (αμ)²]
        let (logits, mean, ln_std) = two_effects();
        let q = susie_from(&logits, &mean, &ln_std, (2, 3, 1))?;
        let var = q.var()?.flatten_all()?.to_vec1::<f64>()?;
        let effects: Vec<_> = (0..2)
            .map(|l| effect(&logits, &mean, &ln_std, l, 3))
            .collect();
        for (j, v) in var.iter().enumerate() {
            let expected: f64 = effects
                .iter()
                .map(|eff| {
                    let (a, m, s2) = eff[j];
                    a * (s2 + m * m) - (a * m).powi(2)
                })
                .sum();
            assert!(
                (v - expected).abs() < 1e-10,
                "var[{j}] {v}, expected {expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn eta_moments_are_exact() -> Result<()> {
        // η_i = Σ_l x_i·θ_l, θ_l = β_l at one feature drawn from α_l:
        // E[η_i] = Σ_l Σ_j α x μ, Var[η_i] = Σ_l [Σ_j α x² (s² + μ²) − (Σ_j α x μ)²]
        let (logits, mean, ln_std) = two_effects();
        let q = susie_from(&logits, &mean, &ln_std, (2, 3, 1))?;
        let x = design(3)?;
        let m = q.local_reparam(&x, &x.sqr()?, &prior(1.0)?)?;
        let (eta_mean, eta_var) = (
            m.eta_mean.flatten_all()?.to_vec1::<f64>()?,
            m.eta_var.flatten_all()?.to_vec1::<f64>()?,
        );
        let xs = x.to_vec2::<f64>()?;
        let effects: Vec<_> = (0..2)
            .map(|l| effect(&logits, &mean, &ln_std, l, 3))
            .collect();
        for i in 0..2 {
            let (mut e, mut v) = (0.0, 0.0);
            for eff in &effects {
                let first: f64 = (0..3).map(|j| eff[j].0 * xs[i][j] * eff[j].1).sum();
                let second: f64 = (0..3)
                    .map(|j| eff[j].0 * xs[i][j].powi(2) * (eff[j].2 + eff[j].1.powi(2)))
                    .sum();
                e += first;
                v += second - first * first;
            }
            assert!(
                (eta_mean[i] - e).abs() < 1e-10,
                "E[η_{i}] {}, expected {e}",
                eta_mean[i]
            );
            assert!(
                (eta_var[i] - v).abs() < 1e-10,
                "Var[η_{i}] {}, expected {v}",
                eta_var[i]
            );
        }
        Ok(())
    }

    #[test]
    fn kl_is_zero_when_q_is_the_prior() -> Result<()> {
        // Uniform selection, every effect N(0, τ²): q equals the SuSiE prior.
        let shape = (3, 5, 2);
        let len = 3 * 5 * 2;
        let tau: f64 = 0.7;
        let x = design(shape.1)?;
        let q = susie_from(
            &vec![0.0; len],
            &vec![0.0; len],
            &vec![tau.ln(); len],
            shape,
        )?;
        let kl: f64 = q
            .local_reparam(&x, &x.sqr()?, &prior(tau as f32)?)?
            .kl
            .to_scalar()?;
        assert!(kl.abs() < 1e-6, "KL(q || prior) = {kl}, expected 0");
        Ok(())
    }

    #[test]
    fn kl_is_the_susie_kl() -> Result<()> {
        // Σ_l Σ_k [ Σ_j α log(α p) + Σ_j α KL(N(μ, s²) || N(0, τ²)) ]
        let (l, p, k) = (2, 4, 2);
        let len = l * p * k;
        let logits: Vec<f64> = (0..len).map(|i| ((i * 7) % 5) as f64 * 0.6 - 1.0).collect();
        let mean: Vec<f64> = (0..len).map(|i| ((i * 3) % 7) as f64 * 0.3 - 0.9).collect();
        let ln_std: Vec<f64> = (0..len).map(|i| ((i * 5) % 3) as f64 * 0.4 - 0.5).collect();
        let tau: f64 = 0.7;
        let q = susie_from(&logits, &mean, &ln_std, (l, p, k))?;
        let x = design(p)?;
        let kl: f64 = q
            .local_reparam(&x, &x.sqr()?, &prior(tau as f32)?)?
            .kl
            .to_scalar()?;

        let at = |li: usize, j: usize, ki: usize| (li * p + j) * k + ki;
        let mut expected = 0.0;
        for li in 0..l {
            for ki in 0..k {
                let lse = (0..p)
                    .map(|j| logits[at(li, j, ki)].exp())
                    .sum::<f64>()
                    .ln();
                for j in 0..p {
                    let i = at(li, j, ki);
                    let a = (logits[i] - lse).exp();
                    let s2 = (2.0 * ln_std[i]).exp();
                    let kl_gauss =
                        tau.ln() - ln_std[i] + (s2 + mean[i] * mean[i]) / (2.0 * tau * tau) - 0.5;
                    expected += a * (a * p as f64).ln() + a * kl_gauss;
                }
            }
        }
        assert!((kl - expected).abs() < 1e-5, "KL {kl}, expected {expected}");
        Ok(())
    }

    #[test]
    fn test_susie_variational_shapes() -> Result<()> {
        let device = Device::Cpu;
        let dtype = DType::F32;

        let l = 3;
        let p = 20;
        let k = 2;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, dtype, &device);

        let susie = SusieVar::new(vb, l, p, k)?;

        // Check alpha shape - now (L, p, k)
        let alpha = susie.alpha()?;
        assert_eq!(alpha.dims(), &[l, p, k]);

        // Check PIP shape - now (p, k)
        let pip = susie.pip()?;
        assert_eq!(pip.dims(), &[p, k]);

        // Check mean shape
        let theta_mean = susie.mean()?;
        assert_eq!(theta_mean.dims(), &[p, k]);

        // Check var shape
        let var = susie.var()?;
        assert_eq!(var.dims(), &[p, k]);

        Ok(())
    }

    #[test]
    fn test_alpha_sums_to_one() -> Result<()> {
        let device = Device::Cpu;
        let dtype = DType::F64;

        let l = 3;
        let p = 20;
        let k = 2;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, dtype, &device);

        let susie = SusieVar::new(vb, l, p, k)?;

        let alpha = susie.alpha()?; // (L, p, k)
        let alpha_sum = alpha.sum(1)?; // Sum over p -> (L, k)

        for i in 0..l {
            for j in 0..k {
                let sum: f64 = alpha_sum.get(i)?.get(j)?.to_scalar()?;
                assert!(
                    (sum - 1.0).abs() < 1e-5,
                    "Alpha should sum to 1 for l={}, k={}, got {}",
                    i,
                    j,
                    sum
                );
            }
        }

        Ok(())
    }

    #[test]
    fn test_susie_with_linear_model() -> Result<()> {
        use crate::engine::sgvb::traits::BlackBoxLikelihood;
        use crate::engine::sgvb::{
            samples_local_reparam_loss, GaussianPrior, RegressionSgvb, SgvbParams,
        };
        use candle_core::Tensor;

        let device = Device::Cpu;
        let dtype = DType::F32;

        let n = 30;
        let p = 10;
        let k = 1;
        let l = 2;

        // Create design matrix and observations
        let x = Tensor::randn(0f32, 1f32, (n, p), &device)?;
        let y = Tensor::randn(0f32, 1f32, (n, k), &device)?;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, dtype, &device);

        // Create Susie variational distribution
        let susie = SusieVar::new(vb.pp("susie"), l, p, k)?;

        // Create prior and config
        let prior = GaussianPrior::new(vb.pp("prior"), 1.0)?;
        let config = SgvbParams::default();

        // Combine into generic RegressionSgvb
        let model = RegressionSgvb::from_variational(susie, x, prior, config)?;

        // Simple Gaussian likelihood
        struct GaussianLik {
            y: Tensor,
        }
        impl BlackBoxLikelihood for GaussianLik {
            fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
                let eta = etas[0];
                let diff_sq = eta.broadcast_sub(&self.y)?.sqr()?;
                let log_prob = (diff_sq * (-0.5))?;
                log_prob.sum(2)?.sum(1)
            }
        }
        let likelihood = GaussianLik { y };

        // Test that samples_local_reparam_loss works
        let loss = samples_local_reparam_loss(&[model.forward(10)?], &likelihood, 1.0)?;
        assert!(loss.dims().is_empty());

        // Test model methods
        let eta_mean = model.eta_mean()?;
        assert_eq!(eta_mean.dims(), &[n, k]);

        let coef_mean = model.coef_mean()?;
        assert_eq!(coef_mean.dims(), &[p, k]);

        Ok(())
    }
}
