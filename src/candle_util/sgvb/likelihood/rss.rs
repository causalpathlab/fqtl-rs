//! RSS (Regression with Summary Statistics) likelihood.
//!
//! Implements the eigenspace projection approach for summary-statistics-based
//! variational inference.
//!
//! # References
//!
//! - Zhu, X. & Stephens, M. "Bayesian large-scale multiple regression with
//!   summary statistics from genome-wide association studies."
//!   Ann. Appl. Stat. 11(3): 1561-1592, 2017.
//!
//! - Park, Y. Eigenspace projection for summary-statistics-based QTL mapping.
//!   <https://github.com/YPARK/zqtl>
//!
//! # Model
//!
//! Starting from the RSS likelihood (Zhu & Stephens, 2017):
//!
//! ```text
//! z ~ N(R β, R)    where R = X'X / n
//! ```
//!
//! We avoid forming R explicitly via SVD of X/√n = U D V',
//! giving R = V D² V'. In the K-dimensional eigenspace
//! (Park, YPARK/zqtl), define α = V'β, ỹ = V'z, and the
//! RSS log-likelihood:
//!
//! ```text
//! ℓ(β) = z'β - ½ β'Rβ = ỹ'α - ½ α'D²α
//! ```
//!
//! This is equivalent to -½ ‖D̃⁻¹ỹ - D̃V'β‖² + const, a standard
//! fixed-variance Gaussian regression in K-space with:
//!
//! ```text
//! ỹ_rss = D̃⁻¹ V' z      (K × T)
//! X̃     = D̃ V'            (K × p)
//! ```
//!
//! where D̃ = diag(√(d_k² + λ)) are the regularized singular values.
//! The regularization λ ensures D̃⁻¹ is well-conditioned.
//!
//! # Usage
//!
//! ```ignore
//! // Compute SVD once from genotypes (nalgebra), reuse it for each z-score set
//! let svd = RssSvdNal::from_genotypes(&x, max_rank, lambda)?;
//! let rss = RssLikelihood::from_projected(svd.project_zscores(&z).to_tensor(&device)?);
//!
//! // Use svd.x_design() as the design matrix in RegressionSGVB
//! let x_design = svd.x_design().to_tensor(&device)?;
//! let model = RegressionSGVB::from_variational(susie, x_design, prior, config);
//! let loss = local_reparam_loss(&model, &rss1, num_samples, kl_weight)?;
//! ```

use candle_core::{Result, Tensor};

use crate::candle_util::sgvb::BlackBoxLikelihood;

/// RSS likelihood via eigenspace projection.
///
/// Constructed from z-scores projected by
/// [`RssSvdNal::project_zscores`](crate::summary_stats::rss_svd::RssSvdNal::project_zscores).
/// Implements [`BlackBoxLikelihood`] for use with SGVB models.
///
/// References:
/// - Zhu & Stephens, Ann. Appl. Stat. 2017.
/// - <https://github.com/YPARK/zqtl>
pub struct RssLikelihood {
    /// Projected z-scores ỹ = D̃⁻¹ V' z, shape (K, T)
    y_tilde: Tensor,
}

impl RssLikelihood {
    /// Create from pre-projected ỹ (already in eigenspace).
    ///
    /// Use this when you have already computed ỹ = D̃⁻¹ V' z
    /// and want to avoid recomputing it.
    pub fn from_projected(y_tilde: Tensor) -> Self {
        Self { y_tilde }
    }

    /// Get the projected z-scores ỹ = D̃⁻¹ V' z, shape (K, T).
    pub fn y_tilde(&self) -> &Tensor {
        &self.y_tilde
    }
}

impl BlackBoxLikelihood for RssLikelihood {
    /// Evaluate the RSS log-likelihood in K-space.
    ///
    /// ```text
    /// log p(z | β) = -½ ‖ỹ - Σ_j η_j‖²
    /// ```
    ///
    /// where η_j = X̃_j β_j (K × T) are additive components and
    /// ỹ = D̃⁻¹ V' z (K × T).
    ///
    /// # Arguments
    /// * `etas` - Each `etas[j]` has shape (S, K, T). All are summed
    ///   to form the combined predictor.
    ///
    /// # Returns
    /// Log-likelihood values, shape (S,).
    fn log_likelihood(&self, etas: &[&Tensor]) -> Result<Tensor> {
        // Sum all additive components: sparse + intercept [+ polygenic]
        let mut eta = etas[0].clone();
        for e in &etas[1..] {
            eta = eta.broadcast_add(e)?;
        }
        let diff_sq = eta.broadcast_sub(&self.y_tilde)?.sqr()?; // (S, K, T)
        diff_sq.sum(2)?.sum(1)? * (-0.5) // (S,)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix_util::traits::ConvertMatOps;
    use crate::summary_stats::rss_svd::RssSvdNal;
    use candle_core::{DType, Device};
    use nalgebra::DMatrix;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};

    fn randn(n: usize, p: usize, sd: f32, rng: &mut SmallRng) -> DMatrix<f32> {
        DMatrix::from_fn(n, p, |_, _| {
            let v: f64 = StandardNormal.sample(rng);
            v as f32 * sd
        })
    }

    /// Design X̃ and the RSS likelihood for genotypes `x` and z-scores `z`.
    fn rss_setup(
        x: &DMatrix<f32>,
        z: &DMatrix<f32>,
        k: usize,
        lambda: f64,
        device: &Device,
    ) -> anyhow::Result<(Tensor, RssLikelihood)> {
        let svd = RssSvdNal::from_genotypes(x, k, lambda)?;
        let x_design = svd.x_design().to_tensor(device)?.contiguous()?;
        let y_tilde = svd.project_zscores(z).to_tensor(device)?.contiguous()?;
        Ok((x_design, RssLikelihood::from_projected(y_tilde)))
    }

    #[test]
    fn test_rss_evaluation() -> anyhow::Result<()> {
        let device = Device::Cpu;
        let (n, p, t, s, k) = (100, 30, 2, 5, 20);
        let mut rng = SmallRng::seed_from_u64(1);
        let x = randn(n, p, 1.0, &mut rng);
        let z = randn(p, t, 1.0, &mut rng);

        let (x_design, rss) = rss_setup(&x, &z, k, 0.1 / k as f64, &device)?;
        assert_eq!(x_design.dims(), &[k, p]);
        assert_eq!(rss.y_tilde().dims(), &[k, t]);

        let beta = Tensor::randn(0f32, 0.1f32, (s, p, t), &device)?;
        let eta = x_design.unsqueeze(0)?.broadcast_matmul(&beta)?;
        let llik = rss.log_likelihood(&[&eta])?;

        assert_eq!(llik.dims(), &[s]);
        let vals: Vec<f32> = llik.to_vec1()?;
        assert!(vals.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn test_rss_susie_recovery() -> anyhow::Result<()> {
        use crate::candle_util::sgvb::{
            local_reparam_loss, GaussianPrior, RegressionSGVB, SGVBConfig, SusieVar,
        };
        use candle_nn::{Optimizer, VarBuilder, VarMap};

        let device = Device::Cpu;
        let dtype = DType::F32;
        let (n, p, t, l, k) = (200, 50, 1, 3, 40);
        let lambda = 0.1 / k as f64;
        let mut rng = SmallRng::seed_from_u64(2);

        let x = randn(n, p, 1.0, &mut rng);
        let y = x.columns(10, 1) * 3.0 + randn(n, 1, 1.0, &mut rng);
        let z = x.tr_mul(&y) / (n as f32).sqrt();

        let (x_design, rss) = rss_setup(&x, &z, k, lambda, &device)?;

        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, dtype, &device);
        let susie = SusieVar::new(vb.pp("susie"), l, p, t)?;
        let prior = GaussianPrior::new(vb.pp("prior"), 1.0)?;
        let config = SGVBConfig::new(50);
        let model = RegressionSGVB::from_variational(susie, x_design, prior, config);

        let mut optimizer = candle_nn::AdamW::new_lr(varmap.all_vars(), 0.01)?;
        for _ in 0..300 {
            let loss = local_reparam_loss(&model, &rss, 50, 1.0)?;
            optimizer.backward_step(&loss)?;
        }

        let pip: Vec<f32> = model.variational.pip()?.flatten_all()?.to_vec1()?;
        let other_mean = (pip.iter().sum::<f32>() - pip[10]) / (p - 1) as f32;
        println!("PIP[10]={:.4}, others mean={:.4}", pip[10], other_mean);
        assert!(pip[10] > other_mean * 3.0);
        Ok(())
    }
}
