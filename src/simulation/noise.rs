//! Phenotype noise: Gaussian; Student t (3 df, heavy tails); centered
//! chi-square with 1 df (skewed); or Gaussian whose sd depends on null
//! variants (variance QTLs: they change the spread of the phenotype, not its
//! mean). Every model has unit variance before it is scaled to its share.

use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal, StudentT};

/// Distribution of the phenotype noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseModel {
    Gaussian,
    /// Student t with 3 degrees of freedom.
    StudentT,
    /// Centered chi-square with 1 degree of freedom.
    Skewed,
    /// Gaussian with sd `exp(vqtl_effect * sum_v (G_v - mean))`, rescaled.
    VarianceQtl,
}

impl NoiseModel {
    pub fn name(self) -> &'static str {
        match self {
            NoiseModel::Gaussian => "gaussian",
            NoiseModel::StudentT => "t3",
            NoiseModel::Skewed => "skewed",
            NoiseModel::VarianceQtl => "vqtl",
        }
    }
}

/// Per-individual sd multipliers with mean square 1: `exp(effect · Σ_v
/// (G_iv − mean_v))` over the variance QTLs `vqtl`; all 1 without any.
pub fn vqtl_scale(geno: &DMatrix<f32>, vqtl: &[usize], effect: f64) -> Vec<f64> {
    let n = geno.nrows();
    if vqtl.is_empty() {
        return vec![1.0; n];
    }
    let mut ls = vec![0.0; n];
    for &v in vqtl {
        let col = geno.column(v);
        let m = col.mean() as f64;
        for (l, &g) in ls.iter_mut().zip(col.iter()) {
            *l += effect * (g as f64 - m);
        }
    }
    let s: Vec<f64> = ls.iter().map(|l| l.exp()).collect();
    let rms = (s.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    s.iter().map(|x| x / rms).collect()
}

/// One draw of noise per individual, each multiplied by its `scale`.
pub fn sample_noise(model: NoiseModel, scale: &[f64], rng: &mut StdRng) -> Vec<f64> {
    let t3 = StudentT::new(3.0).expect("3 degrees of freedom");
    scale
        .iter()
        .map(|s| {
            let e: f64 = match model {
                NoiseModel::Gaussian | NoiseModel::VarianceQtl => StandardNormal.sample(rng),
                // t_3 has variance 3
                NoiseModel::StudentT => t3.sample(rng) / 3f64.sqrt(),
                NoiseModel::Skewed => {
                    let z: f64 = StandardNormal.sample(rng);
                    (z * z - 1.0) / 2f64.sqrt()
                }
            };
            s * e
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn unit_variance_for_every_model() {
        for model in [
            NoiseModel::Gaussian,
            NoiseModel::StudentT,
            NoiseModel::Skewed,
        ] {
            let e = sample_noise(model, &[1.0; 200_000], &mut StdRng::seed_from_u64(1));
            let m = e.iter().sum::<f64>() / e.len() as f64;
            let v = e.iter().map(|x| (x - m).powi(2)).sum::<f64>() / e.len() as f64;
            assert!(
                m.abs() < 0.02 && (v - 1.0).abs() < 0.1,
                "{}: mean {m}, var {v}",
                model.name()
            );
        }
    }

    #[test]
    fn vqtl_scale_has_mean_square_one() {
        let geno = DMatrix::from_fn(100, 2, |i, j| ((i + j) % 3) as f32);
        let s = vqtl_scale(&geno, &[0, 1], 0.4);
        let ms = s.iter().map(|x| x * x).sum::<f64>() / 100.0;
        assert!((ms - 1.0).abs() < 1e-12);
        assert!(s.iter().any(|&x| (x - s[0]).abs() > 0.1));
    }
}
