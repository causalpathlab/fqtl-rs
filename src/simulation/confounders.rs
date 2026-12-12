//! Confounders and covariates.
//!
//! - Ancestry → phenotype: a nonlinear function of the standardized admixture
//!   proportions `q_1..q_{K-1}` (`sin(2x)`, `x²/2`, `x/2`, cycled), the same
//!   for every trait.
//! - Low-rank confounders `C` (n × L): `Q Λ`, with `Q` the orthonormalized
//!   columns of an n × R Gaussian matrix (R hidden factors) and `Λ` (R × L)
//!   Gaussian, each column standardized. Each trait mixes them with its own
//!   weights `γ_t ~ N(0, I/L)`.
//! - Null covariates: standard normal columns that affect nothing.

use crate::stats::standardize;
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, StandardNormal};

/// The ancestry term of the phenotype, before scaling: one value per
/// individual from the admixture proportions (individuals × populations).
pub fn ancestry_effect(proportions: &DMatrix<f64>) -> Vec<f64> {
    let (n, k) = proportions.shape();
    let fns: [fn(f64) -> f64; 3] = [|x| (2.0 * x).sin(), |x| x * x / 2.0, |x| x / 2.0];
    let mut out = vec![0.0; n];
    for kk in 0..k.saturating_sub(1) {
        let mut s: Vec<f64> = proportions.column(kk).iter().copied().collect();
        standardize(&mut s);
        for (o, x) in out.iter_mut().zip(&s) {
            *o += fns[kk % 3](*x);
        }
    }
    out
}

/// Low-rank confounders, individuals × `num_confounders`, each column
/// standardized.
pub fn sample_confounders(
    n: usize,
    num_confounders: usize,
    num_hidden_factors: usize,
    rng: &mut StdRng,
) -> DMatrix<f64> {
    let l = num_confounders;
    let r = num_hidden_factors.min(n).min(l);
    if l == 0 || r == 0 {
        return DMatrix::zeros(n, l);
    }
    let random = DMatrix::<f64>::from_fn(n, r, |_, _| StandardNormal.sample(rng));
    let q = random.qr().q();
    let lambda = DMatrix::<f64>::from_fn(r, l, |_, _| StandardNormal.sample(rng));
    let mut c = q * lambda;
    for mut col in c.column_iter_mut() {
        standardize(col.as_mut_slice());
    }
    c
}

/// Each trait's confounder weights, `num_confounders` × `num_traits`,
/// entries `N(0, 1/L)`.
pub fn sample_mixing(num_confounders: usize, num_traits: usize, rng: &mut StdRng) -> DMatrix<f64> {
    if num_confounders == 0 {
        return DMatrix::zeros(0, num_traits);
    }
    let normal = Normal::new(0.0, (1.0 / num_confounders as f64).sqrt()).expect("finite sd");
    DMatrix::from_fn(num_confounders, num_traits, |_, _| normal.sample(rng))
}

/// Standard normal columns, individuals × `k`.
pub fn sample_null_covariates(n: usize, k: usize, rng: &mut StdRng) -> DMatrix<f64> {
    DMatrix::from_fn(n, k, |_, _| StandardNormal.sample(rng))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn confounders_are_standardized_and_low_rank() {
        let c = sample_confounders(500, 6, 2, &mut StdRng::seed_from_u64(1));
        assert_eq!(c.shape(), (500, 6));
        for col in c.column_iter() {
            let m = col.mean();
            let v = col.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 500.0;
            assert!(
                m.abs() < 1e-9 && (v - 1.0).abs() < 1e-6,
                "mean {m}, var {v}"
            );
        }
        let sv = c.singular_values();
        assert!(sv[2] < 1e-8 * sv[0], "rank above 2: {sv}");
    }

    #[test]
    fn no_confounders_no_columns() {
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(sample_confounders(10, 0, 5, &mut rng).shape(), (10, 0));
        assert_eq!(sample_mixing(0, 3, &mut rng).shape(), (0, 3));
    }

    #[test]
    fn one_population_has_no_ancestry_effect() {
        let q = DMatrix::from_element(4, 1, 1.0);
        assert_eq!(ancestry_effect(&q), vec![0.0; 4]);
    }
}
