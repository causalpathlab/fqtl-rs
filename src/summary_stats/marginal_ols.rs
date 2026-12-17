use nalgebra::{DMatrix, DMatrixView};
use statrs::distribution::{ContinuousCDF, StudentsT};

/// Summary statistics for one SNP-trait pair
#[derive(Debug, Clone)]
pub struct SumstatRecord {
    pub trait_idx: usize,
    pub snp_idx: usize,
    pub beta: f32,
    pub se: f32,
    pub z: f32,
    pub pvalue: f64,
}

/// Compute marginal OLS, with an intercept, for one block of SNPs against all
/// T traits.
///
/// With `X_j` and `Y_t` centered and `Y_t'Y_t` the centered sum of squares
/// ([`compute_yty_diagonal`]), for each SNP j and trait t:
///   beta_hat = (X_j' Y_t) / (X_j' X_j)
///   RSS = Y_t'Y_t - beta_hat * X_j'Y_t
///   SE = sqrt(RSS / (n-2)) / sqrt(X_j'X_j)
///   z = beta_hat / SE
///   p from Student's t(n-2)
///
/// Only Y is centered in a copy: `X'Y_c` equals `X_c'Y_c`, and `X_j'X_j` is
/// computed as `Σx² − n·x̄²` (in f64), so the block itself is never copied.
///
/// With fewer than 3 individuals SE, z and p are NaN (z = 0, p = 1 for a
/// monomorphic SNP, as with more).
pub fn compute_block_sumstats(
    x_block: DMatrixView<f32>,
    phenotypes: &DMatrix<f32>,
    yty_diag: &[f32],
    global_snp_offset: usize,
) -> Vec<SumstatRecord> {
    let n = x_block.nrows() as f32;
    let m_b = x_block.ncols();
    let t = phenotypes.ncols();
    let df = (x_block.nrows() as f64) - 2.0;

    // X'X diagonal, centered: M_b vector
    let xtx_diag: Vec<f32> = x_block
        .column_iter()
        .map(|col| {
            let (s, ss) = col.iter().fold((0.0f64, 0.0f64), |(s, ss), &v| {
                let v = v as f64;
                (s + v, ss + v * v)
            });
            (ss - s * s / x_block.nrows().max(1) as f64).max(0.0) as f32
        })
        .collect();

    // X'Y_c: M_b x T (BLAS gemm)
    let mut y_centered = phenotypes.clone_owned();
    for mut col in y_centered.column_iter_mut() {
        let mean = col.mean();
        col.add_scalar_mut(-mean);
    }
    let xty = x_block.tr_mul(&y_centered);

    // Student's t distribution for p-values; none with fewer than 3
    // individuals, which leave no residual degree of freedom
    let t_dist = StudentsT::new(0.0, 1.0, df).ok();

    let mut records = Vec::with_capacity(m_b * t);

    for j in 0..m_b {
        let xtx_j = xtx_diag[j];
        if xtx_j < 1e-10 {
            // Monomorphic SNP or near-zero variance
            for trait_idx in 0..t {
                records.push(SumstatRecord {
                    trait_idx,
                    snp_idx: global_snp_offset + j,
                    beta: 0.0,
                    se: f32::NAN,
                    z: 0.0,
                    pvalue: 1.0,
                });
            }
            continue;
        }

        for trait_idx in 0..t {
            let xty_jt = xty[(j, trait_idx)];
            let beta = xty_jt / xtx_j;
            let Some(t_dist) = &t_dist else {
                records.push(SumstatRecord {
                    trait_idx,
                    snp_idx: global_snp_offset + j,
                    beta,
                    se: f32::NAN,
                    z: f32::NAN,
                    pvalue: f64::NAN,
                });
                continue;
            };

            // RSS = yTy - beta * xTy
            let rss = (yty_diag[trait_idx] - beta * xty_jt).max(0.0);
            let se = (rss / (n - 2.0)).sqrt() / xtx_j.sqrt();

            let z = if se > 1e-10 { beta / se } else { 0.0 };

            // Two-sided p-value from Student's t
            let pvalue = if z.is_finite() {
                // the upper tail directly: 1 − cdf rounds to 0 past |t| ≈ 8
                2.0 * t_dist.sf(z.abs() as f64)
            } else {
                1.0
            };

            records.push(SumstatRecord {
                trait_idx,
                snp_idx: global_snp_offset + j,
                beta,
                se,
                z,
                pvalue,
            });
        }
    }

    records
}

/// Each trait's centered sum of squares, `Σ_i (y_it − ȳ_t)²`.
pub fn compute_yty_diagonal(phenotypes: &DMatrix<f32>) -> Vec<f32> {
    phenotypes
        .column_iter()
        .map(|col| {
            let mean = col.mean();
            col.iter().map(|y| (y - mean).powi(2)).sum()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::dmatrix::rnorm_seeded;

    #[test]
    fn two_individuals_leave_no_degree_of_freedom() {
        let x = DMatrix::<f32>::from_row_slice(2, 2, &[1.0, 0.0, -1.0, 0.0]);
        let y = DMatrix::<f32>::from_row_slice(2, 1, &[0.5, -0.2]);
        let records = compute_block_sumstats(x.as_view(), &y, &compute_yty_diagonal(&y), 0);
        assert_eq!(records.len(), 2);
        let r = &records[0];
        assert!((r.beta - 0.35).abs() < 1e-6);
        assert!(r.se.is_nan() && r.z.is_nan() && r.pvalue.is_nan());
        // a monomorphic SNP is an observed null, as with more individuals
        let r = &records[1];
        assert_eq!((r.beta, r.z, r.pvalue), (0.0, 0.0, 1.0));
    }

    #[test]
    fn test_compute_block_sumstats_null() {
        // Under the null (no true signal), z-scores should be ~N(0,1)
        let n = 1000;
        let m = 50;
        let t = 3;

        let x = rnorm_seeded::<f32>(n, m, 1);
        let y = rnorm_seeded::<f32>(n, t, 2);
        let yty = compute_yty_diagonal(&y);

        let records = compute_block_sumstats(x.as_view(), &y, &yty, 0);
        assert_eq!(records.len(), m * t);

        // Check z-scores are roughly N(0,1) under null
        let z_vals: Vec<f32> = records.iter().map(|r| r.z).collect();
        let mean_z: f32 = z_vals.iter().sum::<f32>() / z_vals.len() as f32;
        let var_z: f32 =
            z_vals.iter().map(|z| (z - mean_z).powi(2)).sum::<f32>() / z_vals.len() as f32;

        assert!(
            mean_z.abs() < 0.3,
            "Mean z-score under null too large: {}",
            mean_z
        );
        assert!(
            (var_z - 1.0).abs() < 0.5,
            "Variance of z-scores under null too far from 1: {}",
            var_z
        );
    }

    #[test]
    fn test_compute_block_sumstats_signal() {
        let n = 500;
        let m = 10;

        let x = rnorm_seeded::<f32>(n, m, 3);
        // Y = X[:,0] * 2.0 + noise (strong signal on first SNP)
        let mut y = rnorm_seeded::<f32>(n, 1, 4);
        for i in 0..n {
            y[(i, 0)] += 2.0 * x[(i, 0)];
        }
        let yty = compute_yty_diagonal(&y);

        let records = compute_block_sumstats(x.as_view(), &y, &yty, 100);
        assert_eq!(records.len(), m);

        // First SNP should have large |z|
        let z_first = records[0].z.abs();
        assert!(z_first > 5.0, "Causal SNP z-score too small: {}", z_first);
        // far past |t| ≈ 8, the p-value stays positive (no 1 − cdf underflow)
        assert!(records[0].pvalue > 0.0, "p-value {}", records[0].pvalue);

        // SNP index should have correct offset
        assert_eq!(records[0].snp_idx, 100);
        assert_eq!(records[5].snp_idx, 105);
    }

    /// 0/1/2 dosages have a mean far from 0: through the origin, z² under
    /// the null shrinks by var / (var + mean²), about half at frequency 0.3.
    #[test]
    fn null_z_is_calibrated_for_dosages_and_shifted_traits() {
        use rand::{RngExt, SeedableRng};
        let (n, m) = (2000, 200);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let x = DMatrix::<f32>::from_fn(n, m, |_, _| {
            (rng.random::<f32>() < 0.3) as u8 as f32 + (rng.random::<f32>() < 0.3) as u8 as f32
        });
        // seeded: with two traits the z² of all variants share their noise
        let y = DMatrix::<f32>::from_fn(n, 2, |_, _| {
            let v: f32 = rng.sample(rand_distr::StandardNormal);
            v + 3.0
        });
        let records = compute_block_sumstats(x.as_view(), &y, &compute_yty_diagonal(&y), 0);
        let mean_z2 =
            records.iter().map(|r| (r.z * r.z) as f64).sum::<f64>() / records.len() as f64;
        assert!((mean_z2 - 1.0).abs() < 0.15, "mean z² {mean_z2}");
    }
}
