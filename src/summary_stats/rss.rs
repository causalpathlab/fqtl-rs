//! Nalgebra-only RSS eigenspace projection for summary-statistics fine-mapping.
//!
//! The one implementation of the RSS eigendecomposition, shared by the IBSS
//! and MCMC fitters, using `crate::linalg::traits::RandomizedAlgs::rsvd`
//! for the randomized SVD.
//!
//! # Model
//!
//! Starting from the RSS likelihood (Zhu & Stephens, 2017):
//! ```text
//! z ~ N(R β, R)    where R = X'X / n
//! ```
//!
//! We avoid forming R explicitly via SVD of X/√n = U D V',
//! giving R = V D² V'. In the K-dimensional eigenspace:
//! ```text
//! ỹ = D̃⁻¹ V' z     (K × T response)
//! X̃ = D̃ V'           (K × p design)
//! ```
//! where D̃ = √(D² + λ) are the regularized singular values.
//! This gives a standard fixed-variance Gaussian regression in K-space.

use crate::linalg::dmatrix::{subset_columns, subset_rows};
use crate::linalg::traits::RandomizedAlgs;
use anyhow::Result;
use nalgebra::{DMatrix, DVector};
use rustc_hash::FxHashMap;
use std::borrow::Cow;

/// The λ-independent half of the RSS eigendecomposition: `D` and `V`.
///
/// The randomized SVD is the expensive step; λ enters only afterwards, through
/// `D̃ = √(D² + λ)`. Holding the decomposition separately lets one λ-independent
/// pass be reused by anything that has to choose λ from the data before a ridge
/// can be applied.
#[derive(Debug, Clone, PartialEq)]
pub struct RssEigenBasis {
    /// Singular values D of X/√n, length K. D² are the eigenvalues of R.
    singular_values: DVector<f32>,
    /// V, shape (p, K)
    v_mat: DMatrix<f32>,
}

impl RssEigenBasis {
    /// Randomized SVD of a standardized genotype matrix.
    ///
    /// # Arguments
    /// * `x` - Standardized genotype matrix, shape (n, p). Columns should be
    ///   mean-centered and unit-variance.
    /// * `max_rank` - Maximum rank for randomized SVD.
    pub fn from_genotypes(x: &DMatrix<f32>, max_rank: usize) -> Result<Self> {
        let n = x.nrows();
        let scale = 1.0 / (n as f32).sqrt();
        let x_scaled = x * scale;

        let (_u, d, v) = x_scaled.rsvd(max_rank)?;

        Ok(Self {
            singular_values: d,
            v_mat: v,
        })
    }

    /// A basis from its parts: `D` (length K) and `V` (p × K).
    pub fn from_parts(singular_values: DVector<f32>, v_mat: DMatrix<f32>) -> Result<Self> {
        anyhow::ensure!(
            v_mat.ncols() == singular_values.len(),
            "LD basis: V has {} columns but {} singular values",
            v_mat.ncols(),
            singular_values.len()
        );
        Ok(Self {
            singular_values,
            v_mat,
        })
    }

    /// `D`, length K.
    pub fn singular_values(&self) -> &DVector<f32> {
        &self.singular_values
    }

    /// `V`, p × K.
    pub fn v(&self) -> &DMatrix<f32> {
        &self.v_mat
    }

    /// Apply a ridge λ, consuming the basis.
    pub fn into_svd(self, lambda: f64) -> RssSvd {
        let k = self.singular_values.len();
        let lambda_f = lambda as f32;
        let d = &self.singular_values;
        let d_reg: DVector<f32> = DVector::from_fn(k, |i, _| (d[i] * d[i] + lambda_f).sqrt());
        let d_reg_inv: DVector<f32> = DVector::from_fn(k, |i, _| 1.0 / d_reg[i]);

        // X̃ = D̃ V' → (K, p), reading V transposed without allocating V'
        let x_tilde = DMatrix::from_fn(k, self.v_mat.nrows(), |i, j| d_reg[i] * self.v_mat[(j, i)]);

        RssSvd {
            x_tilde,
            d_reg_inv,
            singular_values: self.singular_values,
            v_mat: self.v_mat,
        }
    }
}

/// Precomputed SVD of the reference genotype matrix for RSS likelihood (nalgebra).
pub struct RssSvd {
    /// X̃ = D̃ V', shape (K, p)
    x_tilde: DMatrix<f32>,
    /// 1/D̃, length K
    d_reg_inv: DVector<f32>,
    /// Original singular values D, length K
    singular_values: DVector<f32>,
    /// V, shape (p, K)
    v_mat: DMatrix<f32>,
}

impl RssSvd {
    /// Compute the SVD of a standardized genotype matrix and apply the ridge λ.
    ///
    /// Equivalent to [`RssEigenBasis::from_genotypes`] followed by
    /// [`RssEigenBasis::into_svd`]; use those directly to sweep λ without
    /// repeating the decomposition.
    ///
    /// # Arguments
    /// * `x` - Standardized genotype matrix, shape (n, p). Columns should be
    ///   mean-centered and unit-variance.
    /// * `max_rank` - Maximum rank for randomized SVD.
    /// * `lambda` - Regularization: D̃ = √(D² + λ).
    pub fn from_genotypes(x: &DMatrix<f32>, max_rank: usize, lambda: f64) -> Result<Self> {
        Ok(RssEigenBasis::from_genotypes(x, max_rank)?.into_svd(lambda))
    }

    /// [`RssEigenBasis::into_svd`] of a cached `basis` of `x`, if given, else
    /// [`RssSvd::from_genotypes`].
    pub fn from_basis_or_genotypes(
        basis: Option<RssEigenBasis>,
        x: &DMatrix<f32>,
        max_rank: usize,
        lambda: f64,
    ) -> Result<Self> {
        match basis {
            Some(basis) => Ok(basis.into_svd(lambda)),
            None => Self::from_genotypes(x, max_rank, lambda),
        }
    }

    /// Project z-scores into the eigenspace: ỹ = D̃⁻¹ V' z.
    ///
    /// # Arguments
    /// * `z` - Z-score matrix, shape (p, T).
    ///
    /// # Returns
    /// Projected z-scores ỹ, shape (K, T).
    pub fn project_zscores(&self, z: &DMatrix<f32>) -> DMatrix<f32> {
        let k = self.effective_rank();
        let vt_z = self.v_mat.tr_mul(z); // (K, T)
        DMatrix::from_fn(k, z.ncols(), |i, j| self.d_reg_inv[i] * vt_z[(i, j)])
    }

    pub fn x_design(&self) -> &DMatrix<f32> {
        &self.x_tilde
    }

    pub fn singular_values(&self) -> &DVector<f32> {
        &self.singular_values
    }

    pub fn singular_values_sq(&self) -> Vec<f32> {
        self.singular_values.iter().map(|&d| d * d).collect()
    }

    pub fn v_mat(&self) -> &DMatrix<f32> {
        &self.v_mat
    }

    pub fn effective_rank(&self) -> usize {
        self.singular_values.len()
    }

    /// LD score regression in the eigenbasis of R, per trait. Under the
    /// LDSC model (Bulik-Sullivan et al. 2015) `z ~ N(0, c R + (n h²/M) R²)`
    /// for `M` variants, the projected scores satisfy
    /// `E[(V'z)²_k] = c λ_k + (n h²/M) λ_k²`, `λ_k = d²_k` the eigenvalues of
    /// R. Weighted least squares of `(V'z)²_k` on `(λ_k, λ_k²)`, with no
    /// constant, gives the inflation `c` (at least 1: no deflation) and
    /// `n h²/M` (the slope), with weights `1/λ_k²` from the null variance
    /// `2 c² λ_k²`. Components below 1% of the largest eigenvalue are left
    /// out: there a GWAS and its reference panel's LD disagree most, and
    /// the weights would let them dominate.
    ///
    /// * `d_sq` - the eigenvalues λ_k, length K.
    /// * `y_raw` - projected z-scores V'z, as `y_raw[k][t]`.
    ///
    /// Returns `(intercepts, slopes)`, each of length `num_traits`.
    pub fn estimate_ldsc_intercept(
        d_sq: &[f32],
        y_raw: &[Vec<f32>],
        num_traits: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let null = (vec![1.0; num_traits], vec![0.0; num_traits]);
        if d_sq.len() < 2 || num_traits == 0 {
            return null;
        }
        // weighted normal equations of y = c λ + s λ², in f64
        let floor = 0.01 * d_sq.iter().map(|&l| f64::from(l)).fold(0.0, f64::max);
        let used: Vec<(usize, f64)> = (d_sq.iter().enumerate())
            .map(|(k, &l)| (k, f64::from(l)))
            .filter(|&(_, l)| l >= floor && l > 0.0)
            .collect();
        if used.len() < 2 {
            return null;
        }
        let weight = |l: f64| 1.0 / (l * l);
        let (mut a11, mut a12, mut a22) = (0.0f64, 0.0f64, 0.0f64);
        for &(_, l) in &used {
            let w = weight(l);
            a11 += w * l * l;
            a12 += w * l * l * l;
            a22 += w * l * l * l * l;
        }
        let det = a11 * a22 - a12 * a12;
        if det <= 1e-12 * a11 * a22 {
            return null;
        }
        (0..num_traits)
            .map(|tt| {
                let (mut b1, mut b2) = (0.0f64, 0.0f64);
                for &(k, l) in &used {
                    let y2 = f64::from(y_raw[k][tt]).powi(2);
                    let w = weight(l);
                    b1 += w * l * y2;
                    b2 += w * l * l * y2;
                }
                let c = (a22 * b1 - a12 * b2) / det;
                let s = (a11 * b2 - a12 * b1) / det;
                ((c as f32).max(1.0), s as f32)
            })
            .unzip()
    }

    /// Per-trait LDSC h² of z-scores `z` (variants × traits) from a GWAS of
    /// `n` samples in this block, within [0, 1]: `slope · M / n` with `M` the
    /// block's variants (see [`Self::estimate_ldsc_intercept`]). Zeros if the
    /// rank is 2 or less.
    pub fn block_h2(&self, z: &DMatrix<f32>, n: f32) -> Vec<f32> {
        let t = z.ncols();
        let kk = self.effective_rank();
        if kk <= 2 {
            return vec![0.0; t];
        }
        let vt_z = self.v_mat().tr_mul(z); // (K, T)
        let d_sq = self.singular_values_sq();
        let y_raw: Vec<Vec<f32>> = (0..kk)
            .map(|ki| (0..t).map(|tt| vt_z[(ki, tt)]).collect())
            .collect();
        let (_intercepts, slopes) = Self::estimate_ldsc_intercept(&d_sq, &y_raw, t);
        let m = z.nrows() as f32;
        slopes
            .iter()
            .map(|&s| (s * m / n).clamp(0.0, 1.0))
            .collect()
    }

    /// Project z-scores into the eigenspace (see [`Self::project_zscores`]),
    /// first rescaling them by the per-trait LDSC intercept when `ldsc` is set.
    /// Traits whose intercept or slope departs from the null are logged.
    pub fn project_zscores_ldsc(&self, z: &DMatrix<f32>, ldsc: bool) -> DMatrix<f32> {
        if !ldsc {
            return self.project_zscores(z);
        }
        let mut z = z.clone();
        let (intercepts, slopes) = self.ldsc_correct_zscores_inplace(&mut z);
        for (tt, (a, h)) in intercepts.iter().zip(&slopes).enumerate() {
            if *a > 1.01 || h.abs() > 0.01 {
                log::info!("    LDSC trait {tt}: intercept={a:.3}, slope(h)={h:.4}");
            }
        }
        self.project_zscores(&z)
    }

    /// Compute LDSC intercept and rescale z-scores in-place if inflated.
    ///
    /// Returns (intercepts, slopes). Modifies `z_block` directly when correction is needed.
    pub fn ldsc_correct_zscores_inplace(&self, z_block: &mut DMatrix<f32>) -> (Vec<f32>, Vec<f32>) {
        let kk = self.effective_rank();
        let t = z_block.ncols();

        if kk <= 2 {
            return (vec![1.0; t], vec![0.0; t]);
        }

        let vt_z = self.v_mat.tr_mul(&*z_block); // (K, T)
        let d_sq = self.singular_values_sq();

        let y_raw: Vec<Vec<f32>> = (0..kk)
            .map(|ki| (0..t).map(|tt| vt_z[(ki, tt)]).collect())
            .collect();

        let (intercepts, slopes) = Self::estimate_ldsc_intercept(&d_sq, &y_raw, t);

        let any_inflated = intercepts.iter().any(|&a| a > 1.0 + 1e-6);
        if any_inflated {
            for (tt, &intercept) in intercepts.iter().enumerate() {
                let scale = 1.0 / intercept.sqrt();
                z_block.column_mut(tt).scale_mut(scale);
            }
        }

        (intercepts, slopes)
    }
}

/// Traits of a block that observe the same variants.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservedGroup {
    /// Observed variants (rows of the block's z-scores).
    pub rows: Vec<usize>,
    /// The traits (columns) observing exactly those variants.
    pub cols: Vec<usize>,
}

impl ObservedGroup {
    /// Genotypes `x` (n × variants) at the observed variants, and z-scores
    /// (variants × traits) at the observed variants and the group's traits.
    /// `x` is borrowed when every variant is observed.
    pub fn subset<'a>(
        &self,
        x: &'a DMatrix<f32>,
        z: &DMatrix<f32>,
    ) -> Result<(Cow<'a, DMatrix<f32>>, DMatrix<f32>)> {
        let x = if self.rows.len() == x.ncols() {
            Cow::Borrowed(x)
        } else {
            Cow::Owned(subset_columns(x, self.rows.iter().copied())?)
        };
        let z = subset_rows(
            &subset_columns(z, self.cols.iter().copied())?,
            self.rows.iter().copied(),
        )?;
        Ok((x, z))
    }
}

/// [`observed_groups`] with at least two observed variants; the others are
/// logged and left out.
pub fn fittable_groups(z: &DMatrix<f32>) -> Vec<ObservedGroup> {
    let (fit, skip): (Vec<_>, Vec<_>) = observed_groups(z)
        .into_iter()
        .partition(|g| g.rows.len() >= 2);
    for g in skip {
        log::debug!("traits {:?}: fewer than 2 z-scores in the block", g.cols);
    }
    fit
}

/// Group the columns of `z` (NaN = missing) by the rows they observe, in
/// order of each group's first column: the traits of a block's z-scores
/// (variants × traits), or of phenotypes (individuals × traits).
pub fn observed_groups<T: num_traits::Float + nalgebra::Scalar>(
    z: &DMatrix<T>,
) -> Vec<ObservedGroup> {
    let mut groups: Vec<ObservedGroup> = Vec::new();
    let mut index: FxHashMap<Vec<usize>, usize> = FxHashMap::default();
    for (t, col) in z.column_iter().enumerate() {
        let rows: Vec<usize> = (0..col.len()).filter(|&j| !col[j].is_nan()).collect();
        match index.get(&rows) {
            Some(&g) => groups[g].cols.push(t),
            None => {
                index.insert(rows.clone(), groups.len());
                groups.push(ObservedGroup {
                    rows,
                    cols: vec![t],
                });
            }
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};

    fn random_matrix(n: usize, p: usize, seed: u64) -> DMatrix<f32> {
        let mut rng = SmallRng::seed_from_u64(seed);
        DMatrix::from_fn(n, p, |_, _| {
            let v: f64 = StandardNormal.sample(&mut rng);
            v as f32
        })
    }

    #[test]
    fn traits_are_grouped_by_their_missing_variants() {
        let nan = f32::NAN;
        #[rustfmt::skip]
        let z = DMatrix::from_row_slice(4, 4, &[
            1.0, 1.0, 1.0, nan,
            1.0, nan, 1.0, nan,
            1.0, 1.0, 1.0, nan,
            1.0, nan, 1.0, nan,
        ]);
        let groups = observed_groups(&z);
        assert_eq!(groups.len(), 3);
        assert_eq!(
            (groups[0].rows.clone(), groups[0].cols.clone()),
            (vec![0, 1, 2, 3], vec![0, 2])
        );
        assert_eq!(
            (groups[1].rows.clone(), groups[1].cols.clone()),
            (vec![0, 2], vec![1])
        );
        assert_eq!(
            (groups[2].rows.clone(), groups[2].cols.clone()),
            (vec![], vec![3])
        );
    }

    #[test]
    fn test_rss_svd_shapes() {
        let n = 100;
        let p = 50;
        let t = 3;
        let max_rank = 20;
        let lambda = 0.1;

        let x = random_matrix(n, p, 42);
        let z = random_matrix(p, t, 43);

        let svd = RssSvd::from_genotypes(&x, max_rank, lambda).unwrap();

        assert_eq!(svd.effective_rank(), max_rank);
        assert_eq!(svd.x_design().nrows(), max_rank);
        assert_eq!(svd.x_design().ncols(), p);
        assert_eq!(svd.singular_values().len(), max_rank);

        let y_tilde = svd.project_zscores(&z);
        assert_eq!(y_tilde.nrows(), max_rank);
        assert_eq!(y_tilde.ncols(), t);
    }

    #[test]
    fn test_rss_regression_recovers_signal() {
        // Simulate: y = X*beta + noise, compute z = X'y/sqrt(n)
        let n = 200;
        let p = 30;
        let causal = 10;
        let beta_true = 2.0f32;

        let mut rng = SmallRng::seed_from_u64(42);
        let x = DMatrix::from_fn(n, p, |_, _| {
            let v: f64 = StandardNormal.sample(&mut rng);
            v as f32
        });
        let noise = DVector::from_fn(n, |_, _| {
            let v: f64 = StandardNormal.sample(&mut rng);
            v as f32
        });
        let y = x.column(causal) * beta_true + &noise;

        // Compute z-scores: z_j = x_j'y / sqrt(n)
        let n_sqrt = (n as f32).sqrt();
        let z = DMatrix::from_fn(p, 1, |j, _| x.column(j).dot(&y) / n_sqrt);

        let svd = RssSvd::from_genotypes(&x, n, 0.1).unwrap();
        let y_tilde = svd.project_zscores(&z);

        // The projected z-scores at the causal SNP direction should be large
        let x_tilde = svd.x_design();
        // Simple check: x_tilde * e_causal should correlate with y_tilde
        let pred = DVector::from_fn(x_tilde.nrows(), |i, _| x_tilde[(i, causal)]);
        let corr = pred.dot(&y_tilde.column(0)) / (pred.norm() * y_tilde.column(0).norm());
        assert!(
            corr.abs() > 0.3,
            "correlation with causal direction should be substantial, got {}",
            corr
        );
    }

    #[test]
    fn test_regularization_raises_smallest_singular_value() {
        let x = random_matrix(50, 100, 7);
        let k = 30;
        let small = RssSvd::from_genotypes(&x, k, 1e-6).unwrap();
        let large = RssSvd::from_genotypes(&x, k, 0.1 / k as f64).unwrap();
        // D̃ = 1 / d_reg_inv; a larger λ gives a larger smallest D̃
        let last = k - 1;
        assert!(1.0 / large.d_reg_inv[last] >= 1.0 / small.d_reg_inv[last]);
    }

    /// Projected z-scores `(V'z)_k ~ N(0, c λ_k + s λ_k²)` for eigenvalues
    /// `lambda`, `num_traits` draws each.
    fn ldsc_scores(lambda: &[f32], c: f32, s: f32, num_traits: usize) -> Vec<Vec<f32>> {
        let mut rng = SmallRng::seed_from_u64(42);
        (lambda.iter())
            .map(|&l| {
                let sd = (c * l + s * l * l).sqrt();
                (0..num_traits)
                    .map(|_| {
                        let v: f64 = StandardNormal.sample(&mut rng);
                        sd * v as f32
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn ldsc_recovers_the_inflation_and_the_slope() {
        // LDSC in the eigenbasis: Var(V'z)_k = c λ_k + (n h²/M) λ_k²
        let lambda: Vec<f32> = (0..200).map(|i| 0.05 + 10.0 * (i as f32 / 200.0)).collect();
        let (c, s) = (1.5f32, 0.4f32);
        let (intercepts, slopes) =
            RssSvd::estimate_ldsc_intercept(&lambda, &ldsc_scores(&lambda, c, s, 50), 50);
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
        assert!(
            (mean(&intercepts) - c).abs() < 0.1,
            "intercept {}",
            mean(&intercepts)
        );
        assert!((mean(&slopes) - s).abs() < 0.05, "slope {}", mean(&slopes));
    }

    #[test]
    fn inflated_null_zscores_are_rescaled() {
        // correlated genotypes: each column mixes its neighbours
        let (n, p, t) = (500, 120, 40);
        let raw = random_matrix(n, p + 4, 3);
        let mut x = DMatrix::from_fn(n, p, |i, j| {
            (0..5).map(|d| raw[(i, j + d % 5)]).sum::<f32>()
        });
        for mut c in x.column_iter_mut() {
            let (m, sd) = (c.mean(), c.variance().sqrt());
            c.apply(|v| *v = (*v - m) / sd);
        }
        let svd = RssSvd::from_genotypes(&x, p, 0.0).unwrap();
        // null z = √c X'e / √n ~ N(0, c R), inflation c = 1.5
        let e = random_matrix(n, t, 4);
        let mut z = x.tr_mul(&e) * (1.5f32 / n as f32).sqrt();
        let (intercepts, _) = svd.ldsc_correct_zscores_inplace(&mut z);
        let mean_c = intercepts.iter().sum::<f32>() / t as f32;
        assert!((mean_c - 1.5).abs() < 0.15, "intercept {mean_c}");
        let mean_z2 = z.iter().map(|v| v * v).sum::<f32>() / z.len() as f32;
        assert!(
            (mean_z2 - 1.0).abs() < 0.15,
            "mean z² after rescaling {mean_z2}"
        );
    }

    #[test]
    fn ld_mismatch_in_tiny_components_does_not_look_like_inflation() {
        // null scores, plus 20 components of eigenvalue 1e-3 λ_max whose
        // scores stay at 1 (the GWAS LD departs from the panel's there)
        let mut lambda: Vec<f32> = (0..200).map(|i| 0.05 + 10.0 * (i as f32 / 200.0)).collect();
        let mut y = ldsc_scores(&lambda, 1.0, 0.0, 50);
        lambda.extend([0.01f32; 20]);
        y.extend((0..20).map(|_| vec![1.0f32; 50]));
        let (intercepts, slopes) = RssSvd::estimate_ldsc_intercept(&lambda, &y, 50);
        let mean_a = intercepts.iter().sum::<f32>() / 50.0;
        let mean_s = slopes.iter().sum::<f32>() / 50.0;
        assert!(mean_a < 1.15, "intercept {mean_a}");
        assert!(mean_s.abs() < 0.05, "slope {mean_s}");
    }

    #[test]
    fn ldsc_finds_no_inflation_or_signal_under_the_null() {
        // null z ~ N(0, R): Var(V'z)_k = λ_k, no constant term
        let lambda: Vec<f32> = (0..200).map(|i| 0.05 + 10.0 * (i as f32 / 200.0)).collect();
        let (intercepts, slopes) =
            RssSvd::estimate_ldsc_intercept(&lambda, &ldsc_scores(&lambda, 1.0, 0.0, 50), 50);
        assert!(intercepts.iter().all(|&a| a >= 1.0), "clamped at 1");
        let mean_a = intercepts.iter().sum::<f32>() / 50.0;
        let mean_s = slopes.iter().sum::<f32>() / 50.0;
        assert!(mean_a < 1.1, "intercept {mean_a}");
        assert!(mean_s.abs() < 0.03, "slope {mean_s}");
    }
}
