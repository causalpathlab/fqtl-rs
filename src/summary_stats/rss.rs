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
        self.project_rotated(&self.rotate(z), None)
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

    /// V'z: z-scores (variants × traits) rotated into the eigenbasis.
    pub fn rotate(&self, z: &DMatrix<f32>) -> DMatrix<f32> {
        self.v_mat.tr_mul(z)
    }

    /// LD score regression of the rotated z-scores `vt_z` ([`Self::rotate`])
    /// on this block's eigenvalues ([`estimate_ldsc`]).
    pub fn ldsc(&self, vt_z: &DMatrix<f32>) -> LdscFit {
        estimate_ldsc(&self.singular_values_sq(), vt_z)
    }

    /// The projected response `D̃⁻¹ V'z` from rotated z-scores `vt_z`, each
    /// trait's column divided by the square root of its `intercepts` entry
    /// when given (the LDSC rescaling, which commutes with the rotation).
    pub fn project_rotated(&self, vt_z: &DMatrix<f32>, intercepts: Option<&[f32]>) -> DMatrix<f32> {
        DMatrix::from_fn(vt_z.nrows(), vt_z.ncols(), |i, j| {
            let scale = intercepts.map_or(1.0, |c| 1.0 / c[j].sqrt());
            self.d_reg_inv[i] * vt_z[(i, j)] * scale
        })
    }
}

/// Eigenvalues below this fraction of the largest are left out of LD score
/// regression: there a GWAS and its reference panel's LD disagree most, and
/// the `1/λ²` weights would let them dominate.
pub const LDSC_MIN_EIGEN_FRACTION: f64 = 0.01;

/// Per-trait LD score regression of one block ([`estimate_ldsc`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LdscFit {
    /// The inflation `c`, at least 1 (no deflation).
    pub intercepts: Vec<f32>,
    /// `n h²/M`.
    pub slopes: Vec<f32>,
}

impl LdscFit {
    fn null(num_traits: usize) -> Self {
        Self {
            intercepts: vec![1.0; num_traits],
            slopes: vec![0.0; num_traits],
        }
    }

    /// Per-trait h² within [0, 1] of `num_variants` variants from a GWAS of
    /// `n` samples: `slope · M / n`.
    pub fn h2(&self, num_variants: usize, n: f32) -> Vec<f32> {
        let m = num_variants as f32;
        (self.slopes.iter())
            .map(|&s| (s * m / n).clamp(0.0, 1.0))
            .collect()
    }

    /// The fit of the z-scores once each trait is rescaled by
    /// `1/√intercept`: no inflation left, and the slopes divided by it.
    pub fn rescaled(&self) -> Self {
        Self {
            intercepts: vec![1.0; self.intercepts.len()],
            slopes: (self.slopes.iter().zip(&self.intercepts))
                .map(|(&s, &c)| s / c)
                .collect(),
        }
    }
}

/// LD score regression in the eigenbasis of R, per trait. Under the LDSC
/// model (Bulik-Sullivan et al. 2015) `z ~ N(0, c R + (n h²/M) R²)` for `M`
/// variants, the rotated scores satisfy `E[(V'z)²_k] = c λ_k + (n h²/M) λ_k²`,
/// `λ_k` the eigenvalues of R. Weighted least squares with the null weights
/// `1/λ_k²` is ordinary least squares of `(V'z)²_k / λ_k` on `(1, λ_k)`: the
/// intercept is `c` (at least 1) and the slope `n h²/M`. Eigenvalues below
/// [`LDSC_MIN_EIGEN_FRACTION`] of the largest are left out.
///
/// * `lambda` - the eigenvalues λ_k, length K.
/// * `vt_z` - rotated z-scores V'z, K × traits.
pub fn estimate_ldsc(lambda: &[f32], vt_z: &DMatrix<f32>) -> LdscFit {
    let t = vt_z.ncols();
    let top = lambda.iter().map(|&l| f64::from(l)).fold(0.0, f64::max);
    let used: Vec<(usize, f64)> = (lambda.iter().enumerate())
        .map(|(k, &l)| (k, f64::from(l)))
        .filter(|&(_, l)| l > 0.0 && l >= LDSC_MIN_EIGEN_FRACTION * top)
        .collect();
    let k = used.len() as f64;
    let mean_x = used.iter().map(|&(_, l)| l).sum::<f64>() / k;
    let var_x: f64 = used.iter().map(|&(_, l)| (l - mean_x).powi(2)).sum();
    if used.len() < 2 || var_x <= 1e-12 * mean_x * mean_x {
        return LdscFit::null(t);
    }
    let (intercepts, slopes) = (0..t)
        .map(|tt| {
            let col = vt_z.column(tt);
            let y: Vec<f64> = (used.iter())
                .map(|&(i, l)| f64::from(col[i]).powi(2) / l)
                .collect();
            let mean_y = y.iter().sum::<f64>() / k;
            let cov: f64 = (used.iter().zip(&y))
                .map(|(&(_, l), &yi)| (l - mean_x) * (yi - mean_y))
                .sum();
            let slope = cov / var_x;
            (((mean_y - slope * mean_x) as f32).max(1.0), slope as f32)
        })
        .unzip();
    LdscFit { intercepts, slopes }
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
    /// Rotated z-scores `(V'z)_k ~ N(0, c λ_k + s λ_k²)` for eigenvalues
    /// `lambda`, K × `num_traits`.
    fn ldsc_scores(lambda: &[f32], c: f32, s: f32, num_traits: usize) -> DMatrix<f32> {
        let mut rng = SmallRng::seed_from_u64(42);
        DMatrix::from_fn(lambda.len(), num_traits, |k, _| {
            let (l, v): (f32, f64) = (lambda[k], StandardNormal.sample(&mut rng));
            (c * l + s * l * l).sqrt() * v as f32
        })
    }

    fn eigenvalues() -> Vec<f32> {
        (0..200).map(|i| 0.05 + 10.0 * (i as f32 / 200.0)).collect()
    }

    fn mean(v: &[f32]) -> f32 {
        v.iter().sum::<f32>() / v.len() as f32
    }

    #[test]
    fn ldsc_recovers_the_inflation_and_the_slope() {
        // LDSC in the eigenbasis: Var(V'z)_k = c λ_k + (n h²/M) λ_k²
        let lambda = eigenvalues();
        let (c, s) = (1.5f32, 0.4f32);
        let fit = estimate_ldsc(&lambda, &ldsc_scores(&lambda, c, s, 50));
        let (a, b) = (mean(&fit.intercepts), mean(&fit.slopes));
        assert!((a - c).abs() < 0.1, "intercept {a}");
        assert!((b - s).abs() < 0.05, "slope {b}");
        // rescaled by 1/√c, the slope is divided by c
        let r = fit.rescaled();
        assert!(r.intercepts.iter().all(|&a| a == 1.0));
        assert!((r.slopes[0] - fit.slopes[0] / fit.intercepts[0]).abs() < 1e-6);
    }

    #[test]
    fn ldsc_finds_no_inflation_or_signal_under_the_null() {
        // null z ~ N(0, R): Var(V'z)_k = λ_k, no constant term
        let lambda = eigenvalues();
        let fit = estimate_ldsc(&lambda, &ldsc_scores(&lambda, 1.0, 0.0, 50));
        assert!(fit.intercepts.iter().all(|&a| a >= 1.0), "clamped at 1");
        let (a, b) = (mean(&fit.intercepts), mean(&fit.slopes));
        assert!(a < 1.1, "intercept {a}");
        assert!(b.abs() < 0.03, "slope {b}");
    }

    #[test]
    fn ld_mismatch_in_tiny_components_does_not_look_like_inflation() {
        // null scores, plus 20 components of eigenvalue 1e-3 λ_max whose
        // scores stay at 1 (the GWAS LD departs from the panel's there)
        let mut lambda = eigenvalues();
        let null = ldsc_scores(&lambda, 1.0, 0.0, 50);
        lambda.extend([0.01f32; 20]);
        let y = DMatrix::from_fn(220, 50, |k, t| if k < 200 { null[(k, t)] } else { 1.0 });
        let fit = estimate_ldsc(&lambda, &y);
        let (a, b) = (mean(&fit.intercepts), mean(&fit.slopes));
        assert!(a < 1.15, "intercept {a}");
        assert!(b.abs() < 0.05, "slope {b}");
    }

    #[test]
    fn inflated_null_zscores_are_rescaled() {
        // correlated genotypes: each column sums 5 neighbours
        let (n, p, t) = (500, 120, 40);
        let raw = random_matrix(n, p + 4, 3);
        let mut x = DMatrix::from_fn(n, p, |i, j| (0..5).map(|d| raw[(i, j + d)]).sum::<f32>());
        for mut c in x.column_iter_mut() {
            let (m, sd) = (c.mean(), c.variance().sqrt());
            c.apply(|v| *v = (*v - m) / sd);
        }
        let svd = RssSvd::from_genotypes(&x, p, 0.0).unwrap();
        // null z = √c X'e / √n ~ N(0, c R), inflation c = 1.5
        let e = random_matrix(n, t, 4);
        let z = x.tr_mul(&e) * (1.5f32 / n as f32).sqrt();
        let vt_z = svd.rotate(&z);
        let fit = svd.ldsc(&vt_z);
        let c = mean(&fit.intercepts);
        assert!((c - 1.5).abs() < 0.15, "intercept {c}");
        // the rescaled projection is the projection of z / √c
        let scaled = DMatrix::from_fn(p, t, |i, j| z[(i, j)] / fit.intercepts[j].sqrt());
        let want = svd.project_zscores(&scaled);
        let got = svd.project_rotated(&vt_z, Some(&fit.intercepts));
        assert!((got - want).abs().max() < 1e-4);
        let mean_z2 = scaled.iter().map(|v| v * v).sum::<f32>() / scaled.len() as f32;
        assert!(
            (mean_z2 - 1.0).abs() < 0.15,
            "mean z² after rescaling {mean_z2}"
        );
    }
}
