//! Cross-fitted expected outcome `E[Y | X]`, which the contrasts adjust for, by
//! kernel ridge regression on random Fourier features.
//!
//! The features depend on `X` only, so one [`Features`] serves every fit on
//! the same inputs, such as several traits' expected outcomes. A [`KernelRidge`] holds each fold's
//! eigen-decomposed Gram matrix on the samples it is fitted to; the ridge
//! penalty is chosen per fold by generalized cross-validation (GCV) from the
//! eigenvalues. Sample `i` is predicted by the fit on the folds without it.
//! Feature rows are computed in blocks when used, so a fit holds
//! O(BLOCK D + K D^2) values, never n D.

use super::logistic::Folds;
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;

/// Random Fourier features per fit.
pub const NUM_FEATURES: usize = 300;
/// Ridge penalties tried, per training sample (`lambda = tau * n_train`).
const TAUS: [f64; 7] = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0];
/// Samples used for the median-distance bandwidth.
const BANDWIDTH_SAMPLES: usize = 512;
/// Rows of features computed at a time.
const BLOCK: usize = 256;

/// Random Fourier features of a Gaussian kernel on inputs already on a
/// common scale, with the median pairwise distance as bandwidth.
pub struct Features {
    /// Inputs (n × d).
    z: DMatrix<f64>,
    /// Frequencies (d × D) and phases (D); D = 0 when there are no inputs.
    omega: DMatrix<f64>,
    phase: DVector<f64>,
}

impl Features {
    pub fn new(z: DMatrix<f64>, seed: u64) -> Self {
        let (n, d) = z.shape();
        let dim = if d == 0 || n == 0 { 0 } else { NUM_FEATURES };
        let bandwidth = median_distance(&z);
        let mut rng = StdRng::seed_from_u64(seed);
        let omega = DMatrix::from_fn(d, dim, |_, _| {
            let v: f64 = StandardNormal.sample(&mut rng);
            v / bandwidth
        });
        let phase = DVector::from_fn(dim, |_, _| rng.random::<f64>() * std::f64::consts::TAU);
        Self { z, omega, phase }
    }

    /// The inputs.
    #[cfg(test)]
    pub(crate) fn inputs(&self) -> &DMatrix<f64> {
        &self.z
    }

    fn dim(&self) -> usize {
        self.omega.ncols()
    }

    /// The features of samples `rows`, one row each.
    fn rows(&self, rows: &[usize]) -> DMatrix<f64> {
        let mut phi = self.z.select_rows(rows.iter()) * &self.omega;
        let scale = (2.0 / NUM_FEATURES as f64).sqrt();
        for (mut col, b) in phi.column_iter_mut().zip(self.phase.iter()) {
            col.iter_mut().for_each(|v| *v = scale * (*v + b).cos());
        }
        phi
    }
}

/// Median Euclidean distance between pairs of rows of `z`, on at most
/// [`BANDWIDTH_SAMPLES`] evenly spaced rows; 1 if it is not positive.
fn median_distance(z: &DMatrix<f64>) -> f64 {
    let n = z.nrows();
    let rows: Vec<usize> = (0..n)
        .step_by(n.div_ceil(BANDWIDTH_SAMPLES).max(1))
        .collect();
    let mut dist = Vec::with_capacity(rows.len() * rows.len().saturating_sub(1) / 2);
    for (a, &i) in rows.iter().enumerate() {
        for &j in &rows[a + 1..] {
            let ss: f64 = (0..z.ncols())
                .map(|k| (z[(i, k)] - z[(j, k)]).powi(2))
                .sum();
            dist.push(ss.sqrt());
        }
    }
    if dist.is_empty() {
        return 1.0;
    }
    let mid = dist.len() / 2;
    let (_, &mut median, _) = dist.select_nth_unstable_by(mid, f64::total_cmp);
    if median > 0.0 {
        median
    } else {
        1.0
    }
}

/// One fold's centered Gram matrix on its training samples, eigen-decomposed.
struct FoldFit<'a> {
    /// The fold's held-out samples that are fitted (ascending): the training
    /// samples of the other folds.
    held: Vec<usize>,
    /// Every held-out sample: the ones the fold predicts.
    test: &'a [usize],
    /// Training samples.
    m: usize,
    /// Training mean of the features.
    mean: DVector<f64>,
    vecs: DMatrix<f64>,
    vals: DVector<f64>,
}

/// One fold's fitted held-out samples, with their Gram, feature sums and
/// (given an outcome) outcome sums.
struct FoldPart {
    held: Vec<usize>,
    gram: DMatrix<f64>,
    sum: DVector<f64>,
    sums: Option<OutcomeSums>,
}

/// One fold's sums over its fitted held-out samples: `Phi' (y - shift)`,
/// `sum (y - shift)` and `sum (y - shift)^2`.
struct OutcomeSums {
    c: DVector<f64>,
    sy: f64,
    syy: f64,
}

/// Cross-fitted kernel ridge regressions on `rows`, ready to predict any `Y`.
pub struct KernelRidge<'a> {
    features: &'a Features,
    folds: Vec<FoldFit<'a>>,
}

impl<'a> KernelRidge<'a> {
    /// Fits on the samples `rows` (ascending): fold `k` trains on its
    /// training samples among `rows` and predicts every sample of its
    /// held-out fold, in `rows` or not.
    pub fn new(features: &'a Features, rows: &[usize], folds: &'a Folds) -> Self {
        Self::build(features, rows, folds, None).0
    }

    /// [`KernelRidge::new`] then [`KernelRidge::predict`] of `y`, in one pass
    /// over the features.
    pub fn fit_predict(
        features: &'a Features,
        rows: &[usize],
        folds: &'a Folds,
        y: &[f64],
    ) -> Option<Vec<f64>> {
        let shift = mean_at(y, rows);
        let (fit, sums) = Self::build(features, rows, folds, Some((y, shift)));
        fit.predict_from(sums, shift)
    }

    /// Out-of-fold predictions of `y` (n values, read at the fitted rows only)
    /// for every sample; `None` when some fold has no training sample.
    pub fn predict(&self, y: &[f64]) -> Option<Vec<f64>> {
        let held: Vec<usize> = self
            .folds
            .iter()
            .flat_map(|f| f.held.iter().copied())
            .collect();
        let shift = mean_at(y, &held);
        let sums = self
            .folds
            .par_iter()
            .map(|f| {
                let mut s = OutcomeSums::zeros(self.features.dim());
                for chunk in f.held.chunks(BLOCK) {
                    s.add(&self.features.rows(chunk), chunk, y, shift);
                }
                s
            })
            .collect();
        self.predict_from(sums, shift)
    }

    /// The fit and, with `(y, shift)`, each fold's outcome sums, from one
    /// pass over the fitted samples' features (no sums without `y`).
    fn build(
        features: &'a Features,
        rows: &[usize],
        folds: &'a Folds,
        y: Option<(&[f64], f64)>,
    ) -> (Self, Vec<OutcomeSums>) {
        let d = features.dim();
        let mut fitted = vec![false; features.z.nrows()];
        rows.iter().for_each(|&i| fitted[i] = true);
        // per fold, over its fitted held-out samples: Gram, feature sums and
        // outcome sums; a fold's training part is the total minus its own
        let parts: Vec<FoldPart> = folds
            .test
            .par_iter()
            .map(|test| {
                let held: Vec<usize> = test.iter().copied().filter(|&i| fitted[i]).collect();
                let mut gram = DMatrix::zeros(d, d);
                let mut sum = DVector::zeros(d);
                let mut sums = y.map(|_| OutcomeSums::zeros(d));
                for chunk in held.chunks(BLOCK) {
                    let phi = features.rows(chunk);
                    gram.gemm_tr(1.0, &phi, &phi, 1.0);
                    sum += phi.row_sum().transpose();
                    if let (Some(s), Some((y, shift))) = (sums.as_mut(), y) {
                        s.add(&phi, chunk, y, shift);
                    }
                }
                FoldPart {
                    held,
                    gram,
                    sum,
                    sums,
                }
            })
            .collect();
        let mut gram = DMatrix::zeros(d, d);
        let mut sum = DVector::zeros(d);
        for part in &parts {
            gram += &part.gram;
            sum += &part.sum;
        }
        let (fits, sums): (Vec<FoldFit>, Vec<Option<OutcomeSums>>) = parts
            .into_par_iter()
            .zip(&folds.test)
            .map(|(part, test)| {
                let FoldPart {
                    held,
                    gram: mut gc,
                    sum: s,
                    sums,
                } = part;
                let m = rows.len() - held.len();
                let mean = (&sum - s) / m.max(1) as f64;
                // training Gram, centered: total - own - m mean mean'
                gc.neg_mut();
                gc += &gram;
                gc.ger(-(m as f64), &mean, &mean, 1.0);
                let (vecs, vals) = if d == 0 {
                    (DMatrix::zeros(0, 0), DVector::zeros(0))
                } else {
                    let eig = SymmetricEigen::new(gc);
                    (eig.eigenvectors, eig.eigenvalues.map(|v| v.max(0.0)))
                };
                let fit = FoldFit {
                    held,
                    test,
                    m,
                    mean,
                    vecs,
                    vals,
                };
                (fit, sums)
            })
            .unzip();
        let fit = Self {
            features,
            folds: fits,
        };
        (fit, sums.into_iter().flatten().collect())
    }

    /// Predictions for every sample from each fold's outcome sums (shifted by
    /// `shift`, against cancellation).
    fn predict_from(&self, sums: Vec<OutcomeSums>, shift: f64) -> Option<Vec<f64>> {
        if self.folds.iter().any(|f| f.m == 0) {
            return None;
        }
        let mut out = vec![f64::NAN; self.features.z.nrows()];
        let fits: Vec<(&[usize], DVector<f64>)> = self
            .projections(sums, shift)
            .into_par_iter()
            .zip(&self.folds)
            .map(|(proj, fold)| {
                let proj = proj.expect("training samples");
                let lambda = TAUS
                    .iter()
                    .map(|tau| tau * fold.m as f64)
                    .min_by(|&a, &b| proj.gcv(fold, a).total_cmp(&proj.gcv(fold, b)))
                    .expect("penalties");
                let coef = proj.coef(fold, lambda);
                let offset = proj.ybar - fold.mean.dot(&coef);
                let mut fit = DVector::zeros(fold.test.len());
                for (chunk, part) in fold
                    .test
                    .chunks(BLOCK)
                    .zip(fit.as_mut_slice().chunks_mut(BLOCK))
                {
                    let f = self.features.rows(chunk) * &coef;
                    part.iter_mut()
                        .zip(f.iter())
                        .for_each(|(o, v)| *o = offset + v);
                }
                (fold.test, fit)
            })
            .collect();
        for (test, fit) in fits {
            for (&i, &v) in test.iter().zip(fit.iter()) {
                out[i] = v;
            }
        }
        Some(out)
    }

    /// Each fold's centered training outcome projected on the eigenvectors of
    /// its Gram, from the folds' outcome sums; `None` for a fold with no
    /// training sample.
    fn projections(&self, sums: Vec<OutcomeSums>, shift: f64) -> Vec<Option<Projection>> {
        let mut all = OutcomeSums::zeros(self.features.dim());
        for s in &sums {
            all.c += &s.c;
            all.sy += s.sy;
            all.syy += s.syy;
        }
        self.folds
            .iter()
            .zip(sums)
            .map(|(fold, s)| {
                if fold.m == 0 {
                    return None;
                }
                let m = fold.m as f64;
                let mean = (all.sy - s.sy) / m;
                // sum (phi_i - phibar)(y_i - ybar) = sum phi_i (y_i - shift) - m phibar mean
                let mut c = &all.c - s.c;
                c.axpy(-m * mean, &fold.mean, 1.0);
                Some(Projection {
                    ybar: shift + mean,
                    yy: ((all.syy - s.syy) - m * mean * mean).max(0.0),
                    z: fold.vecs.tr_mul(&c),
                })
            })
            .collect()
    }

    /// Fold `k`'s ridge coefficients on the centered features at penalty
    /// `lambda`, and their GCV score.
    #[cfg(test)]
    fn fold_path(&self, k: usize, y: &[f64], lambda: f64) -> (DVector<f64>, f64) {
        let held: Vec<usize> = self
            .folds
            .iter()
            .flat_map(|f| f.held.iter().copied())
            .collect();
        let shift = mean_at(y, &held);
        let sums = self
            .folds
            .iter()
            .map(|f| {
                let mut s = OutcomeSums::zeros(self.features.dim());
                for chunk in f.held.chunks(BLOCK) {
                    s.add(&self.features.rows(chunk), chunk, y, shift);
                }
                s
            })
            .collect();
        let proj = self
            .projections(sums, shift)
            .swap_remove(k)
            .expect("training samples");
        let fold = &self.folds[k];
        (proj.coef(fold, lambda), proj.gcv(fold, lambda))
    }
}

impl OutcomeSums {
    fn zeros(d: usize) -> Self {
        Self {
            c: DVector::zeros(d),
            sy: 0.0,
            syy: 0.0,
        }
    }

    /// Adds the samples `rows`, with feature rows `phi`.
    fn add(&mut self, phi: &DMatrix<f64>, rows: &[usize], y: &[f64], shift: f64) {
        let v = DVector::from_iterator(rows.len(), rows.iter().map(|&i| y[i] - shift));
        self.c.gemv_tr(1.0, phi, &v, 1.0);
        self.sy += v.sum();
        self.syy += v.norm_squared();
    }
}

/// Mean of `y` at `rows` (0 if none).
fn mean_at(y: &[f64], rows: &[usize]) -> f64 {
    rows.iter().map(|&i| y[i]).sum::<f64>() / rows.len().max(1) as f64
}

/// A fold's outcome in the eigenbasis of its centered Gram `V S V'`.
struct Projection {
    ybar: f64,
    /// `sum (y - ybar)^2` over the training samples.
    yy: f64,
    /// `V' Phc' (y - ybar)`.
    z: DVector<f64>,
}

impl Projection {
    /// `V (z / (s + lambda))`: the ridge solution.
    fn coef(&self, fold: &FoldFit, lambda: f64) -> DVector<f64> {
        let w = self.z.zip_map(&fold.vals, |z, s| z / (s + lambda));
        &fold.vecs * w
    }

    /// GCV: residual sum of squares over `(1 - df/m)^2`, with the intercept
    /// counted in `df`; infinite when `df >= m`.
    fn gcv(&self, fold: &FoldFit, lambda: f64) -> f64 {
        let (mut fit, mut df) = (0.0, 1.0);
        for (z, s) in self.z.iter().zip(&fold.vals) {
            let r = 1.0 / (s + lambda);
            fit += z * z * (2.0 * r - s * r * r);
            df += s * r;
        }
        let denom = 1.0 - df / fold.m as f64;
        if denom > 0.0 {
            (self.yy - fit).max(0.0) / (denom * denom)
        } else {
            f64::INFINITY
        }
    }
}

#[cfg(test)]
mod tests;
