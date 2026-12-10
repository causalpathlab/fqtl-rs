//! Cross-fitted expected outcome `E[Y | X]`, the AIPW nuisance, by kernel
//! ridge regression on random Fourier features.
//!
//! The features depend on `X` only, so one [`Features`] serves every fit on
//! the same inputs: the shared expected outcome of a round and the per-arm
//! ones of its credible set. A [`KernelRidge`] holds each fold's
//! eigen-decomposed Gram matrix on the samples it is fitted to, which depend on
//! `X` and those samples only; predicting a new `Y` then costs O(n D) and the
//! ridge penalty is chosen per fold by generalized cross-validation (GCV) from
//! the eigenvalues. Sample `i` is predicted by the fit on the folds without it.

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

/// Random Fourier features of standardized inputs, Gaussian kernel with the
/// median pairwise distance as bandwidth. Feature rows are computed when
/// used, in blocks, so a fit holds O(BLOCK D + D^2) values, not n D.
pub struct Features {
    /// Standardized inputs (n × d; a constant column is all zero).
    z: DMatrix<f64>,
    /// Frequencies (d × D) and phases (D); D = 0 when there are no inputs.
    omega: DMatrix<f64>,
    phase: DVector<f64>,
}

/// Rows of features computed at a time.
const BLOCK: usize = 1024;

impl Features {
    /// Features of every row of `x` (n × d).
    pub fn new(x: &DMatrix<f64>, seed: u64) -> Self {
        let (n, d) = x.shape();
        let mut z = x.clone();
        for mut col in z.column_iter_mut() {
            let mean = col.mean();
            let sd = (col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
            let scale = if sd > 0.0 { 1.0 / sd } else { 0.0 };
            col.iter_mut().for_each(|v| *v = (*v - mean) * scale);
        }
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

    /// Number of input columns.
    #[cfg(test)]
    pub(crate) fn num_inputs(&self) -> usize {
        self.z.ncols()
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
struct FoldFit {
    /// The fold's held-out samples that are fitted (ascending): the training
    /// samples of the other folds.
    held: Vec<usize>,
    /// Every held-out sample: the ones the fold predicts.
    test: Vec<usize>,
    /// Training samples.
    m: usize,
    /// Training mean of the features.
    mean: DVector<f64>,
    vecs: DMatrix<f64>,
    vals: DVector<f64>,
}

/// Cross-fitted kernel ridge regressions on `rows`, ready to predict any `Y`.
pub struct KernelRidge<'a> {
    features: &'a Features,
    folds: Vec<FoldFit>,
}

impl<'a> KernelRidge<'a> {
    /// Fits on the samples `rows` (ascending): fold `k` trains on its
    /// training samples among `rows` and predicts every sample of its
    /// held-out fold, in `rows` or not.
    pub fn new(features: &'a Features, rows: &[usize], folds: &Folds) -> Self {
        let n = features.z.nrows();
        let d = features.dim();
        let mut fitted = vec![false; n];
        rows.iter().for_each(|&i| fitted[i] = true);
        // Gram and feature sums of each fold's fitted held-out samples; a
        // fold's training part is the total minus its own
        let parts: Vec<(Vec<usize>, DMatrix<f64>, DVector<f64>)> = folds
            .test
            .par_iter()
            .map(|test| {
                let held: Vec<usize> = test.iter().copied().filter(|&i| fitted[i]).collect();
                let mut gram = DMatrix::zeros(d, d);
                let mut sum = DVector::zeros(d);
                for chunk in held.chunks(BLOCK) {
                    let phi = features.rows(chunk);
                    gram.gemm_tr(1.0, &phi, &phi, 1.0);
                    sum += phi.row_sum().transpose();
                }
                (held, gram, sum)
            })
            .collect();
        let mut gram = DMatrix::zeros(d, d);
        let mut sum = DVector::zeros(d);
        for (_, g, s) in &parts {
            gram += g;
            sum += s;
        }
        let folds = parts
            .into_par_iter()
            .zip(&folds.test)
            .map(|((held, g, s), test)| {
                let m = rows.len() - held.len();
                let mean = (&sum - s) / m.max(1) as f64;
                let mut gc = &gram - g;
                gc.ger(-(m as f64), &mean, &mean, 1.0);
                let (vecs, vals) = if d == 0 {
                    (DMatrix::zeros(0, 0), DVector::zeros(0))
                } else {
                    let eig = SymmetricEigen::new(gc);
                    (eig.eigenvectors, eig.eigenvalues.map(|v| v.max(0.0)))
                };
                FoldFit {
                    held,
                    test: test.clone(),
                    m,
                    mean,
                    vecs,
                    vals,
                }
            })
            .collect();
        Self { features, folds }
    }

    /// The fewest training samples of any fold.
    pub fn min_train(&self) -> usize {
        self.folds.iter().map(|f| f.m).min().unwrap_or(0)
    }

    /// Out-of-fold predictions of `y` (n values, read at the fitted rows only)
    /// for every sample; NaN for a fold with no training sample.
    pub fn predict(&self, y: &[f64]) -> Vec<f64> {
        let mut out = vec![f64::NAN; self.features.z.nrows()];
        let fits: Vec<(&[usize], DVector<f64>)> = self
            .folds
            .par_iter()
            .zip(self.projections(y))
            .filter_map(|(fold, proj)| {
                let proj = proj?;
                let lambda = TAUS
                    .iter()
                    .map(|tau| tau * fold.m as f64)
                    .min_by(|&a, &b| proj.gcv(&fold.vals, a).total_cmp(&proj.gcv(&fold.vals, b)))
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
                Some((&fold.test[..], fit))
            })
            .collect();
        for (test, fit) in fits {
            for (&i, &v) in test.iter().zip(fit.iter()) {
                out[i] = v;
            }
        }
        out
    }

    /// Each fold's centered training outcome projected on the eigenvectors of
    /// its Gram; `None` for a fold with no training sample. One pass over the
    /// fitted samples: a fold's training sums are the totals minus its own.
    fn projections(&self, y: &[f64]) -> Vec<Option<Projection>> {
        let d = self.features.dim();
        // shifted by the mean of every fitted value, against cancellation
        let count: usize = self.folds.iter().map(|f| f.held.len()).sum();
        let shift = self
            .folds
            .iter()
            .flat_map(|f| f.held.iter().map(|&i| y[i]))
            .sum::<f64>()
            / count.max(1) as f64;
        // per fold: (sum phi (y - shift), sum (y - shift), sum (y - shift)^2)
        let parts: Vec<(DVector<f64>, f64, f64)> = self
            .folds
            .par_iter()
            .map(|f| {
                let mut c = DVector::zeros(d);
                let (mut sy, mut syy) = (0.0, 0.0);
                for chunk in f.held.chunks(BLOCK) {
                    let v =
                        DVector::from_iterator(chunk.len(), chunk.iter().map(|&i| y[i] - shift));
                    c.gemv_tr(1.0, &self.features.rows(chunk), &v, 1.0);
                    sy += v.sum();
                    syy += v.norm_squared();
                }
                (c, sy, syy)
            })
            .collect();
        let mut c_all = DVector::zeros(d);
        let (mut sy_all, mut syy_all) = (0.0, 0.0);
        for (c, sy, syy) in &parts {
            c_all += c;
            sy_all += sy;
            syy_all += syy;
        }
        self.folds
            .iter()
            .zip(parts)
            .map(|(fold, (c, sy, syy))| {
                if fold.m == 0 {
                    return None;
                }
                let m = fold.m as f64;
                let mean = (sy_all - sy) / m;
                // sum (phi_i - phibar)(y_i - ybar) = sum phi_i (y_i - shift) - m phibar mean
                let mut cc = &c_all - c;
                cc.axpy(-m * mean, &fold.mean, 1.0);
                Some(Projection {
                    ybar: shift + mean,
                    yy: ((syy_all - syy) - m * mean * mean).max(0.0),
                    z: fold.vecs.tr_mul(&cc),
                    m,
                })
            })
            .collect()
    }

    /// Fold `k`'s ridge coefficients on the centered features at penalty
    /// `lambda`, and their GCV score.
    #[cfg(test)]
    fn fold_path(&self, k: usize, y: &[f64], lambda: f64) -> (DVector<f64>, f64) {
        let proj = self
            .projections(y)
            .swap_remove(k)
            .expect("training samples");
        let fold = &self.folds[k];
        (proj.coef(fold, lambda), proj.gcv(&fold.vals, lambda))
    }
}

/// A fold's outcome in the eigenbasis of its centered Gram `V S V'`.
struct Projection {
    ybar: f64,
    /// `sum (y - ybar)^2` over the training samples.
    yy: f64,
    /// `V' Phc' (y - ybar)`.
    z: DVector<f64>,
    /// Training samples.
    m: f64,
}

impl Projection {
    /// `V (z / (s + lambda))`: the ridge solution.
    fn coef(&self, fold: &FoldFit, lambda: f64) -> DVector<f64> {
        let w = self.z.zip_map(&fold.vals, |z, s| z / (s + lambda));
        &fold.vecs * w
    }

    /// GCV: residual sum of squares over `(1 - df/m)^2`, with the intercept
    /// counted in `df`; infinite when `df >= m`.
    fn gcv(&self, vals: &DVector<f64>, lambda: f64) -> f64 {
        let (mut fit, mut df) = (0.0, 1.0);
        for (z, s) in self.z.iter().zip(vals) {
            let r = 1.0 / (s + lambda);
            fit += z * z * (2.0 * r - s * r * r);
            df += s * r;
        }
        let denom = 1.0 - df / self.m;
        if denom > 0.0 {
            (self.yy - fit).max(0.0) / (denom * denom)
        } else {
            f64::INFINITY
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};

    fn folds(n: usize, k: usize) -> Folds {
        Folds::new(&(0..n).map(|i| i % k).collect::<Vec<_>>(), k)
    }

    fn inputs(n: usize, d: usize, seed: u64) -> DMatrix<f64> {
        let mut rng = StdRng::seed_from_u64(seed);
        DMatrix::from_fn(n, d, |_, _| StandardNormal.sample(&mut rng))
    }

    fn truth(x: &DMatrix<f64>) -> Vec<f64> {
        (0..x.nrows())
            .map(|i| (2.0 * x[(i, 0)]).sin() + 0.5 * x[(i, 1)].powi(2))
            .collect()
    }

    fn corr(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            sab += (x - ma) * (y - mb);
            saa += (x - ma).powi(2);
            sbb += (y - mb).powi(2);
        }
        sab / (saa * sbb).sqrt()
    }

    #[test]
    fn recovers_a_nonlinear_mean_out_of_fold() {
        let n = 2000;
        let x = inputs(n, 2, 1);
        let f = truth(&x);
        let mut rng = StdRng::seed_from_u64(2);
        let y: Vec<f64> = f
            .iter()
            .map(|v| {
                let e: f64 = StandardNormal.sample(&mut rng);
                v + 0.5 * e
            })
            .collect();
        let feats = Features::new(&x, 3);
        let rows: Vec<usize> = (0..n).collect();
        let pred = KernelRidge::new(&feats, &rows, &folds(n, 5)).predict(&y);
        let r = corr(&pred, &f);
        assert!(r > 0.95, "corr with the true mean {r}");
        // a linear fit cannot: sin(2x) and x^2 are nearly orthogonal to x
        let r_linear = corr(&x.column(0).iter().copied().collect::<Vec<_>>(), &f);
        assert!(r_linear.abs() < 0.7, "{r_linear}");
    }

    #[test]
    fn a_prediction_uses_neither_its_own_fold_nor_unfitted_rows() {
        let n = 300;
        let x = inputs(n, 2, 4);
        let y = truth(&x);
        let feats = Features::new(&x, 5);
        let fo = folds(n, 3);
        // fitted on the even samples only
        let rows: Vec<usize> = (0..n).step_by(2).collect();
        let fit = KernelRidge::new(&feats, &rows, &fo);
        let base = fit.predict(&y);
        assert!(base.iter().all(|v| v.is_finite()), "every sample predicted");

        // a fitted sample's own value does not move its prediction
        let i = 4;
        let mut y2 = y.clone();
        y2[i] += 100.0;
        let moved = fit.predict(&y2);
        // it cancels out of the sums it enters, up to rounding
        assert!(
            (moved[i] - base[i]).abs() < 1e-12,
            "{} vs {}",
            moved[i],
            base[i]
        );
        assert!(moved.iter().zip(&base).any(|(a, b)| a != b), "others move");

        // an unfitted sample's value moves nothing
        let mut y3 = y.clone();
        y3[5] = f64::NAN;
        assert_eq!(fit.predict(&y3), base);
    }

    #[test]
    fn without_inputs_it_predicts_the_training_mean() {
        let n = 40;
        let x = DMatrix::zeros(n, 0);
        let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let feats = Features::new(&x, 1);
        let fo = folds(n, 2);
        let rows: Vec<usize> = (0..n).collect();
        let pred = KernelRidge::new(&feats, &rows, &fo).predict(&y);
        for (k, test) in fo.test.iter().enumerate() {
            let tr = &fo.train[k];
            let mean = tr.iter().map(|&i| y[i]).sum::<f64>() / tr.len() as f64;
            for &i in test {
                assert!((pred[i] - mean).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn eigen_path_matches_a_direct_ridge_solve_and_gcv() {
        let n = 200;
        let x = inputs(n, 3, 6);
        let y = truth(&x);
        let feats = Features::new(&x, 7);
        let fo = folds(n, 4);
        let rows: Vec<usize> = (0..n).collect();
        let fit = KernelRidge::new(&feats, &rows, &fo);
        let k = 1;
        let tr = &fo.train[k];
        let m = tr.len();
        // direct: centered training features and outcome
        let phi = feats.rows(tr);
        let mean = phi.row_mean();
        let pc = DMatrix::from_fn(m, phi.ncols(), |i, j| phi[(i, j)] - mean[j]);
        let ybar = tr.iter().map(|&i| y[i]).sum::<f64>() / m as f64;
        let yc = DVector::from_iterator(m, tr.iter().map(|&i| y[i] - ybar));
        for &tau in &TAUS {
            let lambda = tau * m as f64;
            let mut a = pc.tr_mul(&pc);
            for d in 0..a.ncols() {
                a[(d, d)] += lambda;
            }
            let chol = a.clone().cholesky().expect("positive definite");
            let beta = chol.solve(&pc.tr_mul(&yc));
            let (coef, gcv) = fit.fold_path(k, &y, lambda);
            assert!(
                (&coef - &beta).amax() < 1e-8 * beta.amax().max(1.0),
                "tau {tau}"
            );
            // GCV with the hat matrix written out (intercept counted)
            let hat = &pc * chol.inverse() * pc.transpose();
            let resid = &yc - &hat * &yc;
            let df = hat.trace() + 1.0;
            let want = resid.norm_squared() / (1.0 - df / m as f64).powi(2);
            assert!(
                (gcv - want).abs() < 1e-8 * want,
                "tau {tau}: {gcv} vs {want}"
            );
        }
    }
}
