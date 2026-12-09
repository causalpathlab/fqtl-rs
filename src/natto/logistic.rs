//! Logistic propensity models for the cut-point exposures of a dosage.
//!
//! `logit Pr(A = 1) = X beta`, fitted by Newton/IRLS with a small ridge on
//! every coefficient but the intercept. Each cut `1[G >= c]` gets its own
//! logit. A single binomial(2) model for `G` with Hardy–Weinberg cut
//! propensities is *not* used: Hardy–Weinberg holds given ancestry, but not
//! given the genotype of an LD neighbour revealed by `eta`, and the resulting
//! misspecified propensities leave LD proxies confounded.

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use std::sync::Arc;

use crate::stats::sigmoid;

/// How a propensity is fitted: the ridge on every coefficient but the
/// intercept, and Newton's iteration limit and stopping tolerance: a fit
/// stops once a step changes the penalized log-likelihood by at most `tol`
/// times `1 + |log-likelihood|`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogitParams {
    pub ridge: f64,
    pub max_iter: usize,
    pub tol: f64,
}

impl Default for LogitParams {
    fn default() -> Self {
        Self {
            ridge: 1e-4,
            max_iter: 100,
            tol: 1e-10,
        }
    }
}

/// A propensity design: dense columns (intercept, standardized covariates),
/// then one-hot factor columns (reference level dropped), stored as each
/// row's column rather than as columns of zeros and ones. The dense block
/// depends only on `W` and the rows, so designs that differ only in their
/// factors share it. Newton's Hessian fills the factor blocks from per-level
/// sums of the weights, and its dense block in f32: the Hessian only steers
/// Newton's steps, while the linear predictor, gradient and likelihood stay
/// f64, so the fit's fixed point is the f64 optimum.
#[derive(Debug, Clone, PartialEq)]
pub struct Design {
    dense: Arc<DMatrix<f64>>,
    /// Per factor: each row's design column, 0 for the reference level (column
    /// 0 is the intercept, never a factor column).
    levels: Vec<Vec<u32>>,
    ncols: usize,
}

#[cfg(test)]
impl From<DMatrix<f64>> for Design {
    /// Every column dense.
    fn from(dense: DMatrix<f64>) -> Self {
        Self::new(Arc::new(dense), &[], &[], &[])
    }
}

impl Design {
    /// The `dense` block, then a factor per `eta` column coded by its
    /// `codings`, on the samples `rows` (the dense block's rows, in order).
    pub fn new(
        dense: Arc<DMatrix<f64>>,
        codings: &[FactorCoding],
        etas: &[Vec<f64>],
        rows: &[usize],
    ) -> Self {
        let mut c = dense.ncols();
        let levels = codings
            .iter()
            .zip(etas)
            .map(|(f, e)| {
                let off = c - 1;
                c += f.ncols();
                rows.iter()
                    .map(|&i| match f.level(e[i]) {
                        0 => 0,
                        l => (off + l) as u32,
                    })
                    .collect()
            })
            .collect();
        Self {
            dense,
            levels,
            ncols: c,
        }
    }

    pub fn nrows(&self) -> usize {
        self.dense.nrows()
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// The design as one dense matrix.
    #[cfg(test)]
    fn to_dense(&self) -> DMatrix<f64> {
        let mut x = DMatrix::zeros(self.nrows(), self.ncols);
        x.columns_mut(0, self.dense.ncols()).copy_from(&*self.dense);
        for lv in &self.levels {
            for (i, &c) in lv.iter().enumerate() {
                if c > 0 {
                    x[(i, c as usize)] = 1.0;
                }
            }
        }
        x
    }

    /// `X beta`.
    pub fn linear_predictor(&self, beta: &DVector<f64>) -> DVector<f64> {
        let pd = self.dense.ncols();
        let mut eta = &*self.dense * beta.rows(0, pd);
        for lv in &self.levels {
            for (e, &c) in eta.iter_mut().zip(lv) {
                if c > 0 {
                    *e += beta[c as usize];
                }
            }
        }
        eta
    }

    /// `X' r`.
    fn tr_mul(&self, r: &DVector<f64>) -> DVector<f64> {
        let pd = self.dense.ncols();
        let mut g = DVector::zeros(self.ncols);
        g.rows_mut(0, pd).copy_from(&self.dense.tr_mul(r));
        for lv in &self.levels {
            for (&ri, &c) in r.iter().zip(lv) {
                if c > 0 {
                    g[c as usize] += ri;
                }
            }
        }
        g
    }

    /// `X' diag(w) X`, the dense block from `(sqrt(w) X)'(sqrt(w) X)` in f32
    /// (`xw` a buffer the dense block's shape); the factor blocks from
    /// per-level sums.
    fn weighted_gram(&self, w: &DVector<f64>, xw: &mut DMatrix<f32>) -> DMatrix<f64> {
        let pd = self.dense.ncols();
        let mut h = DMatrix::zeros(self.ncols, self.ncols);
        let sqrt_w = w.map(f64::sqrt);
        for (mut out, x) in xw.column_iter_mut().zip(self.dense.column_iter()) {
            for ((o, &xi), &s) in out.iter_mut().zip(x.iter()).zip(sqrt_w.iter()) {
                *o = (xi * s) as f32;
            }
        }
        h.view_mut((0, 0), (pd, pd))
            .copy_from(&xw.tr_mul(xw).map(f64::from));
        for (a, lv) in self.levels.iter().enumerate() {
            // dense column × level: sum of w x over the level's rows
            for (j, x) in self.dense.column_iter().enumerate() {
                for ((&c, &wi), &xi) in lv.iter().zip(w.iter()).zip(x.iter()) {
                    if c > 0 {
                        h[(j, c as usize)] += wi * xi;
                    }
                }
            }
            // level × level: the levels of one factor are disjoint
            for (&c, &wi) in lv.iter().zip(w.iter()) {
                if c > 0 {
                    h[(c as usize, c as usize)] += wi;
                }
            }
            // level × a later factor's level (a larger column): sum of w over
            // their joint rows
            for lv2 in &self.levels[a + 1..] {
                for ((&c, &c2), &wi) in lv.iter().zip(lv2).zip(w.iter()) {
                    if c > 0 && c2 > 0 {
                        h[(c as usize, c2 as usize)] += wi;
                    }
                }
            }
        }
        // the factor blocks were filled above the diagonal: mirror them
        for c in pd..self.ncols {
            for r in 0..c {
                h[(c, r)] = h[(r, c)];
            }
        }
        h
    }
}

/// Weight of row `i` (1 without weights).
#[inline]
fn weight(weights: Option<&[f64]>, i: usize) -> f64 {
    weights.map_or(1.0, |w| w[i])
}

/// Penalized Bernoulli log-likelihood and the linear predictor it used.
fn log_lik(
    x: &Design,
    y: &[f64],
    weights: Option<&[f64]>,
    beta: &DVector<f64>,
    ridge: f64,
) -> (f64, DVector<f64>) {
    let eta = x.linear_predictor(beta);
    let ll: f64 = eta
        .iter()
        .zip(y)
        .enumerate()
        .map(|(i, (&t, &yi))| {
            // y log p + (1 - y) log(1 - p), written stably in eta
            let log1pexp = if t > 0.0 {
                t + (-t).exp().ln_1p()
            } else {
                t.exp().ln_1p()
            };
            weight(weights, i) * (yi * t - log1pexp)
        })
        .sum();
    let pen: f64 = beta.iter().skip(1).map(|b| b * b).sum();
    (ll - 0.5 * ridge * pen, eta)
}

/// Fit `y ~ Bernoulli(sigmoid(x beta))`, `y` in {0, 1}, each row's
/// log-likelihood scaled by its weight (`None`: all 1; a row of weight 0 is
/// left out), by Newton with step halving, as `params` say. Column 0 of `x`
/// is the intercept (not penalized). Newton starts from `start` (its leading
/// coefficients; the rest 0), such as the fit on the first columns of `x`, or
/// else from the intercept-only fit. Returns `beta`.
pub fn fit_logit(
    x: &Design,
    y: &[f64],
    weights: Option<&[f64]>,
    params: &LogitParams,
    start: Option<&DVector<f64>>,
) -> DVector<f64> {
    let ridge = params.ridge;
    let (n, d) = (x.nrows(), x.ncols());
    debug_assert_eq!(n, y.len());

    let mut beta = DVector::zeros(d);
    match start {
        Some(b) => {
            assert!(
                b.len() <= d,
                "a start of {} coefficients for {d} columns",
                b.len()
            );
            beta.rows_mut(0, b.len()).copy_from(b)
        }
        None => {
            let ybar = match weights {
                None => y.iter().sum::<f64>() / n as f64,
                Some(w) => {
                    y.iter().zip(w).map(|(yi, wi)| yi * wi).sum::<f64>() / w.iter().sum::<f64>()
                }
            }
            .clamp(1e-4, 1.0 - 1e-4);
            beta[0] = (ybar / (1.0 - ybar)).ln();
        }
    }
    let (mut ll, mut eta) = log_lik(x, y, weights, &beta, ridge);

    let mut pen = DVector::from_element(d, ridge);
    pen[0] = 0.0;
    let mut xw = DMatrix::zeros(n, x.dense.ncols());

    for _ in 0..params.max_iter {
        let p = eta.map(sigmoid);
        let resid = DVector::from_iterator(
            n,
            y.iter()
                .zip(p.iter())
                .enumerate()
                .map(|(i, (yi, pi))| weight(weights, i) * (yi - pi)),
        );
        let wt = DVector::from_iterator(
            n,
            p.iter()
                .enumerate()
                .map(|(i, pi)| weight(weights, i) * (pi * (1.0 - pi)).max(1e-10)),
        );
        let mut hess = x.weighted_gram(&wt, &mut xw);
        let mut grad = x.tr_mul(&resid);
        for a in 0..d {
            grad[a] -= pen[a] * beta[a];
            hess[(a, a)] += pen[a] + 1e-10;
        }
        let step = match hess.clone().cholesky() {
            Some(ch) => ch.solve(&grad),
            None => match hess.lu().solve(&grad) {
                Some(s) => s,
                None => break,
            },
        };

        // step halving keeps the penalized likelihood non-decreasing
        let mut t = 1.0;
        let mut improved = false;
        for _ in 0..30 {
            let cand = &beta + &step * t;
            let (ll_new, eta_new) = log_lik(x, y, weights, &cand, ridge);
            if ll_new.is_finite() && ll_new >= ll - 1e-12 {
                improved = (ll_new - ll).abs() > params.tol * (1.0 + ll_new.abs());
                beta = cand;
                ll = ll_new;
                eta = eta_new;
                break;
            }
            t *= 0.5;
        }
        if !improved {
            break;
        }
    }
    beta
}

/// How one confounder column enters the propensity design: as a factor whose
/// levels are the intervals between `cuts` (sorted). A value falls in level
/// `#{cuts < value}`; level 0 is the reference and gets no column.
#[derive(Debug, Clone)]
pub struct FactorCoding {
    cuts: Vec<f64>,
}

#[inline]
pub(crate) fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

impl FactorCoding {
    /// Levels learned from the training values. With at most `max_levels`
    /// distinct values (rounded to 1e-6), each value is its own level and the
    /// cut points are the midpoints between them, so an unseen test value maps
    /// to the nearest seen one. Otherwise the levels are `max_levels` quantile
    /// bins of the training values.
    pub fn learn(train: impl Iterator<Item = f64>, max_levels: usize) -> Self {
        let k = max_levels.max(2);
        let mut v: Vec<f64> = train.map(round6).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        let mut distinct = v.clone();
        distinct.dedup();
        let cuts = if distinct.len() <= k {
            distinct.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect()
        } else {
            let mut c: Vec<f64> = (1..k)
                .map(|b| v[(b * v.len() / k).min(v.len() - 1)])
                .collect();
            c.dedup();
            // a cut at the minimum would leave level 0 empty
            c.retain(|&x| x > v[0]);
            c
        };
        Self { cuts }
    }

    /// Number of indicator columns (levels minus the reference).
    pub fn ncols(&self) -> usize {
        self.cuts.len()
    }

    /// Level index of one value.
    pub fn level(&self, x: f64) -> usize {
        let x = round6(x);
        self.cuts.partition_point(|&c| c < x)
    }
}

/// Training and held-out rows of each cross-fitting fold, computed once.
#[derive(Debug, Clone, PartialEq)]
pub struct Folds {
    pub train: Vec<Vec<usize>>,
    pub test: Vec<Vec<usize>>,
}

impl Folds {
    /// Each fold's coding of `eta`, learned on its training rows.
    pub fn codings(&self, eta: &[f64], max_levels: usize) -> Vec<FactorCoding> {
        self.train
            .iter()
            .map(|tr| FactorCoding::learn(tr.iter().map(|&i| eta[i]), max_levels))
            .collect()
    }

    /// From a fold label per sample (`0..num_folds`).
    pub fn new(label: &[usize], num_folds: usize) -> Self {
        let mut train = vec![Vec::new(); num_folds];
        let mut test = vec![Vec::new(); num_folds];
        for (i, &f) in label.iter().enumerate() {
            for (k, tr) in train.iter_mut().enumerate() {
                if k != f {
                    tr.push(i);
                }
            }
            test[f].push(i);
        }
        Self { train, test }
    }

    pub fn len(&self) -> usize {
        self.test.len()
    }

    pub fn is_empty(&self) -> bool {
        self.test.is_empty()
    }
}

/// The dense block of a propensity design: intercept and the numeric
/// covariates `w`, standardized on the training rows; a constant covariate is
/// left out.
pub struct DenseCoding {
    w_mean: Vec<f64>,
    w_sd: Vec<f64>,
}

impl DenseCoding {
    pub fn learn(w: &DMatrix<f64>, train: &[usize]) -> Self {
        let ntr = train.len().max(1) as f64;
        let (w_mean, w_sd) = w
            .column_iter()
            .map(|c| {
                let m = train.iter().map(|&i| c[i]).sum::<f64>() / ntr;
                let s = (train.iter().map(|&i| (c[i] - m).powi(2)).sum::<f64>() / ntr).sqrt();
                (m, if s > 1e-12 { s } else { 0.0 })
            })
            .unzip();
        Self { w_mean, w_sd }
    }

    /// The block's rows for samples `rows`, in order.
    pub fn build(&self, w: &DMatrix<f64>, rows: &[usize]) -> DMatrix<f64> {
        let pd = 1 + self.w_sd.iter().filter(|&&s| s > 0.0).count();
        let mut dense = DMatrix::zeros(rows.len(), pd);
        dense.column_mut(0).fill(1.0);
        let mut c = 1;
        for (k, (&m, &s)) in self.w_mean.iter().zip(&self.w_sd).enumerate() {
            if s > 0.0 {
                for (r, &i) in rows.iter().enumerate() {
                    dense[(r, c)] = (w[(i, k)] - m) / s;
                }
                c += 1;
            }
        }
        dense
    }
}

/// The propensity designs of every fold, on its training and its test rows,
/// for one set of covariates: built once, shared by every exposure fitted on
/// those covariates.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldDesigns {
    folds: Arc<Folds>,
    designs: Vec<(Design, Design)>,
}

impl FoldDesigns {
    /// Each fold's `[1, W]` design, standardized on its training rows.
    pub fn new(w: &DMatrix<f64>, folds: Arc<Folds>) -> Self {
        let designs = folds
            .train
            .par_iter()
            .zip(&folds.test)
            .map(|(train, test)| {
                let coding = DenseCoding::learn(w, train);
                let design =
                    |rows: &[usize]| Design::new(Arc::new(coding.build(w, rows)), &[], &[], rows);
                (design(train), design(test))
            })
            .collect();
        Self { folds, designs }
    }

    /// These designs with each `eta` column added as a factor, coded on each
    /// fold's training rows. The dense blocks are shared, not copied.
    pub fn with_etas(&self, etas: &[Vec<f64>], max_levels: usize) -> Self {
        let per_eta: Vec<Vec<FactorCoding>> = etas
            .iter()
            .map(|e| self.folds.codings(e, max_levels))
            .collect();
        let designs = self
            .designs
            .iter()
            .zip(&self.folds.train)
            .zip(&self.folds.test)
            .enumerate()
            .map(|(f, (((xtr, xte), train), test))| {
                let codings: Vec<FactorCoding> = per_eta.iter().map(|c| c[f].clone()).collect();
                (
                    Design::new(xtr.dense.clone(), &codings, etas, train),
                    Design::new(xte.dense.clone(), &codings, etas, test),
                )
            })
            .collect();
        Self {
            folds: self.folds.clone(),
            designs,
        }
    }

    pub fn folds(&self) -> &Folds {
        &self.folds
    }
}

/// One exposure's cross-fitted propensities, and each fold's coefficients.
pub struct CrossFit {
    pub e: Vec<f64>,
    pub coef: Vec<DVector<f64>>,
}

/// Cross-fitted propensities `Pr(A_i = 1 | covariates)` of several binary
/// exposures sharing one set of covariates (the cuts of one variant), on the
/// fold `designs`; an exposure's folds run in parallel, each fit started from
/// its `starts` (per fold; see [`fit_logit`]). `weights` (per sample) scale
/// the training rows; a sample of weight 0 is left out of the fits (it still
/// gets a held-out propensity). `None` exposures are skipped (and return
/// `None`), as is an exposure with no weight in an arm of a training fold.
pub fn crossfit_propensities<const K: usize>(
    exposures: [Option<&[bool]>; K],
    weights: Option<&[f64]>,
    starts: [Option<&[DVector<f64>]>; K],
    designs: &FoldDesigns,
    params: &LogitParams,
) -> [Option<CrossFit>; K] {
    let folds = designs.folds();
    let n: usize = folds.test.iter().map(Vec::len).sum();
    // weight of the exposed and unexposed training samples of each fold
    let both_arms_weighted = |a: &[bool]| {
        folds.train.iter().all(|tr| {
            let (mut exposed, mut unexposed) = (0.0, 0.0);
            for &i in tr {
                let w = weight(weights, i);
                if a[i] {
                    exposed += w;
                } else {
                    unexposed += w;
                }
            }
            exposed > 0.0 && unexposed > 0.0
        })
    };
    std::array::from_fn(|c| {
        exposures[c]
            .filter(|a| weights.is_none() || both_arms_weighted(a))
            .map(|a| {
                let fits: Vec<(Vec<f64>, DVector<f64>)> = (0..folds.len())
                    .into_par_iter()
                    .map(|f| {
                        let (xtr, xte) = &designs.designs[f];
                        let train = &folds.train[f];
                        let ytr: Vec<f64> = train.iter().map(|&i| f64::from(a[i])).collect();
                        let wtr: Option<Vec<f64>> =
                            weights.map(|w| train.iter().map(|&i| w[i]).collect());
                        let beta =
                            fit_logit(xtr, &ytr, wtr.as_deref(), params, starts[c].map(|s| &s[f]));
                        let pred = xte.linear_predictor(&beta).map(sigmoid).data.into();
                        (pred, beta)
                    })
                    .collect();
                let mut e = vec![0.0; n];
                let mut coef = Vec::with_capacity(folds.len());
                for (test, (pred, beta)) in folds.test.iter().zip(fits) {
                    for (&i, v) in test.iter().zip(pred) {
                        e[i] = v;
                    }
                    coef.push(beta);
                }
                CrossFit { e, coef }
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One design on `rows`, its codings learned from the same rows.
    fn design(w: &DMatrix<f64>, etas: &[Vec<f64>], rows: &[usize]) -> Design {
        let dense = Arc::new(DenseCoding::learn(w, rows).build(w, rows));
        let codings: Vec<FactorCoding> = etas
            .iter()
            .map(|e| FactorCoding::learn(rows.iter().map(|&i| e[i]), 8))
            .collect();
        Design::new(dense, &codings, etas, rows)
    }

    #[test]
    fn a_cut_with_no_weight_in_an_arm_is_not_fitted() {
        let n = 60;
        let w = DMatrix::from_fn(n, 1, |i, _| (i % 5) as f64);
        let folds = Folds::new(&(0..n).map(|i| i % 3).collect::<Vec<_>>(), 3);
        let designs = FoldDesigns::new(&w, Arc::new(folds));
        let a: Vec<bool> = (0..n).map(|i| i % 4 == 0).collect();
        let b: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
        // every exposed sample of `a` weighted 0
        let weights: Vec<f64> = (0..n).map(|i| f64::from(!a[i])).collect();
        let fits = crossfit_propensities(
            [Some(a.as_slice()), Some(b.as_slice())],
            Some(&weights),
            [None, None],
            &designs,
            &LogitParams::default(),
        );
        assert!(fits[0].is_none());
        let b_fit = fits[1].as_ref().unwrap();
        assert!(b_fit.e.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn saturated_factor_matches_group_frequencies() {
        // one 3-level factor: the MLE of Pr(A=1) in each group is its mean
        let groups = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        let a = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let w = DMatrix::<f64>::zeros(12, 0);
        let etas = vec![groups.to_vec()];
        let all: Vec<usize> = (0..12).collect();
        let x = design(&w, &etas, &all);
        assert_eq!(x.ncols(), 3);
        let beta = fit_logit(
            &x,
            &a,
            None,
            &LogitParams {
                ridge: 0.0,
                ..LogitParams::default()
            },
            None,
        );
        let expect = [0.25, 0.5, 0.75];
        for (i, t) in x.linear_predictor(&beta).iter().enumerate() {
            let e = expect[groups[i] as usize];
            assert!((sigmoid(*t) - e).abs() < 1e-5, "row {i}");
        }
    }

    #[test]
    fn factor_columns_by_level_fit_as_dense_one_hot_columns() {
        // intercept, two covariates and two factors (as two selected effects'
        // predictions enter), with propensities from about 0.03 to 0.9
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal, Uniform};
        let n = 1500;
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let w = DMatrix::from_fn(n, 2, |_, _| StandardNormal.sample(&mut rng));
        let etas = vec![
            (0..n).map(|i| (i % 4) as f64 * 0.25).collect::<Vec<f64>>(),
            (0..n)
                .map(|i| ((i / 4) % 3) as f64 * -0.1)
                .collect::<Vec<f64>>(),
        ];
        let u = Uniform::new(0.0, 1.0).unwrap();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let t =
                    [-3.5, -1.0, 0.5, 2.2][i % 4] + [0.0, 0.8, -0.6][(i / 4) % 3] + 0.4 * w[(i, 0)]
                        - 0.3 * w[(i, 1)];
                f64::from(u.sample(&mut rng) < sigmoid(t))
            })
            .collect();
        let all: Vec<usize> = (0..n).collect();
        let x = design(&w, &etas, &all);
        assert_eq!(x.ncols(), 3 + 3 + 2);
        let dense = Design::from(x.to_dense());
        let structured = fit_logit(&x, &y, None, &LogitParams::default(), None);
        let reference = fit_logit(&dense, &y, None, &LogitParams::default(), None);
        // equal up to the f32 Hessian's rounding
        let e = |b: &DVector<f64>| dense.linear_predictor(b).map(sigmoid);
        let diff = (e(&structured) - e(&reference)).amax();
        assert!(diff < 1e-6, "max |e| difference {diff:e}");
        let eta_diff = (x.linear_predictor(&structured) - x.to_dense() * &structured).amax();
        assert!(eta_diff < 1e-12, "{eta_diff:e}");
    }

    #[test]
    fn a_warm_start_from_a_narrower_design_reaches_the_cold_optimum() {
        // round 1's [1, W] coefficients start a later round's fit, whose
        // factor columns start at 0
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal, Uniform};
        let n = 1200;
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let w = DMatrix::from_fn(n, 3, |_, _| StandardNormal.sample(&mut rng));
        let etas = vec![(0..n).map(|i| (i % 5) as f64 * 0.2).collect::<Vec<f64>>()];
        let u = Uniform::new(0.0, 1.0).unwrap();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let t = [-3.0, -1.5, 0.0, 1.0, 2.5][i % 5] + 0.5 * w[(i, 0)] - 0.4 * w[(i, 2)];
                f64::from(u.sample(&mut rng) < sigmoid(t))
            })
            .collect();
        let all: Vec<usize> = (0..n).collect();
        let narrow = design(&w, &[], &all);
        let wide = design(&w, &etas, &all);
        let start = fit_logit(&narrow, &y, None, &LogitParams::default(), None);
        let warm = fit_logit(&wide, &y, None, &LogitParams::default(), Some(&start));
        let cold = fit_logit(&wide, &y, None, &LogitParams::default(), None);
        let e = |b: &DVector<f64>| wide.linear_predictor(b).map(sigmoid);
        let diff = (e(&warm) - e(&cold)).amax();
        assert!(diff < 1e-6, "max |e| difference {diff:e}");
    }

    #[test]
    fn zero_weight_rows_fit_as_left_out() {
        // a row of weight 0 (a missing genotype call) changes nothing: the fit
        // equals one on the other rows, with the same codings
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal, Uniform};
        let n = 900;
        let mut rng = rand::rngs::StdRng::seed_from_u64(8);
        let w = DMatrix::from_fn(n, 2, |_, _| StandardNormal.sample(&mut rng));
        let etas = vec![(0..n).map(|i| (i % 3) as f64 * 0.5).collect::<Vec<f64>>()];
        let u = Uniform::new(0.0, 1.0).unwrap();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let t = [-1.0, 0.3, 1.2][i % 3] + 0.6 * w[(i, 0)] - 0.2 * w[(i, 1)];
                f64::from(u.sample(&mut rng) < sigmoid(t))
            })
            .collect();
        let all: Vec<usize> = (0..n).collect();
        let kept: Vec<usize> = (0..n).filter(|i| i % 7 != 3).collect();
        let weights: Vec<f64> = (0..n).map(|i| f64::from(i % 7 != 3)).collect();
        let dense = DenseCoding::learn(&w, &kept);
        let codings = [FactorCoding::learn(kept.iter().map(|&i| etas[0][i]), 8)];
        let on =
            |rows: &[usize]| Design::new(Arc::new(dense.build(&w, rows)), &codings, &etas, rows);
        let y_kept: Vec<f64> = kept.iter().map(|&i| y[i]).collect();
        let params = LogitParams::default();
        let weighted = fit_logit(&on(&all), &y, Some(&weights), &params, None);
        let left_out = fit_logit(&on(&kept), &y_kept, None, &params, None);
        let x = on(&all);
        let e = |b: &DVector<f64>| x.linear_predictor(b).map(sigmoid);
        let diff = (e(&weighted) - e(&left_out)).amax();
        assert!(diff < 1e-6, "max |e| difference {diff:e}");
    }

    #[test]
    fn unseen_level_maps_to_nearest() {
        let f = FactorCoding::learn([0.0, 1.0, 3.0].into_iter(), 8);
        assert_eq!(f.ncols(), 2);
        assert_eq!(f.level(0.4), 0);
        assert_eq!(f.level(0.6), 1);
        assert_eq!(f.level(2.1), 2);
        assert_eq!(f.level(10.0), 2);
    }

    #[test]
    fn many_levels_fall_back_to_quantile_bins() {
        let f = FactorCoding::learn((0..100).map(|i| i as f64), 4);
        assert_eq!(f.ncols(), 3);
        assert_eq!(f.level(0.0), 0);
        assert_eq!(f.level(99.0), 3);
    }

    #[test]
    fn folds_partition_samples() {
        let folds = Folds::new(&[0, 1, 2, 0, 1], 3);
        assert_eq!(folds.test[0], vec![0, 3]);
        assert_eq!(folds.train[0], vec![1, 2, 4]);
    }
}
