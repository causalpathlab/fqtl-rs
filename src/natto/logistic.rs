//! Logistic propensity models for the cut-point exposures of a dosage.
//!
//! `logit Pr(A = 1) = X beta`, fitted by Newton/IRLS with a small ridge on
//! every coefficient but the intercept. Each cut `1[G >= c]` gets its own
//! logit. A single binomial(2) model for `G` with Hardy–Weinberg cut
//! propensities is *not* used: Hardy–Weinberg holds given ancestry, but not
//! given the genotype of an LD neighbour already selected, and the resulting
//! misspecified propensities leave LD proxies confounded.

use nalgebra::{Cholesky, DMatrix, DVector, Dyn, RealField};
use num_traits::AsPrimitive;
use rayon::prelude::*;
use std::collections::HashMap;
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
/// then one-hot factor columns (reference level dropped), stored as each row's
/// combination of levels rather than as columns of zeros and ones: one pass
/// over the rows then serves every factor. The dense block depends only on `W`
/// and the rows, so designs that differ only in their factors share it.
/// Newton's Hessian has its dense block in f32 unless its rounding matters
/// ([`factor_hessian`]): the Hessian only steers Newton's steps, while the linear
/// predictor, gradient and likelihood stay f64, so the fit's fixed point is the
/// f64 optimum.
#[derive(Debug, Clone, PartialEq)]
pub struct Design {
    dense: Arc<DMatrix<f64>>,
    /// Each row's cell: its combination of levels.
    cell: Vec<u32>,
    /// Per cell, the columns that are one in its rows (ascending): those of
    /// its levels but the reference ones.
    cells: Vec<Vec<usize>>,
    ncols: usize,
}

#[cfg(test)]
impl From<DMatrix<f64>> for Design {
    /// Every column dense.
    fn from(dense: DMatrix<f64>) -> Self {
        let rows: Vec<usize> = (0..dense.nrows()).collect();
        Self::new(Arc::new(dense), &[], &[], &rows)
    }
}

impl Design {
    /// The `dense` block, then a factor per column of `genotypes` coded by its
    /// `codings`, on the samples `rows` (the dense block's rows, in order).
    pub fn new(
        dense: Arc<DMatrix<f64>>,
        codings: &[FactorCoding],
        genotypes: &[&[f64]],
        rows: &[usize],
    ) -> Self {
        let mut ncols = dense.ncols();
        // per factor, the column of its level 1
        let first: Vec<usize> = (codings.iter())
            .map(|f| {
                ncols += f.ncols();
                ncols - f.ncols()
            })
            .collect();
        let mut cells = Vec::new();
        let mut index = HashMap::new();
        let cell = (rows.iter())
            .map(|&i| {
                let columns: Vec<usize> = (codings.iter().zip(genotypes).zip(&first))
                    .filter_map(|((f, g), first)| Some(first + f.level(g[i]).checked_sub(1)?))
                    .collect();
                *index.entry(columns).or_insert_with_key(|columns| {
                    cells.push(columns.clone());
                    cells.len() as u32 - 1
                })
            })
            .collect();
        Self {
            dense,
            cell,
            cells,
            ncols,
        }
    }

    /// `[1, w]`, `w` as in [`DenseCoding`], then each of `genotypes` as a factor
    /// ([`FactorCoding`]): coded on the samples `train`, for the samples `rows`.
    pub fn coded(w: &DMatrix<f64>, genotypes: &[&[f64]], train: &[usize], rows: &[usize]) -> Self {
        let dense = DenseCoding::learn(w, train).build(w, rows);
        let codings = factor_codings(genotypes, train);
        Self::new(Arc::new(dense), &codings, genotypes, rows)
    }

    pub fn nrows(&self) -> usize {
        self.dense.nrows()
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Columns of the dense block.
    pub fn dense_ncols(&self) -> usize {
        self.dense.ncols()
    }

    /// The design as one dense matrix.
    #[cfg(test)]
    fn to_dense(&self) -> DMatrix<f64> {
        let mut x = DMatrix::zeros(self.nrows(), self.ncols);
        x.columns_mut(0, self.dense.ncols()).copy_from(&*self.dense);
        for (i, &k) in self.cell.iter().enumerate() {
            for &c in &self.cells[k as usize] {
                x[(i, c)] = 1.0;
            }
        }
        x
    }

    /// `X beta`.
    pub fn linear_predictor(&self, beta: &DVector<f64>) -> DVector<f64> {
        let pd = self.dense.ncols();
        let mut eta = &*self.dense * beta.rows(0, pd);
        if self.ncols > pd {
            let of_cell: Vec<f64> = (self.cells.iter())
                .map(|columns| columns.iter().map(|&c| beta[c]).sum())
                .collect();
            for (e, &k) in eta.iter_mut().zip(&self.cell) {
                *e += of_cell[k as usize];
            }
        }
        eta
    }

    /// Each cell's columns and its sum of the rows' `v`.
    fn by_cell(&self, v: impl Iterator<Item = f64>) -> impl Iterator<Item = (&[usize], f64)> {
        let mut sums = vec![0.0; self.cells.len()];
        for (v, &k) in v.zip(&self.cell) {
            sums[k as usize] += v;
        }
        self.cells.iter().map(Vec::as_slice).zip(sums)
    }

    /// `X' r`.
    pub fn tr_mul(&self, r: &DVector<f64>) -> DVector<f64> {
        let pd = self.dense.ncols();
        let mut g = DVector::zeros(self.ncols);
        g.rows_mut(0, pd).copy_from(&self.dense.tr_mul(r));
        if self.ncols > pd {
            for (columns, sum) in self.by_cell(r.iter().copied()) {
                for &c in columns {
                    g[c] += sum;
                }
            }
        }
        g
    }

    /// `X' diag(w) X`, the dense block from `(sqrt(w) X)'(sqrt(w) X)` in the
    /// precision of `xw`, a buffer the dense block's shape; the factor blocks
    /// from the cells' sums.
    pub fn weighted_gram<T>(&self, w: &DVector<f64>, xw: &mut DMatrix<T>) -> DMatrix<f64>
    where
        T: RealField + Copy + AsPrimitive<f64>,
        f64: AsPrimitive<T>,
    {
        let pd = self.dense.ncols();
        let mut h = DMatrix::<f64>::zeros(self.ncols, self.ncols);
        let sqrt_w = w.map(f64::sqrt);
        for (mut out, x) in xw.column_iter_mut().zip(self.dense.column_iter()) {
            for ((o, &xi), &s) in out.iter_mut().zip(x.iter()).zip(sqrt_w.iter()) {
                *o = (xi * s).as_();
            }
        }
        // above the diagonal: dense × dense column, dense column × level, then
        // level × level
        for c in 0..pd {
            for a in 0..=c {
                h[(a, c)] = xw.column(a).dot(&xw.column(c)).as_();
            }
        }
        for (j, x) in self.dense.column_iter().enumerate() {
            for (columns, sum) in self.by_cell(w.iter().zip(x.iter()).map(|(w, x)| w * x)) {
                for &c in columns {
                    h[(j, c)] += sum;
                }
            }
        }
        for (columns, sum) in self.by_cell(w.iter().copied()) {
            for (a, &c) in columns.iter().enumerate() {
                for &c2 in &columns[a..] {
                    h[(c, c2)] += sum;
                }
            }
        }
        h.fill_lower_triangle_with_upper_triangle();
        h
    }
}

/// Weight of row `i` (1 without weights).
#[inline]
fn weight(weights: Option<&[f64]>, i: usize) -> f64 {
    weights.map_or(1.0, |w| w[i])
}

/// The Cholesky factor of a penalized Hessian, given with its sums over `n`
/// rows in `single` precision; `double` gives it again in double, for when the
/// first's rounding could decide the factor. A sum's error is at most `n`
/// times the precision of its column's own sum of squares, so each pivot, what
/// the columns before it leave of a column's, must be above that. Collinear
/// covariates and many samples bring it below, and the step of the rounded
/// Hessian need not go uphill. `None` when singular.
pub fn factor_hessian(
    n: usize,
    single: DMatrix<f64>,
    double: impl FnOnce() -> DMatrix<f64>,
) -> Option<Cholesky<f64, Dyn>> {
    let error = n as f64 * f64::from(f32::EPSILON);
    let sums = single.diagonal();
    (single.cholesky())
        .filter(|f| {
            let pivots = f.l_dirty().diagonal();
            (pivots.iter().zip(&sums)).all(|(l, s)| l * l > error * s)
        })
        .or_else(|| double().cholesky())
}

/// Added to every pivot of a penalized Hessian.
pub const JITTER: f64 = 1e-10;

/// The ridge on the coefficients of `k` logits on `q` columns each, one after
/// the other: on all but the intercepts, their first.
pub fn penalties(k: usize, q: usize, ridge: f64) -> impl Iterator<Item = f64> {
    (0..k * q).map(move |a| if a % q == 0 { 0.0 } else { ridge })
}

/// A penalized logit at the coefficients `beta`.
pub struct Fitted<P> {
    pub beta: DVector<f64>,
    /// The penalized log-likelihood.
    pub value: f64,
    /// Each sample's probabilities.
    pub prob: P,
}

/// Newton's iterations from `f` to the penalized log-likelihood's maximum, as
/// `params` say: `at` evaluates it, and `step` gives a point's Newton step, whose
/// halving keeps it from falling. `None` when the iterations allowed do not
/// reach the maximum, or there is no step.
pub fn newton<P>(
    mut f: Fitted<P>,
    params: &LogitParams,
    at: impl Fn(DVector<f64>) -> Fitted<P>,
    mut step: impl FnMut(&Fitted<P>) -> Option<DVector<f64>>,
) -> Option<Fitted<P>> {
    for _ in 0..params.max_iter {
        let step = step(&f)?;
        let next = (0..30)
            .map(|halvings| at(&f.beta + &step * 0.5f64.powi(halvings)))
            .find(|next| next.value.is_finite() && next.value >= f.value - 1e-12);
        let Some(next) = next else { return Some(f) };
        let gain = (next.value - f.value).abs();
        f = next;
        if gain <= params.tol * (1.0 + f.value.abs()) {
            return Some(f);
        }
    }
    None
}

/// The penalized Bernoulli log-likelihood at `beta`.
fn log_lik(
    x: &Design,
    y: &[f64],
    weights: Option<&[f64]>,
    beta: DVector<f64>,
    ridge: f64,
) -> Fitted<DVector<f64>> {
    let mut prob = x.linear_predictor(&beta);
    let mut ll = 0.0;
    for (i, (t, &yi)) in prob.iter_mut().zip(y).enumerate() {
        // p = sigmoid(t) and -log(1 - p) = log(1 + exp(t)), stable for large
        // |t|, from one exponential
        let small = (-t.abs()).exp();
        let log1pexp = t.max(0.0) + small.ln_1p();
        ll += weight(weights, i) * (yi * *t - log1pexp);
        *t = if *t >= 0.0 { 1.0 } else { small } / (1.0 + small);
    }
    let pen: f64 = beta.iter().skip(1).map(|b| b * b).sum();
    Fitted {
        beta,
        value: ll - 0.5 * ridge * pen,
        prob,
    }
}

/// Fit `y ~ Bernoulli(sigmoid(x beta))`, `y` in {0, 1}, each row's
/// log-likelihood scaled by its weight (`None`: all 1; a row of weight 0 is
/// left out), by Newton with step halving, as `params` say. Column 0 of `x`
/// is the intercept (not penalized). Newton starts from `start` (its leading
/// coefficients; the rest 0), such as the fit on the first columns of `x`, or
/// else from the intercept-only fit. Returns `beta`; `None` when the iterations
/// allowed do not reach the optimum, or it is not unique.
pub fn fit_logit(
    x: &Design,
    y: &[f64],
    weights: Option<&[f64]>,
    params: &LogitParams,
    start: Option<&DVector<f64>>,
) -> Option<DVector<f64>> {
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
    let pen: Vec<f64> = penalties(1, d, ridge).collect();
    let mut xw = DMatrix::<f32>::zeros(n, x.dense.ncols());
    let at = |beta| log_lik(x, y, weights, beta, ridge);
    let step = |f: &Fitted<DVector<f64>>| {
        let resid = DVector::from_iterator(
            n,
            y.iter()
                .zip(f.prob.iter())
                .enumerate()
                .map(|(i, (yi, pi))| weight(weights, i) * (yi - pi)),
        );
        let wt = DVector::from_iterator(
            n,
            (f.prob.iter().enumerate())
                .map(|(i, pi)| weight(weights, i) * (pi * (1.0 - pi)).max(1e-10)),
        );
        let mut grad = x.tr_mul(&resid);
        for a in 0..d {
            grad[a] -= pen[a] * f.beta[a];
        }
        let penalized = |mut hess: DMatrix<f64>| {
            for a in 0..d {
                hess[(a, a)] += pen[a] + JITTER;
            }
            hess
        };
        let hess = penalized(x.weighted_gram(&wt, &mut xw));
        let factor = factor_hessian(n, hess, || {
            let mut xw = DMatrix::<f64>::zeros(n, x.dense.ncols());
            penalized(x.weighted_gram(&wt, &mut xw))
        });
        Some(factor?.solve(&grad))
    };
    Some(newton(at(beta), params, at, step)?.beta)
}

/// How a selected variant's genotype enters the propensity design: as a factor
/// whose levels are the intervals between `cuts` (sorted). A value falls in level
/// `#{cuts < value}`; level 0 is the reference and gets no column.
#[derive(Debug, Clone)]
pub struct FactorCoding {
    cuts: Vec<f64>,
}

impl FactorCoding {
    /// Each distinct training value is its own level, with cut points at the
    /// midpoints between them, so an unseen test value maps to the nearest
    /// seen one.
    pub fn learn(train: impl Iterator<Item = f64>) -> Self {
        let mut v: Vec<f64> = train.collect();
        v.sort_by(f64::total_cmp);
        v.dedup();
        Self {
            cuts: v.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect(),
        }
    }

    /// Number of indicator columns (levels minus the reference).
    pub fn ncols(&self) -> usize {
        self.cuts.len()
    }

    /// Level index of one value.
    pub fn level(&self, x: f64) -> usize {
        self.cuts.partition_point(|&c| c < x)
    }
}

/// Each of `genotypes` coded on the samples `train`.
fn factor_codings(genotypes: &[&[f64]], train: &[usize]) -> Vec<FactorCoding> {
    (genotypes.iter())
        .map(|g| FactorCoding::learn(train.iter().map(|&i| g[i])))
        .collect()
}

/// Training and held-out rows of each cross-fitting fold, computed once.
#[derive(Debug, Clone, PartialEq)]
pub struct Folds {
    pub train: Vec<Vec<usize>>,
    pub test: Vec<Vec<usize>>,
}

impl Folds {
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

    /// These designs with each column of `genotypes` added as a factor, coded
    /// on each fold's training rows. The dense blocks are shared, not copied.
    pub fn with_factors(&self, genotypes: &[&[f64]]) -> Self {
        let designs = self
            .designs
            .iter()
            .zip(&self.folds.train)
            .zip(&self.folds.test)
            .map(|(((xtr, xte), train), test)| {
                let codings = factor_codings(genotypes, train);
                (
                    Design::new(xtr.dense.clone(), &codings, genotypes, train),
                    Design::new(xte.dense.clone(), &codings, genotypes, test),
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

/// A fold's fit did not reach its optimum ([`fit_logit`]).
#[derive(Debug)]
pub struct Unfinished;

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
) -> [Result<Option<CrossFit>, Unfinished>; K] {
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
        let usable = |a: &&[bool]| weights.is_none() || both_arms_weighted(a);
        let Some(a) = exposures[c].filter(usable) else {
            return Ok(None);
        };
        let fits: Option<Vec<(Vec<f64>, DVector<f64>)>> = (0..folds.len())
            .into_par_iter()
            .map(|f| {
                let (xtr, xte) = &designs.designs[f];
                let train = &folds.train[f];
                let ytr: Vec<f64> = train.iter().map(|&i| f64::from(a[i])).collect();
                let wtr: Option<Vec<f64>> = weights.map(|w| train.iter().map(|&i| w[i]).collect());
                let start = starts[c].map(|s| &s[f]);
                let beta = fit_logit(xtr, &ytr, wtr.as_deref(), params, start)?;
                let pred = xte.linear_predictor(&beta).map(sigmoid).data.into();
                Some((pred, beta))
            })
            .collect();
        let mut e = vec![0.0; n];
        let mut coef = Vec::with_capacity(folds.len());
        for (test, (pred, beta)) in folds.test.iter().zip(fits.ok_or(Unfinished)?) {
            for (&i, v) in test.iter().zip(pred) {
                e[i] = v;
            }
            coef.push(beta);
        }
        Ok(Some(CrossFit { e, coef }))
    })
}

#[cfg(test)]
mod tests;
