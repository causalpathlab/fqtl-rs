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
/// row's level rather than as columns of zeros and ones. Newton's Hessian
/// fills the factor blocks from per-level sums of the weights, and its dense
/// block in f32: the Hessian only steers Newton's steps, while the linear
/// predictor, gradient and likelihood stay f64, so the fit's fixed point is
/// the f64 optimum.
#[derive(Debug, Clone, PartialEq)]
pub struct Design {
    dense: DMatrix<f64>,
    /// `dense` in f32, for the Hessian.
    dense32: DMatrix<f32>,
    /// Per factor: each row's level, 0 the reference.
    levels: Vec<Vec<u32>>,
    /// Per factor: its first column in the design (the column of level 1).
    offsets: Vec<usize>,
    ncols: usize,
}

impl From<DMatrix<f64>> for Design {
    /// Every column dense.
    fn from(dense: DMatrix<f64>) -> Self {
        let ncols = dense.ncols();
        Self {
            dense32: dense.map(|v| v as f32),
            dense,
            levels: Vec::new(),
            offsets: Vec::new(),
            ncols,
        }
    }
}

impl Design {
    pub fn nrows(&self) -> usize {
        self.dense.nrows()
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Each factor's first design column and its rows' levels.
    fn factor_columns(&self) -> impl Iterator<Item = (usize, &Vec<u32>)> {
        self.offsets.iter().copied().zip(&self.levels)
    }

    /// The design as one dense matrix.
    pub fn to_dense(&self) -> DMatrix<f64> {
        let mut x = DMatrix::zeros(self.nrows(), self.ncols);
        x.columns_mut(0, self.dense.ncols()).copy_from(&self.dense);
        for (off, lv) in self.factor_columns() {
            for (i, &l) in lv.iter().enumerate() {
                if l > 0 {
                    x[(i, off + l as usize - 1)] = 1.0;
                }
            }
        }
        x
    }

    /// `X beta`.
    pub fn linear_predictor(&self, beta: &DVector<f64>) -> DVector<f64> {
        let pd = self.dense.ncols();
        let mut eta = &self.dense * beta.rows(0, pd);
        for (off, lv) in self.factor_columns() {
            for (e, &l) in eta.iter_mut().zip(lv) {
                if l > 0 {
                    *e += beta[off + l as usize - 1];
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
        for (off, lv) in self.factor_columns() {
            for (&ri, &l) in r.iter().zip(lv) {
                if l > 0 {
                    g[off + l as usize - 1] += ri;
                }
            }
        }
        g
    }

    /// `X' diag(w) X`, the dense block from `(sqrt(w) X)'(sqrt(w) X)` (`xw` a
    /// buffer the dense columns' shape); the factor blocks from per-level sums.
    fn weighted_gram(&self, w: &DVector<f64>, xw: &mut DMatrix<f32>) -> DMatrix<f64> {
        let pd = self.dense.ncols();
        let mut h = DMatrix::zeros(self.ncols, self.ncols);
        let sqrt_w = w.map(|v| v.sqrt() as f32);
        xw.copy_from(&self.dense32);
        for mut col in xw.column_iter_mut() {
            col.component_mul_assign(&sqrt_w);
        }
        h.view_mut((0, 0), (pd, pd))
            .copy_from(&xw.tr_mul(xw).map(f64::from));
        let factors: Vec<(usize, &Vec<u32>)> = self.factor_columns().collect();
        for (a, &(off, lv)) in factors.iter().enumerate() {
            // dense column × level: sum of w x over the level's rows
            for (j, x) in self.dense.column_iter().enumerate() {
                for ((&l, &wi), &xi) in lv.iter().zip(w.iter()).zip(x.iter()) {
                    if l > 0 {
                        h[(j, off + l as usize - 1)] += wi * xi;
                    }
                }
            }
            // level × level: the levels of one factor are disjoint
            for (&l, &wi) in lv.iter().zip(w.iter()) {
                if l > 0 {
                    let c = off + l as usize - 1;
                    h[(c, c)] += wi;
                }
            }
            // level × another factor's level: sum of w over their joint rows
            for &(off2, lv2) in &factors[a + 1..] {
                for ((&l, &l2), &wi) in lv.iter().zip(lv2).zip(w.iter()) {
                    if l > 0 && l2 > 0 {
                        h[(off + l as usize - 1, off2 + l2 as usize - 1)] += wi;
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

/// Penalized Bernoulli log-likelihood and the linear predictor it used.
fn log_lik(x: &Design, y: &[f64], beta: &DVector<f64>, ridge: f64) -> (f64, DVector<f64>) {
    let eta = x.linear_predictor(beta);
    let ll: f64 = eta
        .iter()
        .zip(y)
        .map(|(&t, &yi)| {
            // y log p + (1 - y) log(1 - p), written stably in eta
            let log1pexp = if t > 0.0 {
                t + (-t).exp().ln_1p()
            } else {
                t.exp().ln_1p()
            };
            yi * t - log1pexp
        })
        .sum();
    let pen: f64 = beta.iter().skip(1).map(|b| b * b).sum();
    (ll - 0.5 * ridge * pen, eta)
}

/// Fit `y ~ Bernoulli(sigmoid(x beta))`, `y` in {0, 1}, by Newton with step
/// halving, as `params` say. Column 0 of `x` is the intercept (not
/// penalized). Newton starts from `start` (its leading
/// coefficients; the rest 0), such as the fit on the first columns of `x`, or
/// else from the intercept-only fit. Returns `beta`.
pub fn fit_logit(
    x: &Design,
    y: &[f64],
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
            let ybar = (y.iter().sum::<f64>() / n as f64).clamp(1e-4, 1.0 - 1e-4);
            beta[0] = (ybar / (1.0 - ybar)).ln();
        }
    }
    let (mut ll, mut eta) = log_lik(x, y, &beta, ridge);

    let mut pen = DVector::from_element(d, ridge);
    pen[0] = 0.0;
    let mut xw = x.dense32.clone();

    for _ in 0..params.max_iter {
        let p = eta.map(sigmoid);
        let resid = DVector::from_iterator(n, y.iter().zip(p.iter()).map(|(yi, pi)| yi - pi));
        let wt = p.map(|pi| (pi * (1.0 - pi)).max(1e-10));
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
            let (ll_new, eta_new) = log_lik(x, y, &cand, ridge);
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
#[derive(Debug, Clone)]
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

    pub fn is_empty(&self) -> bool {
        self.test.is_empty()
    }
}

/// Propensity design for one variant: intercept, standardized numeric
/// covariates `w`, then each `eta` column one-hot coded (reference dropped).
/// Codings and standardization are learned from the training rows.
pub struct DesignBuilder {
    w_mean: Vec<f64>,
    w_sd: Vec<f64>,
    factors: Vec<FactorCoding>,
}

impl DesignBuilder {
    pub fn learn(w: &DMatrix<f64>, etas: &[Vec<f64>], train: &[usize], max_levels: usize) -> Self {
        let ntr = train.len().max(1) as f64;
        let (w_mean, w_sd) = w
            .column_iter()
            .map(|c| {
                let m = train.iter().map(|&i| c[i]).sum::<f64>() / ntr;
                let s = (train.iter().map(|&i| (c[i] - m).powi(2)).sum::<f64>() / ntr).sqrt();
                (m, if s > 1e-12 { s } else { 0.0 })
            })
            .unzip();
        let factors = etas
            .iter()
            .map(|e| FactorCoding::learn(train.iter().map(|&i| e[i]), max_levels))
            .collect();
        Self {
            w_mean,
            w_sd,
            factors,
        }
    }

    pub fn ncols(&self) -> usize {
        1 + self.w_sd.iter().filter(|&&s| s > 0.0).count()
            + self.factors.iter().map(FactorCoding::ncols).sum::<usize>()
    }

    /// Design rows for samples `rows`, in order.
    pub fn build(&self, w: &DMatrix<f64>, etas: &[Vec<f64>], rows: &[usize]) -> Design {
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
        let mut offsets = Vec::with_capacity(etas.len());
        let mut levels = Vec::with_capacity(etas.len());
        for (f, e) in self.factors.iter().zip(etas) {
            offsets.push(c);
            levels.push(rows.iter().map(|&i| f.level(e[i]) as u32).collect());
            c += f.ncols();
        }
        Design {
            dense32: dense.map(|v| v as f32),
            dense,
            levels,
            offsets,
            ncols: c,
        }
    }
}

/// The propensity designs of every fold, on its training and its test rows,
/// for one set of covariates: built once, shared by every exposure fitted on
/// those covariates.
#[derive(Debug, Clone, PartialEq)]
pub struct FoldDesigns {
    folds: Vec<(Design, Design)>,
}

impl FoldDesigns {
    /// Each fold's design on `w` and `etas`, its codings and standardization
    /// learned from the fold's training rows.
    pub fn new(w: &DMatrix<f64>, etas: &[Vec<f64>], folds: &Folds, max_levels: usize) -> Self {
        let folds = folds
            .train
            .par_iter()
            .zip(&folds.test)
            .map(|(train, test)| {
                let builder = DesignBuilder::learn(w, etas, train, max_levels);
                (builder.build(w, etas, train), builder.build(w, etas, test))
            })
            .collect();
        Self { folds }
    }
}

/// One exposure's cross-fitted propensities, and each fold's coefficients.
pub struct CrossFit {
    pub e: Vec<f64>,
    pub coef: Vec<DVector<f64>>,
}

/// Cross-fitted propensities `Pr(A_i = 1 | covariates)` of several binary
/// exposures sharing one set of covariates (the cuts of one variant), on the
/// `designs` of `folds`; an exposure's folds run in parallel, each fit
/// started from its `starts` (per fold; see [`fit_logit`]). `None` exposures
/// are skipped (and return `None`).
pub fn crossfit_propensities<const K: usize>(
    exposures: [Option<&[bool]>; K],
    starts: [Option<&[DVector<f64>]>; K],
    designs: &FoldDesigns,
    folds: &Folds,
    params: &LogitParams,
) -> [Option<CrossFit>; K] {
    assert_eq!(designs.folds.len(), folds.len(), "designs of other folds");
    let n: usize = folds.test.iter().map(Vec::len).sum();
    std::array::from_fn(|c| {
        exposures[c].map(|a| {
            let fits: Vec<(Vec<f64>, DVector<f64>)> = (0..folds.len())
                .into_par_iter()
                .map(|f| {
                    let (xtr, xte) = &designs.folds[f];
                    let ytr: Vec<f64> = folds.train[f]
                        .iter()
                        .map(|&i| f64::from(u8::from(a[i])))
                        .collect();
                    let beta = fit_logit(xtr, &ytr, params, starts[c].map(|s| &s[f]));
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

    #[test]
    fn saturated_factor_matches_group_frequencies() {
        // one 3-level factor: the MLE of Pr(A=1) in each group is its mean
        let groups = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        let a = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
        let w = DMatrix::<f64>::zeros(12, 0);
        let etas = vec![groups.to_vec()];
        let all: Vec<usize> = (0..12).collect();
        let b = DesignBuilder::learn(&w, &etas, &all, 8);
        assert_eq!(b.ncols(), 3);
        let x = b.build(&w, &etas, &all);
        let beta = fit_logit(
            &x,
            &a,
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
        let x = DesignBuilder::learn(&w, &etas, &all, 8).build(&w, &etas, &all);
        assert_eq!(x.ncols(), 3 + 3 + 2);
        let dense = Design::from(x.to_dense());
        let structured = fit_logit(&x, &y, &LogitParams::default(), None);
        let reference = fit_logit(&dense, &y, &LogitParams::default(), None);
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
        let narrow = DesignBuilder::learn(&w, &[], &all, 8).build(&w, &[], &all);
        let wide = DesignBuilder::learn(&w, &etas, &all, 8).build(&w, &etas, &all);
        let start = fit_logit(&narrow, &y, &LogitParams::default(), None);
        let warm = fit_logit(&wide, &y, &LogitParams::default(), Some(&start));
        let cold = fit_logit(&wide, &y, &LogitParams::default(), None);
        let e = |b: &DVector<f64>| wide.linear_predictor(b).map(sigmoid);
        let diff = (e(&warm) - e(&cold)).amax();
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
