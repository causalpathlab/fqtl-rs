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

const MAX_ITER: usize = 100;
const TOL: f64 = 1e-8;

#[inline]
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Penalized Bernoulli log-likelihood and the linear predictor it used.
fn log_lik(x: &DMatrix<f64>, y: &[f64], beta: &DVector<f64>, ridge: f64) -> (f64, DVector<f64>) {
    let eta = x * beta;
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

/// Fit `y ~ Bernoulli(sigmoid(x beta))`, `y` in {0, 1}. Column 0 of `x` is the
/// intercept (not penalized). Returns `beta`.
pub fn fit_logit(x: &DMatrix<f64>, y: &[f64], ridge: f64) -> DVector<f64> {
    let (n, d) = x.shape();
    debug_assert_eq!(n, y.len());

    // start from the intercept-only fit
    let ybar = (y.iter().sum::<f64>() / n as f64).clamp(1e-4, 1.0 - 1e-4);
    let mut beta = DVector::zeros(d);
    beta[0] = (ybar / (1.0 - ybar)).ln();
    let (mut ll, mut eta) = log_lik(x, y, &beta, ridge);

    let mut pen = DVector::from_element(d, ridge);
    pen[0] = 0.0;
    let mut xw = x.clone();

    for _ in 0..MAX_ITER {
        let p = eta.map(sigmoid);
        let resid = DVector::from_iterator(n, y.iter().zip(p.iter()).map(|(yi, pi)| yi - pi));
        let sqrt_w = p.map(|pi| (pi * (1.0 - pi)).max(1e-10).sqrt());
        // X' diag(w) X as (sqrt(w) X)'(sqrt(w) X)
        xw.copy_from(x);
        for mut col in xw.column_iter_mut() {
            col.component_mul_assign(&sqrt_w);
        }
        let mut hess = xw.tr_mul(&xw);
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
                improved = (ll_new - ll).abs() > TOL * (1.0 + ll_new.abs());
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
fn round6(x: f64) -> f64 {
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
    pub fn build(&self, w: &DMatrix<f64>, etas: &[Vec<f64>], rows: &[usize]) -> DMatrix<f64> {
        let mut x = DMatrix::zeros(rows.len(), self.ncols());
        for (r, &i) in rows.iter().enumerate() {
            x[(r, 0)] = 1.0;
            let mut c = 1;
            for (k, (&m, &s)) in self.w_mean.iter().zip(&self.w_sd).enumerate() {
                if s > 0.0 {
                    x[(r, c)] = (w[(i, k)] - m) / s;
                    c += 1;
                }
            }
            for (f, e) in self.factors.iter().zip(etas) {
                let lv = f.level(e[i]);
                if lv > 0 {
                    x[(r, c + lv - 1)] = 1.0;
                }
                c += f.ncols();
            }
        }
        x
    }
}

/// Cross-fitted propensities `Pr(A_i = 1 | covariates)` of several binary
/// exposures sharing one set of covariates (the cuts of one variant). Each
/// fold's design is built once and reused by every exposure; folds run in
/// parallel. `None` exposures are skipped (and return `None`).
pub fn crossfit_propensities<const K: usize>(
    exposures: [Option<&[bool]>; K],
    w: &DMatrix<f64>,
    etas: &[Vec<f64>],
    folds: &Folds,
    max_levels: usize,
    ridge: f64,
) -> [Option<Vec<f64>>; K] {
    let n = w.nrows();
    let per_fold: Vec<[Option<Vec<f64>>; K]> = (0..folds.len())
        .into_par_iter()
        .map(|f| {
            let (train, test) = (&folds.train[f], &folds.test[f]);
            let builder = DesignBuilder::learn(w, etas, train, max_levels);
            let xtr = builder.build(w, etas, train);
            let xte = builder.build(w, etas, test);
            exposures.map(|a| {
                a.map(|a| {
                    let ytr: Vec<f64> = train.iter().map(|&i| a[i] as u8 as f64).collect();
                    let beta = fit_logit(&xtr, &ytr, ridge);
                    (&xte * beta).iter().map(|&t| sigmoid(t)).collect()
                })
            })
        })
        .collect();
    std::array::from_fn(|c| {
        exposures[c].map(|_| {
            let mut e = vec![0.0; n];
            for (f, preds) in per_fold.iter().enumerate() {
                let pred = preds[c].as_ref().expect("fitted exposure");
                for (&i, &v) in folds.test[f].iter().zip(pred) {
                    e[i] = v;
                }
            }
            e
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
        let beta = fit_logit(&x, &a, 0.0);
        let expect = [0.25, 0.5, 0.75];
        for (i, t) in (&x * beta).iter().enumerate() {
            let e = expect[groups[i] as usize];
            assert!((sigmoid(*t) - e).abs() < 1e-5, "row {i}");
        }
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
