//! AIPW contrast of two potential-outcome means, with its influence function.
//!
//! The estimator is the normalized (Hájek-weighted) AIPW: the residual terms
//! are weighted by `A/e` and `(1-A)/(1-e)` normalized to mean one within each
//! arm. It is doubly robust: consistent if either the propensity `e` or the
//! arm regressions `mu_a(W) = E[Y | A = a, W]` are correct. With any constant
//! `mu_a` it is exactly the Hájek contrast, which by Proposition 1 of the
//! chickpea paper is unbiased whenever the propensity is correct.
//!
//! NATTO passes one expected outcome shared by both arms (`mu_1 = mu_0 = m`),
//! so its double robustness covers the null test only: the effect itself is
//! consistent only if the propensity is correct.

use crate::stats::t_to_z;

/// Effect estimate of one binary exposure with its influence function.
#[derive(Debug, Clone)]
pub struct Contrast {
    pub theta: f64,
    /// `psi_i`, mean zero; IJ variance is `sum psi^2 / n^2`.
    pub psi: Vec<f64>,
    /// Degrees of freedom of that variance, for a small-sample test
    /// ([`Contrast::z`]); infinite for a normal one.
    pub df: f64,
}

impl Contrast {
    /// A contrast tested on the normal reference (infinite `df`).
    pub fn normal(theta: f64, psi: Vec<f64>) -> Self {
        Self {
            theta,
            psi,
            df: f64::INFINITY,
        }
    }

    /// `z` of the test of `theta = 0` given its IJ variance `var`, with
    /// Student's `t` on [`Contrast::df`] as the reference: the normal `z` of
    /// the same p-value, with the sign of `theta`.
    pub fn z(&self, var: f64) -> f64 {
        t_to_z(z_score(self.theta, var), self.df)
    }

    /// Infinitesimal-jackknife variance `n^-2 sum psi_i^2`.
    pub fn ij_var(&self) -> f64 {
        ij_var(&self.psi)
    }

    /// The contrast of a subset of `n` samples, at `positions` (ascending),
    /// carried on all `n`: `psi` scaled by `n / m` there and 0 elsewhere, so
    /// that its IJ variance, and its covariance with another contrast on the
    /// same `n` samples, are the subset's.
    pub fn spread(mut self, positions: &[usize], n: usize) -> Self {
        let m = positions.len();
        if m == n {
            return self;
        }
        let scale = n as f64 / m as f64;
        let mut psi = vec![0.0; n];
        for (&k, &v) in positions.iter().zip(&self.psi) {
            psi[k] = scale * v;
        }
        self.psi = psi;
        self
    }
}

/// Infinitesimal-jackknife variance of an estimate with influence function
/// `psi`: `n^-2 sum psi_i^2`.
pub fn ij_var(psi: &[f64]) -> f64 {
    ij_cov(psi, psi)
}

/// Infinitesimal-jackknife covariance of two estimates with influence
/// functions `a` and `b` on the same samples: `n^-2 sum a_i b_i`.
pub fn ij_cov(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (n * n)
}

/// `theta / sqrt(var)`, or 0 when the variance is not positive and finite.
pub fn z_score(theta: f64, var: f64) -> f64 {
    if var > 0.0 && var.is_finite() {
        theta / var.sqrt()
    } else {
        0.0
    }
}

/// Normalized AIPW contrast `theta = mean(mu1 - mu0) + R1 - R0`, with
/// `R1 = sum A (Y - mu1)/e / sum A/e` and
/// `R0 = sum (1-A)(Y - mu0)/(1-e) / sum (1-A)/(1-e)`.
///
/// Influence function (propensity and arm regressions treated as fixed, as
/// under cross-fitting), with `s1 = mean(A/e)` and `s0 = mean((1-A)/(1-e))`:
/// `psi_i = (mu1_i - mu0_i - mean(mu1 - mu0))
///        + (A_i/e_i)(Y_i - mu1_i - R1)/s1 - ((1-A_i)/(1-e_i))(Y_i - mu0_i - R0)/s0`.
///
/// `mu = None` stands for `mu_1 = mu_0 = 0`: the Hájek contrast, computed with
/// the same floating-point operations as the Hájek formula (identical values,
/// up to the sign of a zero).
///
/// `mu` must be cross-fitted (each sample predicted out of fold), or `psi`,
/// which treats it as fixed, understates the variance. Both arms must be
/// non-empty, or `theta` and `psi` are NaN.
pub fn estimate_aipw(y: &[f64], a: &[bool], e: &[f64], mu: Option<(&[f64], &[f64])>) -> Contrast {
    let n = y.len();
    assert!(a.len() == n && e.len() == n, "y, a and e differ in length");
    if let Some((mu1, mu0)) = mu {
        assert!(
            mu1.len() == n && mu0.len() == n,
            "arm regressions differ in length from y"
        );
    }
    let mu_at = |i: usize| mu.map_or((0.0, 0.0), |(mu1, mu0)| (mu1[i], mu0[i]));
    let (mut sw1, mut sr1, mut sw0, mut sr0, mut sum_diff) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let (mu1, mu0) = mu_at(i);
        sum_diff += mu1 - mu0;
        if a[i] {
            let w = 1.0 / e[i];
            sw1 += w;
            sr1 += w * (y[i] - mu1);
        } else {
            let w = 1.0 / (1.0 - e[i]);
            sw0 += w;
            sr0 += w * (y[i] - mu0);
        }
    }
    let mean_diff = sum_diff / n as f64;
    let (r1, r0) = (sr1 / sw1, sr0 / sw0);
    let (s1, s0) = (sw1 / n as f64, sw0 / n as f64);
    let psi = (0..n)
        .map(|i| {
            let (mu1, mu0) = mu_at(i);
            let resid = if a[i] {
                (y[i] - mu1 - r1) / (e[i] * s1)
            } else {
                -(y[i] - mu0 - r0) / ((1.0 - e[i]) * s0)
            };
            (mu1 - mu0 - mean_diff) + resid
        })
        .collect();
    Contrast::normal(mean_diff + r1 - r0, psi)
}

/// Overlap-weighted AIPW contrast with an expected outcome `m` shared by both
/// arms (`None`: `m = 0`, the overlap-weighted Hájek contrast):
/// `theta = R1 - R0` with `R1 = sum A (1-e)(Y - m) / sum A (1-e)` and
/// `R0 = sum (1-A) e (Y - m) / sum (1-A) e` (Li, Morgan & Zaslavsky 2018).
///
/// Its target is the overlap-weighted effect, which is zero whenever the
/// exposure has no effect given the propensity's covariates, as the IPW
/// contrast's is; its weights are bounded by 1, so no sample dominates the
/// variance when a propensity is near 0 or 1. NATTO tests with it and reports
/// the IPW contrast ([`estimate_aipw`]).
///
/// Influence function (`e` and `m` fixed, as under cross-fitting), with
/// `s1 = mean(A(1-e))` and `s0 = mean((1-A)e)`:
/// `psi_i = A_i(1-e_i)(Y_i - m_i - R1)/s1 - (1-A_i)e_i(Y_i - m_i - R0)/s0`,
/// each arm's terms scaled by `sqrt(k / (k - 1))`, `k` the arm's effective
/// size under the weights (Kish), so that its variance is unbiased for a
/// weighted mean, as `n / (n - 1)` is for a plain one. `df` is Welch and
/// Satterthwaite's from the two arms' variances on `k - 1` each: at small
/// arms the normal reference makes the null z too wide.
/// With `m = None` the contrast is not orthogonal to the propensity, so
/// `psi`, which treats the cross-fitted `e` as known, leaves out the
/// propensity's estimation; estimating it lowers the variance (Hirano, Imbens
/// & Ridder 2003), so the IJ variance is then conservative.
/// Both arms must have positive weight, or `theta` and `psi` are NaN.
pub fn estimate_overlap(y: &[f64], a: &[bool], e: &[f64], m: Option<&[f64]>) -> Contrast {
    let n = y.len();
    assert!(a.len() == n && e.len() == n, "y, a and e differ in length");
    let resid = |i: usize| y[i] - m.map_or(0.0, |m| m[i]);
    // per arm (exposed, unexposed): sum w, sum w r, sum w^2
    let mut sums = [[0.0f64; 3]; 2];
    for (i, &x) in a.iter().enumerate() {
        let (w, r) = (overlap_weight(x, e[i]), resid(i));
        let s = &mut sums[usize::from(!x)];
        s[0] += w;
        s[1] += w * r;
        s[2] += w * w;
    }
    let mean = sums.map(|[sw, swr, _]| swr / sw);
    let share = sums.map(|[sw, _, _]| sw / n as f64);
    let ess = sums.map(|[sw, _, sw2]| kish(sw, sw2));
    // an arm of effective size 1 or less has no variance to correct: then the
    // normal reference, uncorrected
    let small_sample = ess.iter().all(|&k| k > 1.0);
    let scale = ess.map(|k| {
        if small_sample {
            (k / (k - 1.0)).sqrt()
        } else {
            1.0
        }
    });
    // per arm: sum psi^2, for the Welch df (the n^-2 cancels)
    let mut arm_ss = [0.0f64; 2];
    let psi: Vec<f64> = (0..n)
        .map(|i| {
            let arm = usize::from(!a[i]);
            let (w, r) = (overlap_weight(a[i], e[i]), resid(i));
            let p = scale[arm] * w * (r - mean[arm]) / share[arm];
            arm_ss[arm] += p * p;
            if a[i] {
                p
            } else {
                -p
            }
        })
        .collect();
    let df = if small_sample {
        let [v1, v0] = arm_ss;
        (v1 + v0).powi(2) / (v1 * v1 / (ess[0] - 1.0) + v0 * v0 / (ess[1] - 1.0))
    } else {
        f64::INFINITY
    };
    Contrast {
        theta: mean[0] - mean[1],
        psi,
        df,
    }
}

/// What the smaller arm has to compare under overlap weights (`1 - e` exposed,
/// `e` unexposed). It uses no outcome, so gating a cut on it cannot bias the
/// test.
pub struct Overlap {
    /// The sum of the weights: how many of its samples have a like in the other
    /// arm. Exposures that the covariates decide have next to none.
    pub total: f64,
    /// Kish's effective sample size, `(sum w)^2 / sum w^2`: how evenly the
    /// samples weigh, whatever their total.
    pub ess: f64,
}

impl Overlap {
    pub fn new(a: &[bool], e: &[f64]) -> Self {
        // per arm (exposed, unexposed): (sum w, sum w^2)
        let mut sums = [(0.0f64, 0.0f64); 2];
        for (&x, &e) in a.iter().zip(e) {
            let w = overlap_weight(x, e);
            let s = &mut sums[usize::from(!x)];
            s.0 += w;
            s.1 += w * w;
        }
        let [(w1, sq1), (w0, sq0)] = sums;
        Self {
            total: w1.min(w0),
            ess: kish(w1, sq1).min(kish(w0, sq0)),
        }
    }
}

/// Kish's effective size `(sum w)^2 / sum w^2` of weights with these sums; 0
/// with no weight.
fn kish(sw: f64, sw2: f64) -> f64 {
    if sw2 > 0.0 {
        sw * sw / sw2
    } else {
        0.0
    }
}

/// A sample's overlap weight: `1 - e` exposed, `e` unexposed.
fn overlap_weight(exposed: bool, e: f64) -> f64 {
    if exposed {
        1.0 - e
    } else {
        e
    }
}

#[cfg(test)]
mod tests;
