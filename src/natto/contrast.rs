//! The contrast of a trait between the arms of one binary exposure, and how
//! much the arms overlap.
//!
//! Samples weigh by overlap (Li, Morgan & Zaslavsky 2018): `1 - e` exposed and
//! `e` unexposed, `e` the propensity. A weight is at most 1, so no sample
//! dominates the variance when its propensity is near 0 or 1, where an inverse
//! propensity weight would be large, and none has to be left out. The target is
//! the effect averaged over the covariates with weight `e (1 - e)`: the average
//! effect when it does not vary with them, and zero when there is none.

use crate::stats::{ser_log_bf, t_to_z};

/// A trait's difference between the arms of an exposure.
#[derive(Debug, Clone)]
pub struct Contrast {
    pub theta: f64,
    /// Infinitesimal-jackknife variance: `n^-2 sum psi_i^2`.
    pub var: f64,
    /// The normal z with the p-value of `theta / sqrt(var)` on Student's `t`.
    pub z: f64,
    /// The influence function `psi_i`, mean zero.
    pub psi: Vec<f64>,
}

impl Contrast {
    /// With `df` degrees of freedom of the variance (infinite: a normal
    /// reference); `None` when the variance is not positive and finite.
    pub fn new(theta: f64, psi: Vec<f64>, df: f64) -> Option<Self> {
        let var = ij_cov(&psi, &psi);
        (var > 0.0 && var.is_finite()).then(|| Self {
            theta,
            var,
            z: t_to_z(theta / var.sqrt(), df),
            psi,
        })
    }

    /// The log Bayes factor of an effect `N(0, w0)` against none, at the
    /// estimate that has this z.
    pub fn log_bf(&self, w0: f64) -> f64 {
        ser_log_bf(self.z / self.var.sqrt(), 1.0 / self.var, w0)
    }
}

/// Infinitesimal-jackknife covariance of two estimates with influence
/// functions `a` and `b` on the same samples: `n^-2 sum a_i b_i`.
pub fn ij_cov(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (n * n)
}

/// The overlap-weighted contrast of `y` between the arms of the exposure `a`
/// with propensities `e`, and an expected outcome `m` both arms share (`None`:
/// a constant): `theta = R1 - R0`, with `R1 = sum A (1-e)(Y - m) / sum A (1-e)`
/// and `R0 = sum (1-A) e (Y - m) / sum (1-A) e`.
///
/// Without an effect it is centred at zero if either `e` or `m` is right, so
/// the test is doubly robust. The effect is right if `e` is. Both must be
/// cross-fitted (each sample predicted out of fold): `psi` takes them as fixed.
///
/// With `s1 = mean(A(1-e))` and `s0 = mean((1-A)e)`,
/// `psi_i = A_i(1-e_i)(Y_i - m_i - R1)/s1 - (1-A_i)e_i(Y_i - m_i - R0)/s0`,
/// each arm's terms scaled by `sqrt(k / (k - 1))`, `k` the arm's effective
/// size under the weights (Kish), so that its variance is unbiased for a
/// weighted mean, as `n / (n - 1)` is for a plain one. The degrees of freedom
/// are Welch and Satterthwaite's from the two arms' variances on `k - 1` each:
/// at small arms the normal reference makes the null z too wide.
/// With `m = None` the contrast is not orthogonal to the propensity, so `psi`
/// leaves out its estimation; that lowers the variance (Hirano, Imbens &
/// Ridder 2003), so `var` is then conservative.
///
/// `None` when the variance is not positive and finite, or unknown, as in an
/// arm of effective size 1 or less.
pub fn estimate_overlap(y: &[f64], a: &[bool], e: &[f64], m: Option<&[f64]>) -> Option<Contrast> {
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
    let ess = sums.map(|[sw, _, sw2]| kish(sw, sw2));
    if ess.iter().any(|&k| k <= 1.0) {
        return None;
    }
    let mean = sums.map(|[sw, swr, _]| swr / sw);
    let share = sums.map(|[sw, _, _]| sw / n as f64);
    let scale = ess.map(|k| (k / (k - 1.0)).sqrt());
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
    let [v1, v0] = arm_ss;
    let df = (v1 + v0).powi(2) / (v1 * v1 / (ess[0] - 1.0) + v0 * v0 / (ess[1] - 1.0));
    Contrast::new(mean[0] - mean[1], psi, df)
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
