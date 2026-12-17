//! A variant's two cuts together: one effect, their average with approximate
//! Bayes factor (Wakefield) weights; one z, the joint Wald test that neither
//! has an effect; and one Bayes factor, of both jointly.
//!
//! The effect over its se is not a test: the weights favour the cut with the
//! larger |z|, which makes the ratio too wide without an effect (its mean
//! square is about 1.3 with calibrated cuts). `z` has the right null
//! distribution.

use super::contrast::{ij_cov, Contrast};
use super::rounds::NUM_CUTS;
use crate::stats::{chi2_2df_to_z, sigmoid};

/// Both cuts of one variant.
#[derive(Debug, Clone)]
pub struct Aggregate {
    pub theta: f64,
    pub var: f64,
    /// Joint Wald z, with the sign of `theta`; NaN without a cut, as nothing is
    /// then tested.
    pub z: f64,
    /// `log BF` of effects at the cuts against none; `-inf` without a cut.
    pub log_bf: f64,
    /// Each cut's weight in `theta` (0 for a dropped one).
    pub weights: [f64; NUM_CUTS],
}

/// The `cuts` (`None` = dropped) together, under independent `N(0, w0)` priors
/// on their effects: `theta = sum w_c theta_c`, the weights `w_c` proportional
/// to the cuts' Bayes factors and held fixed in its variance. With no cut,
/// `theta` is 0, the variance infinite and `z` NaN.
pub fn aggregate(cuts: &[Option<Contrast>; NUM_CUTS], w0: f64) -> Aggregate {
    let one = |c: &Contrast, weights| Aggregate {
        theta: c.theta,
        var: c.var,
        z: c.z,
        log_bf: c.log_bf(w0),
        weights,
    };
    match cuts {
        [None, None] => Aggregate {
            theta: 0.0,
            var: f64::INFINITY,
            z: f64::NAN,
            log_bf: f64::NEG_INFINITY,
            weights: [0.0, 0.0],
        },
        [Some(c), None] => one(c, [1.0, 0.0]),
        [None, Some(c)] => one(c, [0.0, 1.0]),
        [Some(c1), Some(c2)] => both(c1, c2, w0),
    }
}

/// Two cuts, tested jointly on 2 degrees of freedom with the correlation of
/// their influence functions. Each enters by its own `z`, already on its own
/// degrees of freedom, so one on few cannot weaken one on many. Two nearly
/// collinear cuts (squared correlation above `1 - 1e-8`) are tested as one: the
/// cut with the larger `|z|`.
fn both(c1: &Contrast, c2: &Contrast, w0: f64) -> Aggregate {
    let log_bfs = [c1.log_bf(w0), c2.log_bf(w0)];
    let w2 = sigmoid(log_bfs[1] - log_bfs[0]);
    let w1 = 1.0 - w2;
    let cov = ij_cov(&c1.psi, &c2.psi);
    let rho = cov / (c1.var * c2.var).sqrt();
    let (z, log_bf) = if 1.0 - rho * rho > 1e-8 {
        let x = [c1.z * c1.var.sqrt(), c2.z * c2.var.sqrt()];
        let (q, _) = wald_2(x, [c1.var, c2.var], cov);
        (chi2_2df_to_z(q), log_bf_2(x, [c1.var, c2.var], cov, w0))
    } else if c1.z.abs() >= c2.z.abs() {
        (c1.z.abs(), log_bfs[0])
    } else {
        (c2.z.abs(), log_bfs[1])
    };
    let theta = w1 * c1.theta + w2 * c2.theta;
    Aggregate {
        theta,
        var: w1 * w1 * c1.var + 2.0 * w1 * w2 * cov + w2 * w2 * c2.var,
        z: z.copysign(theta),
        log_bf,
        weights: [w1, w2],
    }
}

/// The Wald statistic `x' V^-1 x` of two estimates `x` with variances `v` and
/// covariance `cov`, and the determinant of `V`.
fn wald_2([x1, x2]: [f64; 2], [v1, v2]: [f64; 2], cov: f64) -> (f64, f64) {
    let det = v1 * v2 - cov * cov;
    (
        (v2 * x1 * x1 - 2.0 * cov * x1 * x2 + v1 * x2 * x2) / det,
        det,
    )
}

/// The log Bayes factor of two estimates `x`, with variances `v` and covariance
/// `cov`, under independent `N(0, w0)` priors on the two effects: no mode of
/// action is favoured, as an additive effect gives the cuts the same sign and
/// one of a single copy opposite signs. An effect seen at both cuts has the
/// evidence of both, which an average of the two cuts' Bayes factors would not
/// give it.
fn log_bf_2(x: [f64; 2], v: [f64; 2], cov: f64, w0: f64) -> f64 {
    let (q, det) = wald_2(x, v, cov);
    // the same under V + w0 I, the estimates' variance with the effects
    let (q1, det1) = wald_2(x, v.map(|v| v + w0), cov);
    0.5 * (det / det1).ln() + 0.5 * (q - q1)
}

#[cfg(test)]
mod tests;
