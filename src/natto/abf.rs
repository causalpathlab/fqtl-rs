//! Aggregating the two cut-point effects of a variant: one effect, with
//! approximate Bayes factor (Wakefield) weights; one z, the joint Wald test of
//! both cuts; and one Bayes factor, also of both cuts jointly.
//!
//! The Wald z (`z_wald`) is not the ABF-weighted effect over its IJ se: the
//! weights favour the cut with the larger |z|, so that ratio is inflated under
//! the null (mean z^2 about 1.3 with calibrated cuts). The Wald test has the
//! right null distribution and, on the NATTO benchmark, the same recall.

use super::ipw::{ij_cov, ij_var, Contrast};
use crate::stats::{chi2_2df_to_z, normalize_log_weights};

/// `log ABF` of effect vs no effect for estimate `theta` with variance `v`,
/// under a `N(0, w0)` prior on the effect.
pub fn log_abf(theta: f64, v: f64, w0: f64) -> f64 {
    let z2 = theta * theta / v;
    0.5 * (v / (v + w0)).ln() + 0.5 * z2 * w0 / (v + w0)
}

/// Aggregate of one variant's cut effects.
#[derive(Debug, Clone)]
pub struct Aggregate {
    pub theta: f64,
    pub var: f64,
    pub z_wald: f64,
    /// `log BF` of an effect at the tested cuts against none; `-inf` without a
    /// usable cut.
    pub log_bf: f64,
    /// ABF weight per input cut (0 for a dropped cut).
    pub weights: Vec<f64>,
}

/// A contrast's IJ variance when that is positive and finite.
fn usable_var(c: &Contrast) -> Option<f64> {
    Some(c.ij_var()).filter(|&v| v > 0.0 && v.is_finite())
}

/// Combine the available cuts (`None` = dropped), each given as its reported
/// contrast and the contrast it is tested by (NATTO tests by the
/// overlap-weighted one): weights `w_c ∝ ABF_c` of the reported effects,
/// held fixed; `theta = sum w_c theta_c`; combined influence function
/// `psi = sum w_c psi_c`, so the IJ variance accounts for the cut
/// covariance. `z_wald` is the joint Wald z of the tested contrasts of the
/// cuts usable in both (a positive, finite variance), with the sign of
/// `theta`, and `log_bf` their joint Bayes factor. With no cut available, the
/// variant gets `theta = 0`, infinite variance and `z_wald = 0`.
pub fn aggregate(cuts: &[Option<(&Contrast, &Contrast)>], w0: f64) -> Aggregate {
    // per cut, its reported and tested contrasts with their variances when
    // both are usable; other cuts carry no weight and are not tested
    type Usable<'a> = ((&'a Contrast, f64), (&'a Contrast, f64));
    let usable: Vec<Option<Usable>> = (cuts.iter())
        .map(|c| {
            let (e, t) = (*c)?;
            Some(((e, usable_var(e)?), (t, usable_var(t)?)))
        })
        .collect();
    let labf: Vec<f64> = usable
        .iter()
        .map(|u| u.map_or(f64::NEG_INFINITY, |((c, v), _)| log_abf(c.theta, v, w0)))
        .collect();
    let Some(weights) = normalize_log_weights(&labf) else {
        return Aggregate {
            theta: 0.0,
            var: f64::INFINITY,
            z_wald: 0.0,
            log_bf: f64::NEG_INFINITY,
            weights: vec![0.0; cuts.len()],
        };
    };

    let n = cuts.iter().flatten().next().map_or(0, |(c, _)| c.psi.len());
    let mut psi = vec![0.0; n];
    let mut theta = 0.0;
    for (c, &w) in cuts.iter().zip(&weights) {
        if let Some((c, _)) = c {
            theta += w * c.theta;
            for (p, q) in psi.iter_mut().zip(&c.psi) {
                *p += w * q;
            }
        }
    }
    let var = ij_var(&psi);
    let tested: Vec<(&Contrast, f64)> = usable.iter().flatten().map(|&(_, t)| t).collect();
    let (z, log_bf) = joint(&tested, w0);
    let z_wald = z.copysign(theta);
    Aggregate {
        theta,
        var,
        z_wald,
        log_bf,
        weights,
    }
}

/// `|z|` of the joint Wald test that every cut effect is zero, and the log
/// Bayes factor of effects at the cuts against none, given each cut with its
/// (positive, finite) IJ variance. Each cut is first referred to Student's `t`
/// on its own degrees of freedom and taken to the normal `z` of the same
/// p-value; two cuts are then tested jointly on 2 degrees of freedom with the
/// correlation of their influence functions, so a cut on few degrees of
/// freedom cannot weaken one on many. Two nearly collinear cuts (squared
/// correlation above `1 - 1e-8`) are taken as one: the cut with the larger
/// `|z|`.
fn joint(cuts: &[(&Contrast, f64)], w0: f64) -> (f64, f64) {
    let one = |z: f64, v: f64| (z.abs(), log_abf(z * v.sqrt(), v, w0));
    match *cuts {
        [] => (0.0, f64::NEG_INFINITY),
        [(c, v)] => one(c.z(v), v),
        [(c1, v1), (c2, v2)] => {
            let (z1, z2) = (c1.z(v1), c2.z(v2));
            let rho = ij_cov(&c1.psi, &c2.psi) / (v1 * v2).sqrt();
            if 1.0 - rho * rho <= 1e-8 {
                let larger = if z1.abs() >= z2.abs() {
                    (z1, v1)
                } else {
                    (z2, v2)
                };
                return one(larger.0, larger.1);
            }
            let q = (z1 * z1 - 2.0 * rho * z1 * z2 + z2 * z2) / (1.0 - rho * rho);
            (chi2_2df_to_z(q), log_abf_2(q, (z1, v1), (z2, v2), rho, w0))
        }
        _ => panic!("joint: at most two cuts"),
    }
}

/// [`log_abf`] of two estimates, each given as `(z, variance)` with their
/// correlation `rho`, under independent `N(0, w0)` priors on the two effects:
/// no mode of action is favoured, as an additive effect gives the cuts the
/// same sign and one of a single copy opposite signs. `q`: their Wald
/// statistic `x' V^-1 x`. An effect seen at both cuts has the evidence of
/// both, which an average of the two cuts' Bayes factors would not give it.
fn log_abf_2(q: f64, (z1, v1): (f64, f64), (z2, v2): (f64, f64), rho: f64, w0: f64) -> f64 {
    let (x1, x2) = (z1 * v1.sqrt(), z2 * v2.sqrt());
    let c = rho * (v1 * v2).sqrt();
    let det = v1 * v2 - c * c;
    // the same under V + w0 I, the estimates' variance with the effects
    let (a, b) = (v1 + w0, v2 + w0);
    let det1 = a * b - c * c;
    let q1 = (b * x1 * x1 - 2.0 * c * x1 * x2 + a * x2 * x2) / det1;
    0.5 * (det / det1).ln() + 0.5 * (q - q1)
}

#[cfg(test)]
mod tests;
