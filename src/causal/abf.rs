//! Aggregating the two cut-point effects of a variant into one z-score by
//! approximate Bayes factor (Wakefield) weights.

use super::ipw::{ij_var, z_score, Contrast};

/// `log ABF` of effect vs no effect for estimate `theta` with variance `v`,
/// under a `N(0, w0)` prior on the effect.
pub fn log_abf(theta: f64, v: f64, w0: f64) -> f64 {
    let z2 = theta * theta / v;
    0.5 * (v / (v + w0)).ln() + 0.5 * z2 * w0 / (v + w0)
}

/// Normalize log-weights: `exp(lw - max) / sum`. All `-inf` gives `None`.
pub fn normalize_log_weights(lw: &[f64]) -> Option<Vec<f64>> {
    let mx = lw.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !mx.is_finite() {
        return None;
    }
    let raw: Vec<f64> = lw.iter().map(|l| (l - mx).exp()).collect();
    let tot: f64 = raw.iter().sum();
    Some(raw.iter().map(|r| r / tot).collect())
}

/// Aggregate of one variant's cut effects.
#[derive(Debug, Clone)]
pub struct Aggregate {
    pub theta: f64,
    pub var: f64,
    pub z: f64,
    /// ABF weight per input cut (0 for a dropped cut).
    pub weights: Vec<f64>,
}

/// Combine the available cuts (`None` = dropped): weights `w_c ∝ ABF_c`, held
/// fixed; `theta = sum w_c theta_c`; combined influence function
/// `psi = sum w_c psi_c`, so the IJ variance accounts for the cut covariance.
/// With no cut available, the variant gets `z = 0`.
pub fn aggregate(cuts: &[Option<&Contrast>], w0: f64) -> Aggregate {
    let labf: Vec<f64> = cuts
        .iter()
        .map(|c| match c {
            Some(c) => {
                let v = c.ij_var();
                if v > 0.0 && v.is_finite() {
                    log_abf(c.theta, v, w0)
                } else {
                    f64::NEG_INFINITY
                }
            }
            None => f64::NEG_INFINITY,
        })
        .collect();
    let Some(weights) = normalize_log_weights(&labf) else {
        return Aggregate {
            theta: 0.0,
            var: f64::INFINITY,
            z: 0.0,
            weights: vec![0.0; cuts.len()],
        };
    };

    let n = cuts.iter().flatten().next().map_or(0, |c| c.psi.len());
    let mut psi = vec![0.0; n];
    let mut theta = 0.0;
    for (c, &w) in cuts.iter().zip(&weights) {
        if let Some(c) = c {
            theta += w * c.theta;
            for (p, q) in psi.iter_mut().zip(&c.psi) {
                *p += w * q;
            }
        }
    }
    let var = ij_var(&psi);
    Aggregate {
        theta,
        var,
        z: z_score(theta, var),
        weights,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contrast(theta: f64, psi: Vec<f64>) -> Contrast {
        Contrast { theta, psi }
    }

    #[test]
    fn single_cut_passes_through() {
        let c = contrast(0.5, vec![1.0, -1.0, 2.0, -2.0]);
        let a = aggregate(&[Some(&c), None], 0.04);
        assert_eq!(a.weights, vec![1.0, 0.0]);
        assert!((a.theta - 0.5).abs() < 1e-12);
        assert!((a.var - c.ij_var()).abs() < 1e-12);
    }

    #[test]
    fn stronger_cut_dominates() {
        let n = 400;
        let psi: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let strong = contrast(0.5, psi.clone());
        let weak = contrast(0.01, psi);
        let a = aggregate(&[Some(&strong), Some(&weak)], 0.04);
        assert!(a.weights[0] > 0.99, "{:?}", a.weights);
    }

    #[test]
    fn nothing_available_is_null() {
        let a = aggregate(&[None, None], 0.04);
        assert_eq!(a.z, 0.0);
    }
}
