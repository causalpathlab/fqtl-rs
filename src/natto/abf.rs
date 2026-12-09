//! Aggregating the two cut-point effects of a variant into one effect and one
//! z-score: approximate Bayes factor (Wakefield) weights for the effect, and the
//! joint Wald test of both cuts for the z.
//!
//! The z is not the ABF-weighted effect over its IJ se: the weights favour the
//! cut with the larger |z|, so that ratio is inflated under the null (mean z^2
//! about 1.3 with calibrated cuts). The Wald test has the right null
//! distribution and, on the NATTO benchmark, the same recall.

use super::ipw::{ij_var, Contrast};
use crate::stats::normalize_log_weights;
use statrs::distribution::{ContinuousCDF, Normal};

/// `log ABF` of effect vs no effect for estimate `theta` with variance `v`,
/// under a `N(0, w0)` prior on the effect.
pub fn log_abf(theta: f64, v: f64, w0: f64) -> f64 {
    let z2 = theta * theta / v;
    0.5 * (v / (v + w0)).ln() + 0.5 * z2 * w0 / (v + w0)
}

/// Two-sided normal z with the same p-value as a chi-square statistic `t`
/// on `df` (1 or 2) degrees of freedom; 0 for `t <= 0`.
pub fn chi2_to_z(t: f64, df: usize) -> f64 {
    if t <= 0.0 || t.is_nan() {
        return 0.0;
    }
    match df {
        1 => t.sqrt(),
        2 => normal_upper_quantile_ln(-0.5 * t - std::f64::consts::LN_2),
        _ => panic!("chi2_to_z: df must be 1 or 2, got {df}"),
    }
}

/// `z` with `ln P(Z > z) = ln_tail`, `Z ~ N(0, 1)`, for `ln_tail <= ln 0.5`;
/// valid far beyond the range of `f64` probabilities.
fn normal_upper_quantile_ln(ln_tail: f64) -> f64 {
    if ln_tail > -700.0 {
        return -Normal::standard().inverse_cdf(ln_tail.exp());
    }
    // Newton on the asymptotic ln P(Z > z) = -z^2/2 - ln z - ln(2 pi)/2 + ln(1 - 1/z^2 + 3/z^4)
    let ln_q = |z: f64| {
        -0.5 * z * z - z.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
            + (1.0 - 1.0 / (z * z) + 3.0 / z.powi(4)).ln()
    };
    let mut z = (-2.0 * ln_tail).sqrt();
    for _ in 0..50 {
        // d/dz ln P(Z > z) ~ -z - 1/z
        let step = (ln_q(z) - ln_tail) / (z + 1.0 / z);
        z += step;
        if step.abs() < 1e-12 * z {
            break;
        }
    }
    z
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
/// The z is the joint Wald z of the available cuts (those with a positive,
/// finite variance), with the sign of `theta`. With no cut available, the
/// variant gets `z = 0`.
pub fn aggregate(cuts: &[Option<&Contrast>], w0: f64) -> Aggregate {
    let usable = |c: &Contrast| {
        let v = c.ij_var();
        (v > 0.0 && v.is_finite()).then_some(v)
    };
    let labf: Vec<f64> = cuts
        .iter()
        .map(|c| {
            c.and_then(|c| usable(c).map(|v| log_abf(c.theta, v, w0)))
                .unwrap_or(f64::NEG_INFINITY)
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
    // cuts with a degenerate variance carry no weight and are not tested
    let available: Vec<&Contrast> = cuts
        .iter()
        .flatten()
        .copied()
        .filter(|c| usable(c).is_some())
        .collect();
    let z = wald_z(&available).copysign(theta);
    Aggregate {
        theta,
        var,
        z,
        weights,
    }
}

/// `|z|` of the joint Wald test that every cut effect is zero, with the cut
/// covariance from the influence functions. Two nearly collinear cuts (squared
/// correlation above `1 - 1e-8`) are tested as one: the cut with the smaller
/// variance.
fn wald_z(cuts: &[&Contrast]) -> f64 {
    match cuts {
        [] => 0.0,
        [c] => chi2_to_z(c.theta * c.theta / c.ij_var(), 1),
        [c1, c2] => {
            let (v1, v2) = (c1.ij_var(), c2.ij_var());
            let n = c1.psi.len() as f64;
            let v12 = c1.psi.iter().zip(&c2.psi).map(|(a, b)| a * b).sum::<f64>() / (n * n);
            let det = v1 * v2 - v12 * v12;
            if det <= 1e-8 * v1 * v2 {
                return wald_z(&[if v1 <= v2 { c1 } else { c2 }]);
            }
            let (t1, t2) = (c1.theta, c2.theta);
            let t = (v2 * t1 * t1 - 2.0 * v12 * t1 * t2 + v1 * t2 * t2) / det;
            chi2_to_z(t, 2)
        }
        _ => panic!("wald_z: at most two cuts"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::natto::ipw::{estimate_aipw, z_score};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use rand_distr::{Distribution, StandardNormal};

    fn contrast(theta: f64, psi: Vec<f64>) -> Contrast {
        Contrast { theta, psi }
    }

    /// Both cut contrasts of a randomized dosage `G ~ Binomial(2, maf)` (true
    /// propensities, no confounding) with `Y = effect(G) + N(0, 1)`.
    fn cut_contrasts(n: usize, maf: f64, effect: fn(u8) -> f64, seed: u64) -> [Contrast; 2] {
        let mut rng = StdRng::seed_from_u64(seed);
        let g: Vec<u8> = (0..n)
            .map(|_| (rng.random::<f64>() < maf) as u8 + (rng.random::<f64>() < maf) as u8)
            .collect();
        let y: Vec<f64> = g
            .iter()
            .map(|&gi| {
                let eps: f64 = StandardNormal.sample(&mut rng);
                effect(gi) + eps
            })
            .collect();
        let e = [1.0 - (1.0 - maf).powi(2), maf * maf];
        std::array::from_fn(|c| {
            let a: Vec<bool> = g.iter().map(|&gi| gi as usize > c).collect();
            estimate_aipw(&y, &a, &vec![e[c]; n], None)
        })
    }

    fn null_z() -> Vec<f64> {
        (0..500)
            .map(|r| {
                let [c1, c2] = cut_contrasts(1_000, 0.3, |_| 0.0, 1_000 + r);
                aggregate(&[Some(&c1), Some(&c2)], 0.04).z
            })
            .collect()
    }

    fn assert_calibrated(z: &[f64], what: &str) {
        let n = z.len() as f64;
        let mean_z2 = z.iter().map(|v| v * v).sum::<f64>() / n;
        let tail = z.iter().filter(|v| v.abs() > 1.96).count() as f64 / n;
        assert!(
            (0.85..1.15).contains(&mean_z2),
            "{what}: mean z^2 {mean_z2}"
        );
        assert!(
            (0.03..0.075).contains(&tail),
            "{what}: P(|z| > 1.96) {tail}"
        );
    }

    #[test]
    fn chi2_to_z_matches_normal_quantiles() {
        assert_eq!(chi2_to_z(0.0, 2), 0.0);
        // 1 df: z^2 back to |z|
        assert!((chi2_to_z(1.959964f64.powi(2), 1) - 1.959964).abs() < 1e-6);
        // 2 df: p = exp(-t/2); p = 0.05 is |z| = 1.959964
        assert!((chi2_to_z(-2.0 * 0.05f64.ln(), 2) - 1.959964).abs() < 1e-6);
        // far tail: finite and increasing, close to the 1-df z for large t
        let (a, b) = (chi2_to_z(4_000.0, 2), chi2_to_z(5_000.0, 2));
        assert!(a.is_finite() && b > a, "{a} {b}");
        assert!((b - 5_000f64.sqrt()).abs() < 0.2, "{b}");
    }

    #[test]
    fn wald_single_cut_is_the_cut_z() {
        let c = contrast(-0.3, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
        let a = aggregate(&[None, Some(&c)], 0.04);
        let zc = z_score(c.theta, c.ij_var());
        assert!((a.z - zc).abs() < 1e-9, "{} vs {}", a.z, zc);
    }

    #[test]
    fn wald_sign_follows_the_effect() {
        let [c1, c2] = cut_contrasts(2_000, 0.3, |g| -0.3 * g as f64, 5);
        let a = aggregate(&[Some(&c1), Some(&c2)], 0.04);
        assert!(a.theta < 0.0 && a.z < 0.0, "theta {} z {}", a.theta, a.z);
    }

    #[test]
    fn wald_identical_cuts_fall_back_to_one_df() {
        let c = contrast(0.2, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
        let a = aggregate(&[Some(&c), Some(&c)], 0.04);
        let zc = z_score(c.theta, c.ij_var());
        assert!((a.z - zc).abs() < 1e-6, "{} vs {}", a.z, zc);
    }

    #[test]
    fn degenerate_cut_is_left_out_of_the_wald_test() {
        let good = contrast(0.3, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
        let flat = contrast(0.7, vec![0.0; 6]);
        let a = aggregate(&[Some(&good), Some(&flat)], 0.04);
        let zc = z_score(good.theta, good.ij_var());
        assert!((a.z - zc).abs() < 1e-9, "{} vs {}", a.z, zc);
        let b = aggregate(&[Some(&flat), Some(&flat)], 0.04);
        assert_eq!(b.z, 0.0);
    }

    #[test]
    fn chi2_to_z_is_continuous_and_increasing_in_the_far_tail() {
        // the switch to the asymptotic quantile is at ln P = -700, t ~ 1398.6
        let ts: Vec<f64> = (0..400).map(|k| 1_380.0 + 0.1 * k as f64).collect();
        let z: Vec<f64> = ts.iter().map(|&t| chi2_to_z(t, 2)).collect();
        for w in z.windows(2) {
            assert!(w[1] > w[0], "not increasing: {} -> {}", w[0], w[1]);
            assert!(w[1] - w[0] < 1e-2, "jump: {} -> {}", w[0], w[1]);
        }
    }

    #[test]
    fn wald_is_calibrated_under_the_null() {
        assert_calibrated(&null_z(), "wald");
    }

    #[test]
    fn wald_keeps_power_for_dominant_and_recessive_effects() {
        let dominant = cut_contrasts(2_000, 0.3, |g| if g >= 1 { 0.3 } else { 0.0 }, 21);
        let recessive = cut_contrasts(4_000, 0.3, |g| if g >= 2 { 0.4 } else { 0.0 }, 22);
        for (what, [c1, c2]) in [("dominant", dominant), ("recessive", recessive)] {
            let best = z_score(c1.theta, c1.ij_var())
                .abs()
                .max(z_score(c2.theta, c2.ij_var()).abs());
            let a = aggregate(&[Some(&c1), Some(&c2)], 0.04);
            assert!(
                a.z.abs() > 0.85 * best,
                "{what}: wald {} best cut {best}",
                a.z
            );
        }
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
