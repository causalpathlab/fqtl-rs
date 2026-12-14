//! Aggregating the two cut-point effects of a variant into one effect and one
//! z-score: approximate Bayes factor (Wakefield) weights for the effect, and the
//! joint Wald test of both cuts for the z.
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
/// `theta`. With no cut available, the variant gets `theta = 0`, infinite
/// variance and `z_wald = 0`.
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
    let z_wald = wald_z(&tested).copysign(theta);
    Aggregate {
        theta,
        var,
        z_wald,
        weights,
    }
}

/// `|z|` of the joint Wald test that every cut effect is zero, given each cut
/// with its (positive, finite) IJ variance. Each cut is first referred to
/// Student's `t` on its own degrees of freedom and taken to the normal `z` of
/// the same p-value; two cuts are then tested jointly on 2 degrees of freedom
/// with the correlation of their influence functions, so a cut on few degrees
/// of freedom cannot weaken one on many. Two nearly collinear cuts (squared
/// correlation above `1 - 1e-8`) are tested as one: the cut with the larger
/// `|z|`.
fn wald_z(cuts: &[(&Contrast, f64)]) -> f64 {
    match *cuts {
        [] => 0.0,
        [(c, v)] => c.z(v).abs(),
        [(c1, v1), (c2, v2)] => {
            // each cut on its own t reference, then jointly on 2 df
            let (z1, z2) = (c1.z(v1), c2.z(v2));
            let rho = ij_cov(&c1.psi, &c2.psi) / (v1 * v2).sqrt();
            if 1.0 - rho * rho <= 1e-8 {
                return z1.abs().max(z2.abs());
            }
            chi2_2df_to_z((z1 * z1 - 2.0 * rho * z1 * z2 + z2 * z2) / (1.0 - rho * rho))
        }
        _ => panic!("wald_z: at most two cuts"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::t_to_z;

    /// Cuts tested by their own contrasts.
    fn same<'a>(cuts: &[Option<&'a Contrast>]) -> Vec<Option<(&'a Contrast, &'a Contrast)>> {
        cuts.iter().map(|c| c.map(|c| (c, c))).collect()
    }
    use crate::genomics::alleles::exposed;
    use crate::natto::ipw::{estimate_aipw, z_score};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use rand_distr::{Distribution, StandardNormal};

    fn contrast(theta: f64, psi: Vec<f64>) -> Contrast {
        Contrast::normal(theta, psi)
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
            let a: Vec<bool> = g.iter().map(|&gi| exposed(gi as f64, c)).collect();
            estimate_aipw(&y, &a, &vec![e[c]; n], None)
        })
    }

    #[test]
    fn wald_single_cut_is_the_cut_z() {
        let c = contrast(-0.3, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
        let a = aggregate(&same(&[None, Some(&c)]), 0.04);
        let zc = z_score(c.theta, c.ij_var());
        assert!((a.z_wald - zc).abs() < 1e-9, "{} vs {}", a.z_wald, zc);
    }

    #[test]
    fn wald_sign_follows_the_effect() {
        let [c1, c2] = cut_contrasts(2_000, 0.3, |g| -0.3 * g as f64, 5);
        let a = aggregate(&same(&[Some(&c1), Some(&c2)]), 0.04);
        assert!(
            a.theta < 0.0 && a.z_wald < 0.0,
            "theta {} z {}",
            a.theta,
            a.z_wald
        );
    }

    #[test]
    fn wald_identical_cuts_fall_back_to_one_df() {
        let c = contrast(0.2, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
        let a = aggregate(&same(&[Some(&c), Some(&c)]), 0.04);
        let zc = z_score(c.theta, c.ij_var());
        assert!((a.z_wald - zc).abs() < 1e-6, "{} vs {}", a.z_wald, zc);
    }

    #[test]
    fn degenerate_cut_is_left_out_of_the_wald_test() {
        let good = contrast(0.3, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
        let flat = contrast(0.7, vec![0.0; 6]);
        let a = aggregate(&same(&[Some(&good), Some(&flat)]), 0.04);
        let zc = z_score(good.theta, good.ij_var());
        assert!((a.z_wald - zc).abs() < 1e-9, "{} vs {}", a.z_wald, zc);
        let b = aggregate(&same(&[Some(&flat), Some(&flat)]), 0.04);
        assert_eq!(b.z_wald, 0.0);
    }

    #[test]
    fn wald_is_calibrated_under_the_null() {
        let z: Vec<f64> = (0..500)
            .map(|r| {
                let [c1, c2] = cut_contrasts(1_000, 0.3, |_| 0.0, 1_000 + r);
                aggregate(&same(&[Some(&c1), Some(&c2)]), 0.04).z_wald
            })
            .collect();
        let n = z.len() as f64;
        let mean_z2 = z.iter().map(|v| v * v).sum::<f64>() / n;
        let tail = z.iter().filter(|v| v.abs() > 1.96).count() as f64 / n;
        assert!((0.85..1.15).contains(&mean_z2), "mean z^2 {mean_z2}");
        assert!((0.03..0.075).contains(&tail), "P(|z| > 1.96) {tail}");
    }

    #[test]
    fn wald_keeps_power_for_dominant_and_recessive_effects() {
        let dominant = cut_contrasts(2_000, 0.3, |g| if g >= 1 { 0.3 } else { 0.0 }, 21);
        let recessive = cut_contrasts(4_000, 0.3, |g| if g >= 2 { 0.4 } else { 0.0 }, 22);
        for (what, [c1, c2]) in [("dominant", dominant), ("recessive", recessive)] {
            let best = z_score(c1.theta, c1.ij_var())
                .abs()
                .max(z_score(c2.theta, c2.ij_var()).abs());
            let a = aggregate(&same(&[Some(&c1), Some(&c2)]), 0.04);
            assert!(
                a.z_wald.abs() > 0.85 * best,
                "{what}: wald {} best cut {best}",
                a.z_wald
            );
        }
    }

    #[test]
    fn single_cut_passes_through() {
        let c = contrast(0.5, vec![1.0, -1.0, 2.0, -2.0]);
        let a = aggregate(&same(&[Some(&c), None]), 0.04);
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
        let a = aggregate(&same(&[Some(&strong), Some(&weak)]), 0.04);
        assert!(a.weights[0] > 0.99, "{:?}", a.weights);
    }

    #[test]
    fn nothing_available_is_null() {
        let a = aggregate(&same(&[None, None]), 0.04);
        assert_eq!(a.z_wald, 0.0);
    }
    /// A strong cut on many degrees of freedom keeps its strength next to a
    /// null cut on few: each cut is referred to its own `t`, and the two are
    /// tested jointly on 2 degrees of freedom.
    #[test]
    fn a_thin_null_cut_does_not_weaken_a_strong_one() {
        // uncorrelated influence functions, each of IJ variance 1/4
        let strong = Contrast {
            theta: 10.0 * 0.5,
            psi: vec![1.0, -1.0, 1.0, -1.0],
            df: 1_000.0,
        };
        let thin = Contrast {
            theta: 0.1 * 0.5,
            psi: vec![1.0, 1.0, -1.0, -1.0],
            df: 19.0,
        };
        let a = aggregate(&same(&[Some(&strong), Some(&thin)]), 0.04);
        let (z1, z2) = (t_to_z(10.0, 1_000.0), t_to_z(0.1, 19.0));
        let want = chi2_2df_to_z(z1 * z1 + z2 * z2);
        assert!((a.z_wald - want).abs() < 1e-9, "{} vs {want}", a.z_wald);
        assert!(a.z_wald > 9.0, "{}", a.z_wald);
    }
}
