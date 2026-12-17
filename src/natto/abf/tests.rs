use super::*;
use crate::genomics::alleles::exposed;
use crate::natto::contrast::estimate_overlap;
use crate::stats::t_to_z;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// A contrast tested on the normal reference.
fn contrast(theta: f64, psi: Vec<f64>) -> Contrast {
    Contrast::new(theta, psi, f64::INFINITY).expect("a variance")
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
        estimate_overlap(&y, &a, &vec![e[c]; n], None).expect("both arms")
    })
}

#[test]
fn wald_single_cut_is_the_cut_z() {
    let c = contrast(-0.3, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
    let a = aggregate(&[None, Some(c.clone())], 0.04);
    let zc = c.theta / c.var.sqrt();
    assert!((a.z - zc).abs() < 1e-9, "{} vs {}", a.z, zc);
}

#[test]
fn wald_sign_follows_the_effect() {
    let [c1, c2] = cut_contrasts(2_000, 0.3, |g| -0.3 * g as f64, 5);
    let a = aggregate(&[Some(c1), Some(c2)], 0.04);
    assert!(a.theta < 0.0 && a.z < 0.0, "theta {} z {}", a.theta, a.z);
}

#[test]
fn wald_identical_cuts_fall_back_to_one_df() {
    let c = contrast(0.2, vec![1.0, -1.0, 2.0, -2.0, 0.5, -0.5]);
    let a = aggregate(&[Some(c.clone()), Some(c.clone())], 0.04);
    let zc = c.theta / c.var.sqrt();
    assert!((a.z - zc).abs() < 1e-6, "{} vs {}", a.z, zc);
}

/// Without any variance there is nothing to test.
#[test]
fn a_flat_contrast_is_none() {
    assert!(Contrast::new(0.7, vec![0.0; 6], f64::INFINITY).is_none());
    assert!(Contrast::new(f64::NAN, vec![f64::NAN; 6], 10.0).is_none());
}

#[test]
fn wald_is_calibrated_under_the_null() {
    let z: Vec<f64> = (0..500)
        .map(|r| {
            let [c1, c2] = cut_contrasts(1_000, 0.3, |_| 0.0, 1_000 + r);
            aggregate(&[Some(c1), Some(c2)], 0.04).z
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
        let best = c1.z.abs().max(c2.z.abs());
        let a = aggregate(&[Some(c1), Some(c2)], 0.04);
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
    let a = aggregate(&[Some(c.clone()), None], 0.04);
    assert_eq!(a.weights, [1.0, 0.0]);
    assert_eq!((a.theta, a.var), (0.5, c.var));
}

/// The effect is the cuts' average under their Bayes factors, its variance
/// that of the averaged influence functions.
#[test]
fn the_variance_has_the_cuts_covariance() {
    let [c1, c2] = cut_contrasts(500, 0.4, |g| 0.1 * g as f64, 9);
    let a = aggregate(&[Some(c1.clone()), Some(c2.clone())], 0.04);
    let [w1, w2] = a.weights;
    assert!(w1 > 0.1 && w2 > 0.1, "{:?}", a.weights);
    assert!((w2 / w1 - (c2.log_bf(0.04) - c1.log_bf(0.04)).exp()).abs() < 1e-9);
    let psi: Vec<f64> = (c1.psi.iter().zip(&c2.psi))
        .map(|(p, q)| w1 * p + w2 * q)
        .collect();
    assert!((a.theta - (w1 * c1.theta + w2 * c2.theta)).abs() < 1e-12);
    assert!((a.var / ij_cov(&psi, &psi) - 1.0).abs() < 1e-9, "{}", a.var);
}

#[test]
fn stronger_cut_dominates() {
    let n = 400;
    let psi: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let strong = contrast(0.5, psi.clone());
    let weak = contrast(0.01, psi);
    let a = aggregate(&[Some(strong), Some(weak)], 0.04);
    assert!(a.weights[0] > 0.99, "{:?}", a.weights);
}

#[test]
fn nothing_available_is_null() {
    let a = aggregate(&[None, None], 0.04);
    assert!(a.z.is_nan());
}
/// A strong cut on many degrees of freedom keeps its strength next to a
/// null cut on few: each cut is referred to its own `t`, and the two are
/// tested jointly on 2 degrees of freedom.
#[test]
fn a_thin_null_cut_does_not_weaken_a_strong_one() {
    // uncorrelated influence functions, each of IJ variance 1/4
    let strong = Contrast::new(10.0 * 0.5, vec![1.0, -1.0, 1.0, -1.0], 1_000.0).unwrap();
    let thin = Contrast::new(0.1 * 0.5, vec![1.0, 1.0, -1.0, -1.0], 19.0).unwrap();
    let a = aggregate(&[Some(strong), Some(thin)], 0.04);
    let (z1, z2) = (t_to_z(10.0, 1_000.0), t_to_z(0.1, 19.0));
    let want = chi2_2df_to_z(z1 * z1 + z2 * z2);
    assert!((a.z - want).abs() < 1e-9, "{} vs {want}", a.z);
    assert!(a.z > 9.0, "{}", a.z);
}

/// The Bayes factor of two cuts is the likelihood of their estimates averaged
/// over the prior of the two effects, against that of none: the integral on a
/// grid, for effects of the same and of opposite signs.
#[test]
fn the_joint_bayes_factor_integrates_over_both_effects() {
    let w = 0.04;
    for (z1, z2, v1, v2, rho) in [
        (2.0, 1.0, 0.01, 0.03, 0.6),
        (3.0, -2.0, 0.02, 0.01, 0.3),
        (0.1, 0.2, 0.01, 0.01, 0.9),
        (4.0, 3.5, 0.008, 0.02, 0.75),
    ] {
        let (z1, z2, v1, v2, rho): (f64, f64, f64, f64, f64) = (z1, z2, v1, v2, rho);
        let (x1, x2, c) = (z1 * v1.sqrt(), z2 * v2.sqrt(), rho * (v1 * v2).sqrt());
        let det = v1 * v2 - c * c;
        let q = |a: f64, b: f64| (v2 * a * a - 2.0 * c * a * b + v1 * b * b) / det;
        let (h, k) = (0.005, 300);
        let mut sum = 0.0;
        for i in -k..=k {
            for j in -k..=k {
                let (a, b) = (f64::from(i) * h, f64::from(j) * h);
                let log_like = -0.5 * (q(x1 - a, x2 - b) - q(x1, x2));
                let log_prior = -0.5 * (a * a + b * b) / w;
                sum += (log_like + log_prior).exp() * h * h / (2.0 * std::f64::consts::PI * w);
            }
        }
        let got = log_bf_2([x1, x2], [v1, v2], c, w);
        assert!((got - sum.ln()).abs() < 1e-6, "{got} vs {}", sum.ln());
    }
}

/// One usable cut, and two that are the same, have the one-cut Bayes factor;
/// none has no evidence. Of a well measured additive effect, both cuts have
/// more than the better one alone, which misses some of it; of a weak one, the
/// second effect's prior can cost more than that.
#[test]
fn the_joint_bayes_factor_of_one_cut_is_its_own() {
    let w = 0.04;
    let [c1, c2] = cut_contrasts(2_000, 0.3, |g| 0.2 * g as f64, 5);
    let alone = |c: &Contrast| c.log_bf(w);
    let bf =
        |cuts: [Option<&Contrast>; 2]| aggregate(&cuts.map(Option::<&Contrast>::cloned), w).log_bf;
    assert_eq!(bf([Some(&c1), None]), alone(&c1));
    assert_eq!(bf([None, Some(&c2)]), alone(&c2));
    assert_eq!(bf([Some(&c1), Some(&c1)]), alone(&c1));
    assert_eq!(bf([None, None]), f64::NEG_INFINITY);
    // carriers alone have a squared correlation of 0.87 with the dosage: 0.13
    // of the Wald statistic, about 340 here, is the other cut's
    let [c1, c2] = cut_contrasts(20_000, 0.3, |g| 0.2 * g as f64, 6);
    let more = bf([Some(&c1), Some(&c2)]) - alone(&c1).max(alone(&c2));
    assert!((10.0..35.0).contains(&more), "{more}");
}
