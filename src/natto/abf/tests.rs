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
        let got = log_abf_2(q(x1, x2), (z1, v1), (z2, v2), rho, w);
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
    let alone = |c: &Contrast| {
        let v = c.ij_var();
        log_abf(c.z(v) * v.sqrt(), v, w)
    };
    let bf = |cuts: &[Option<&Contrast>]| aggregate(&same(cuts), w).log_bf;
    assert_eq!(bf(&[Some(&c1), None]), alone(&c1));
    assert_eq!(bf(&[None, Some(&c2)]), alone(&c2));
    assert_eq!(bf(&[Some(&c1), Some(&c1)]), alone(&c1));
    assert_eq!(bf(&[None, None]), f64::NEG_INFINITY);
    // carriers alone have a squared correlation of 0.87 with the dosage: 0.13
    // of the Wald statistic, about 340 here, is the other cut's
    let [c1, c2] = cut_contrasts(20_000, 0.3, |g| 0.2 * g as f64, 6);
    let more = bf(&[Some(&c1), Some(&c2)]) - alone(&c1).max(alone(&c2));
    assert!((10.0..35.0).contains(&more), "{more}");
}
