use super::*;
use crate::stats::sigmoid;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// W -> A (through `e`) and W -> Y, with the exposure's effect `effect`; `m`
/// is the expected outcome `E[Y | W]`.
struct Confounded {
    y: Vec<f64>,
    a: Vec<bool>,
    e: Vec<f64>,
    m: Vec<f64>,
}

fn confounded(n: usize, w_to_y: f64, noise_sd: f64, effect: f64, seed: u64) -> Confounded {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut d = Confounded {
        y: vec![0.0; n],
        a: vec![false; n],
        e: vec![0.0; n],
        m: vec![0.0; n],
    };
    for i in 0..n {
        let w: f64 = StandardNormal.sample(&mut rng);
        d.e[i] = sigmoid(1.2 * w);
        d.a[i] = rng.random::<f64>() < d.e[i];
        d.m[i] = w_to_y * w + effect * d.e[i];
        let eps: f64 = StandardNormal.sample(&mut rng);
        d.y[i] = w_to_y * w + effect * f64::from(u8::from(d.a[i])) + noise_sd * eps;
    }
    d
}

/// With the true propensity the effect needs no expected outcome, and any
/// other will do.
#[test]
fn the_effect_is_right_if_the_propensity_is() {
    let d = confounded(20_000, 2.0, 1.0, 1.0, 7);
    let wrong: Vec<f64> = d.m.iter().map(|m| 0.5 - m).collect();
    for m in [None, Some(&d.m[..]), Some(&wrong[..])] {
        let c = estimate_overlap(&d.y, &d.a, &d.e, m).unwrap();
        assert!((c.theta - 1.0).abs() < 4.0 * c.var.sqrt(), "{}", c.theta);
        assert!(c.psi.iter().sum::<f64>().abs() < 1e-6);
    }
    let naive = estimate_overlap(&d.y, &d.a, &vec![0.5; d.y.len()], None).unwrap();
    assert!(naive.theta > 2.0, "naive {}", naive.theta);
}

/// Without an effect, the expected outcome makes up for a wrong propensity,
/// and the propensity for a wrong expected outcome.
#[test]
fn the_null_is_doubly_robust() {
    let d = confounded(20_000, 2.0, 1.0, 0.0, 7);
    let half = vec![0.5; d.y.len()];
    let z = |e: &[f64], m: Option<&[f64]>| estimate_overlap(&d.y, &d.a, e, m).unwrap().z;
    assert!(z(&half, Some(&d.m)).abs() < 4.0);
    assert!(z(&d.e, None).abs() < 4.0);
    assert!(z(&half, None) > 50.0, "neither is right");
}

#[test]
fn smaller_se_when_w_explains_y() {
    let d = confounded(5_000, 3.0, 0.5, 1.0, 11);
    let se = |m| estimate_overlap(&d.y, &d.a, &d.e, m).unwrap().var.sqrt();
    let (with, without) = (se(Some(&d.m[..])), se(None));
    assert!(with < 0.5 * without, "se {with}, without {without}");
}

#[test]
fn overlap_contrast_matches_its_formula() {
    let mut rng = StdRng::seed_from_u64(5);
    let n = 400;
    let e: Vec<f64> = (0..n).map(|_| rng.random_range(0.02..0.98)).collect();
    let a: Vec<bool> = e.iter().map(|&e| rng.random::<f64>() < e).collect();
    let m: Vec<f64> = (0..n).map(|_| rng.random::<f64>()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| m[i] + 0.3 * a[i] as u8 as f64 + rng.random::<f64>())
        .collect();
    let c = estimate_overlap(&y, &a, &e, Some(&m)).unwrap();
    // written out: overlap-weighted arm means of y - m
    let arm = |x: bool| {
        let w = |i: usize| if x { 1.0 - e[i] } else { e[i] };
        let idx = (0..n).filter(|&i| a[i] == x);
        let sw: f64 = idx.clone().map(w).sum();
        (
            idx.map(|i| w(i) * (y[i] - m[i])).sum::<f64>() / sw,
            sw / n as f64,
        )
    };
    let ((r1, s1), (r0, s0)) = (arm(true), arm(false));
    assert!((c.theta - (r1 - r0)).abs() < 1e-12);
    // each arm scaled by sqrt(k / (k - 1)), k its Kish effective size
    let scale = |x: bool| {
        let w: Vec<f64> = (0..n)
            .filter(|&i| a[i] == x)
            .map(|i| if x { 1.0 - e[i] } else { e[i] })
            .collect();
        let k = w.iter().sum::<f64>().powi(2) / w.iter().map(|w| w * w).sum::<f64>();
        (k / (k - 1.0)).sqrt()
    };
    let (c1, c0) = (scale(true), scale(false));
    for i in 0..n {
        let want = if a[i] {
            c1 * (1.0 - e[i]) * (y[i] - m[i] - r1) / s1
        } else {
            -c0 * e[i] * (y[i] - m[i] - r0) / s0
        };
        assert!((c.psi[i] - want).abs() < 1e-12);
    }
    assert!(c.psi.iter().sum::<f64>().abs() < 1e-9, "psi has mean zero");
}

#[test]
fn overlap_counts_equal_weights_and_shrinks_with_unequal_ones() {
    let a = [true, true, true, false, false];
    let even = Overlap::new(&a, &[0.5; 5]);
    assert!((even.ess - 2.0).abs() < 1e-12 && (even.total - 1.0).abs() < 1e-12);
    // one exposed sample carries almost all the weight
    let ess = Overlap::new(&a, &[0.01, 0.99, 0.99, 0.5, 0.5]).ess;
    assert!(ess < 1.1, "{ess}");
    // weights as even as can be, with nothing to compare
    let decided = Overlap::new(&a, &[0.999, 0.999, 0.999, 0.001, 0.001]);
    assert!((decided.ess - 2.0).abs() < 1e-9 && decided.total < 0.01);
    let one_arm = Overlap::new(&[true, true], &[0.5, 0.5]);
    assert_eq!((one_arm.ess, one_arm.total), (0.0, 0.0), "no unexposed arm");
}

#[test]
fn overlap_null_z_is_calibrated_with_extreme_propensities() {
    // propensities down to 0.005: inverse weights up to 200, overlap's at most 1
    let (n, reps) = (500, 400);
    let mut rng = StdRng::seed_from_u64(9);
    let x: Vec<f64> = (0..n).map(|_| StandardNormal.sample(&mut rng)).collect();
    let e: Vec<f64> = x.iter().map(|&x| sigmoid(-3.0 + 1.5 * x)).collect();
    let a: Vec<bool> = e.iter().map(|&e| rng.random::<f64>() < e).collect();
    let mut z2 = 0.0;
    for _ in 0..reps {
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let v: f64 = StandardNormal.sample(&mut rng);
                x[i] + v
            })
            .collect();
        let c = estimate_overlap(&y, &a, &e, Some(&x)).unwrap();
        z2 += c.theta * c.theta / c.var;
    }
    let mean_z2 = z2 / reps as f64;
    assert!((0.8..1.2).contains(&mean_z2), "mean z^2 {mean_z2}");
}

/// Overlap z on pure noise with a known propensity and a small exposed
/// arm (about 16 of 200): with the normal reference its variance is about
/// 1.20 and its tail past 2.5 about twice nominal; with the t reference
/// but no small-sample variance correction, about 1.06 and 1.3 times.
#[test]
fn overlap_null_z_is_calibrated_with_a_small_arm() {
    let (n, reps) = (200, 20_000);
    let mut rng = StdRng::seed_from_u64(11);
    let e = vec![0.08; n];
    let (mut z2, mut beyond) = (0.0, 0usize);
    for _ in 0..reps {
        let a: Vec<bool> = (0..n).map(|_| rng.random::<f64>() < 0.08).collect();
        let y: Vec<f64> = (0..n).map(|_| StandardNormal.sample(&mut rng)).collect();
        let z = estimate_overlap(&y, &a, &e, None).unwrap().z;
        z2 += z * z;
        beyond += usize::from(z.abs() > 2.5);
    }
    let mean_z2 = z2 / reps as f64;
    // P(|Z| > 2.5) = 0.0124
    let tail = beyond as f64 / reps as f64 / 0.012_419;
    assert!((0.97..1.03).contains(&mean_z2), "mean z^2 {mean_z2}");
    assert!((0.85..1.15).contains(&tail), "tail ratio {tail}");
}

/// The variance of an arm of one sample is unknown.
#[test]
fn a_single_sample_arm_has_no_contrast() {
    let y = [0.3, -1.2, 0.8, 0.1, -0.4, 1.5];
    let a = [true, false, false, false, false, false];
    assert!(estimate_overlap(&y, &a, &[0.2; 6], None).is_none());
}
