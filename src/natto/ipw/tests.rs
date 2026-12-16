use super::*;
use crate::stats::sigmoid;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// Reference Hájek contrast, written out independently: `m1 - m0` with weighted arm means and
/// `psi_i = (A_i/e_i)(Y_i - m1)/s1 - ((1-A_i)/(1-e_i))(Y_i - m0)/s0`.
fn hajek(y: &[f64], a: &[bool], e: &[f64]) -> (f64, f64, Contrast) {
    let n = y.len();
    let (mut sw1, mut swy1, mut sw0, mut swy0) = (0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        if a[i] {
            let w = 1.0 / e[i];
            sw1 += w;
            swy1 += w * y[i];
        } else {
            let w = 1.0 / (1.0 - e[i]);
            sw0 += w;
            swy0 += w * y[i];
        }
    }
    let (m1, m0) = (swy1 / sw1, swy0 / sw0);
    let (s1, s0) = (sw1 / n as f64, sw0 / n as f64);
    let psi = (0..n)
        .map(|i| {
            if a[i] {
                (y[i] - m1) / (e[i] * s1)
            } else {
                -(y[i] - m0) / ((1.0 - e[i]) * s0)
            }
        })
        .collect();
    (m1, m0, Contrast::normal(m1 - m0, psi))
}

/// W -> A (through `e`) and W -> Y; true effect `effect`. `mu1`, `mu0` are
/// the true arm regressions `mu_a(W) = w_to_y W + a effect`.
struct Confounded {
    y: Vec<f64>,
    a: Vec<bool>,
    e: Vec<f64>,
    mu1: Vec<f64>,
    mu0: Vec<f64>,
}

fn confounded(n: usize, w_to_y: f64, noise_sd: f64, effect: f64, seed: u64) -> Confounded {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut d = Confounded {
        y: vec![0.0; n],
        a: vec![false; n],
        e: vec![0.0; n],
        mu1: vec![0.0; n],
        mu0: vec![0.0; n],
    };
    for i in 0..n {
        let w: f64 = StandardNormal.sample(&mut rng);
        d.e[i] = sigmoid(1.2 * w);
        d.a[i] = rng.random::<f64>() < d.e[i];
        d.mu0[i] = w_to_y * w;
        d.mu1[i] = d.mu0[i] + effect;
        let eps: f64 = StandardNormal.sample(&mut rng);
        d.y[i] = if d.a[i] { d.mu1[i] } else { d.mu0[i] } + noise_sd * eps;
    }
    d
}

#[test]
fn constant_mu_reproduces_hajek() {
    let d = confounded(2_000, 2.0, 1.0, 1.0, 3);
    let (m1, m0, h) = hajek(&d.y, &d.a, &d.e);
    let n = d.y.len();
    for (c1, c0) in [(m1, m0), (0.3, -1.7), (0.0, 0.0)] {
        let (mu1, mu0) = (vec![c1; n], vec![c0; n]);
        let c = estimate_aipw(&d.y, &d.a, &d.e, Some((&mu1, &mu0)));
        assert!((c.theta - h.theta).abs() < 1e-12, "theta {c1} {c0}");
        let max_dpsi = c
            .psi
            .iter()
            .zip(&h.psi)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        assert!(max_dpsi < 1e-12, "psi {c1} {c0}: {max_dpsi}");
    }
    // `None` is the Hájek contrast to the last bit
    let c = estimate_aipw(&d.y, &d.a, &d.e, None);
    assert_eq!(c.theta, h.theta);
    assert_eq!(c.psi, h.psi);
}

#[test]
fn correct_propensity_constant_mu_is_unbiased() {
    // Proposition 1: with the true propensity, no outcome regression is needed.
    let d = confounded(20_000, 2.0, 1.0, 1.0, 7);
    let c = estimate_aipw(&d.y, &d.a, &d.e, None);
    let se = c.ij_var().sqrt();
    assert!(
        (c.theta - 1.0).abs() < 4.0 * se,
        "theta {} se {}",
        c.theta,
        se
    );
    assert!(c.psi.iter().sum::<f64>().abs() < 1e-6);

    let naive = estimate_aipw(&d.y, &d.a, &vec![0.5; d.y.len()], None);
    assert!(naive.theta > 2.0, "naive {}", naive.theta);
}

#[test]
fn doubly_robust_under_wrong_propensity() {
    // W -> A and W -> Y, true effect 1; the propensity used is wrong (0.5),
    // the arm regressions are right.
    let d = confounded(20_000, 2.0, 1.0, 1.0, 7);
    let wrong = vec![0.5; d.y.len()];
    let c = estimate_aipw(&d.y, &d.a, &wrong, Some((&d.mu1, &d.mu0)));
    let se = c.ij_var().sqrt();
    // the residual terms carry the noise: without them se would collapse to 0
    assert!(se > 1e-3, "se {se}");
    assert!(
        (c.theta - 1.0).abs() < 4.0 * se,
        "theta {} se {}",
        c.theta,
        se
    );
    // the wrong propensity alone is badly biased
    let ipw_only = estimate_aipw(&d.y, &d.a, &wrong, None);
    assert!(ipw_only.theta > 2.0, "ipw only {}", ipw_only.theta);
}

#[test]
fn smaller_se_when_w_explains_y() {
    let d = confounded(5_000, 3.0, 0.5, 1.0, 11);
    let se = estimate_aipw(&d.y, &d.a, &d.e, Some((&d.mu1, &d.mu0)))
        .ij_var()
        .sqrt();
    let se_hajek = estimate_aipw(&d.y, &d.a, &d.e, None).ij_var().sqrt();
    assert!(se < 0.5 * se_hajek, "aipw se {se}, hajek se {se_hajek}");
}

#[test]
fn randomized_null_has_unit_z_scale() {
    let mut z2 = 0.0;
    let reps = 200;
    for r in 0..reps {
        let mut rng = StdRng::seed_from_u64(100 + r);
        let n = 500;
        let a: Vec<bool> = (0..n).map(|_| rng.random::<f64>() < 0.3).collect();
        let y: Vec<f64> = (0..n).map(|_| StandardNormal.sample(&mut rng)).collect();
        let c = estimate_aipw(&y, &a, &vec![0.3; n], None);
        z2 += c.theta * c.theta / c.ij_var();
    }
    let mean_z2 = z2 / reps as f64;
    assert!((0.7..1.3).contains(&mean_z2), "mean z^2 {mean_z2}");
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
    let c = estimate_overlap(&y, &a, &e, Some(&m));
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
    // propensities down to 0.005: IPW weights up to 200, overlap's at most 1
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
        let c = estimate_overlap(&y, &a, &e, Some(&x));
        z2 += c.theta * c.theta / c.ij_var();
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
        let c = estimate_overlap(&y, &a, &e, None);
        let z = c.z(c.ij_var());
        z2 += z * z;
        beyond += usize::from(z.abs() > 2.5);
    }
    let mean_z2 = z2 / reps as f64;
    // P(|Z| > 2.5) = 0.0124
    let tail = beyond as f64 / reps as f64 / 0.012_419;
    assert!((0.97..1.03).contains(&mean_z2), "mean z^2 {mean_z2}");
    assert!((0.85..1.15).contains(&tail), "tail ratio {tail}");
}

/// An arm of one sample has no variance to correct: the contrast stays
/// finite and is tested on the normal reference.
#[test]
fn a_single_sample_arm_stays_finite() {
    let y = [0.3, -1.2, 0.8, 0.1, -0.4, 1.5];
    let a = [true, false, false, false, false, false];
    let c = estimate_overlap(&y, &a, &[0.2; 6], None);
    assert!(c.theta.is_finite() && c.psi.iter().all(|p| p.is_finite()));
    assert_eq!(c.df, f64::INFINITY);
    assert!(c.z(c.ij_var()).is_finite());
}
