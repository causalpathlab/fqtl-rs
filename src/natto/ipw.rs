//! AIPW contrast of two potential-outcome means, with its influence function.
//!
//! The estimator is the normalized (Hájek-weighted) AIPW: the residual terms
//! are weighted by `A/e` and `(1-A)/(1-e)` normalized to mean one within each
//! arm. It is doubly robust: consistent if either the propensity `e` or the
//! arm regressions `mu_a(W) = E[Y | A = a, W]` are correct. With any constant
//! `mu_a` it is exactly the Hájek contrast, which by Proposition 1 of the
//! chickpea paper is unbiased whenever the propensity is correct.
//!
//! NATTO passes one expected outcome shared by both arms (`mu_1 = mu_0 = m`),
//! so its double robustness covers the null test only: the effect itself is
//! consistent only if the propensity is correct.

use crate::stats::t_to_z;

/// Effect estimate of one binary exposure with its influence function.
#[derive(Debug, Clone)]
pub struct Contrast {
    pub theta: f64,
    /// `psi_i`, mean zero; IJ variance is `sum psi^2 / n^2`.
    pub psi: Vec<f64>,
    /// Degrees of freedom of that variance, for a small-sample test
    /// ([`Contrast::z`]); infinite for a normal one.
    pub df: f64,
}

impl Contrast {
    /// A contrast tested on the normal reference (infinite `df`).
    pub fn normal(theta: f64, psi: Vec<f64>) -> Self {
        Self {
            theta,
            psi,
            df: f64::INFINITY,
        }
    }

    /// `z` of the test of `theta = 0` given its IJ variance `var`, with
    /// Student's `t` on [`Contrast::df`] as the reference: the normal `z` of
    /// the same p-value, with the sign of `theta`.
    pub fn z(&self, var: f64) -> f64 {
        t_to_z(z_score(self.theta, var), self.df)
    }

    /// Infinitesimal-jackknife variance `n^-2 sum psi_i^2`.
    pub fn ij_var(&self) -> f64 {
        ij_var(&self.psi)
    }

    /// The contrast of a subset of `n` samples, at `positions` (ascending),
    /// carried on all `n`: `psi` scaled by `n / m` there and 0 elsewhere, so
    /// that its IJ variance, and its covariance with another contrast on the
    /// same `n` samples, are the subset's.
    pub fn spread(mut self, positions: &[usize], n: usize) -> Self {
        let m = positions.len();
        if m == n {
            return self;
        }
        let scale = n as f64 / m as f64;
        let mut psi = vec![0.0; n];
        for (&k, &v) in positions.iter().zip(&self.psi) {
            psi[k] = scale * v;
        }
        self.psi = psi;
        self
    }
}

/// Infinitesimal-jackknife variance of an estimate with influence function
/// `psi`: `n^-2 sum psi_i^2`.
pub fn ij_var(psi: &[f64]) -> f64 {
    ij_cov(psi, psi)
}

/// Infinitesimal-jackknife covariance of two estimates with influence
/// functions `a` and `b` on the same samples: `n^-2 sum a_i b_i`.
pub fn ij_cov(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (n * n)
}

/// `theta / sqrt(var)`, or 0 when the variance is not positive and finite.
pub fn z_score(theta: f64, var: f64) -> f64 {
    if var > 0.0 && var.is_finite() {
        theta / var.sqrt()
    } else {
        0.0
    }
}

/// Normalized AIPW contrast `theta = mean(mu1 - mu0) + R1 - R0`, with
/// `R1 = sum A (Y - mu1)/e / sum A/e` and
/// `R0 = sum (1-A)(Y - mu0)/(1-e) / sum (1-A)/(1-e)`.
///
/// Influence function (propensity and arm regressions treated as fixed, as
/// under cross-fitting), with `s1 = mean(A/e)` and `s0 = mean((1-A)/(1-e))`:
/// `psi_i = (mu1_i - mu0_i - mean(mu1 - mu0))
///        + (A_i/e_i)(Y_i - mu1_i - R1)/s1 - ((1-A_i)/(1-e_i))(Y_i - mu0_i - R0)/s0`.
///
/// `mu = None` stands for `mu_1 = mu_0 = 0`: the Hájek contrast, computed with
/// the same floating-point operations as the Hájek formula (identical values,
/// up to the sign of a zero).
///
/// `mu` must be cross-fitted (each sample predicted out of fold), or `psi`,
/// which treats it as fixed, understates the variance. Both arms must be
/// non-empty, or `theta` and `psi` are NaN.
pub fn estimate_aipw(y: &[f64], a: &[bool], e: &[f64], mu: Option<(&[f64], &[f64])>) -> Contrast {
    let n = y.len();
    assert!(a.len() == n && e.len() == n, "y, a and e differ in length");
    if let Some((mu1, mu0)) = mu {
        assert!(
            mu1.len() == n && mu0.len() == n,
            "arm regressions differ in length from y"
        );
    }
    let mu_at = |i: usize| mu.map_or((0.0, 0.0), |(mu1, mu0)| (mu1[i], mu0[i]));
    let (mut sw1, mut sr1, mut sw0, mut sr0, mut sum_diff) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let (mu1, mu0) = mu_at(i);
        sum_diff += mu1 - mu0;
        if a[i] {
            let w = 1.0 / e[i];
            sw1 += w;
            sr1 += w * (y[i] - mu1);
        } else {
            let w = 1.0 / (1.0 - e[i]);
            sw0 += w;
            sr0 += w * (y[i] - mu0);
        }
    }
    let mean_diff = sum_diff / n as f64;
    let (r1, r0) = (sr1 / sw1, sr0 / sw0);
    let (s1, s0) = (sw1 / n as f64, sw0 / n as f64);
    let psi = (0..n)
        .map(|i| {
            let (mu1, mu0) = mu_at(i);
            let resid = if a[i] {
                (y[i] - mu1 - r1) / (e[i] * s1)
            } else {
                -(y[i] - mu0 - r0) / ((1.0 - e[i]) * s0)
            };
            (mu1 - mu0 - mean_diff) + resid
        })
        .collect();
    Contrast::normal(mean_diff + r1 - r0, psi)
}

/// Overlap-weighted AIPW contrast with an expected outcome `m` shared by both
/// arms (`None`: `m = 0`, the overlap-weighted Hájek contrast):
/// `theta = R1 - R0` with `R1 = sum A (1-e)(Y - m) / sum A (1-e)` and
/// `R0 = sum (1-A) e (Y - m) / sum (1-A) e` (Li, Morgan & Zaslavsky 2018).
///
/// Its target is the overlap-weighted effect, which is zero whenever the
/// exposure has no effect given the propensity's covariates, as the IPW
/// contrast's is; its weights are bounded by 1, so no sample dominates the
/// variance when a propensity is near 0 or 1. NATTO tests with it and reports
/// the IPW contrast ([`estimate_aipw`]).
///
/// Influence function (`e` and `m` fixed, as under cross-fitting), with
/// `s1 = mean(A(1-e))` and `s0 = mean((1-A)e)`:
/// `psi_i = A_i(1-e_i)(Y_i - m_i - R1)/s1 - (1-A_i)e_i(Y_i - m_i - R0)/s0`,
/// each arm's terms scaled by `sqrt(k / (k - 1))`, `k` the arm's effective
/// size under the weights (Kish), so that its variance is unbiased for a
/// weighted mean, as `n / (n - 1)` is for a plain one. `df` is Welch and
/// Satterthwaite's from the two arms' variances on `k - 1` each: at small
/// arms the normal reference makes the null z too wide.
/// With `m = None` the contrast is not orthogonal to the propensity, so
/// `psi`, which treats the cross-fitted `e` as known, leaves out the
/// propensity's estimation; estimating it lowers the variance (Hirano, Imbens
/// & Ridder 2003), so the IJ variance is then conservative.
/// Both arms must have positive weight, or `theta` and `psi` are NaN.
pub fn estimate_overlap(y: &[f64], a: &[bool], e: &[f64], m: Option<&[f64]>) -> Contrast {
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
    let mean = sums.map(|[sw, swr, _]| swr / sw);
    let share = sums.map(|[sw, _, _]| sw / n as f64);
    let ess = sums.map(|[sw, _, sw2]| kish(sw, sw2));
    // an arm of effective size 1 or less has no variance to correct: then the
    // normal reference, uncorrected
    let small_sample = ess.iter().all(|&k| k > 1.0);
    let scale = ess.map(|k| {
        if small_sample {
            (k / (k - 1.0)).sqrt()
        } else {
            1.0
        }
    });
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
    let df = if small_sample {
        let [v1, v0] = arm_ss;
        (v1 + v0).powi(2) / (v1 * v1 / (ess[0] - 1.0) + v0 * v0 / (ess[1] - 1.0))
    } else {
        f64::INFINITY
    };
    Contrast {
        theta: mean[0] - mean[1],
        psi,
        df,
    }
}

/// Kish's effective sample size of the smaller arm under overlap weights
/// (`1 - e` exposed, `e` unexposed): `(sum w)^2 / sum w^2` per arm. It uses
/// no outcome, so gating a cut on it cannot bias the test.
pub fn overlap_ess(a: &[bool], e: &[f64]) -> f64 {
    // per arm (exposed, unexposed): (sum w, sum w^2)
    let mut sums = [(0.0f64, 0.0f64); 2];
    for (&x, &e) in a.iter().zip(e) {
        let w = overlap_weight(x, e);
        let s = &mut sums[usize::from(!x)];
        s.0 += w;
        s.1 += w * w;
    }
    kish(sums[0].0, sums[0].1).min(kish(sums[1].0, sums[1].1))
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
mod tests {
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
    fn overlap_ess_counts_equal_weights_and_shrinks_with_unequal_ones() {
        let a = [true, true, true, false, false];
        assert!((overlap_ess(&a, &[0.5; 5]) - 2.0).abs() < 1e-12);
        // one exposed sample carries almost all the weight
        let ess = overlap_ess(&a, &[0.01, 0.99, 0.99, 0.5, 0.5]);
        assert!(ess < 1.1, "{ess}");
        assert_eq!(
            overlap_ess(&[true, true], &[0.5, 0.5]),
            0.0,
            "no unexposed arm"
        );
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
}
