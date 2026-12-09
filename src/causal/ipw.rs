//! Hájek (normalized IPW) contrast of two potential-outcome means, with its
//! influence function. This is AIPW with each outcome model replaced by the
//! constant weighted arm mean, so no outcome model is fitted: by Proposition 1
//! of the chickpea paper the estimate is unbiased whenever the propensity is
//! correct, whatever (constant) outcome model is used.

/// Effect estimate of one binary exposure with its influence function.
#[derive(Debug, Clone)]
pub struct Contrast {
    pub theta: f64,
    /// `psi_i`, mean zero; IJ variance is `sum psi^2 / n^2`.
    pub psi: Vec<f64>,
}

impl Contrast {
    /// Infinitesimal-jackknife variance `n^-2 sum psi_i^2`.
    pub fn ij_var(&self) -> f64 {
        ij_var(&self.psi)
    }
}

/// Infinitesimal-jackknife variance of an estimate with influence function
/// `psi`: `n^-2 sum psi_i^2`.
pub fn ij_var(psi: &[f64]) -> f64 {
    let n = psi.len() as f64;
    psi.iter().map(|x| x * x).sum::<f64>() / (n * n)
}

/// `theta / sqrt(var)`, or 0 when the variance is not positive and finite.
pub fn z_score(theta: f64, var: f64) -> f64 {
    if var > 0.0 && var.is_finite() {
        theta / var.sqrt()
    } else {
        0.0
    }
}

/// Hájek contrast `m1 - m0` with `m1 = sum A Y/e / sum A/e` and
/// `m0 = sum (1-A) Y/(1-e) / sum (1-A)/(1-e)`.
///
/// Influence function (propensity treated as fixed, as under cross-fitting):
/// `psi_i = (A_i/e_i)(Y_i - m1)/s1 - ((1-A_i)/(1-e_i))(Y_i - m0)/s0`, with
/// `s1 = mean(A/e)` and `s0 = mean((1-A)/(1-e))`.
pub fn hajek(y: &[f64], a: &[bool], e: &[f64]) -> Contrast {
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
    let m1 = swy1 / sw1;
    let m0 = swy0 / sw0;
    let s1 = sw1 / n as f64;
    let s0 = sw0 / n as f64;
    let psi = (0..n)
        .map(|i| {
            if a[i] {
                (y[i] - m1) / (e[i] * s1)
            } else {
                -(y[i] - m0) / ((1.0 - e[i]) * s0)
            }
        })
        .collect();
    Contrast {
        theta: m1 - m0,
        psi,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal::logistic::sigmoid;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use rand_distr::{Distribution, StandardNormal};

    #[test]
    fn recovers_effect_under_known_confounding() {
        // W -> A, W -> Y; true effect 1. Naive difference is biased; Hájek with
        // the true propensity is not, and its IJ z is sensible.
        let mut rng = StdRng::seed_from_u64(7);
        let n = 20_000;
        let (mut y, mut a, mut e) = (vec![0.0; n], vec![false; n], vec![0.0; n]);
        for i in 0..n {
            let w: f64 = StandardNormal.sample(&mut rng);
            e[i] = sigmoid(1.2 * w);
            a[i] = rng.random::<f64>() < e[i];
            let eps: f64 = StandardNormal.sample(&mut rng);
            y[i] = 2.0 * w + if a[i] { 1.0 } else { 0.0 } + eps;
        }
        let c = hajek(&y, &a, &e);
        let se = c.ij_var().sqrt();
        assert!(
            (c.theta - 1.0).abs() < 4.0 * se,
            "theta {} se {}",
            c.theta,
            se
        );
        assert!(c.psi.iter().sum::<f64>().abs() < 1e-6);

        let naive = hajek(&y, &a, &vec![0.5; n]);
        assert!(naive.theta > 2.0, "naive {}", naive.theta);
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
            let c = hajek(&y, &a, &vec![0.3; n]);
            z2 += c.theta * c.theta / c.ij_var();
        }
        let mean_z2 = z2 / reps as f64;
        assert!((0.7..1.3).contains(&mean_z2), "mean z^2 {mean_z2}");
    }
}
