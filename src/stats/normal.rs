//! Normal quantiles for test statistics, valid in the far tail.

use statrs::distribution::{ContinuousCDF, Normal, StudentsT};

/// `|z|` of the two-sided normal test with the same p-value as a chi-square
/// statistic `t` on 2 degrees of freedom (`p = exp(-t/2)`); 0 for `t <= 0`.
pub fn chi2_2df_to_z(t: f64) -> f64 {
    if t <= 0.0 || t.is_nan() {
        return 0.0;
    }
    normal_upper_quantile_ln(-0.5 * t - std::f64::consts::LN_2)
}

/// The normal `z` with the same two-sided p-value as Student's `t` on `df`
/// degrees of freedom, with the sign of `t`; `t` itself for infinite `df` or
/// one that is not positive.
pub fn t_to_z(t: f64, df: f64) -> f64 {
    let finite_df = df > 0.0 && df.is_finite();
    if !finite_df || t.is_nan() {
        return t;
    }
    let tail = StudentsT::new(0.0, 1.0, df).map_or(0.0, |d| d.sf(t.abs()));
    // beyond f64's range the test is decided anyway: keep t
    if tail > 0.0 {
        normal_upper_quantile_ln(tail.ln()).copysign(t)
    } else {
        t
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi2_2df_to_z_matches_normal_quantiles() {
        assert_eq!(chi2_2df_to_z(0.0), 0.0);
        // 2 df: p = exp(-t/2); p = 0.05 is |z| = 1.959964
        assert!((chi2_2df_to_z(-2.0 * 0.05f64.ln()) - 1.959964).abs() < 1e-6);
        // far tail: finite, increasing, close to sqrt(t) for large t
        let (a, b) = (chi2_2df_to_z(4_000.0), chi2_2df_to_z(5_000.0));
        assert!(a.is_finite() && b > a, "{a} {b}");
        assert!((b - 5_000f64.sqrt()).abs() < 0.2, "{b}");
    }

    #[test]
    fn chi2_2df_to_z_is_continuous_and_increasing_in_the_far_tail() {
        // the switch to the asymptotic quantile is at ln P = -700, t ~ 1398.6
        let ts: Vec<f64> = (0..400).map(|k| 1_380.0 + 0.1 * k as f64).collect();
        let z: Vec<f64> = ts.iter().map(|&t| chi2_2df_to_z(t)).collect();
        for w in z.windows(2) {
            assert!(w[1] > w[0], "not increasing: {} -> {}", w[0], w[1]);
            assert!(w[1] - w[0] < 1e-2, "jump: {} -> {}", w[0], w[1]);
        }
    }
    #[test]
    fn t_to_z_matches_students_t_tails() {
        // scipy: norm.isf(t.sf(t, df))
        for (t, df, want) in [
            (2.0, 10.0, 1.790409932268829),
            (4.0, 30.0, 3.552323126199353),
            (-6.0, 25.0, -4.678818457227241),
        ] {
            let z = t_to_z(t, df);
            assert!((z - want).abs() < 1e-6, "t {t} df {df}: {z} vs {want}");
        }
        assert_eq!(t_to_z(-3.5, f64::INFINITY), -3.5);
    }
}
