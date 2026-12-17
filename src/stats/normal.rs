//! Normal quantiles for test statistics, valid in the far tail.

use statrs::distribution::{ContinuousCDF, Normal, StudentsT};
use statrs::function::beta::ln_beta;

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
    if !finite_df || !t.is_finite() {
        return t;
    }
    let tail = StudentsT::new(0.0, 1.0, df).map_or(0.0, |d| d.sf(t.abs()));
    let ln_tail = if tail >= f64::MIN_POSITIVE {
        tail.ln()
    } else {
        ln_t_tail(t, df)
    };
    normal_upper_quantile_ln(ln_tail).copysign(t)
}

/// `ln P(T > |t|)` of Student's `t` on `df` degrees of freedom, however small:
/// half the incomplete beta function `I_x(a, 1/2)` at `x = df / (df + t^2)`
/// and `a = df / 2`, by its power series, whose terms are positive and
/// each less than `x` times the last.
fn ln_t_tail(t: f64, df: f64) -> f64 {
    let a = 0.5 * df;
    let ratio = t * t / df;
    let x = 1.0 / (1.0 + ratio);
    let (mut term, mut sum, mut k) = (1.0, 1.0, 1.0);
    while term > f64::EPSILON * (1.0 - x) * sum {
        term *= x * (a + k - 0.5) / (a + k);
        sum += term;
        k += 1.0;
    }
    // ln(x^a (1 - x)^(1/2) / (a B(a, 1/2))), and the half
    -a * ratio.ln_1p() + 0.5 * (ratio * x).ln() - a.ln() - ln_beta(a, 0.5) + sum.ln()
        - std::f64::consts::LN_2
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
mod tests;
