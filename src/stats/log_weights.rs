use num_traits::Float;

/// Normalize log-weights: `exp(lw - max) / sum` (a numerically stable
/// softmax). Returns `None` when the maximum is not finite: empty input, all
/// `-inf`, any `+inf`, or NaN.
pub fn normalize_log_weights<T: Float>(lw: &[T]) -> Option<Vec<T>> {
    let mx = lw.iter().cloned().fold(T::neg_infinity(), T::max);
    if !mx.is_finite() {
        return None;
    }
    let mut w: Vec<T> = lw.iter().map(|&l| (l - mx).exp()).collect();
    let inv = T::one() / w.iter().fold(T::zero(), |a, &r| a + r);
    for r in &mut w {
        *r = *r * inv;
    }
    Some(w)
}

/// The sum of `xs` with Neumaier's compensation: about as accurate as R's
/// `sum`, which accumulates in extended (80-bit) precision, so results that
/// depend on the last bits (an optimizer's path) follow R's.
pub fn sum_extended(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for x in xs {
        let t = sum + x;
        comp += if sum.abs() >= x.abs() {
            (sum - t) + x
        } else {
            (x - t) + sum
        };
        sum = t;
    }
    sum + comp
}

/// [`log_sum_exp`] with the sum accumulated as R's ([`sum_extended`]).
pub fn log_sum_exp_extended(lw: &[f64]) -> f64 {
    let max = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + sum_extended(lw.iter().map(|v| (v - max).exp())).ln()
}

/// `log sum_i exp(lw_i)`, shifted by the maximum for stability: the
/// maximum itself when it is not finite (`-inf` for empty input).
pub fn log_sum_exp<T: Float>(lw: &[T]) -> T {
    let mx = lw.iter().cloned().fold(T::neg_infinity(), T::max);
    if !mx.is_finite() {
        return mx;
    }
    mx + lw.iter().fold(T::zero(), |a, &l| a + (l - mx).exp()).ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_to_one_and_handles_neg_inf() {
        let w = normalize_log_weights(&[0.0f64, f64::NEG_INFINITY, 2f64.ln()]).unwrap();
        assert!((w[0] - 1.0 / 3.0).abs() < 1e-12 && w[1] == 0.0);
        assert!(normalize_log_weights(&[f32::NEG_INFINITY]).is_none());
    }

    #[test]
    fn log_sum_exp_is_stable() {
        let s = log_sum_exp(&[1000.0f64, 1000.0]);
        assert!((s - (1000.0 + 2f64.ln())).abs() < 1e-12);
        assert_eq!(log_sum_exp::<f64>(&[]), f64::NEG_INFINITY);
    }
}
