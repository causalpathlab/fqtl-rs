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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_to_one_and_handles_neg_inf() {
        let w = normalize_log_weights(&[0.0f64, f64::NEG_INFINITY, 2f64.ln()]).unwrap();
        assert!((w[0] - 1.0 / 3.0).abs() < 1e-12 && w[1] == 0.0);
        assert!(normalize_log_weights(&[f32::NEG_INFINITY]).is_none());
    }
}
