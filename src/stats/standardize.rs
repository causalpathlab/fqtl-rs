use num_traits::Float;

/// Mean and population standard deviation (divisor `n`).
pub fn mean_sd<T: Float>(v: &[T]) -> (T, T) {
    let n = T::from(v.len()).expect("length fits");
    let m = v.iter().fold(T::zero(), |a, &x| a + x) / n;
    let ss = v.iter().fold(T::zero(), |a, &x| a + (x - m) * (x - m));
    (m, (ss / n).sqrt())
}

/// Mean and sample standard deviation (divisor `n - 1`, as R's `sd`), with
/// the sums accumulated as R's ([`super::sum_extended`]).
pub fn mean_sd_sample(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = super::sum_extended(v.iter().copied()) / n;
    let ss = super::sum_extended(v.iter().map(|x| (x - m) * (x - m)));
    (m, (ss / (n - 1.0)).sqrt())
}

/// Whether a spread `sd` around mean `m` is indistinguishable from rounding
/// noise: `sd <= sqrt(eps) * max(|m|, 1)`, relative to the type's precision so
/// the same rule holds for `f32` and `f64`.
pub fn is_degenerate<T: Float>(m: T, sd: T) -> bool {
    sd <= T::epsilon().sqrt() * m.abs().max(T::one())
}

/// Center and scale to mean 0, population sd 1, in place. A (near-)constant
/// input (see [`is_degenerate`]) becomes all zeros.
pub fn standardize<T: Float>(v: &mut [T]) {
    let (m, s) = mean_sd(v);
    if is_degenerate(m, s) {
        v.fill(T::zero());
        return;
    }
    for x in v.iter_mut() {
        *x = (*x - m) / s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_scale() {
        let mut v = vec![1.0f64, 2.0, 3.0, 4.0];
        standardize(&mut v);
        let (m, s) = mean_sd(&v);
        assert!(m.abs() < 1e-12 && (s - 1.0).abs() < 1e-12);
    }

    #[test]
    fn near_constant_f32_is_zeroed_not_inflated() {
        // f32 rounding makes the centered values ~1e-8, not exactly 0
        for c in [0.1f32, 1.7, 123.456] {
            let mut v = vec![c; 1000];
            standardize(&mut v);
            assert!(v.iter().all(|&x| x == 0.0), "constant {c}");
        }
    }
}
