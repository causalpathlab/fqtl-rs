use num_traits::Float;

/// Mean and population standard deviation (divisor `n`).
pub fn mean_sd<T: Float>(v: &[T]) -> (T, T) {
    let n = T::from(v.len()).expect("length fits");
    let m = v.iter().fold(T::zero(), |a, &x| a + x) / n;
    let ss = v.iter().fold(T::zero(), |a, &x| a + (x - m) * (x - m));
    (m, (ss / n).sqrt())
}

/// Center and scale to mean 0, population sd 1, in place. A (near-)constant
/// input, with sd at most `1e-12`, is only centered.
pub fn standardize<T: Float>(v: &mut [T]) {
    let (m, s) = mean_sd(v);
    let s = if s > T::from(1e-12).expect("representable") {
        s
    } else {
        T::one()
    };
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
    fn constant_is_centered() {
        let mut v = vec![5.0f32; 3];
        standardize(&mut v);
        assert!(v.iter().all(|&x| x == 0.0));
    }
}
