use num_traits::Float;

/// Posterior inclusion probability `PIP_j = 1 - prod_l (1 - alpha_lj)` from
/// single-effect weights `alpha[l][j]` over `p` variables, accumulated in log
/// space (each factor floored at `1e-15`).
pub fn pip<T: Float>(alpha: &[impl AsRef<[T]>], p: usize) -> Vec<T> {
    let floor = T::from(1e-15).expect("representable");
    (0..p)
        .map(|j| {
            let log_excl = alpha.iter().fold(T::zero(), |acc, a| {
                acc + (T::one() - a.as_ref()[j]).max(floor).ln()
            });
            T::one() - log_excl.exp()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_effect_pip_is_alpha() {
        let a = vec![vec![0.7f64, 0.2, 0.1]];
        let p = pip(&a, 3);
        for (x, y) in p.iter().zip(&a[0]) {
            assert!((x - y).abs() < 1e-12);
        }
    }

    #[test]
    fn two_effects_combine() {
        let p = pip(&[vec![0.5f32], vec![0.5]], 1);
        assert!((p[0] - 0.75).abs() < 1e-6);
    }
}
