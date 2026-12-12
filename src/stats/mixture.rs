use num_traits::Float;

/// Mean and sd of `sum_l z_l b_l` over independent single effects: with `z_l`
/// selecting variable `j` with probability `alpha[l][j]` and `b_lj` of mean
/// `mean[l][j]` and sd `sd[l][j]`, per variable, `sum_l alpha b` and
/// `sqrt(sum_l [alpha (b^2 + s^2) - (alpha b)^2])` (susieR's
/// `susie_get_posterior_mean` / `susie_get_posterior_sd`), over `p` variables
/// (zeros without effects). An effect that cannot select a variable
/// (`alpha` 0) adds nothing to it, whatever its `b` and `s`.
pub fn mixture_mean_se<T: Float>(
    p: usize,
    alpha: &[impl AsRef<[T]>],
    mean: &[impl AsRef<[T]>],
    sd: &[impl AsRef<[T]>],
) -> (Vec<T>, Vec<T>) {
    let (mut m, mut var) = (vec![T::zero(); p], vec![T::zero(); p]);
    for ((a, b), s) in alpha.iter().zip(mean).zip(sd) {
        let (a, b, s) = (a.as_ref(), b.as_ref(), s.as_ref());
        for j in (0..p).filter(|&j| a[j] > T::zero()) {
            // α(b² + s²) − (αb)², never negative for α in [0, 1]
            m[j] = m[j] + a[j] * b[j];
            var[j] = var[j] + a[j] * s[j] * s[j] + a[j] * (T::one() - a[j]) * b[j] * b[j];
        }
    }
    (m, var.into_iter().map(Float::sqrt).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_effect_moments_are_its_own() {
        let alpha = vec![vec![0.0, 1.0, 0.0]];
        let (m, s) = mixture_mean_se(3, &alpha, &[vec![0.0, 0.5, 0.0]], &[vec![0.0, 0.1, 0.0]]);
        assert!((m[1] - 0.5).abs() < 1e-12 && (s[1] - 0.1).abs() < 1e-12);
        assert_eq!((m[0], s[0]), (0.0, 0.0));
    }

    #[test]
    fn moments_of_independent_single_effects() {
        // sum_l a_l b_l and sqrt(sum_l [a_l (b_l^2 + s_l^2) - (a_l b_l)^2])
        let alpha = vec![vec![0.6f64], vec![0.3]];
        let (b, s) = (vec![vec![1.0], vec![-2.0]], vec![vec![0.2], vec![0.5]]);
        let (m, se) = mixture_mean_se(1, &alpha, &b, &s);
        let mean = 0.6 * 1.0 + 0.3 * -2.0;
        let var = 0.6 * (1.0 + 0.04) - 0.36 + 0.3 * (4.0 + 0.25) - 0.36;
        assert!((m[0] - mean).abs() < 1e-12);
        assert!((se[0] - var.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn an_effect_that_cannot_select_a_variable_adds_nothing() {
        let alpha = vec![vec![0.0f64, 1.0], vec![0.5, 0.0]];
        let b = vec![vec![0.0, 2.0], vec![1.0, 0.0]];
        let s = vec![vec![f64::INFINITY, 0.1], vec![0.2, f64::INFINITY]];
        let (m, se) = mixture_mean_se(2, &alpha, &b, &s);
        assert!(m.iter().chain(&se).all(|v| v.is_finite()), "{m:?} {se:?}");
        assert!((se[1] - 0.1).abs() < 1e-12);
    }
}
