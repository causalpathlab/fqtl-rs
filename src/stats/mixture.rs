use num_traits::Float;

/// Mean and sd of `sum_l z_l b_l` over the single-effect mixture: with `z_l`
/// selecting variable `j` with probability `alpha[l][j]` and `b_lj` of mean
/// `mean[l][j]` and sd `sd[l][j]`, per variable,
/// `sum_l alpha b` and `sqrt(sum_l alpha (b^2 + s^2) - mean^2)` (floored at 0),
/// over `p` variables (zeros without effects).
pub fn mixture_mean_se<T: Float>(
    p: usize,
    alpha: &[impl AsRef<[T]>],
    mean: &[impl AsRef<[T]>],
    sd: &[impl AsRef<[T]>],
) -> (Vec<T>, Vec<T>) {
    let (mut m, mut second) = (vec![T::zero(); p], vec![T::zero(); p]);
    for ((a, b), s) in alpha.iter().zip(mean).zip(sd) {
        let (a, b, s) = (a.as_ref(), b.as_ref(), s.as_ref());
        for j in 0..p {
            m[j] = m[j] + a[j] * b[j];
            second[j] = second[j] + a[j] * (b[j] * b[j] + s[j] * s[j]);
        }
    }
    let se = second
        .iter()
        .zip(&m)
        .map(|(&q, &mu)| (q - mu * mu).max(T::zero()).sqrt())
        .collect();
    (m, se)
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
    fn moments_of_the_alpha_mixture() {
        // sum_l a_l b_l and sqrt(sum_l a_l (b_l^2 + s_l^2) - mean^2)
        let alpha = vec![vec![0.6f64], vec![0.3]];
        let (b, s) = (vec![vec![1.0], vec![-2.0]], vec![vec![0.2], vec![0.5]]);
        let (m, se) = mixture_mean_se(1, &alpha, &b, &s);
        let mean = 0.6 * 1.0 + 0.3 * -2.0;
        let second = 0.6 * (1.0 + 0.04) + 0.3 * (4.0 + 0.25);
        assert!((m[0] - mean).abs() < 1e-12);
        assert!((se[0] - (second - mean * mean).sqrt()).abs() < 1e-12);
    }
}
