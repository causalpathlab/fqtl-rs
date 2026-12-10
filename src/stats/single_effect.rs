use num_traits::Float;

/// Posterior `(mean, var)` of a single effect's size given it is on variable
/// `j`, with `z = x_j'r / σ²`, `d = x_j'x_j / σ²` and prior variance `v`:
/// `var = 1 / (d + 1/v)`, `mean = var z`.
pub fn ser_posterior<T: Float>(z: T, d: T, v: T) -> (T, T) {
    let var = T::one() / (d + T::one() / v);
    (var * z, var)
}

/// Log Bayes factor of a single effect on variable `j` against no effect,
/// its size integrated out: `0.5 (z² / (d + 1/v) - ln(1 + d v))`, with `z`,
/// `d` and `v` as in [`ser_posterior`]. At `z = 0` it is the Occam penalty
/// alone.
pub fn ser_log_bf<T: Float>(z: T, d: T, v: T) -> T {
    let half = T::from(0.5).expect("representable");
    half * (z * z / (d + T::one() / v) - (T::one() + d * v).ln())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Bayes factor is the ratio of `N(z; 0, d + d² v)` to `N(z; 0, d)`,
    /// the marginal of `z ~ N(d b, d)` with `b ~ N(0, v)` against `b = 0`.
    #[test]
    fn log_bf_is_the_marginal_likelihood_ratio() {
        let log_normal = |x: f64, var: f64| -0.5 * var.ln() - x * x / (2.0 * var);
        for (z, d, v) in [(2.0, 3.0, 0.5), (-1.0, 10.0, 4.0), (0.0, 1.0, 1.0)] {
            let ratio = log_normal(z, d + d * d * v) - log_normal(z, d);
            assert!((ser_log_bf(z, d, v) - ratio).abs() < 1e-12);
        }
    }

    #[test]
    fn posterior_is_the_conjugate_normal() {
        let (mean, var) = ser_posterior(2.0, 3.0, 0.5);
        // precision d + 1/v = 5
        assert!((var - 0.2f64).abs() < 1e-15 && (mean - 0.4).abs() < 1e-15);
    }
}
