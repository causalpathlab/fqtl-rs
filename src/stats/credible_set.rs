use num_traits::Float;

/// Smallest set of variables whose weights sum to at least `coverage`, by
/// decreasing weight. Variables with zero weight (excluded earlier) never enter.
pub fn credible_set<T: Float>(alpha: &[T], coverage: T) -> Vec<usize> {
    let mut order: Vec<usize> = (0..alpha.len()).filter(|&j| alpha[j] > T::zero()).collect();
    order.sort_by(|&a, &b| {
        alpha[b]
            .partial_cmp(&alpha[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut cum = T::zero();
    let mut cs = Vec::new();
    for j in order {
        cs.push(j);
        cum = cum + alpha[j];
        if cum >= coverage {
            break;
        }
    }
    cs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smallest_covering_set() {
        let a = [0.05, 0.6, 0.3, 0.05];
        assert_eq!(credible_set(&a, 0.85), vec![1, 2]);
        assert_eq!(credible_set(&a, 0.5), vec![1]);
    }

    #[test]
    fn zero_weights_never_enter() {
        assert_eq!(credible_set(&[0.0, 0.4, 0.0], 0.95), vec![1]);
    }
}
