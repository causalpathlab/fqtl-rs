use nalgebra::DMatrix;
use num_traits::float::TotalOrder;
use num_traits::Float;

/// Smallest set of variables whose weights sum to at least `coverage`, by
/// decreasing weight. Variables with zero weight (excluded earlier) never enter.
pub fn credible_set<T: Float + TotalOrder>(alpha: &[T], coverage: T) -> Vec<usize> {
    let mut order: Vec<usize> = (0..alpha.len()).filter(|&j| alpha[j] > T::zero()).collect();
    order.sort_by(|&a, &b| alpha[b].total_cmp(&alpha[a]));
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

/// One single effect's credible set.
#[derive(Debug, Clone, PartialEq)]
pub struct CredibleSet {
    /// Index of the effect (0-based; reported as `L{effect + 1}`).
    pub effect: usize,
    /// `(variable, alpha)` by decreasing alpha.
    pub members: Vec<(usize, f32)>,
}

/// Purity is computed over at most this many members (the largest alpha
/// first), as in susieR.
const PURITY_MAX_MEMBERS: usize = 100;

/// An effect whose weights on the variables sum to less than this (the rest
/// on a null slot or an off gate) is more likely absent than present, and
/// gets no credible set.
pub const MIN_EFFECT_MASS: f32 = 0.5;

/// Credible sets of the single effects `alpha[l][j]` at `coverage`.
///
/// An effect's weights may sum to less than 1 (a null slot, or a gate on the
/// trait). An effect below [`MIN_EFFECT_MASS`] gets no set; otherwise its set
/// is built from its weights normalized over the variables, so a set covers
/// the effect's location given the effect is present, and members carry
/// those normalized weights. Weights that already sum to 1 are unchanged.
///
/// With `purity = Some((x, min))`, a set whose members' smallest absolute
/// correlation in `x` (columns = variables) is below `min` is dropped: the
/// common SuSiE filter for effects spread over unlinked variables.
pub fn credible_sets(
    alpha: &[Vec<f32>],
    coverage: f32,
    purity_filter: Option<(&DMatrix<f32>, f32)>,
) -> Vec<CredibleSet> {
    alpha
        .iter()
        .enumerate()
        .filter_map(|(l, a)| {
            let mass: f32 = a.iter().sum();
            if mass.is_nan() || mass < MIN_EFFECT_MASS {
                return None;
            }
            let a: Vec<f32> = a.iter().map(|&v| v / mass).collect();
            let cs = credible_set(&a, coverage);
            if let Some((x, min)) = purity_filter {
                if !is_pure(x, &cs, min) {
                    return None;
                }
            }
            Some(CredibleSet {
                effect: l,
                members: cs.iter().map(|&j| (j, a[j])).collect(),
            })
        })
        .collect()
}

/// Whether every pair among the `members` columns of `x` (at most the first
/// [`PURITY_MAX_MEMBERS`]) has absolute Pearson correlation at least `min`;
/// stops at the first pair below it. A single member is pure.
fn is_pure(x: &DMatrix<f32>, members: &[usize], min: f32) -> bool {
    let members = &members[..members.len().min(PURITY_MAX_MEMBERS)];
    if members.len() < 2 {
        return true;
    }
    let mean_norm: Vec<(f32, f32)> = members
        .iter()
        .map(|&j| {
            let c = x.column(j);
            let mu = c.mean();
            (
                mu,
                c.iter().map(|&v| (v - mu) * (v - mu)).sum::<f32>().sqrt(),
            )
        })
        .collect();
    for a in 0..members.len() {
        let (xa, (ma, na)) = (x.column(members[a]), mean_norm[a]);
        for b in a + 1..members.len() {
            let (xb, (mb, nb)) = (x.column(members[b]), mean_norm[b]);
            let dot: f32 = xa
                .iter()
                .zip(xb.iter())
                .map(|(&u, &v)| (u - ma) * (v - mb))
                .sum();
            let denom = na * nb;
            let r = if denom > 0.0 { dot / denom } else { 0.0 };
            if r.abs() < min {
                return false;
            }
        }
    }
    true
}

/// Per variable (of `p`), the effect of the set holding it, if any: the one
/// where its weight is largest when sets overlap.
pub fn set_of_each_variable(sets: &[CredibleSet], p: usize) -> Vec<Option<usize>> {
    let mut best: Vec<Option<(usize, f32)>> = vec![None; p];
    for set in sets {
        for &(j, a) in &set.members {
            if best[j].is_none_or(|(_, b)| a > b) {
                best[j] = Some((set.effect, a));
            }
        }
    }
    best.into_iter().map(|b| b.map(|(l, _)| l)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sets_condition_on_the_effect_and_skip_likely_null_effects() {
        // 0.08 of effect 0 sits on a null slot outside the variants
        let present = vec![0.88, 0.02, 0.01, 0.01];
        let absent = vec![0.1, 0.1, 0.05, 0.05];
        let sets = credible_sets(&[present, absent], 0.95, None);
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].effect, 0);
        let members: Vec<usize> = sets[0].members.iter().map(|m| m.0).collect();
        assert_eq!(members, vec![0]);
        assert!((sets[0].members[0].1 - 0.88 / 0.92).abs() < 1e-6);
    }

    #[test]
    fn smallest_covering_set() {
        let a = [0.05, 0.6, 0.3, 0.05];
        assert_eq!(credible_set(&a, 0.85), vec![1, 2]);
        assert_eq!(credible_set(&a, 0.5), vec![1]);
    }

    #[test]
    fn credible_sets_keep_their_effect_and_drop_impure_ones() {
        // columns 0-1 identical, 2 independent of both
        let x = nalgebra::DMatrix::from_row_slice(
            6,
            3,
            &[
                1.0f32, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 1.0,
                0.0, 0.0, -1.0,
            ],
        );
        let alpha = vec![
            vec![0.5f32, 0.48, 0.02], // a tight set {0, 1}
            vec![0.4, 0.1, 0.5],      // {2, 0, 1}: 2 and 0 uncorrelated
        ];
        let sets = credible_sets(&alpha, 0.95, None);
        assert_eq!(sets.len(), 2);
        assert_eq!(sets[1].effect, 1);
        assert_eq!(sets[1].members, vec![(2, 0.5), (0, 0.4), (1, 0.1)]);
        let pure = credible_sets(&alpha, 0.95, Some((&x, 0.5)));
        assert_eq!(pure.len(), 1);
        assert_eq!(pure[0].effect, 0);
        assert_eq!(pure[0].members, vec![(0, 0.5), (1, 0.48)]);
        assert!(is_pure(&x, &[0, 1], 0.999));
        assert!(!is_pure(&x, &[0, 2], 1e-6));
        assert!(is_pure(&x, &[2], 1.0));
        assert_eq!(set_of_each_variable(&pure, 3), vec![Some(0), Some(0), None]);
    }

    #[test]
    fn zero_weights_never_enter() {
        assert_eq!(credible_set(&[0.0, 0.4, 0.0], 0.95), vec![1]);
    }
}
