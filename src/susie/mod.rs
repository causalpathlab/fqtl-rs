//! Sum of single effects (SuSiE) fine-mapping.
//!
//! - `ibss`: coordinate-ascent SuSiE (IBSS), as susieR's `susie()`.
//! - `individual`: fit-susie's and fit-mtsusie's block fits: susieR's covariate
//!   recipe, then `ibss` or `multi_trait`.
//! - `multi_trait`: multi-trait SuSiE, effects shared by subsets of the traits.
//! - `rss`: IBSS fit on summary statistics, in the LD eigen-space, and the
//!   block runner every RSS fitter (IBSS, MCMC) shares.
//! - `mcmc`: MCMC fit on summary statistics (`mcmc::gibbs`: SuSiE's Gibbs
//!   sampler).
pub mod ibss;
pub mod individual;
pub mod mcmc;
pub mod multi_trait;
pub mod rss;

pub use mcmc::{McmcFitParams, McmcSampler};
pub use rss::IbssRss;

use crate::stats::credible_set::is_pure;
use crate::stats::CredibleSet;
use nalgebra::DMatrix;

/// Coverage of a SuSiE credible set.
pub const SUSIE_COVERAGE: f32 = 0.95;
/// A SuSiE credible set whose members' smallest absolute correlation is
/// below this is not reported (susieR's `min_abs_corr`).
pub const SUSIE_MIN_PURITY: f32 = 0.5;
/// An effect whose prior variance is at most this is inactive: it counts in
/// no PIP and no credible set (susieR's `prior_tol`, and the `1e-9` of
/// `susie_get_cs`).
pub const SUSIE_PRIOR_TOL: f64 = 1e-9;

/// The SuSiE credible sets of one trait's single effects `alpha[l][j]`, as
/// susieR's `susie_get_cs` at its defaults: each effect's smallest set
/// reaching [`SUSIE_COVERAGE`] by decreasing α (ties in variable order); an
/// effect not `active` (prior variance at most [`SUSIE_PRIOR_TOL`]; all are
/// active when `None`) or with
/// the same members as an earlier effect (active or not) is
/// left out, and so is a set whose members' smallest absolute correlation in
/// `x` (the genotypes of the fitted variants) is below [`SUSIE_MIN_PURITY`].
/// Purity is over at most 100 members, the largest α first (susieR samples
/// 100 at random). An effect with non-finite weights (a failed fit), or
/// whose weights sum to less than the coverage (likely absent), gets no set.
pub(crate) fn susie_credible_sets(
    alpha: &[Vec<f32>],
    active: Option<&[bool]>,
    x: &DMatrix<f32>,
) -> Vec<CredibleSet> {
    let mut seen: Vec<Vec<usize>> = Vec::with_capacity(alpha.len());
    let mut sets = Vec::new();
    for (l, a) in alpha.iter().enumerate() {
        if a.iter().any(|v| !v.is_finite()) {
            continue;
        }
        let mut order: Vec<usize> = (0..a.len()).collect();
        order.sort_by(|&i, &j| a[j].total_cmp(&a[i]));
        let mut cs = Vec::new();
        let mut cum = 0.0f64;
        for &j in &order {
            cs.push(j);
            cum += f64::from(a[j]);
            if cum >= f64::from(SUSIE_COVERAGE) {
                break;
            }
        }
        if cum < f64::from(SUSIE_COVERAGE) {
            continue;
        }
        // susieR compares the members in variable order
        let mut key = cs.clone();
        key.sort_unstable();
        let duplicate = seen.contains(&key);
        seen.push(key);
        let is_active = active.is_none_or(|a| a[l]);
        if !is_active || duplicate || !is_pure(x, &cs, SUSIE_MIN_PURITY) {
            continue;
        }
        sets.push(CredibleSet {
            effect: l,
            members: cs.iter().map(|&j| (j, a[j])).collect(),
        });
    }
    sets
}

#[cfg(test)]
mod tests {
    use super::*;

    /// susieR's `duplicated` compares the members in variable order: two
    /// effects over the same variables in a different α order are one set.
    /// Columns 0 and 1 identical, 2 independent of both.
    fn genotypes() -> DMatrix<f32> {
        DMatrix::from_row_slice(
            6,
            3,
            &[
                1.0f32, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 1.0,
                0.0, 0.0, -1.0,
            ],
        )
    }

    #[test]
    fn no_set_for_failed_inactive_impure_or_repeated_effects() {
        let alpha = vec![
            vec![0.5f32, 0.48, 0.02], // {0, 1}
            vec![f32::NAN; 3],        // a failed fit
            vec![0.47, 0.5, 0.03],    // {1, 0}: the same members as effect 0
            vec![0.4, 0.1, 0.5],      // {2, 0, 1}: 2 and 0 uncorrelated
            vec![0.0, 0.03, 0.97],    // {2}, inactive
            vec![0.01, 0.02, 0.97],   // {2}: a repeat of the inactive effect's
        ];
        let active = [true, true, true, true, false, true];
        let sets = susie_credible_sets(&alpha, Some(&active), &genotypes());
        let effects: Vec<usize> = sets.iter().map(|s| s.effect).collect();
        assert_eq!(effects, vec![0]);
        assert_eq!(sets[0].members, vec![(0, 0.5), (1, 0.48)]);
        let all = susie_credible_sets(&alpha, None, &genotypes());
        let effects: Vec<usize> = all.iter().map(|s| s.effect).collect();
        assert_eq!(effects, vec![0, 4]);
    }

    #[test]
    fn same_members_in_another_order_are_one_set() {
        let x = DMatrix::from_fn(50, 3, |i, j| {
            ((i * 7 + j) % 5) as f32 + if j < 2 { i as f32 } else { 0.0 }
        });
        let alpha = vec![vec![0.6, 0.4, 0.0], vec![0.45, 0.55, 0.0]];
        let sets = susie_credible_sets(&alpha, None, &x);
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].effect, 0);
    }
}
