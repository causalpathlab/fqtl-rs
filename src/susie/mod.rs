//! Sum of single effects (SuSiE) fine-mapping.
//!
//! - `cavi`: coordinate-ascent SuSiE (IBSS), as susieR's `susie()`.
//! - `individual`: fit-susie's block fit: susieR's covariate recipe, then `cavi`.
//! - `prs`: per-block CAVI fit on individual-level data (fit-susie and the
//!   ridge-PRS route).
//! - `rss`: CAVI fit on summary statistics, in the LD eigen-space.
//! - `mcmc`: MCMC fit on summary statistics (`mcmc::gibbs`: SuSiE's Gibbs
//!   sampler).
pub mod cavi;
pub mod individual;
pub mod mcmc;
pub mod prs;
pub mod rss;

// The per-block result and RSS settings these fitters take and return.
pub use crate::summary_stats::pipeline::{BlockFitResult, RssParams};
pub use mcmc::{McmcFitParams, McmcSampler};
pub use prs::fit_block_cavi;
pub use rss::CaviRss;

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
/// effect not `active` (prior variance at most [`SUSIE_PRIOR_TOL`]) or with
/// the same members as an earlier effect (active or not) is
/// left out, and so is a set whose members' smallest absolute correlation in
/// `x` (the genotypes of the fitted variants) is below [`SUSIE_MIN_PURITY`].
/// Purity is over at most 100 members, the largest α first (susieR samples
/// 100 at random). An effect with non-finite weights (a failed fit) gets no
/// set.
pub(crate) fn susie_credible_sets(
    alpha: &[Vec<f32>],
    active: &[bool],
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
        let mut cum = 0.0f64;
        let size = order
            .iter()
            .take_while(|&&j| {
                cum += f64::from(a[j]);
                cum - f64::from(a[j]) < f64::from(SUSIE_COVERAGE)
            })
            .count();
        let cs = order[..size].to_vec();
        // susieR compares the members in variable order
        let mut key = cs.clone();
        key.sort_unstable();
        let duplicate = seen.contains(&key);
        seen.push(key);
        if !active[l] || duplicate || !is_pure(x, &cs, SUSIE_MIN_PURITY) {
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
    #[test]
    fn same_members_in_another_order_are_one_set() {
        let x = DMatrix::from_fn(50, 3, |i, j| {
            ((i * 7 + j) % 5) as f32 + if j < 2 { i as f32 } else { 0.0 }
        });
        let alpha = vec![vec![0.6, 0.4, 0.0], vec![0.45, 0.55, 0.0]];
        let sets = susie_credible_sets(&alpha, &[true, true], &x);
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].effect, 0);
    }
}
