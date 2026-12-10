//! Ancestry principal components from genome-wide genotypes, to use as the
//! measured confounders `W`.
//!
//! The PCs must come from variants *outside* the region being fine-mapped: a
//! PC computed from the tested variants is a weighted sum of them, so it would
//! partly reveal each variant's own genotype in its propensity model (Lemma 1,
//! positivity) and absorb the causal signal.

use crate::linalg::traits::{MatOps, RandomizedAlgs};
use anyhow::{ensure, Result};
use nalgebra::DMatrix;

/// Top `k` principal-component scores (n × k, `U D`) of the standardized
/// dosage matrix `g` (n × m), by randomized SVD.
pub fn compute_genotype_pcs(g: &DMatrix<f64>, k: usize) -> Result<DMatrix<f64>> {
    ensure!(
        k >= 1 && k < g.nrows().min(g.ncols()),
        "need 1 <= num_pcs ({k}) < min(individuals {}, variants {})",
        g.nrows(),
        g.ncols()
    );
    let (u, d, _) = g.scale_columns().rsvd(k)?;
    let mut pcs = u.columns(0, k).into_owned();
    for (mut c, s) in pcs.column_iter_mut().zip(d.iter()) {
        c *= *s;
    }
    Ok(pcs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::dosage_confounded::{simulate_dosage_confounded, DosageSimParams};

    #[test]
    fn pcs_track_ancestry() {
        let sim = simulate_dosage_confounded(&DosageSimParams {
            num_individuals: 1000,
            num_snps: 20,
            num_causal: 1,
            num_background_snps: 1000,
            fst: 0.15,
            ..Default::default()
        })
        .unwrap();
        let pcs = compute_genotype_pcs(&sim.background, 2).unwrap();
        // regress each ancestry column on the 2 PCs: high R^2
        let x = {
            let mut x = DMatrix::from_element(pcs.nrows(), 3, 1.0);
            x.view_mut((0, 1), (pcs.nrows(), 2)).copy_from(&pcs);
            x
        };
        for c in sim.covar.column_iter() {
            let y = c.clone_owned();
            let beta = (x.tr_mul(&x)).lu().solve(&x.tr_mul(&y)).unwrap();
            let r = &y - &x * beta;
            let ym = y.mean();
            let r2 = 1.0 - r.norm_squared() / y.iter().map(|v| (v - ym).powi(2)).sum::<f64>();
            assert!(r2 > 0.8, "ancestry R^2 on PCs {r2}");
        }
    }
}
