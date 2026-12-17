//! Principal components to use as measured confounders `W`, e.g. ancestry
//! PCs of genome-wide genotypes or expression PCs of a phenotype table.
//!
//! The PCs must come from variants *outside* the region being fine-mapped: a
//! PC computed from the tested variants is a weighted sum of them, so it would
//! partly reveal each variant's own genotype in its propensity model (Lemma 1,
//! positivity) and absorb the causal signal.

use crate::genomics::coordinates::canonical_chr;
use crate::io::genotype::GenotypeMatrix;
use crate::linalg::traits::{MatOps, RandomizedAlgs};
use anyhow::{ensure, Context, Result};
use log::info;
use nalgebra::DMatrix;
use rustc_hash::{FxHashMap as HashMap, FxHashSet};

/// Principal-component scores and the share of the total sum of squares each
/// one explains.
pub struct PcScores {
    /// `U D`, n × k.
    pub scores: DMatrix<f64>,
    /// `d_k² / ||z||²_F` for each PC, in decreasing order.
    pub variance_explained: Vec<f64>,
}

/// Top `k` principal-component scores (n × k, `U D`) of an already
/// standardized matrix `z` (n × m), by randomized SVD.
pub fn compute_pcs(z: &DMatrix<f64>, k: usize) -> Result<PcScores> {
    ensure!(
        k >= 1 && k < z.nrows().min(z.ncols()),
        "need 1 <= num_pcs ({k}) < min(individuals {}, columns {})",
        z.nrows(),
        z.ncols()
    );
    // a NaN or infinity carries into the total (the SVD does not return on NaN)
    let total = z.norm_squared();
    ensure!(
        total.is_finite() && total > 0.0,
        "PCs of a matrix with a missing or infinite value, or no variation"
    );
    let (u, d, _) = z.rsvd(k)?;
    let mut scores = u.columns(0, k).into_owned();
    for (mut c, s) in scores.column_iter_mut().zip(d.iter()) {
        c *= *s;
    }
    let variance_explained = d.iter().take(k).map(|s| s * s / total).collect();
    Ok(PcScores {
        scores,
        variance_explained,
    })
}

/// Top `k` principal-component scores (n × k, `U D`) of the standardized
/// dosage matrix `g` (n × m), by randomized SVD.
pub fn compute_genotype_pcs(g: &DMatrix<f64>, k: usize) -> Result<DMatrix<f64>> {
    Ok(compute_pcs(&g.scale_columns(), k)?.scores)
}

/// Top `k` PCs of the genome-wide genotypes `gw`, for the individuals of
/// `geno` in its order. Variants of `geno` (those being fine-mapped) are
/// dropped from `gw`, since a PC built from them would reveal each one's own
/// genotype: those at the place of one, whatever its name in `gw`, and those
/// of its name on its chromosome, whatever the assembly `gw` is in.
pub fn compute_ancestry_pcs(
    gw: &GenotypeMatrix,
    geno: &GenotypeMatrix,
    k: usize,
) -> Result<DMatrix<f64>> {
    let row: HashMap<&str, usize> = gw
        .individual_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_ref(), i))
        .collect();
    let mut places: FxHashSet<(&str, u64)> = FxHashSet::default();
    let mut names: FxHashSet<(&str, &str)> = FxHashSet::default();
    for j in 0..geno.num_snps() {
        let chr = canonical_chr(&geno.chromosomes[j]);
        places.insert((chr, geno.positions[j]));
        // `.` is PLINK's word for no name
        if geno.snp_ids[j].as_ref() != "." {
            names.insert((chr, geno.snp_ids[j].as_ref()));
        }
    }
    let cols: Vec<usize> = (0..gw.num_snps())
        .filter(|&j| {
            let chr = canonical_chr(&gw.chromosomes[j]);
            !places.contains(&(chr, gw.positions[j]))
                && !names.contains(&(chr, gw.snp_ids[j].as_ref()))
        })
        .collect();
    if cols.len() < gw.num_snps() {
        info!(
            "ancestry PCs: dropped {} variants that are also tested",
            gw.num_snps() - cols.len()
        );
    }
    let rows = geno
        .individual_ids
        .iter()
        .map(|id| {
            row.get(id.as_ref()).copied().with_context(|| {
                format!("individual '{id}' missing from the genome-wide genotypes")
            })
        })
        .collect::<Result<Vec<usize>>>()?;
    let g = DMatrix::from_fn(rows.len(), cols.len(), |r, c| {
        gw.genotypes[(rows[r], cols[c])] as f64
    });
    let pcs = compute_genotype_pcs(&g, k)?;
    info!("ancestry PCs: {k} PCs from {} variants", cols.len());
    Ok(pcs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcs_explain_their_share_of_the_total_sum_of_squares() {
        // rank 2: two PCs explain everything, the first more than the second
        let a = DMatrix::from_fn(50, 1, |i, _| (i as f64 * 0.37).sin());
        let b = DMatrix::from_fn(1, 8, |_, j| 1.0 + j as f64);
        let c = DMatrix::from_fn(50, 1, |i, _| (i as f64 * 1.3).cos());
        let d = DMatrix::from_fn(1, 8, |_, j| (j as f64 - 3.5).powi(2));
        let z = &a * &b + &c * &d;
        let pcs = compute_pcs(&z, 3).unwrap();
        assert_eq!(pcs.scores.shape(), (50, 3));
        let ve = &pcs.variance_explained;
        assert!(ve[0] > ve[1] && ve[2] < 1e-12, "{ve:?}");
        assert!((ve.iter().sum::<f64>() - 1.0).abs() < 1e-10, "{ve:?}");
        // scores are U D: each column's squared norm is its share of ||z||^2
        let total = z.norm_squared();
        for (k, c) in pcs.scores.column_iter().enumerate() {
            assert!((c.norm_squared() / total - ve[k]).abs() < 1e-10);
        }
    }

    #[test]
    fn too_many_pcs_or_a_nan_is_an_error() {
        let mut z = DMatrix::from_fn(10, 4, |i, j| (i + j) as f64);
        assert!(compute_pcs(&z, 4).is_err());
        z[(2, 1)] = f64::NAN;
        assert!(compute_pcs(&z, 2).is_err());
    }
    use crate::simulation::genotypes::{simulate_admixture, AdmixtureParams};

    #[test]
    fn pcs_track_ancestry() {
        let sim = simulate_admixture(
            &AdmixtureParams {
                num_individuals: 1000,
                num_snps: 20,
                num_background_snps: 1000,
                fst: 0.15,
                ..Default::default()
            },
            &[],
            42,
        )
        .unwrap();
        let pcs = compute_genotype_pcs(
            &sim.background.as_ref().unwrap().genotypes.map(f64::from),
            2,
        )
        .unwrap();
        // regress each ancestry column on the 2 PCs: high R^2
        let x = {
            let mut x = DMatrix::from_element(pcs.nrows(), 3, 1.0);
            x.view_mut((0, 1), (pcs.nrows(), 2)).copy_from(&pcs);
            x
        };
        let q = &sim.ancestry.proportions;
        for c in q.columns(0, q.ncols() - 1).column_iter() {
            let y = c.clone_owned();
            let beta = (x.tr_mul(&x)).lu().solve(&x.tr_mul(&y)).unwrap();
            let r = &y - &x * beta;
            let ym = y.mean();
            let r2 = 1.0 - r.norm_squared() / y.iter().map(|v| (v - ym).powi(2)).sum::<f64>();
            assert!(r2 > 0.8, "ancestry R^2 on PCs {r2}");
        }
    }
}
