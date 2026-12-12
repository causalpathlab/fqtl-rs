//! NATTO's exposures: a block's genotype calls as hard 0/1/2 dosages.

use crate::io::genotype::GenotypeMatrix;
use crate::summary_stats::ld_block::LdBlock;
use nalgebra::DMatrix;

/// A block's dosages as 0/1/2, NaN where a call is missing (NATTO leaves it
/// out of that variant's fits). A fractional dosage is rounded to the nearest
/// genotype, since the cuts need hard 0/1/2 values. Also returns the number of
/// calls rounded.
pub fn block_dosages(geno: &GenotypeMatrix, block: &LdBlock) -> (DMatrix<f64>, usize) {
    let mut n_rounded = 0usize;
    let g = DMatrix::from_fn(geno.num_individuals(), block.num_snps(), |i, j| {
        let v = geno.genotypes[(i, block.snp_start + j)] as f64;
        if !v.is_finite() {
            return f64::NAN;
        }
        let h = v.round().clamp(0.0, 2.0);
        if h != v {
            n_rounded += 1;
        }
        h
    });
    (g, n_rounded)
}
