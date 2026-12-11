use anyhow::{ensure, Result};
use log::info;
use nalgebra::DMatrix;
use rustc_hash::FxHashSet as HashSet;

use crate::genomics::coordinates::chr_eq;
use crate::io::text::read_lines;

/// Genotype matrix with metadata
#[derive(Debug, Clone)]
pub struct GenotypeMatrix {
    pub genotypes: DMatrix<f32>, // N individuals x M SNPs (values: 0, 1, 2)
    pub individual_ids: Vec<Box<str>>,
    pub snp_ids: Vec<Box<str>>,
    pub chromosomes: Vec<Box<str>>,
    pub positions: Vec<u64>,
    pub allele1: Vec<Box<str>>,
    pub allele2: Vec<Box<str>>,
}

impl GenotypeMatrix {
    pub fn num_individuals(&self) -> usize {
        self.genotypes.nrows()
    }

    pub fn num_snps(&self) -> usize {
        self.genotypes.ncols()
    }
}

/// Genomic region filter for efficient SNP loading
#[derive(Debug, Clone)]
pub struct GenomicRegion {
    pub chromosome: Option<Box<str>>,
    pub left_bound: Option<u64>,
    pub right_bound: Option<u64>,
}

impl GenomicRegion {
    pub fn new(
        chromosome: Option<Box<str>>,
        left_bound: Option<u64>,
        right_bound: Option<u64>,
    ) -> Self {
        Self {
            chromosome,
            left_bound,
            right_bound,
        }
    }

    /// Check if a SNP is within this region
    pub fn contains(&self, chr: &str, pos: u64) -> bool {
        // Check chromosome
        if let Some(ref target_chr) = self.chromosome {
            if !chr_eq(chr, target_chr) {
                return false;
            }
        }

        // Check left bound
        if let Some(left) = self.left_bound {
            if pos < left {
                return false;
            }
        }

        // Check right bound
        if let Some(right) = self.right_bound {
            if pos > right {
                return false;
            }
        }

        true
    }
}

/// Trait for reading genotype data from various formats
///
/// Implementations exist for:
/// - PLINK BED/BIM/FAM format
/// - VCF format (future)
/// - BGEN format (future)
pub trait GenotypeReader {
    /// Read genotype matrix with optional filters
    fn read(
        &mut self,
        max_individuals: Option<usize>,
        region: Option<GenomicRegion>,
    ) -> Result<GenotypeMatrix>;
}

/// Parse individual IDs from either a file path or a comma-separated list;
/// also says which of the two `value` was read as.
pub(crate) fn parse_individual_ids(value: &str) -> Result<(HashSet<Box<str>>, &'static str)> {
    if value.contains(',') || !std::path::Path::new(value).is_file() {
        let ids: HashSet<Box<str>> = value
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(Box::from)
            .collect();
        ensure!(!ids.is_empty(), "Empty individual ID list");
        info!("Parsed {} individual IDs from command line", ids.len());
        Ok((ids, "a comma-separated ID list"))
    } else {
        let lines = read_lines(value)?;
        let mut ids: HashSet<Box<str>> = Default::default();
        for line in &lines {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split_whitespace().collect();
            let iid = if fields.len() >= 2 {
                fields[1]
            } else {
                fields[0]
            };
            ids.insert(iid.into());
        }
        ensure!(!ids.is_empty(), "No individual IDs found in {}", value);
        info!("Read {} individual IDs from {}", ids.len(), value);
        Ok((ids, "a file"))
    }
}

/// Subset a GenotypeMatrix to keep only the specified individual (row) indices.
pub fn filter_individuals(geno: &mut GenotypeMatrix, indices: &[usize]) {
    if indices.len() == geno.num_individuals() && indices.iter().enumerate().all(|(i, &j)| i == j) {
        return;
    }
    let m = geno.genotypes.ncols();
    geno.genotypes = DMatrix::from_fn(indices.len(), m, |i, j| geno.genotypes[(indices[i], j)]);
    geno.individual_ids = indices
        .iter()
        .map(|&i| geno.individual_ids[i].clone())
        .collect();
}

/// Test genotypes `g` (individuals × variants), with made-up ids on
/// chromosome 1 at positions 0, 1, ...
#[cfg(test)]
pub(crate) fn test_genotypes(g: nalgebra::DMatrix<f32>) -> GenotypeMatrix {
    let (n, m) = g.shape();
    GenotypeMatrix {
        genotypes: g,
        individual_ids: (0..n).map(|i| format!("i{i}").into()).collect(),
        snp_ids: (0..m).map(|j| format!("rs{j}").into()).collect(),
        chromosomes: vec!["1".into(); m],
        positions: (0..m as u64).collect(),
        allele1: vec!["A".into(); m],
        allele2: vec!["T".into(); m],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_genomic_region_contains() {
        let region = GenomicRegion::new(Some("chr1".into()), Some(1000), Some(2000));

        assert!(region.contains("chr1", 1500));
        assert!(!region.contains("chr2", 1500));
        assert!(!region.contains("chr1", 500));
        assert!(!region.contains("chr1", 2500));
    }

    #[test]
    fn test_genomic_region_chr_only() {
        let region = GenomicRegion::new(Some("chr1".into()), None, None);

        assert!(region.contains("chr1", 100));
        assert!(region.contains("chr1", 999999));
        assert!(!region.contains("chr2", 100));
    }

    #[test]
    fn test_genomic_region_cross_prefix() {
        // "chr1" region should match SNPs labeled "1" and vice versa
        let region_with = GenomicRegion::new(Some("chr1".into()), Some(1000), Some(2000));
        assert!(region_with.contains("1", 1500));
        assert!(!region_with.contains("2", 1500));

        let region_without = GenomicRegion::new(Some("1".into()), Some(1000), Some(2000));
        assert!(region_without.contains("chr1", 1500));
        assert!(!region_without.contains("chr2", 1500));
    }

    #[test]
    fn test_genomic_region_position_only() {
        let region = GenomicRegion::new(None, Some(1000), Some(2000));

        assert!(region.contains("chr1", 1500));
        assert!(region.contains("chr2", 1500));
        assert!(!region.contains("chr1", 500));
    }
}
