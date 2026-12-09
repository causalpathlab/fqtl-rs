use crate::genomics::annotations::GeneId;

/// Compare chromosome names ignoring optional "chr" prefix.
///
/// Handles mixed conventions (e.g., "chr1" vs "1", "chrX" vs "X").
pub fn chr_eq(a: &str, b: &str) -> bool {
    chr_stripped(a) == chr_stripped(b)
}

/// Strip the "chr" prefix from a chromosome name for use as a lookup key.
pub fn chr_stripped(s: &str) -> &str {
    s.strip_prefix("chr").unwrap_or(s)
}

/// Gene annotation simplified for eQTL and cis-regulatory analysis.
#[derive(Debug, Clone)]
pub struct Gene {
    pub gene_id: GeneId,
    pub gene_name: Option<Box<str>>,
    pub chromosome: Box<str>,
    pub tss: u64,
    pub strand: Strand,
}

/// Collection of gene annotations with cis window utilities.
#[derive(Debug, Clone)]
pub struct GeneAnnotations {
    pub genes: Vec<Gene>,
    pub cis_window: u64,
}

impl GeneAnnotations {
    /// Get cis-regulatory window for a gene (TSS ± cis_window).
    pub fn cis_region(&self, gene_idx: usize) -> (u64, u64) {
        let gene = &self.genes[gene_idx];
        let start = gene.tss.saturating_sub(self.cis_window);
        let end = gene.tss + self.cis_window;
        (start, end)
    }

    /// Get SNP indices within cis window for a gene.
    pub fn cis_snp_indices(
        &self,
        gene_idx: usize,
        snp_positions: &[u64],
        snp_chromosomes: &[Box<str>],
    ) -> Vec<usize> {
        let gene = &self.genes[gene_idx];
        let (start, end) = self.cis_region(gene_idx);

        snp_positions
            .iter()
            .enumerate()
            .filter(|(idx, &pos)| {
                chr_eq(&snp_chromosomes[*idx], &gene.chromosome) && pos >= start && pos <= end
            })
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// forward vs. backward(reverse) alignment reads
#[derive(Hash, PartialEq, Eq, PartialOrd, Ord, Clone, Debug, Copy, Default)]
pub enum Strand {
    #[default]
    Forward,
    Backward,
}

impl std::fmt::Display for Strand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let x: Box<str> = (*self).into();
        write!(f, "{}", x)
    }
}

impl From<Strand> for Box<str> {
    fn from(read_direction: Strand) -> Self {
        match read_direction {
            Strand::Forward => Box::from("+"),
            Strand::Backward => Box::from("-"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chr_eq_same_prefix() {
        assert!(chr_eq("chr1", "chr1"));
        assert!(chr_eq("chrX", "chrX"));
        assert!(!chr_eq("chr1", "chr2"));
    }

    #[test]
    fn test_chr_eq_no_prefix() {
        assert!(chr_eq("1", "1"));
        assert!(chr_eq("X", "X"));
        assert!(!chr_eq("1", "2"));
    }

    #[test]
    fn test_chr_eq_mixed_prefix() {
        assert!(chr_eq("chr1", "1"));
        assert!(chr_eq("1", "chr1"));
        assert!(chr_eq("chrX", "X"));
        assert!(chr_eq("X", "chrX"));
        assert!(chr_eq("chrMT", "MT"));
        assert!(chr_eq("MT", "chrMT"));
    }

    #[test]
    fn test_chr_eq_mixed_no_match() {
        assert!(!chr_eq("chr1", "2"));
        assert!(!chr_eq("1", "chr2"));
        assert!(!chr_eq("chrX", "Y"));
    }
}
