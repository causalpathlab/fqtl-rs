//! Chromosome-name matching and strand.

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

/// Strand of a gene or feature: `+` (forward) or `-` (backward).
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
    fn from(strand: Strand) -> Self {
        match strand {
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
