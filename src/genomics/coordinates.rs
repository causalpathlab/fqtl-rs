//! Chromosome names and strand.

/// A chromosome's name in fqtl's one form, whatever the convention it came
/// in: no `chr` prefix (any case), and PLINK's human numeric codes and other
/// spellings of the sex chromosomes and mitochondria by name:
/// `23`/`x` → `X`, `24`/`y` → `Y`, `25`/`xy` → `XY` (the pseudo-autosomal
/// regions), `26`/`M`/`m`/`mt` → `MT`. Every reader of chromosome names
/// matches through this, and genotypes carry it, so outputs name each
/// chromosome one way.
pub fn canonical_chr(s: &str) -> &str {
    let name = match s.get(..3) {
        Some(prefix) if prefix.eq_ignore_ascii_case("chr") => &s[3..],
        _ => s,
    };
    match name {
        "23" | "x" => "X",
        "24" | "y" => "Y",
        "25" | "xy" | "Xy" | "xY" => "XY",
        "26" | "M" | "m" | "mt" | "Mt" | "mT" => "MT",
        _ => name,
    }
}

/// Whether two chromosome names name the same chromosome, whatever their
/// conventions (`chr1` and `1`, `chrX` and `23`): see [`canonical_chr`].
pub fn chr_eq(a: &str, b: &str) -> bool {
    canonical_chr(a) == canonical_chr(b)
}

/// Strand of a gene or feature: `+` (forward) or `-` (backward).
#[derive(Hash, PartialEq, Eq, PartialOrd, Ord, Clone, Debug, Copy, Default)]
pub enum Strand {
    #[default]
    Forward,
    Backward,
}

impl Strand {
    /// Transcription start site of a feature spanning `start..=end`: its
    /// start on the forward strand, its end on the backward strand.
    pub fn tss(self, start: u64, end: u64) -> u64 {
        match self {
            Strand::Forward => start,
            Strand::Backward => end,
        }
    }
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
    fn the_tss_is_the_start_on_the_forward_strand_and_the_end_on_the_backward() {
        assert_eq!(Strand::Forward.tss(100, 200), 100);
        assert_eq!(Strand::Backward.tss(100, 200), 200);
    }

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
    fn plink_codes_and_spellings_are_one_name() {
        for (names, canonical) in [
            (&["X", "x", "chrX", "CHRX", "23", "chr23"][..], "X"),
            (&["Y", "y", "chrY", "24"][..], "Y"),
            (&["XY", "xy", "chrXY", "25"][..], "XY"),
            (&["MT", "M", "m", "chrM", "chrMT", "26"][..], "MT"),
            (&["1", "chr1", "Chr1"][..], "1"),
            (&["22", "chr22"][..], "22"),
        ] {
            for &n in names {
                assert_eq!(canonical_chr(n), canonical, "{n}");
            }
        }
        assert!(chr_eq("chrX", "23"));
        assert!(!chr_eq("X", "XY"));
        assert!(!chr_eq("2", "23"));
    }

    #[test]
    fn test_chr_eq_mixed_no_match() {
        assert!(!chr_eq("chr1", "2"));
        assert!(!chr_eq("1", "chr2"));
        assert!(!chr_eq("chrX", "Y"));
    }
}
