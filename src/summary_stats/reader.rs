use anyhow::{ensure, Context, Result};
use log::{info, warn};
use nalgebra::DMatrix;
use rustc_hash::FxHashMap as HashMap;
use std::io::BufRead;

use crate::io::text::open_buf_reader;

use crate::genomics::alleles::{alleles_match, AlleleMatch};
use crate::genomics::coordinates::canonical_chr;
use crate::summary_stats::writer::SUMSTAT_HEADER;

/// Column indices parsed from a sumstat header.
struct SumstatColumns {
    chr: usize,
    /// "end" column (1-based position).
    end: usize,
    snp_id: Option<usize>,
    a1: Option<usize>,
    a2: Option<usize>,
    trait_idx: Option<usize>,
    /// The trait column is `trait`, holding names, rather than column indices
    /// (`trait_idx`, `phenotype_idx`).
    trait_named: bool,
    n: Option<usize>,
    z: usize,
}

/// The columns a header line (starting with '#') names; an error if it lacks
/// one that is needed, rather than a guess. `None` for a comment: a line of
/// fewer than 3 columns, or starting with '##'.
fn parse_header(line: &str) -> Result<Option<SumstatColumns>> {
    let header = line.trim_start_matches('#');
    let cols: Vec<&str> = header.split('\t').collect();
    if cols.len() < 3 || line.starts_with("##") {
        return Ok(None);
    }

    let find = |names: &[&str]| -> Option<usize> {
        cols.iter().position(|c| {
            let lower = c.to_ascii_lowercase();
            names.iter().any(|n| lower == *n)
        })
    };

    let need = |what: &str, names: &[&str]| -> Result<usize> {
        find(names).with_context(|| {
            format!(
                "no {what} column (named {}) among: {}",
                names.join(", "),
                cols.join(", ")
            )
        })
    };
    let chr = need("chromosome", &["chr", "chrom", "chromosome"])?;
    let end = need("position", &["end", "pos", "position", "bp"])?;
    let z = need("z-score", &["z", "zscore", "z_score", "z_stat"])?;

    Ok(Some(SumstatColumns {
        chr,
        end,
        snp_id: find(&["snp_id", "snp", "rsid", "id", "variant_id"]),
        a1: find(&["a1", "ea", "effect_allele", "alt"]),
        a2: find(&["a2", "nea", "non_effect_allele", "other_allele", "ref"]),
        trait_idx: find(&["trait_idx", "trait", "phenotype_idx"]),
        trait_named: find(&["trait_idx", "phenotype_idx"]).is_none() && find(&["trait"]).is_some(),
        n: find(&["n", "sample_size", "nobs"]),
        z,
    }))
}

/// The layout of a file without a header, whose rows have `num_fields`
/// columns: only fqtl's own is known.
fn headerless_columns(num_fields: usize) -> Result<SumstatColumns> {
    ensure!(
        num_fields == SUMSTAT_HEADER.split('\t').count(),
        "no header, and {num_fields} columns, so which holds the z-scores is unknown: start \
         the file with a header line such as '#chr\tpos\tsnp_id\ta1\ta2\tn\tz'"
    );
    parse_header(SUMSTAT_HEADER)?.context("fqtl's own header names no z-scores")
}

/// Z-scores read from a summary statistics file.
pub struct SumstatZscores {
    /// Shape (reference variants × traits); NaN where a variant has no usable
    /// record for a trait.
    pub zscores: DMatrix<f32>,
    /// Trait names. A `trait_idx` (or `phenotype_idx`) column holds column
    /// indices, named "0", "1", ...; a `trait` column holds names, in order of
    /// first appearance. One trait "0" without a trait column.
    pub trait_names: Vec<Box<str>>,
    pub median_n: u64,
}

/// Read z-scores and median sample size from a BGZF-compressed summary statistics file.
///
/// Returns a matrix of z-scores (M × T) aligned to the reference panel SNP ordering.
/// SNPs in the sumstat file that are not in the reference panel are skipped;
/// reference panel SNPs missing from the sumstat file, or dropped by allele
/// checks, get NaN (missing).
///
/// When ref_chromosomes/ref_positions are provided, primary matching uses (chr, position).
/// Falls back to snp_id matching otherwise; pass empty slices to match on snp_id alone.
/// When ref_allele1/ref_allele2 are provided, allele alignment is performed (flipping
/// z-scores when the effect allele is swapped, dropping strand-ambiguous or mismatched SNPs).
pub fn read_sumstat_zscores_with_n(
    path: &str,
    ref_snp_ids: &[Box<str>],
    ref_chromosomes: &[Box<str>],
    ref_positions: &[u64],
    ref_allele1: &[Box<str>],
    ref_allele2: &[Box<str>],
) -> Result<SumstatZscores> {
    let buf_reader = open_buf_reader(path)?;

    let m = ref_snp_ids.len();
    let has_pos = ref_chromosomes.len() == m && ref_positions.len() == m;
    let has_alleles = ref_allele1.len() == m && ref_allele2.len() == m;

    // Build chr+pos lookup: (canonical_chr, position) → ref index
    let mut pos_to_idx: HashMap<(&str, u64), usize> = Default::default();
    if has_pos {
        for i in 0..m {
            let key = (canonical_chr(&ref_chromosomes[i]), ref_positions[i]);
            pos_to_idx.entry(key).or_insert(i);
        }
    }

    // Build snp_id lookup (`.` is PLINK's word for no name)
    let snp_to_idx: HashMap<&str, usize> = ref_snp_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_ref(), i))
        .filter(|(id, _)| *id != ".")
        .collect();

    // trait keys in order of first appearance
    let mut trait_keys: Vec<Box<str>> = Vec::new();
    let mut trait_of: HashMap<Box<str>, usize> = Default::default();
    let mut records: Vec<(usize, usize, f32)> = Vec::new(); // (snp_idx, trait key, z)
    let mut sample_sizes: Vec<u64> = Vec::new();
    let mut cols: Option<SumstatColumns> = None;
    let mut n_ambiguous: usize = 0;
    let mut n_mismatch: usize = 0;
    let mut n_unmatched: usize = 0;
    let mut n_flipped: usize = 0;
    let mut n_matched_pos: usize = 0;
    let mut n_matched_id: usize = 0;

    for (line_no, line) in buf_reader.lines().enumerate() {
        let at = || format!("{path}:{}", line_no + 1);
        let line = line.with_context(at)?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        // Parse header
        if line.starts_with('#') {
            if let Some(named) = parse_header(line).with_context(at)? {
                cols = Some(named);
            }
            continue;
        }

        let fields: Vec<&str> = line.split('\t').collect();
        let c = match &cols {
            Some(c) => c,
            None => {
                let known = headerless_columns(fields.len()).with_context(at)?;
                warn!("{path}: no header; columns taken as in fqtl's own summary statistics");
                cols.insert(known)
            }
        };
        let min_fields = [c.chr, c.end, c.z]
            .into_iter()
            .chain(c.snp_id)
            .chain(c.a1)
            .chain(c.a2)
            .chain(c.trait_idx)
            .chain(c.n)
            .max()
            .unwrap_or(0)
            + 1;

        if fields.len() < min_fields {
            anyhow::bail!(
                "{}: {} fields, expected at least {}: {}",
                at(),
                fields.len(),
                min_fields,
                line
            );
        }

        let chr = fields[c.chr];
        let pos: u64 = fields[c.end].parse().with_context(at)?;
        let snp_id = c.snp_id.map(|i| fields[i]);
        let sum_a1 = c.a1.map(|i| fields[i]);
        let sum_a2 = c.a2.map(|i| fields[i]);
        let key = c.trait_idx.map_or("0", |i| fields[i]);
        let trait_idx = match trait_of.get(key) {
            Some(&t) => t,
            None => {
                trait_keys.push(key.into());
                trait_of.insert(key.into(), trait_keys.len() - 1);
                trait_keys.len() - 1
            }
        };
        let n: u64 =
            c.n.map(|i| fields[i].parse())
                .transpose()
                .with_context(at)?
                .unwrap_or(0);
        let z: f32 = fields[c.z].parse().with_context(at)?;

        // Match to reference panel: prefer chr+pos, fall back to snp_id
        let ref_idx = if has_pos {
            let key = (canonical_chr(chr), pos);
            if let Some(&idx) = pos_to_idx.get(&key) {
                n_matched_pos += 1;
                Some(idx)
            } else if let Some(id) = snp_id {
                if let Some(&idx) = snp_to_idx.get(id) {
                    n_matched_id += 1;
                    Some(idx)
                } else {
                    None
                }
            } else {
                None
            }
        } else if let Some(id) = snp_id {
            snp_to_idx.get(id).copied().inspect(|_| {
                n_matched_id += 1;
            })
        } else {
            None
        };

        let Some(snp_idx) = ref_idx else {
            n_unmatched += 1;
            continue;
        };

        // Allele alignment
        let mut z_final = z;
        if has_alleles {
            if let (Some(sa1), Some(sa2)) = (sum_a1, sum_a2) {
                match alleles_match(sa1, sa2, &ref_allele1[snp_idx], &ref_allele2[snp_idx]) {
                    AlleleMatch::Same => {}
                    AlleleMatch::Flipped => {
                        z_final = -z;
                        n_flipped += 1;
                    }
                    AlleleMatch::Ambiguous => {
                        n_ambiguous += 1;
                        continue;
                    }
                    AlleleMatch::Mismatch => {
                        n_mismatch += 1;
                        continue;
                    }
                }
            }
            // If sumstat has no allele columns but ref does, keep z as-is (no alignment possible)
        }

        records.push((snp_idx, trait_idx, z_final));
        sample_sizes.push(n);
    }

    anyhow::ensure!(
        !records.is_empty(),
        "{path}: no record is of a variant of the reference panel ({n_unmatched} at other \
         positions and ids, {n_mismatch} with other alleles, {n_ambiguous} strand-ambiguous)"
    );

    // keys of an index column (or the "0" of no trait column) that are all
    // integers are column indices; otherwise keys are names
    let as_index = !cols.as_ref().is_some_and(|c| c.trait_named);
    let indices: Option<Vec<usize>> = if as_index {
        trait_keys.iter().map(|k| k.parse().ok()).collect()
    } else {
        None
    };
    let (trait_names, column): (Vec<Box<str>>, Vec<usize>) = match indices {
        Some(idx) => {
            let num = idx.iter().max().map_or(1, |m| m + 1);
            ((0..num).map(|t| t.to_string().into()).collect(), idx)
        }
        None => (trait_keys.clone(), (0..trait_keys.len()).collect()),
    };
    let num_traits = trait_names.len();

    sample_sizes.sort_unstable();
    let median_n = if sample_sizes.is_empty() {
        0
    } else {
        sample_sizes[sample_sizes.len() / 2]
    };

    let n_unique_snps = records
        .iter()
        .map(|(s, _, _)| s)
        .collect::<rustc_hash::FxHashSet<_>>()
        .len();

    info!(
        "Read {} z-score records for {} traits, {} matched reference SNPs (pos: {}, id: {}), median N={}",
        records.len(),
        num_traits,
        n_unique_snps,
        n_matched_pos,
        n_matched_id,
        median_n,
    );

    if n_flipped > 0 {
        info!("Flipped z-scores for {} allele-swapped records", n_flipped);
    }
    if n_ambiguous > 0 {
        warn!(
            "Dropped {} records with strand-ambiguous alleles (A/T or C/G)",
            n_ambiguous
        );
    }
    if n_mismatch > 0 {
        warn!("Dropped {} records with mismatched alleles", n_mismatch);
    }

    let mut zscores = DMatrix::<f32>::from_element(m, num_traits, f32::NAN);
    for (snp_idx, key, z) in records {
        zscores[(snp_idx, column[key])] = z;
    }

    Ok(SumstatZscores {
        zscores,
        trait_names,
        median_n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::text::open_bgzf_writer;
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// Helper to write a BGZF file and return its path.
    fn write_bgzf(lines: &[&str]) -> String {
        let tmp = NamedTempFile::new().unwrap();
        let path = format!("{}.gz", tmp.path().to_str().unwrap());
        let mut writer = open_bgzf_writer(&path).unwrap();
        for line in lines {
            writeln!(writer, "{}", line).unwrap();
        }
        writer.finish().unwrap();
        // Keep the tempfile alive by leaking it (tests are short-lived)
        std::mem::forget(tmp);
        path
    }

    #[test]
    fn traits_may_be_named() {
        let path = write_bgzf(&[
            "#chr\tstart\tend\tsnp_id\ttrait\tn\tbeta\tse\tz\tpvalue",
            "chr1\t99\t100\trs1\tENSG2\t100\t0.1\t0.05\t2.0\t0.05",
            "chr1\t99\t100\trs1\tENSG1\t100\t0.2\t0.05\t4.0\t0.001",
            "chr1\t199\t200\trs2\tENSG2\t100\t-0.1\t0.05\t-2.0\t0.05",
        ]);
        let ref_snp_ids: Vec<Box<str>> = vec![Box::from("rs1"), Box::from("rs2")];
        let ss = read_sumstat_zscores_with_n(&path, &ref_snp_ids, &[], &[], &[], &[]).unwrap();
        // in order of first appearance
        assert_eq!(ss.trait_names, vec![Box::from("ENSG2"), Box::from("ENSG1")]);
        assert_eq!(ss.zscores[(0, 0)], 2.0);
        assert_eq!(ss.zscores[(0, 1)], 4.0);
        assert_eq!(ss.zscores[(1, 0)], -2.0);
        assert!(ss.zscores[(1, 1)].is_nan());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn integer_ids_under_a_trait_header_are_names() {
        let path = write_bgzf(&[
            "#chr\tstart\tend\tsnp_id\ttrait\tn\tbeta\tse\tz\tpvalue",
            "chr1\t99\t100\trs1\t7157\t100\t0.1\t0.05\t2.0\t0.05",
            "chr1\t99\t100\trs1\t672\t100\t0.2\t0.05\t4.0\t0.001",
        ]);
        let ref_snp_ids: Vec<Box<str>> = vec![Box::from("rs1")];
        let ss = read_sumstat_zscores_with_n(&path, &ref_snp_ids, &[], &[], &[], &[]).unwrap();
        assert_eq!(ss.trait_names, vec![Box::from("7157"), Box::from("672")]);
        assert_eq!(ss.zscores.ncols(), 2);
        let _ = std::fs::remove_file(&path);
    }

    /// fqtl's own file, cut to a region without its header line: its trait
    /// column holds names, numbers among them.
    #[test]
    fn a_file_of_fqtls_own_columns_needs_no_header() {
        let rows = [
            "chr1\t99\t100\trs1\tA\tC\t7157\t100\t0.1\t0.05\t2.0\t0.05",
            "chr1\t99\t100\trs1\tA\tC\t672\t100\t0.2\t0.05\t4.0\t0.001",
        ];
        let read = |lines: &[&str]| {
            let path = write_bgzf(lines);
            let ss = read_sumstat_zscores_with_n(&path, &["rs1".into()], &[], &[], &[], &[]);
            std::fs::remove_file(&path).unwrap();
            ss
        };
        let with_header = read(&[SUMSTAT_HEADER, rows[0], rows[1]]).unwrap();
        let without = read(&rows).unwrap();
        assert_eq!(without.trait_names, ["7157".into(), "672".into()]);
        assert_eq!(without.trait_names, with_header.trait_names);
        assert_eq!(without.zscores, with_header.zscores);
        // any other number of columns needs one
        let err = read(&["chr1\t99\t100\trs1\t0\t100\t0.1\t0.05\t2.0\t0.05"]).err();
        assert!(format!("{:#}", err.unwrap()).contains("no header"));
    }

    #[test]
    fn a_file_without_allele_columns_is_read_as_it_is() {
        let path = write_bgzf(&[
            "#chr\tstart\tend\tsnp_id\ttrait_idx\tn\tbeta\tse\tz\tpvalue",
            "chr1\t99\t100\trs1\t0\t100\t0.1\t0.05\t2.0\t0.05",
            "chr1\t99\t100\trs1\t1\t100\t0.2\t0.05\t4.0\t0.001",
            "chr1\t199\t200\trs2\t0\t100\t-0.1\t0.05\t-2.0\t0.05",
            "chr1\t199\t200\trs2\t1\t100\t0.05\t0.05\t1.0\t0.3",
            "chr1\t299\t300\trs3\t0\t100\t0.3\t0.05\t6.0\t0.0001",
        ]);

        let ref_snp_ids: Vec<Box<str>> =
            vec![Box::from("rs1"), Box::from("rs2"), Box::from("rs_missing")];

        let ss = read_sumstat_zscores_with_n(&path, &ref_snp_ids, &[], &[], &[], &[]).unwrap();
        let zscores = ss.zscores;

        assert_eq!(zscores.nrows(), 3);
        assert_eq!(zscores.ncols(), 2);
        assert_eq!(ss.trait_names, vec![Box::from("0"), Box::from("1")]);
        assert!((zscores[(0, 0)] - 2.0).abs() < 1e-6); // rs1, trait 0
        assert!((zscores[(0, 1)] - 4.0).abs() < 1e-6); // rs1, trait 1
        assert!((zscores[(1, 0)] - (-2.0)).abs() < 1e-6); // rs2, trait 0
        assert!(zscores[(2, 0)].is_nan()); // rs_missing
        assert!(zscores[(2, 1)].is_nan());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_read_sumstat_chr_pos_matching() {
        // New format with allele columns, match by chr+pos
        let path = write_bgzf(&[
            "#chr\tstart\tend\tsnp_id\ta1\ta2\ttrait_idx\tn\tbeta\tse\tz\tpvalue",
            // Different snp_id but same chr+pos → should match by position
            "chr1\t99\t100\trs1_different_id\tA\tC\t0\t100\t0.1\t0.05\t2.0\t0.05",
            // Mixed chr prefix ("1" vs ref "chr1") → should still match by position
            "1\t199\t200\trs2\tG\tT\t0\t100\t-0.1\t0.05\t-2.0\t0.05",
        ]);

        let ref_snp_ids: Vec<Box<str>> = vec![Box::from("rs1"), Box::from("rs2")];
        let ref_chrs: Vec<Box<str>> = vec![Box::from("chr1"), Box::from("chr1")];
        let ref_pos: Vec<u64> = vec![100, 200];
        let ref_a1: Vec<Box<str>> = vec![Box::from("A"), Box::from("G")];
        let ref_a2: Vec<Box<str>> = vec![Box::from("C"), Box::from("T")];

        let ss =
            read_sumstat_zscores_with_n(&path, &ref_snp_ids, &ref_chrs, &ref_pos, &ref_a1, &ref_a2)
                .unwrap();
        let zscores = ss.zscores;

        assert_eq!(zscores.nrows(), 2);
        // rs1 matched by chr+pos despite different snp_id, alleles same
        assert!((zscores[(0, 0)] - 2.0).abs() < 1e-6);
        // rs2 matched by chr+pos with mixed chr prefix, alleles same
        assert!((zscores[(1, 0)] - (-2.0)).abs() < 1e-6);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_read_sumstat_allele_flip() {
        let path = write_bgzf(&[
            "#chr\tstart\tend\tsnp_id\ta1\ta2\ttrait_idx\tn\tbeta\tse\tz\tpvalue",
            // Same alleles as ref
            "chr1\t99\t100\trs1\tA\tC\t0\t100\t0.1\t0.05\t2.0\t0.05",
            // Flipped alleles relative to ref (a1/a2 swapped)
            "chr1\t199\t200\trs2\tG\tA\t0\t100\t-0.1\t0.05\t-3.0\t0.01",
        ]);

        let ref_snp_ids: Vec<Box<str>> = vec![Box::from("rs1"), Box::from("rs2")];
        let ref_chrs: Vec<Box<str>> = vec![Box::from("chr1"), Box::from("chr1")];
        let ref_pos: Vec<u64> = vec![100, 200];
        let ref_a1: Vec<Box<str>> = vec![Box::from("A"), Box::from("A")];
        let ref_a2: Vec<Box<str>> = vec![Box::from("C"), Box::from("G")];

        let ss =
            read_sumstat_zscores_with_n(&path, &ref_snp_ids, &ref_chrs, &ref_pos, &ref_a1, &ref_a2)
                .unwrap();
        let zscores = ss.zscores;

        assert_eq!(zscores.nrows(), 2);
        // rs1: same alleles, z unchanged
        assert!((zscores[(0, 0)] - 2.0).abs() < 1e-6);
        // rs2: flipped alleles, z negated: -(-3.0) = 3.0
        assert!((zscores[(1, 0)] - 3.0).abs() < 1e-6);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_read_sumstat_strand_ambiguous_dropped() {
        let path = write_bgzf(&[
            "#chr\tstart\tend\tsnp_id\ta1\ta2\ttrait_idx\tn\tbeta\tse\tz\tpvalue",
            // A/T is strand-ambiguous
            "chr1\t99\t100\trs1\tA\tT\t0\t100\t0.1\t0.05\t2.0\t0.05",
            // C/G is strand-ambiguous
            "chr1\t199\t200\trs2\tC\tG\t0\t100\t-0.1\t0.05\t-2.0\t0.05",
            // A/G is fine
            "chr1\t299\t300\trs3\tA\tG\t0\t100\t0.3\t0.05\t5.0\t0.001",
        ]);

        let ref_snp_ids: Vec<Box<str>> = vec![Box::from("rs1"), Box::from("rs2"), Box::from("rs3")];
        let ref_chrs: Vec<Box<str>> = vec![Box::from("chr1"), Box::from("chr1"), Box::from("chr1")];
        let ref_pos: Vec<u64> = vec![100, 200, 300];
        let ref_a1: Vec<Box<str>> = vec![Box::from("A"), Box::from("C"), Box::from("A")];
        let ref_a2: Vec<Box<str>> = vec![Box::from("T"), Box::from("G"), Box::from("G")];

        let ss =
            read_sumstat_zscores_with_n(&path, &ref_snp_ids, &ref_chrs, &ref_pos, &ref_a1, &ref_a2)
                .unwrap();
        let zscores = ss.zscores;

        assert_eq!(zscores.nrows(), 3);
        // rs1 and rs2 dropped (strand-ambiguous) → missing
        assert!(zscores[(0, 0)].is_nan());
        assert!(zscores[(1, 0)].is_nan());
        // rs3 kept
        assert!((zscores[(2, 0)] - 5.0).abs() < 1e-6);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_read_sumstat_mixed_chr_prefix() {
        let path = write_bgzf(&[
            "#chr\tstart\tend\tsnp_id\ta1\ta2\ttrait_idx\tn\tbeta\tse\tz\tpvalue",
            // Sumstat uses "chr1" while ref uses "1"
            "chr1\t99\t100\trs1\tA\tC\t0\t100\t0.1\t0.05\t2.0\t0.05",
            // Sumstat uses "1" while ref uses "chr1"
            "1\t199\t200\trs2\tA\tG\t0\t100\t-0.1\t0.05\t-2.0\t0.05",
        ]);

        let ref_snp_ids: Vec<Box<str>> = vec![Box::from("rs1"), Box::from("rs2")];
        let ref_chrs: Vec<Box<str>> = vec![Box::from("1"), Box::from("chr1")];
        let ref_pos: Vec<u64> = vec![100, 200];
        let ref_a1: Vec<Box<str>> = vec![Box::from("A"), Box::from("A")];
        let ref_a2: Vec<Box<str>> = vec![Box::from("C"), Box::from("G")];

        let ss =
            read_sumstat_zscores_with_n(&path, &ref_snp_ids, &ref_chrs, &ref_pos, &ref_a1, &ref_a2)
                .unwrap();
        let zscores = ss.zscores;

        assert_eq!(zscores.nrows(), 2);
        assert!((zscores[(0, 0)] - 2.0).abs() < 1e-6);
        assert!((zscores[(1, 0)] - (-2.0)).abs() < 1e-6);

        let _ = std::fs::remove_file(&path);
    }
}
