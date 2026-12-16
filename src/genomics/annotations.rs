//! Gene annotation readers: GFF/GTF records and BED gene tables.

use crate::genomics::coordinates::{chr_eq, Strand};
use crate::io::text::read_lines_of_words_delim;
use anyhow::{ensure, Context, Result};
use log::info;
use rayon::prelude::*;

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
        let end = gene.tss.saturating_add(self.cis_window);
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

        assert_eq!(
            snp_positions.len(),
            snp_chromosomes.len(),
            "one chromosome per position"
        );
        snp_positions
            .iter()
            .zip(snp_chromosomes)
            .enumerate()
            .filter(|(_, (&pos, chr))| {
                chr_eq(chr, &gene.chromosome) && (start..=end).contains(&pos)
            })
            .map(|(idx, _)| idx)
            .collect()
    }
}

/// Ignore ENSEMBL version: `ENSGXXXXXXXXXXX.X_X` to `ENSGXXXXXXXXXXX`
pub fn parse_ensembl_id(ensembl_name: &str) -> Option<&str> {
    ensembl_name.split('.').next()
}

/// read gff records including multiple annotations per gene
pub fn read_gff_records(file_path: &str) -> anyhow::Result<Vec<GffRecord>> {
    let lines_of_words = read_lines_of_words_delim(file_path, &['\t'], -1)?.lines;
    // an indexed collect keeps file order, so duplicates resolve the same
    // way on every run
    (lines_of_words.into_par_iter())
        .filter_map(|words| parse_gff(words).transpose())
        .collect::<Result<Vec<_>>>()
        .with_context(|| format!("reading {file_path}"))
}

#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Clone)]
pub enum FeatureType {
    Gene,
    Transcript,
    Exon,
    CDS,
    UTR,
    FivePrimeUTR,
    ThreePrimeUTR,
    StartCodon,
    StopCodon,
    Other,
}

impl From<&str> for FeatureType {
    fn from(val: &str) -> Self {
        match val {
            "gene" | "Gene" => FeatureType::Gene,
            "transcript" | "mRNA" => FeatureType::Transcript,
            "exon" => FeatureType::Exon,
            "CDS" | "cds" => FeatureType::CDS,
            "UTR" | "utr" => FeatureType::UTR,
            "five_prime_UTR" | "5UTR" | "five_prime_utr" => FeatureType::FivePrimeUTR,
            "three_prime_UTR" | "3UTR" | "three_prime_utr" => FeatureType::ThreePrimeUTR,
            "start_codon" | "start" => FeatureType::StartCodon,
            "stop_codon" | "stop" => FeatureType::StopCodon,
            _ => FeatureType::Other,
        }
    }
}

impl From<FeatureType> for Box<str> {
    fn from(feature_type: FeatureType) -> Self {
        match feature_type {
            FeatureType::Gene => Box::from("gene"),
            FeatureType::Transcript => Box::from("transcript"),
            FeatureType::Exon => Box::from("exon"),
            FeatureType::CDS => Box::from("CDS"),
            FeatureType::UTR => Box::from("UTR"),
            FeatureType::FivePrimeUTR => Box::from("five_prime_UTR"),
            FeatureType::ThreePrimeUTR => Box::from("three_prime_UTR"),
            FeatureType::StartCodon => Box::from("start_codon"),
            FeatureType::StopCodon => Box::from("stop_codon"),
            FeatureType::Other => Box::from("."),
        }
    }
}

impl std::fmt::Display for FeatureType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let x: Box<str> = self.clone().into();
        write!(f, "{}", x)
    }
}

#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Clone)]
pub enum GeneId {
    Ensembl(Box<str>),
    Missing,
}

#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Clone)]
pub enum GeneSymbol {
    Symbol(Box<str>),
    Missing,
}

/// One transcript's identity, when the annotation names it.
///
/// GENCODE writes `transcript_id` on every exon, CDS, UTR and codon line, so a
/// record can be attributed to the isoform it came from rather than only to its
/// gene. `Missing` covers the rest: a `gene` row has no transcript, and an
/// Ensembl-flavoured GFF3 spells the attribute `ID=transcript:ENST…`, which the
/// key/value scan below does not match — the same limitation `gene_id` has.
#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Clone)]
pub enum TranscriptId {
    Ensembl(Box<str>),
    Missing,
}

#[derive(Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Clone)]
pub enum GeneType {
    CodingGene,
    PseudoGene,
    LincRNA,
    SnRNA,
    NonCoding,
}

impl From<Box<str>> for GeneType {
    fn from(val: Box<str>) -> Self {
        val.as_ref().into()
    }
}

impl From<&str> for GeneType {
    fn from(val: &str) -> Self {
        match val {
            "protein_coding" => GeneType::CodingGene,
            "pseudogene" => GeneType::PseudoGene,
            "lncRNA" => GeneType::LincRNA,
            "snRNA" => GeneType::SnRNA,
            _ if val.ends_with("pseudogene") => GeneType::PseudoGene,
            _ if val.ends_with("coding") => GeneType::CodingGene,
            _ => GeneType::NonCoding,
        }
    }
}

impl std::fmt::Display for GeneId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let x: Box<str> = self.clone().into();
        write!(f, "{}", x)
    }
}

impl std::fmt::Display for GeneSymbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let x: Box<str> = self.clone().into();
        write!(f, "{}", x)
    }
}

impl From<GeneId> for Box<str> {
    fn from(gene_id: GeneId) -> Self {
        match gene_id {
            GeneId::Ensembl(id) => id,
            GeneId::Missing => Box::from("."),
        }
    }
}

impl From<GeneSymbol> for Box<str> {
    fn from(gene_id: GeneSymbol) -> Self {
        match gene_id {
            GeneSymbol::Symbol(id) => id.clone(),
            GeneSymbol::Missing => Box::from("."),
        }
    }
}

impl From<TranscriptId> for Box<str> {
    fn from(tx_id: TranscriptId) -> Self {
        match tx_id {
            TranscriptId::Ensembl(id) => id,
            TranscriptId::Missing => Box::from("."),
        }
    }
}

impl std::fmt::Display for TranscriptId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let x: Box<str> = self.clone().into();
        write!(f, "{}", x)
    }
}

/// GFF record
#[derive(Clone, Debug)]
pub struct GffRecord {
    pub seqname: Box<str>,         // sequence name
    pub feature_type: FeatureType, // may need gene only
    pub start: i64,                // 1-based
    pub stop: i64,                 // 1-based
    pub strand: Strand,
    pub gene_id: GeneId,
    pub gene_name: GeneSymbol,
    pub gene_type: GeneType,
    /// The isoform this record came from, `Missing` on gene-level rows.
    /// Every existing consumer keys on `gene_id` and ignores this; it is here
    /// for per-transcript models (`crate::transcript`).
    pub transcript_id: TranscriptId,
}

/// parse a GFF line to a record
/// [gencode](https://www.gencodegenes.org/pages/data_format.html)
///
pub fn parse_gff(words: Vec<Box<str>>) -> Result<Option<GffRecord>> {
    const SPLIT_SEP: char = ';';
    const NUM_FIELDS: usize = 9;

    if words.len() != NUM_FIELDS {
        return Ok(None);
    }

    let seqname = words[0].clone();
    let feature_type: FeatureType = words[2].as_ref().into();
    let (Ok(start), Ok(stop)) = (words[3].parse::<i64>(), words[4].parse::<i64>()) else {
        anyhow::bail!("a GFF row with bad coordinates: {}", words.join("\t"));
    };
    let strand = match words[6].as_ref() {
        "+" => Strand::Forward, // "+"
        _ => Strand::Backward,  // "-" other than "+"
    };

    let mut gene_id = GeneId::Missing;
    let mut gene_name = GeneSymbol::Missing;
    let mut gene_type = GeneType::NonCoding;
    let mut transcript_id = TranscriptId::Missing;

    fn trim(x: Option<&str>) -> Option<&str> {
        x.map(|s| {
            let s = s.trim();
            s.strip_prefix('"')
                .unwrap_or(s)
                .strip_suffix('"')
                .unwrap_or(s)
        })
    }

    for attr in words[8].split(SPLIT_SEP).map(|s| s.trim()) {
        let mut kv = attr.split(&[' ', ':', '=']);

        match (trim(kv.next()), trim(kv.next())) {
            (Some("gene_id"), Some(id)) => {
                if let Some(ensembl) = parse_ensembl_id(id) {
                    gene_id = GeneId::Ensembl(ensembl.into());
                }
            }
            (Some("gene_name"), Some(name)) => {
                gene_name = GeneSymbol::Symbol(name.into());
            }
            (Some("gene_type"), Some(gtype)) => {
                gene_type = gtype.into();
            }
            (Some("transcript_id"), Some(id)) => {
                if let Some(ensembl) = parse_ensembl_id(id) {
                    transcript_id = TranscriptId::Ensembl(ensembl.into());
                }
            }
            _ => {}
        }
    }

    Ok(Some(GffRecord {
        seqname,
        feature_type,
        start,
        stop,
        strand,
        gene_id,
        gene_name,
        gene_type,
        transcript_id,
    }))
}

/// Convert GffRecord to Gene (calculate TSS from start/end based on strand)
fn gff_record_to_gene(rec: &GffRecord) -> Gene {
    let tss = rec.strand.tss(rec.start as u64, rec.stop as u64);

    let gene_name = match &rec.gene_name {
        GeneSymbol::Symbol(s) => Some(s.clone()),
        GeneSymbol::Missing => None,
    };

    Gene {
        gene_id: rec.gene_id.clone(),
        gene_name,
        chromosome: rec.seqname.clone(),
        tss,
        strand: rec.strand,
    }
}

/// Read gene annotations from a GTF/GFF file.
pub fn read_gtf(
    gtf_path: &str,
    chromosome_filter: Option<&str>,
    start_filter: Option<u64>,
    end_filter: Option<u64>,
    cis_window: u64,
) -> Result<GeneAnnotations> {
    info!("Loading gene annotations from GTF: {}", gtf_path);

    let all_records = read_gff_records(gtf_path)?;

    // Filter to "gene" features only
    let gene_records: Vec<&GffRecord> = all_records
        .iter()
        .filter(|rec| rec.feature_type == FeatureType::Gene)
        .collect();

    info!("Found {} gene records before filtering", gene_records.len());

    // Apply filters and convert to Gene structs
    let mut genes = Vec::new();
    let mut seen_genes = rustc_hash::FxHashSet::default();

    for rec in gene_records {
        // Apply chromosome filter
        if let Some(chr_filter) = chromosome_filter {
            if !chr_eq(rec.seqname.as_ref(), chr_filter) {
                continue;
            }
        }

        // Calculate TSS
        let tss = rec.strand.tss(rec.start as u64, rec.stop as u64);

        // Apply position filters
        if let Some(start_pos) = start_filter {
            if tss < start_pos {
                continue;
            }
        }
        if let Some(end_pos) = end_filter {
            if tss > end_pos {
                continue;
            }
        }

        // Skip duplicates
        if let GeneId::Ensembl(ref id) = rec.gene_id {
            if seen_genes.contains(id) {
                continue;
            }
            seen_genes.insert(id.clone());
        }

        genes.push(gff_record_to_gene(rec));
    }

    info!("Loaded {} genes from GTF (after filtering)", genes.len());

    Ok(GeneAnnotations { genes, cis_window })
}

/// The gene each of `names` names, if any: by Ensembl id (version suffix
/// ignored on both sides) or by gene name.
pub fn match_genes<'a>(names: &[Box<str>], genes: &'a [Gene]) -> Vec<Option<&'a Gene>> {
    fn unversioned(id: &str) -> &str {
        parse_ensembl_id(id).unwrap_or(id)
    }
    let mut by_name: rustc_hash::FxHashMap<&str, &Gene> = Default::default();
    for gene in genes {
        if let GeneId::Ensembl(id) = &gene.gene_id {
            by_name.entry(unversioned(id)).or_insert(gene);
        }
    }
    for gene in genes {
        if let Some(name) = &gene.gene_name {
            by_name.entry(name).or_insert(gene);
        }
    }
    names
        .iter()
        .map(|name| {
            by_name
                .get(name.as_ref())
                .or_else(|| by_name.get(unversioned(name)))
                .copied()
        })
        .collect()
}

/// Gene annotations from a BED file (a path ending in `.bed` or `.bed.gz`;
/// the region bounds are not applied) or else a GTF/GFF file.
pub fn read_gene_annotations(
    path: &str,
    chromosome_filter: Option<&str>,
    start_filter: Option<u64>,
    end_filter: Option<u64>,
    cis_window: u64,
) -> Result<GeneAnnotations> {
    if path.ends_with(".bed") || path.ends_with(".bed.gz") {
        read_bed_annotations(path, chromosome_filter, cis_window)
    } else {
        read_gtf(
            path,
            chromosome_filter,
            start_filter,
            end_filter,
            cis_window,
        )
    }
}

/// Gene annotations from a BED file with columns
/// `chr start end gene_id [gene_name [strand]]` (0-based, half-open). The TSS
/// is the gene's first base on its strand, 1-based like `.bim` positions
/// (forward strand when none is given). Lines starting with `#`, `track` or
/// `browser`, and a first line whose coordinates are not numbers, are headers.
pub fn read_bed_annotations(
    bed_path: &str,
    chromosome_filter: Option<&str>,
    cis_window: u64,
) -> Result<GeneAnnotations> {
    info!("Loading gene annotations from BED: {}", bed_path);

    let parsed = read_lines_of_words_delim(bed_path, &['\t', ',', ' '], -1)?;

    let mut genes = Vec::new();
    let mut seen_genes = rustc_hash::FxHashSet::default();

    // rows before the first one with numeric coordinates are headers
    // (`track`, `browser`, column names; `#` lines never reach here)
    let mut in_header = true;
    for words in &parsed.lines {
        if words.len() < 4 {
            continue;
        }
        let (Ok(start), Ok(end)) = (words[1].parse::<u64>(), words[2].parse::<u64>()) else {
            ensure!(
                in_header,
                "{bed_path}: start and end must be numbers: {}",
                words.join("\t")
            );
            continue;
        };
        in_header = false;

        let chr = &words[0];

        // Apply chromosome filter
        if let Some(chr_filter) = chromosome_filter {
            if !chr_eq(chr.as_ref(), chr_filter) {
                continue;
            }
        }

        let gene_id_str = &words[3];

        // Skip duplicates
        if seen_genes.contains(gene_id_str) {
            continue;
        }
        seen_genes.insert(gene_id_str.clone());

        let gene_name = words.get(4).cloned();

        let strand = if let Some(s) = words.get(5) {
            match s.as_ref() {
                "-" => Strand::Backward,
                _ => Strand::Forward,
            }
        } else {
            Strand::Forward
        };

        // BED starts are 0-based; its ends are 1-based inclusive
        let tss = strand.tss(start + 1, end);

        genes.push(Gene {
            gene_id: GeneId::Ensembl(gene_id_str.clone()),
            gene_name,
            chromosome: chr.clone(),
            tss,
            strand,
        });
    }

    info!("Loaded {} genes from BED (after filtering)", genes.len());

    Ok(GeneAnnotations { genes, cis_window })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bed(text: &str) -> Result<GeneAnnotations> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("genes.bed");
        std::fs::write(&path, text).unwrap();
        read_bed_annotations(path.to_str().unwrap(), None, 1000)
    }

    #[test]
    fn bed_genes_have_1_based_tss_and_a_header_is_skipped() {
        let genes = bed("chrom\tstart\tend\tname\n1\t99\t200\tA\tA\t+\n1\t99\t200\tB\tB\t-\n")
            .unwrap()
            .genes;
        assert_eq!(genes.len(), 2);
        // 0-based start 99 is base 100; the end 200 is the last base
        assert_eq!((genes[0].tss, genes[1].tss), (100, 200));
        // column names after a track line are a header too
        let genes = bed("track name=x\n#comment\nchrom\tstart\tend\tname\n1\t0\t10\tA\n")
            .unwrap()
            .genes;
        assert_eq!(genes[0].tss, 1);
    }

    #[test]
    fn a_bed_row_with_bad_coordinates_is_an_error() {
        let err = bed("1\t0\t10\tA\n1\tx\t10\tB\n").unwrap_err();
        assert!(format!("{err:#}").contains("1\tx\t10\tB"), "{err:#}");
    }

    #[test]
    fn a_cis_window_saturates_and_keeps_to_the_genes_chromosome() {
        let genes = GeneAnnotations {
            genes: vec![Gene {
                gene_id: GeneId::Missing,
                gene_name: None,
                chromosome: "chr2".into(),
                tss: 1_000,
                strand: Strand::Forward,
            }],
            cis_window: u64::MAX - 10,
        };
        assert_eq!(genes.cis_region(0), (0, u64::MAX));
        let chromosomes: Vec<Box<str>> = vec!["1".into(), "2".into(), "2".into()];
        assert_eq!(genes.cis_snp_indices(0, &[5, 6, 7], &chromosomes), [1, 2]);
    }

    /// A GENCODE-style CDS attribute column. `transcript_id` used
    /// to fall through the catch-all arm and be lost; every per-transcript
    /// model depends on it surviving, and on the version suffix being stripped
    /// the same way `gene_id` strips it.
    #[test]
    fn transcript_id_survives_parsing() {
        let attrs = "gene_id \"GENE1.7\"; transcript_id \"TX1.2\"; \
                     gene_type \"protein_coding\"; gene_name \"SYM1\"; \
                     transcript_type \"protein_coding\"; transcript_name \"SYM1-201\"; \
                     exon_number 2;";
        let words: Vec<Box<str>> = [
            "chr1", "HAVANA", "CDS", "1000", "1008", ".", "+", "0", attrs,
        ]
        .iter()
        .map(|s| Box::from(*s))
        .collect();

        let rec = parse_gff(words)
            .unwrap()
            .expect("a well-formed CDS line parses");
        assert_eq!(rec.transcript_id, TranscriptId::Ensembl("TX1".into()));
        // …and the fields that were already parsed are untouched.
        assert_eq!(rec.gene_id, GeneId::Ensembl("GENE1".into()));
        assert_eq!(rec.gene_type, GeneType::CodingGene);
        assert_eq!(rec.feature_type, FeatureType::CDS);
    }

    /// A `gene` row carries no transcript, and must not borrow one.
    #[test]
    fn a_gene_row_has_no_transcript_id() {
        let attrs = "gene_id \"GENE1.7\"; gene_type \"protein_coding\"; \
                     gene_name \"SYM1\";";
        let words: Vec<Box<str>> = [
            "chr1", "HAVANA", "gene", "900", "2000", ".", "+", ".", attrs,
        ]
        .iter()
        .map(|s| Box::from(*s))
        .collect();

        let rec = parse_gff(words)
            .unwrap()
            .expect("a well-formed gene line parses");
        assert_eq!(rec.transcript_id, TranscriptId::Missing);
    }
}
