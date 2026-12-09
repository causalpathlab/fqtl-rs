use crate::genomic_data::sam::Strand;

use crate::matrix_util::common_io::read_lines_of_words_delim;
use dashmap::DashMap as HashMap;
use rayon::prelude::*;

/// Ignore ENSEMBL version: `ENSGXXXXXXXXXXX.X_X` to `ENSGXXXXXXXXXXX`
pub fn parse_ensembl_id(ensembl_name: &str) -> Option<&str> {
    ensembl_name.split('.').next()
}

/// Gff record mapping a gene to one record
pub struct GffRecordMap {
    records: HashMap<GeneId, GffRecord>,
}

/// read gff records including multiple annotations per gene
pub fn read_gff_record_vec(file_path: &str) -> anyhow::Result<Vec<GffRecord>> {
    let lines_of_words = read_lines_of_words_delim(file_path, &['\t'], -1)?.lines;

    Ok(lines_of_words
        .into_iter()
        .par_bridge()
        .filter_map(parse_gff)
        .collect::<Vec<_>>())
}

impl Default for GffRecordMap {
    fn default() -> Self {
        Self::new()
    }
}

impl GffRecordMap {
    /// Build from an existing gene map (avoids double-parsing when you
    /// also need exon intervals from the same GFF)
    pub fn from_map(records: HashMap<GeneId, GffRecord>) -> Self {
        Self { records }
    }

    /// Create a new empty `GffRecordMap`
    pub fn new() -> Self {
        Self {
            records: Default::default(),
        }
    }

    /// Get all `GffRecord`s in the map, sorted by `(seqname, start, gene_id)`.
    ///
    /// Callers `par_iter()` this vector and fetch from a BAM at each record's
    /// locus. Rayon splits a slice into contiguous chunks, so coordinate order
    /// gives each worker one forward sweep through a distinct genomic block
    /// instead of the scattered seeking the underlying map's hash order
    /// produces — which is what readahead needs to help, and matters most on
    /// rotational storage. The `gene_id` tie-break also makes the order
    /// deterministic, which hash order never was.
    pub fn records(&self) -> Vec<GffRecord> {
        let mut records = self
            .records
            .iter()
            .map(|entry| entry.value().clone())
            .collect::<Vec<_>>();

        records.sort_unstable_by(|a, b| {
            a.seqname
                .cmp(&b.seqname)
                .then(a.start.cmp(&b.start))
                .then(a.gene_id.cmp(&b.gene_id))
        });

        records
    }

    /// Check if the map is empty
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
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
pub fn parse_gff(words: Vec<Box<str>>) -> Option<GffRecord> {
    const SPLIT_SEP: char = ';';
    const NUM_FIELDS: usize = 9;

    if words.len() != NUM_FIELDS {
        return None;
    }

    let seqname = words[0].clone();
    let feature_type: FeatureType = words[2].as_ref().into();
    let start = words[3].parse::<i64>().unwrap_or(0);
    let stop = words[4].parse::<i64>().unwrap_or(0);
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

    Some(GffRecord {
        seqname,
        feature_type,
        start,
        stop,
        strand,
        gene_id,
        gene_name,
        gene_type,
        transcript_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gene(id: &str, seqname: &str, start: i64, stop: i64) -> (GeneId, GffRecord) {
        let gene_id = GeneId::Ensembl(id.into());
        let rec = GffRecord {
            seqname: seqname.into(),
            feature_type: FeatureType::Gene,
            start,
            stop,
            strand: Strand::Forward,
            gene_id: gene_id.clone(),
            gene_name: GeneSymbol::Missing,
            gene_type: GeneType::CodingGene,
            transcript_id: TranscriptId::Missing,
        };
        (gene_id, rec)
    }

    /// A real GENCODE v46 CDS attribute column, verbatim. `transcript_id` used
    /// to fall through the catch-all arm and be lost; every per-transcript
    /// model depends on it surviving, and on the version suffix being stripped
    /// the same way `gene_id` strips it.
    #[test]
    fn transcript_id_survives_parsing() {
        let attrs = "gene_id \"ENSG00000186092.7\"; transcript_id \"ENST00000641515.2\"; \
                     gene_type \"protein_coding\"; gene_name \"OR4F5\"; \
                     transcript_type \"protein_coding\"; transcript_name \"OR4F5-201\"; \
                     exon_number 2;";
        let words: Vec<Box<str>> = [
            "chr1", "HAVANA", "CDS", "65565", "65573", ".", "+", "0", attrs,
        ]
        .iter()
        .map(|s| Box::from(*s))
        .collect();

        let rec = parse_gff(words).expect("a well-formed CDS line parses");
        assert_eq!(
            rec.transcript_id,
            TranscriptId::Ensembl("ENST00000641515".into())
        );
        // …and the fields that were already parsed are untouched.
        assert_eq!(rec.gene_id, GeneId::Ensembl("ENSG00000186092".into()));
        assert_eq!(rec.gene_type, GeneType::CodingGene);
        assert_eq!(rec.feature_type, FeatureType::CDS);
    }

    /// A `gene` row carries no transcript, and must not borrow one.
    #[test]
    fn a_gene_row_has_no_transcript_id() {
        let attrs = "gene_id \"ENSG00000186092.7\"; gene_type \"protein_coding\"; \
                     gene_name \"OR4F5\";";
        let words: Vec<Box<str>> = [
            "chr1", "HAVANA", "gene", "65419", "71585", ".", "+", ".", attrs,
        ]
        .iter()
        .map(|s| Box::from(*s))
        .collect();

        let rec = parse_gff(words).expect("a well-formed gene line parses");
        assert_eq!(rec.transcript_id, TranscriptId::Missing);
    }

    #[test]
    fn records_come_back_in_coordinate_order() {
        // Two chromosomes, inserted out of coordinate order, with ENSG001 and
        // ENSG002 sharing a start so the gene_id tie-break is exercised too.
        // Callers rely on the sweep being contiguous per rayon chunk, and
        // nothing else in the pipeline would notice a regression to hash order.
        let records: HashMap<GeneId, GffRecord> = Default::default();
        for (id, seqname, start, stop) in [
            ("ENSG005", "chr2", 900, 1000),
            ("ENSG003", "chr1", 5000, 6000),
            ("ENSG001", "chr1", 100, 200),
            ("ENSG004", "chr2", 50, 80),
            ("ENSG002", "chr1", 100, 300),
        ] {
            let (gene_id, rec) = gene(id, seqname, start, stop);
            records.insert(gene_id, rec);
        }

        let got: Vec<String> = GffRecordMap::from_map(records)
            .records()
            .iter()
            .map(|r| r.gene_id.to_string())
            .collect();

        // Gene ids, not coordinates: ENSG001 and ENSG002 are both (chr1, 100),
        // so only the id reveals whether the tie-break actually ran.
        assert_eq!(got, ["ENSG001", "ENSG002", "ENSG003", "ENSG004", "ENSG005"]);
    }
}
