//! Gene annotation readers: GFF/GTF records and BED gene tables.

use crate::genomics::coordinates::{chr_eq, tss};
use crate::io::text::{read_lines_of_words_delim, unquote_field};
use anyhow::{ensure, Context, Result};
use log::info;
use rayon::prelude::*;

/// Gene annotation simplified for eQTL and cis-regulatory analysis.
#[derive(Debug, Clone)]
pub struct Gene {
    /// An Ensembl id without its version, or any other id; not a gene symbol.
    pub gene_id: Option<Box<str>>,
    pub gene_name: Option<Box<str>>,
    pub chromosome: Box<str>,
    pub tss: u64,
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
fn unversioned(id: &str) -> &str {
    id.split('.').next().unwrap_or(id)
}

/// The gene on one line of a GTF/GFF file
/// ([format](https://www.gencodegenes.org/pages/data_format.html)), if it is
/// a `gene` row.
fn parse_gene_row(words: &[Box<str>]) -> Result<Option<Gene>> {
    let [chromosome, _, feature, start, stop, _, strand, _, attributes] = words else {
        return Ok(None);
    };
    // 1-based, both inclusive
    let (Ok(start), Ok(stop)) = (start.parse::<u64>(), stop.parse::<u64>()) else {
        anyhow::bail!("a GFF row with bad coordinates: {}", words.join("\t"));
    };
    if !matches!(feature.as_ref(), "gene" | "Gene") {
        return Ok(None);
    }
    let (mut gene_id, mut gene_name) = (None, None);
    for attribute in attributes.split(';') {
        let Some((key, value)) = attribute.trim().split_once([' ', ':', '=']) else {
            continue;
        };
        match key {
            "gene_id" => gene_id = Some(unversioned(unquote_field(value)).into()),
            "gene_name" => gene_name = Some(unquote_field(value).into()),
            _ => {}
        }
    }
    Ok(Some(Gene {
        gene_id,
        gene_name,
        chromosome: chromosome.clone(),
        tss: tss(strand, start, stop),
    }))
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

    // collected in file order, so duplicates resolve the same way every run
    let mut genes: Vec<Gene> = read_lines_of_words_delim(gtf_path, &['\t'], -1)?
        .lines
        .into_par_iter()
        .filter_map(|words| parse_gene_row(&words).transpose())
        .collect::<Result<_>>()
        .with_context(|| format!("reading {gtf_path}"))?;
    info!("Found {} gene records before filtering", genes.len());

    let mut seen_genes = rustc_hash::FxHashSet::default();
    genes.retain(|gene| {
        chromosome_filter.is_none_or(|chr| chr_eq(&gene.chromosome, chr))
            && start_filter.is_none_or(|start| gene.tss >= start)
            && end_filter.is_none_or(|end| gene.tss <= end)
            && (gene.gene_id.as_ref()).is_none_or(|id| seen_genes.insert(id.clone()))
    });

    info!("Loaded {} genes from GTF (after filtering)", genes.len());

    Ok(GeneAnnotations { genes, cis_window })
}

/// The gene each of `names` names, if any: by Ensembl id (version suffix
/// ignored on both sides) or by gene name.
pub fn match_genes<'a>(names: &[Box<str>], genes: &'a [Gene]) -> Vec<Option<&'a Gene>> {
    let mut by_name: rustc_hash::FxHashMap<&str, &Gene> = Default::default();
    for gene in genes {
        if let Some(id) = &gene.gene_id {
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
        if !seen_genes.insert(gene_id_str.clone()) {
            continue;
        }

        let gene_name = words.get(4).cloned();

        let strand = words.get(5).map_or(".", |s| s.as_ref());

        genes.push(Gene {
            gene_id: Some(gene_id_str.clone()),
            gene_name,
            chromosome: chr.clone(),
            // BED starts are 0-based; its ends are 1-based inclusive
            tss: tss(strand, start + 1, end),
        });
    }

    info!("Loaded {} genes from BED (after filtering)", genes.len());

    Ok(GeneAnnotations { genes, cis_window })
}

#[cfg(test)]
mod tests;
