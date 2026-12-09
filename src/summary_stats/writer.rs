use anyhow::Result;
use log::info;
use rust_htslib::bgzf;
use rust_htslib::tpool::ThreadPool;
use std::io::Write;

use super::ld_block::LdBlock;
use super::ld_score::LdScoreRecord;
use super::marginal_ols::SumstatRecord;

/// Open a BGZF writer with htslib thread pool for parallel compression.
pub(crate) fn open_bgzf_writer(path: &str, tpool: Option<&ThreadPool>) -> Result<bgzf::Writer> {
    let mut writer = bgzf::Writer::from_path(path)?;
    if let Some(tp) = tpool {
        writer.set_thread_pool(tp)?;
    }
    Ok(writer)
}

/// Shared SNP metadata for constructing streaming writers.
pub struct SnpWriterParams<'a> {
    pub path: &'a str,
    pub snp_ids: &'a [Box<str>],
    pub chromosomes: &'a [Box<str>],
    pub positions: &'a [u64],
    pub allele1: &'a [Box<str>],
    pub allele2: &'a [Box<str>],
    pub num_individuals: usize,
    pub tpool: Option<&'a ThreadPool>,
}

/// Streaming writer for summary statistics (BGZF-compressed, tabix-compatible)
pub struct SumstatWriter {
    writer: bgzf::Writer,
    snp_ids: Vec<Box<str>>,
    chromosomes: Vec<Box<str>>,
    positions: Vec<u64>,
    allele1: Vec<Box<str>>,
    allele2: Vec<Box<str>>,
    num_individuals: usize,
}

impl SumstatWriter {
    pub fn new(params: &SnpWriterParams) -> Result<Self> {
        let mut writer = open_bgzf_writer(params.path, params.tpool)?;
        writeln!(
            writer,
            "#chr\tstart\tend\tsnp_id\ta1\ta2\ttrait_idx\tn\tbeta\tse\tz\tpvalue"
        )?;

        Ok(Self {
            writer,
            snp_ids: params.snp_ids.to_vec(),
            chromosomes: params.chromosomes.to_vec(),
            positions: params.positions.to_vec(),
            allele1: params.allele1.to_vec(),
            allele2: params.allele2.to_vec(),
            num_individuals: params.num_individuals,
        })
    }

    pub fn write_block(&mut self, records: &[SumstatRecord]) -> Result<()> {
        for rec in records {
            let pos = self.positions[rec.snp_idx];
            writeln!(
                self.writer,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.4}\t{:.6e}",
                self.chromosomes[rec.snp_idx],
                pos.saturating_sub(1),
                pos,
                self.snp_ids[rec.snp_idx],
                self.allele1[rec.snp_idx],
                self.allele2[rec.snp_idx],
                rec.trait_idx,
                self.num_individuals,
                rec.beta,
                rec.se,
                rec.z,
                rec.pvalue,
            )?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}

/// Streaming writer for LD scores (BGZF-compressed, tabix-compatible)
pub struct LdScoreWriter {
    writer: bgzf::Writer,
    snp_ids: Vec<Box<str>>,
    chromosomes: Vec<Box<str>>,
    positions: Vec<u64>,
}

impl LdScoreWriter {
    pub fn new(
        path: &str,
        snp_ids: &[Box<str>],
        chromosomes: &[Box<str>],
        positions: &[u64],
        tpool: Option<&ThreadPool>,
    ) -> Result<Self> {
        let mut writer = open_bgzf_writer(path, tpool)?;
        writeln!(writer, "#chr\tstart\tend\tsnp_id\tl2\tnum_snps")?;

        Ok(Self {
            writer,
            snp_ids: snp_ids.to_vec(),
            chromosomes: chromosomes.to_vec(),
            positions: positions.to_vec(),
        })
    }

    pub fn write_block(&mut self, records: &[LdScoreRecord]) -> Result<()> {
        for rec in records {
            let pos = self.positions[rec.snp_idx];
            writeln!(
                self.writer,
                "{}\t{}\t{}\t{}\t{:.4}\t{}",
                self.chromosomes[rec.snp_idx],
                pos.saturating_sub(1),
                pos,
                self.snp_ids[rec.snp_idx],
                rec.l2,
                rec.num_snps_in_block,
            )?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}

/// Write LD block definitions (BGZF-compressed, tabix-compatible)
pub fn write_ld_blocks(path: &str, blocks: &[LdBlock], tpool: Option<&ThreadPool>) -> Result<()> {
    let mut writer = open_bgzf_writer(path, tpool)?;
    writeln!(writer, "#chr\tstart\tend\tblock_idx\tnum_snps")?;

    for block in blocks {
        writeln!(
            writer,
            "{}\t{}\t{}\t{}\t{}",
            block.chr,
            block.bp_start.saturating_sub(1),
            block.bp_end,
            block.block_idx,
            block.num_snps(),
        )?;
    }

    writer.flush()?;
    info!("Wrote {} LD blocks to {}", blocks.len(), path);
    Ok(())
}

// ── Mediation-specific writers ──────────────────────────────────────────────

/// Streaming writer for eQTL summary statistics (per gene, cis-SNPs only)
pub struct EqtlSumstatWriter {
    writer: bgzf::Writer,
    snp_ids: Vec<Box<str>>,
    chromosomes: Vec<Box<str>>,
    positions: Vec<u64>,
    allele1: Vec<Box<str>>,
    allele2: Vec<Box<str>>,
    num_individuals: usize,
}

impl EqtlSumstatWriter {
    pub fn new(params: &SnpWriterParams) -> Result<Self> {
        let mut writer = open_bgzf_writer(params.path, params.tpool)?;
        writeln!(
            writer,
            "#chr\tstart\tend\tsnp_id\ta1\ta2\tgene_idx\tgene_id\tn\tbeta\tse\tz\tpvalue"
        )?;

        Ok(Self {
            writer,
            snp_ids: params.snp_ids.to_vec(),
            chromosomes: params.chromosomes.to_vec(),
            positions: params.positions.to_vec(),
            allele1: params.allele1.to_vec(),
            allele2: params.allele2.to_vec(),
            num_individuals: params.num_individuals,
        })
    }

    /// Write eQTL summary stats for one gene's cis-SNPs.
    /// `records` come from `compute_block_sumstats` with trait_idx=0.
    pub fn write_gene_block(
        &mut self,
        records: &[SumstatRecord],
        gene_idx: usize,
        gene_id: &str,
    ) -> Result<()> {
        for rec in records {
            let pos = self.positions[rec.snp_idx];
            writeln!(
                self.writer,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.4}\t{:.6e}",
                self.chromosomes[rec.snp_idx],
                pos.saturating_sub(1),
                pos,
                self.snp_ids[rec.snp_idx],
                self.allele1[rec.snp_idx],
                self.allele2[rec.snp_idx],
                gene_idx,
                gene_id,
                self.num_individuals,
                rec.beta,
                rec.se,
                rec.z,
                rec.pvalue,
            )?;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}
