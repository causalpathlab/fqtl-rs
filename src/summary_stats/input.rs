//! Summary-statistics input for fine-mapping: z-scores matched to an LD
//! reference panel, its LD blocks and any cached LD bases.

use crate::finemap::output::report_top_hits;
use crate::finemap::result::{observed_results, BlockFitResult};
use crate::io::genotype::{read_genotypes, GenotypeInputParams, GenotypeMatrix};
use crate::summary_stats::ld_block::{select_ld_blocks, LdBlockInputParams};
use crate::summary_stats::ld_svd::{read_ld_svd, LdSvdBlocks};
use crate::summary_stats::rss::RssEigenBasis;
use crate::summary_stats::{read_sumstat_zscores_with_n, LdBlock, SumstatZscores};
use anyhow::Result;
use log::info;
use nalgebra::DMatrix;

/// Where the inputs for summary-statistics fine-mapping come from, and how
/// they are prepared (individual filtering, LD blocks, PVE adjustment).
#[derive(Debug, Clone)]
pub struct SumstatInputParams {
    /// GWAS summary statistics file (`.sumstats.bed.gz`).
    pub sumstat: Box<str>,
    /// LD reference panel: PLINK BED prefix and region.
    pub reference: GenotypeInputParams,
    /// LD blocks: read from a BED file, or estimated from the reference.
    pub ld_blocks: LdBlockInputParams,
    /// Max rank for the per-block rSVD (default: reference sample size).
    pub max_rank: Option<usize>,
    /// Apply the PVE adjustment to z-scores.
    pub pve_adjust: bool,
    /// Cached LD eigen bases (`fqtl ld-svd`), used instead of computing them.
    pub ld_svd: Option<Box<str>>,
}

/// Preprocessed summary statistics data, ready for per-block fitting.
pub struct SumstatInput {
    pub geno: GenotypeMatrix,
    /// Shape (variants × traits); NaN = missing.
    pub zscores: DMatrix<f32>,
    pub trait_names: Vec<Box<str>>,
    pub blocks: Vec<LdBlock>,
    pub median_n: u64,
    pub max_rank: usize,
    /// Cached LD eigen bases, matched to `blocks`.
    pub ld_svd: Option<LdSvdBlocks>,
}

impl SumstatInput {
    /// The cached LD basis of block `block_idx` (an index into `blocks`), if
    /// a cache was given and has it.
    pub fn cached_basis(&self, block_idx: usize) -> Result<Option<RssEigenBasis>> {
        match &self.ld_svd {
            Some(cache) => cache.load(block_idx),
            None => Ok(None),
        }
    }

    /// [`report_top_hits`] for an RSS run's results over every trait.
    pub fn report_top_hits(&self, results: &[(usize, BlockFitResult)]) {
        report_top_hits(
            &observed_results(results, &self.blocks, &self.zscores),
            &self.blocks,
            &self.trait_names,
            &self.geno,
        );
    }
}

/// Read genotypes, summary statistics, apply PVE adjustment, estimate LD blocks.
pub fn read_sumstat_input(args: &SumstatInputParams) -> Result<SumstatInput> {
    let geno = read_genotypes(&args.reference)?;

    let n = geno.num_individuals();
    let m = geno.num_snps();
    let max_rank = args.max_rank.unwrap_or(n);

    info!("Reference panel: {} individuals x {} SNPs", n, m);

    // ── Read summary statistics ──────────────────────────────────────────
    let SumstatZscores {
        zscores,
        trait_names,
        median_n,
    } = read_sumstat_zscores_with_n(
        &args.sumstat,
        &geno.snp_ids,
        &geno.chromosomes,
        &geno.positions,
        &geno.allele1,
        &geno.allele2,
    )?;
    let t = zscores.ncols();
    info!(
        "Z-scores: {} SNPs x {} traits, median N={}",
        zscores.nrows(),
        t,
        median_n,
    );

    // ── PVE-adjusted z-scores ────────────────────────────────────────────
    let mut zscores = zscores;
    if args.pve_adjust && median_n > 2 {
        let max_z_before = zscores.iter().map(|z| z.abs()).fold(0.0f32, f32::max);
        let nf = median_n as f32;
        zscores.iter_mut().for_each(|z| {
            let z2 = *z * *z;
            *z *= ((nf - 1.0) / (z2 + nf - 2.0)).sqrt();
        });
        let max_z_after = zscores.iter().map(|z| z.abs()).fold(0.0f32, f32::max);
        info!(
            "PVE adjustment: max|z| {:.2} -> {:.2} (median_n={})",
            max_z_before, max_z_after, median_n,
        );
    } else if !args.pve_adjust {
        info!("PVE adjustment: disabled (--no-pve-adjust)");
    } else {
        info!("PVE adjustment: skipped (median_n={} <= 2)", median_n);
    }

    let blocks = select_ld_blocks(&geno, &args.ld_blocks)?;
    info!("Using {} LD blocks", blocks.len());
    let ld_svd = match args.ld_svd.as_deref() {
        Some(path) => {
            let cache = read_ld_svd(path)?;
            cache.check(&geno, max_rank)?;
            Some(cache.match_blocks(&geno, &blocks))
        }
        None => None,
    };
    if let Some(cache) = &ld_svd {
        let missing = cache.num_missing();
        if missing > 0 {
            log::warn!(
                "the LD SVD has no basis for {missing} of {} blocks (other variants, or its SVD \
                 failed): computing those",
                blocks.len()
            );
        }
    }

    Ok(SumstatInput {
        geno,
        zscores,
        trait_names,
        blocks,
        median_n,
        max_rank,
        ld_svd,
    })
}
