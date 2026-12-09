//! Shared pipeline infrastructure for summary-statistics fine-mapping.
//!
//! `fit-susie-rss` (SGVB, MCMC and the ridge-PRS route) and `fit-susie` share
//! the input parsing, LD block selection and the per-block runner
//! ([`fit_blocks`]). The RSS fitting strategy is abstracted via
//! [`RssBlockFitter`].

use rustc_hash::FxHashSet as HashSet;

use crate::io::text::read_lines;
use crate::linalg::masked::center_scale_observed;
use crate::linalg::traits::MatOps;
use anyhow::{ensure, Result};
use log::info;
use nalgebra::DMatrix;
use rayon::prelude::*;
use rust_htslib::tpool::ThreadPool;

use crate::io::plink::BedReader;

use crate::io::genotype::{GenomicRegion, GenotypeMatrix, GenotypeReader};
use crate::io::results::{
    write_credible_sets, write_parameters, write_variant_results, CredibleSetRow, VariantRow,
};
use crate::stats::{credible_sets, CredibleSet};
use crate::summary_stats::rss::RssSvd;
use crate::summary_stats::{
    compute_uniform_ld_blocks, estimate_ld_blocks, read_ld_blocks, read_sumstat_zscores_with_n,
    LdBlock, LdBlockParams, SumstatZscores,
};

// ── Shared result types ─────────────────────────────────────────────────────

/// Result from fitting a single block (shared by SGVB and MCMC).
#[derive(Debug)]
pub struct BlockFitResult {
    /// Per-(SNP, trait) posterior inclusion probabilities, shape (p, k).
    pub pip: DMatrix<f32>,
    /// Posterior mean effect sizes, shape (p, k).
    pub posterior_mean: DMatrix<f32>,
    /// Posterior std of effect sizes, shape (p, k).
    pub posterior_se: DMatrix<f32>,
    /// Diagnostic score (ELBO for SGVB, NaN for MCMC).
    pub avg_elbo: f32,
    /// Per trait column, each single effect's weights over the block's
    /// variants, `alpha[t][l][j]`; no effects for a model without single
    /// effects (spike-and-slab) or a column not fitted.
    pub alpha: Vec<Vec<Vec<f32>>>,
}

impl BlockFitResult {
    /// All-zero results for `p` variants and `k` traits.
    pub fn zeros(p: usize, k: usize, avg_elbo: f32) -> Self {
        Self {
            pip: DMatrix::zeros(p, k),
            posterior_mean: DMatrix::zeros(p, k),
            posterior_se: DMatrix::zeros(p, k),
            avg_elbo,
            alpha: vec![Vec::new(); k],
        }
    }
}

/// One block's results for the traits fitted there; column `c` of every
/// matrix is trait `traits[c]`. The shape every fine-mapping command writes.
pub struct BlockTraitFit {
    /// Trait indices.
    pub traits: Vec<usize>,
    pub fit: BlockFitResult,
    /// Marginal z-scores, shape (block variants, traits).
    pub z: DMatrix<f32>,
    /// Per trait, the credible sets reported (variants within the block).
    pub credible_sets: Vec<Vec<CredibleSet>>,
    /// Method-specific columns, each of shape (block variants, traits).
    pub extra: Vec<DMatrix<f32>>,
}

/// Coverage of a SuSiE credible set.
pub const SUSIE_COVERAGE: f32 = 0.95;
/// A SuSiE credible set whose members' smallest absolute correlation is
/// below this is not reported (susieR's `min_abs_corr`).
pub const SUSIE_MIN_PURITY: f32 = 0.5;

impl BlockTraitFit {
    /// A fit without credible sets or extra columns yet.
    pub fn new(traits: Vec<usize>, fit: BlockFitResult, z: DMatrix<f32>) -> Self {
        let k = traits.len();
        Self {
            traits,
            fit,
            z,
            credible_sets: vec![Vec::new(); k],
            extra: Vec::new(),
        }
    }

    /// SuSiE credible sets of each trait from its single effects: at
    /// [`SUSIE_COVERAGE`], pure to [`SUSIE_MIN_PURITY`] in `x_block` (the
    /// block's standardized genotypes, or the LD reference's).
    pub fn set_susie_credible_sets(&mut self, x_block: &DMatrix<f32>) {
        self.credible_sets = self
            .fit
            .alpha
            .iter()
            .map(|a| credible_sets(a, SUSIE_COVERAGE, Some((x_block, SUSIE_MIN_PURITY))))
            .collect();
    }

    /// The traits with a z-score in `block` out of a result over every trait.
    pub fn observed(result: &BlockFitResult, block: &LdBlock, zscores: &DMatrix<f32>) -> Self {
        let z_block = zscores.rows(block.snp_start, block.num_snps());
        let traits = observed_traits(&z_block);
        let pick = |m: &DMatrix<f32>| m.select_columns(&traits);
        Self::new(
            traits.clone(),
            BlockFitResult {
                pip: pick(&result.pip),
                posterior_mean: pick(&result.posterior_mean),
                posterior_se: pick(&result.posterior_se),
                avg_elbo: result.avg_elbo,
                alpha: traits.iter().map(|&t| result.alpha[t].clone()).collect(),
            },
            z_block.select_columns(&traits),
        )
    }
}

/// The columns of `z` (a block's z-scores) with at least one observed value.
pub fn observed_traits<S: nalgebra::RawStorage<f32, nalgebra::Dyn, nalgebra::Dyn>>(
    z: &nalgebra::Matrix<f32, nalgebra::Dyn, nalgebra::Dyn, S>,
) -> Vec<usize> {
    (0..z.ncols())
        .filter(|&k| z.column(k).iter().any(|v| !v.is_nan()))
        .collect()
}

/// [`BlockTraitFit::observed`] for every block of an RSS run.
pub fn observed_results(
    results: &[(usize, BlockFitResult)],
    blocks: &[LdBlock],
    zscores: &DMatrix<f32>,
) -> Vec<(usize, BlockTraitFit)> {
    results
        .iter()
        .map(|(b, r)| (*b, BlockTraitFit::observed(r, &blocks[*b], zscores)))
        .collect()
}

/// RSS-specific parameters for per-block fitting.
pub struct RssParams {
    pub max_rank: usize,
    pub lambda: f64,
    pub ldsc_intercept: bool,
}

/// Build an adaptive prior_var grid centered on `h2 / num_components`.
///
/// When `n` is provided (RSS mode), the grid is scaled by `n` to convert
/// from per-SD variance to z-score-scale variance.
pub fn adaptive_prior_grid(h2_estimate: f32, num_components: usize, n: Option<u64>) -> Vec<f32> {
    let center = (h2_estimate / num_components as f32).max(0.01);
    let scale = n.unwrap_or(1) as f32;
    let multipliers = [0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0];
    let mut grid: Vec<f32> = multipliers.iter().map(|&m| center * scale * m).collect();
    grid.iter_mut().for_each(|v| *v = v.clamp(0.001, 1e6));
    grid
}

// ── Settings ────────────────────────────────────────────────────────────────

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
}

impl SumstatInput {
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

/// A PLINK BED region and the individuals to keep from it.
#[derive(Debug, Clone)]
pub struct GenotypeInputParams {
    pub bed_prefix: Box<str>,
    pub chromosome: Option<Box<str>>,
    pub left_bound: Option<u64>,
    pub right_bound: Option<u64>,
    /// Subsample to at most this many individuals.
    pub max_individuals: Option<usize>,
    /// Keep only these individuals (file path or comma-separated IIDs).
    pub keep: Option<Box<str>>,
    /// Remove these individuals (file path or comma-separated IIDs).
    pub remove: Option<Box<str>>,
    /// Mean-impute missing calls; else keep them as NaN, for a fit that
    /// leaves them out.
    pub impute_missing: bool,
}

/// LD blocks: an external BED file, or estimation settings.
#[derive(Debug, Clone)]
pub struct LdBlockInputParams {
    /// External LD block file (BED: chr, start, end); estimated when `None`.
    pub file: Option<Box<str>>,
    /// Settings for estimating blocks from genotypes.
    pub estimate: LdBlockParams,
}

/// Settings for running a fitter over LD blocks.
#[derive(Debug, Clone)]
pub struct RssRunParams {
    /// Number of sparse components L.
    pub num_components: usize,
    /// SVD regularization (default: 0.1 / max_rank).
    pub lambda: Option<f64>,
    /// Apply the per-block LDSC intercept correction.
    pub ldsc_intercept: bool,
    /// Base seed; block `b` uses `seed + b`.
    pub seed: u64,
    /// Number of parallel block-fitting jobs.
    pub num_jobs: usize,
}

// ── Block fitter trait ──────────────────────────────────────────────────────

/// Per-block fine-mapping fitter, generic over inference method.
pub trait RssBlockFitter: Sync {
    /// Fit a single LD block. Returns per-SNP PIPs and effect estimates.
    ///
    /// # Arguments
    /// * `x_block` - Standardized genotypes, shape (n, p_block).
    /// * `z_block` - Z-scores for this block, shape (p_block, T).
    /// * `rss_params` - RSS SVD parameters (max_rank, lambda, ldsc_intercept).
    /// * `seed` - Per-block RNG seed.
    fn fit_block(
        &self,
        x_block: &DMatrix<f32>,
        z_block: &DMatrix<f32>,
        rss_params: &RssParams,
        seed: u64,
    ) -> Result<BlockFitResult>;

    /// Method name for logging and output JSON.
    fn method_name(&self) -> &str;
}

// ── Preprocessed sumstat input ──────────────────────────────────────────────

/// Preprocessed summary statistics data, ready for per-block fitting.
pub struct SumstatInput {
    pub geno: GenotypeMatrix,
    /// Shape (variants × traits); NaN = missing.
    pub zscores: DMatrix<f32>,
    pub trait_names: Vec<Box<str>>,
    pub blocks: Vec<LdBlock>,
    pub median_n: u64,
    pub max_rank: usize,
}

// ── Shared pipeline functions ───────────────────────────────────────────────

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

    Ok(SumstatInput {
        geno,
        zscores,
        trait_names,
        blocks,
        median_n,
        max_rank,
    })
}

/// Read a PLINK BED region, then apply `keep` / `remove` individual filtering.
pub fn read_genotypes(args: &GenotypeInputParams) -> Result<GenotypeMatrix> {
    let region = GenomicRegion::new(args.chromosome.clone(), args.left_bound, args.right_bound);

    let mut reader = BedReader::new(&args.bed_prefix)?;
    reader.impute_missing(args.impute_missing);
    let mut geno = reader.read(args.max_individuals, Some(region))?;

    // Apply --keep / --remove individual filtering
    if let Some(ref keep_val) = args.keep {
        let keep_ids = parse_individual_ids(keep_val)?;
        let keep_indices: Vec<usize> = geno
            .individual_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| keep_ids.contains(id.as_ref()))
            .map(|(i, _)| i)
            .collect();
        let n_before = geno.num_individuals();
        filter_individuals(&mut geno, &keep_indices);
        info!(
            "Kept {}/{} individuals (--keep)",
            geno.num_individuals(),
            n_before
        );
    } else if let Some(ref remove_val) = args.remove {
        let remove_ids = parse_individual_ids(remove_val)?;
        let keep_indices: Vec<usize> = geno
            .individual_ids
            .iter()
            .enumerate()
            .filter(|(_, id)| !remove_ids.contains(id.as_ref()))
            .map(|(i, _)| i)
            .collect();
        let n_before = geno.num_individuals();
        filter_individuals(&mut geno, &keep_indices);
        info!(
            "Removed {}/{} individuals (--remove)",
            n_before - geno.num_individuals(),
            n_before,
        );
    }
    Ok(geno)
}

/// LD blocks for `geno`: read from `args.file`, else estimated from the
/// genotypes (a single block when there are too few variants to split).
pub fn select_ld_blocks(geno: &GenotypeMatrix, args: &LdBlockInputParams) -> Result<Vec<LdBlock>> {
    let m = geno.num_snps();
    let min_block_snps = args.estimate.min_block_snps.unwrap_or(0);
    let blocks = if let Some(ref block_file) = args.file {
        info!("Loading LD blocks from {}", block_file);
        read_ld_blocks(block_file, &geno.positions, &geno.chromosomes)?
    } else if m > min_block_snps * 2 {
        info!("Estimating LD blocks via Nystrom + rSVD");
        estimate_ld_blocks(
            &geno.genotypes,
            &geno.positions,
            &geno.chromosomes,
            &args.estimate,
        )?
    } else {
        info!("Too few SNPs for block estimation, using single block");
        compute_uniform_ld_blocks(m, m, &geno.positions, &geno.chromosomes)
    };
    Ok(blocks)
}

/// Parse comma-separated prior variance string, or return empty vec for adaptive.
pub fn parse_prior_vars(prior_var_str: &str) -> Result<Vec<f32>> {
    if prior_var_str.trim().is_empty() {
        Ok(Vec::new())
    } else {
        Ok(prior_var_str
            .split(',')
            .map(|s| s.trim().parse::<f32>())
            .collect::<std::result::Result<Vec<_>, _>>()?)
    }
}

/// SVD regularization λ for the RSS likelihood: `lambda`, or `0.1 / max_rank`.
pub fn rss_lambda(lambda: Option<f64>, max_rank: usize) -> f64 {
    lambda.unwrap_or(0.1 / max_rank as f64)
}

impl RssRunParams {
    /// Per-block RSS settings for a reference panel of rank `max_rank`.
    pub fn rss_params(&self, max_rank: usize) -> RssParams {
        RssParams {
            max_rank,
            lambda: rss_lambda(self.lambda, max_rank),
            ldsc_intercept: self.ldsc_intercept,
        }
    }
}

/// Estimate adaptive prior variance grid from LDSC h² across LD blocks.
///
/// Uses the nalgebra-based RSS SVD (`RssSvd`) for h² estimation,
/// so this works for both SGVB and MCMC paths without candle dependency.
pub fn estimate_adaptive_prior_vars(
    input: &SumstatInput,
    num_components: usize,
    lambda: Option<f64>,
) -> Vec<f32> {
    let t = input.zscores.ncols();
    let block_lambda = rss_lambda(lambda, input.max_rank);
    let mut h2_sum = vec![0.0f32; t];
    let mut n_blocks_used = 0usize;

    for block in &input.blocks {
        let block_m = block.num_snps();
        if block_m < 10 {
            continue;
        }
        let x_block = block_genotypes(&input.geno, block);
        // a missing z-score counts as no association
        let z_block =
            input
                .zscores
                .rows(block.snp_start, block_m)
                .map(|z| if z.is_nan() { 0.0 } else { z });
        if let Ok(slopes) =
            RssSvd::estimate_block_h2(&x_block, &z_block, input.max_rank, block_lambda)
        {
            for (tt, &s) in slopes.iter().enumerate() {
                h2_sum[tt] += s;
            }
            n_blocks_used += 1;
        }
    }

    let mean_h2 = if n_blocks_used > 0 {
        h2_sum.iter().sum::<f32>() / t as f32
    } else {
        0.1
    };
    let h2_est = mean_h2.max(0.01);
    info!(
        "LDSC h² estimate: {:.4} (per-trait: {:?}, {} blocks)",
        h2_est,
        h2_sum
            .iter()
            .map(|h| format!("{:.4}", h))
            .collect::<Vec<_>>(),
        n_blocks_used,
    );

    adaptive_prior_grid(h2_est, num_components, Some(input.median_n))
}

/// Fit every LD block with `fit` and return `(block index, result)` in block order.
///
/// Blocks with fewer than 10 variants are skipped (all-zero result, ELBO 0); a block
/// whose fit fails is logged and gets an all-zero result with ELBO `-inf`. Runs
/// `num_jobs` blocks at a time.
pub fn fit_blocks<F>(
    blocks: &[LdBlock],
    num_traits: usize,
    num_jobs: usize,
    fit: F,
) -> Result<Vec<(usize, BlockFitResult)>>
where
    F: Fn(usize, &LdBlock) -> Result<BlockFitResult> + Sync,
{
    let zeros = |_: usize, block: &LdBlock, avg_elbo: f32| {
        BlockFitResult::zeros(block.num_snps(), num_traits, avg_elbo)
    };
    fit_blocks_with(blocks, num_jobs, zeros, |r| r.avg_elbo, fit)
}

/// [`fit_blocks`] for any per-block result type: `zeros(block index, block, elbo)`
/// builds the result of a skipped or failed block, and `elbo` reads the value to log.
pub fn fit_blocks_with<R, F, Z, E>(
    blocks: &[LdBlock],
    num_jobs: usize,
    zeros: Z,
    elbo: E,
    fit: F,
) -> Result<Vec<(usize, R)>>
where
    R: Send,
    F: Fn(usize, &LdBlock) -> Result<R> + Sync,
    Z: Fn(usize, &LdBlock, f32) -> R + Sync,
    E: Fn(&R) -> f32 + Sync,
{
    let num_blocks = blocks.len();
    let fit_block_fn = |(block_idx, block): (usize, &LdBlock)| -> (usize, R) {
        let block_m = block.num_snps();
        if block_m < 10 {
            return (block_idx, zeros(block_idx, block, 0.0));
        }
        let result = fit(block_idx, block).unwrap_or_else(|e| {
            log::warn!("Block {} failed: {}, using zeros", block_idx, e);
            zeros(block_idx, block, f32::NEG_INFINITY)
        });
        info!(
            "Block {}/{}: {} SNPs, avg_elbo={:.2}",
            block_idx + 1,
            num_blocks,
            block_m,
            elbo(&result),
        );
        (block_idx, result)
    };

    let mut block_results: Vec<(usize, R)> = if num_jobs <= 1 {
        blocks.iter().enumerate().map(fit_block_fn).collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_jobs)
            .build()?;
        pool.install(|| blocks.par_iter().enumerate().map(fit_block_fn).collect())
    };
    block_results.sort_by_key(|(idx, _)| *idx);
    Ok(block_results)
}

/// Standardized genotypes of one LD block, shape (n, block variants).
pub fn block_genotypes(geno: &GenotypeMatrix, block: &LdBlock) -> DMatrix<f32> {
    let mut x_block = geno
        .genotypes
        .columns(block.snp_start, block.num_snps())
        .clone_owned();
    if x_block.iter().any(|v| v.is_nan()) {
        // missing calls (genotypes read without imputation): each column
        // standardized on its observed rows, a missing call at the mean (0)
        center_scale_observed(&mut x_block);
    } else {
        x_block.scale_columns_inplace();
    }
    x_block
}

/// Run an RSS fitter over every LD block, report top hits, and return sorted results.
pub fn run_blocks<F: RssBlockFitter>(
    input: &SumstatInput,
    fitter: &F,
    run: &RssRunParams,
) -> Result<Vec<(usize, BlockFitResult)>> {
    let t = input.zscores.ncols();
    info!(
        "Fitting {} models for {} blocks ({} jobs)",
        fitter.method_name(),
        input.blocks.len(),
        run.num_jobs,
    );
    let rss_params = run.rss_params(input.max_rank);
    let block_results = fit_blocks(&input.blocks, t, run.num_jobs, |block_idx, block| {
        let x_block = block_genotypes(&input.geno, block);
        let z_block = input
            .zscores
            .rows(block.snp_start, block.num_snps())
            .clone_owned();
        let seed = run.seed.wrapping_add(block_idx as u64);
        fitter.fit_block(&x_block, &z_block, &rss_params, seed)
    })?;

    input.report_top_hits(&block_results);
    Ok(block_results)
}

/// Write `{output}.results.bed.gz` and `{output}.parameters.json` for an RSS run.
///
/// The parameters JSON holds the shared input and run settings, merged with
/// `extra_params` (method-specific settings).
pub fn write_sumstat_output(
    input: &SumstatInput,
    block_results: &[(usize, BlockFitResult)],
    input_params: &SumstatInputParams,
    run: &RssRunParams,
    output: &str,
    extra_params: serde_json::Value,
) -> Result<()> {
    let t = input.zscores.ncols();

    let mut results = observed_results(block_results, &input.blocks, &input.zscores);
    for (b, res) in &mut results {
        if res.fit.alpha.iter().any(|a| !a.is_empty()) {
            res.set_susie_credible_sets(&block_genotypes(&input.geno, &input.blocks[*b]));
        }
    }

    let num_threads = rayon::current_num_threads().max(1) as u32;
    let tpool = ThreadPool::new(num_threads)?;

    write_variant_results(
        &format!("{}.results.bed.gz", output),
        &["trait"],
        &[],
        &variant_rows(&results, &input.blocks, &input.trait_names),
        &input.geno,
        &tpool,
    )?;
    write_credible_sets(
        &format!("{}.credible_sets.tsv.gz", output),
        &["trait"],
        &credible_set_rows(&results, &input.blocks, &input.trait_names),
        &input.geno,
        &tpool,
    )?;

    let mut params = serde_json::json!({
        "sumstat_file": input_params.sumstat,
        "bed_prefix": input_params.reference.bed_prefix,
        "chromosome": input_params.reference.chromosome,
        "num_individuals": input.geno.num_individuals(),
        "num_snps": input.geno.num_snps(),
        "num_traits": t,
        "traits": &input.trait_names,
        "median_n": input.median_n,
        "num_blocks": input.blocks.len(),
        "num_components": run.num_components,
        "max_rank": input.max_rank,
        "lambda": rss_lambda(run.lambda, input.max_rank),
        "seed": run.seed,
        "pve_adjust": input_params.pve_adjust,
        "ldsc_intercept": run.ldsc_intercept,
    });

    if let (Some(base), Some(extra)) = (params.as_object_mut(), extra_params.as_object()) {
        for (k, v) in extra {
            base.insert(k.clone(), v.clone());
        }
    }

    write_parameters(&format!("{}.parameters.json", output), &params)?;

    Ok(())
}

// ── Helper functions ────────────────────────────────────────────────────────

/// Log the variants of each block with PIP >= 0.7 (at most 5 per block), by
/// trait name.
pub fn report_top_hits(
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
    geno: &GenotypeMatrix,
) {
    for (block_idx, res) in results {
        let block = &blocks[*block_idx];
        let mut hits: Vec<(f32, usize, usize)> = Vec::new();
        for (c, col) in res.fit.pip.column_iter().enumerate() {
            for (j, &pip) in col.iter().enumerate() {
                if pip >= 0.7 {
                    hits.push((pip, j, c));
                }
            }
        }
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(pip, j, c) in hits.iter().take(5) {
            info!(
                "  ** {}: trait={}, pip={:.4}, z={:.2}, effect={:.4}",
                geno.snp_ids[block.snp_start + j],
                trait_names[res.traits[c]],
                pip,
                res.z[(j, c)],
                res.fit.posterior_mean[(j, c)],
            );
        }
        if hits.len() > 5 {
            info!("  ... and {} more with pip >= 0.7", hits.len() - 5);
        }
    }
}

/// Parse individual IDs from either a file path or a comma-separated list.
pub(crate) fn parse_individual_ids(value: &str) -> Result<HashSet<Box<str>>> {
    if value.contains(',') || !std::path::Path::new(value).is_file() {
        let ids: HashSet<Box<str>> = value
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(Box::from)
            .collect();
        ensure!(!ids.is_empty(), "Empty individual ID list");
        info!("Parsed {} individual IDs from command line", ids.len());
        Ok(ids)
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
        Ok(ids)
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

/// Result rows: one per variant and fitted trait of each block, labelled by
/// trait name, by position and then trait (the order tabix needs; `results`
/// are in block order).
pub fn variant_rows(
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
) -> Vec<VariantRow> {
    let mut rows = Vec::new();
    for (block_idx, res) in results {
        let block = &blocks[*block_idx];
        // per trait, each variant's set: the one where its alpha is largest
        let cs: Vec<Vec<Option<(usize, f32)>>> = res
            .credible_sets
            .iter()
            .map(|sets| {
                let mut best: Vec<Option<(usize, f32)>> = vec![None; block.num_snps()];
                for set in sets {
                    for &(j, a) in &set.members {
                        if best[j].is_none_or(|(_, b)| a > b) {
                            best[j] = Some((set.effect, a));
                        }
                    }
                }
                best
            })
            .collect();
        for j in 0..block.num_snps() {
            rows.extend(res.traits.iter().enumerate().map(|(c, &t)| VariantRow {
                snp_idx: block.snp_start + j,
                labels: vec![trait_names[t].clone()],
                pip: res.fit.pip[(j, c)],
                cs: cs[c][j].map(|(l, _)| l),
                posterior_mean: res.fit.posterior_mean[(j, c)],
                posterior_se: res.fit.posterior_se[(j, c)],
                z_marginal: res.z[(j, c)],
                extra: res.extra.iter().map(|m| m[(j, c)]).collect(),
            }));
        }
    }
    rows
}

/// Credible-set rows: per block, trait and set, its members by decreasing
/// alpha.
pub fn credible_set_rows(
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
) -> Vec<CredibleSetRow> {
    let mut rows = Vec::new();
    for (block_idx, res) in results {
        let block = &blocks[*block_idx];
        for (&t, sets) in res.traits.iter().zip(&res.credible_sets) {
            for set in sets {
                let mut cum = 0.0f32;
                rows.extend(set.members.iter().map(|&(j, alpha)| {
                    cum += alpha;
                    CredibleSetRow {
                        labels: vec![trait_names[t].clone()],
                        block: *block_idx,
                        effect: set.effect,
                        snp_idx: block.snp_start + j,
                        alpha,
                        cum_alpha: cum,
                    }
                }));
            }
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geno(g: DMatrix<f32>) -> GenotypeMatrix {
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

    fn block(m: usize) -> LdBlock {
        LdBlock {
            block_idx: 0,
            snp_start: 0,
            snp_end: m,
            chr: "1".into(),
            bp_start: 0,
            bp_end: m as u64,
        }
    }

    #[test]
    fn a_block_with_missing_calls_is_standardized_on_observed_rows() {
        let mut g = DMatrix::<f32>::from_fn(9, 3, |i, j| ((i + 2 * j) % 3) as f32);
        let complete = block_genotypes(&geno(g.clone()), &block(3));
        assert_eq!(complete, g.scale_columns());
        g[(4, 1)] = f32::NAN;
        g[(7, 1)] = f32::NAN;
        let x = block_genotypes(&geno(g.clone()), &block(3));
        // column 1: centred and scaled on its 7 observed calls, 0 where missing
        let obs: Vec<f32> = (0..9)
            .filter(|&i| i != 4 && i != 7)
            .map(|i| g[(i, 1)])
            .collect();
        let mu = obs.iter().sum::<f32>() / 7.0;
        let sd = (obs.iter().map(|v| (v - mu).powi(2)).sum::<f32>() / 7.0).sqrt();
        for i in 0..9 {
            let want = if i == 4 || i == 7 {
                0.0
            } else {
                (g[(i, 1)] - mu) / sd
            };
            assert!((x[(i, 1)] - want).abs() < 1e-6, "row {i}");
        }
        assert!((x.column(0) - complete.column(0)).amax() < 1e-6);
    }
}
