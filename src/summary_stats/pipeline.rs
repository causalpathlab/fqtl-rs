//! Shared pipeline infrastructure for summary-statistics fine-mapping.
//!
//! `fit-susie-rss` (IBSS, MCMC and the ridge-PRS route) and `fit-susie` share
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

use crate::io::plink::BedReader;

use crate::io::genotype::{GenomicRegion, GenotypeMatrix, GenotypeReader};
use crate::io::results::{
    output_path, write_credible_sets, write_variant_results, CredibleSetRow, VariantRow,
    CREDIBLE_SETS_FILE, RESULTS_FILE,
};
use crate::stats::{set_of_each_variable, CredibleSet};
use crate::summary_stats::ld_svd::{read_ld_svd, LdSvdBlocks};
use crate::summary_stats::rss::{RssEigenBasis, RssSvd};
use crate::summary_stats::{
    compute_uniform_ld_blocks, estimate_ld_blocks, read_ld_blocks, read_sumstat_zscores_with_n,
    LdBlock, LdBlockParams, SumstatZscores,
};

// ── Shared result types ─────────────────────────────────────────────────────

/// Result from fitting a single block (shared by IBSS and MCMC).
#[derive(Debug)]
pub struct BlockFitResult {
    /// Per-(SNP, trait) posterior inclusion probabilities, shape (p, k).
    pub pip: DMatrix<f32>,
    /// Posterior mean effect sizes, shape (p, k).
    pub posterior_mean: DMatrix<f32>,
    /// Posterior std of effect sizes, shape (p, k).
    pub posterior_se: DMatrix<f32>,
    /// Diagnostic score (mean ELBO over the fitted traits for IBSS, NaN for
    /// MCMC).
    pub avg_elbo: f32,
    /// Per trait column, its credible sets over the block's variants; none for
    /// a column not fitted.
    pub credible_sets: Vec<Vec<CredibleSet>>,
}

impl BlockFitResult {
    /// All-zero results for `p` variants and `k` traits.
    pub fn zeros(p: usize, k: usize, avg_elbo: f32) -> Self {
        Self {
            pip: DMatrix::zeros(p, k),
            posterior_mean: DMatrix::zeros(p, k),
            posterior_se: DMatrix::zeros(p, k),
            avg_elbo,
            credible_sets: vec![Vec::new(); k],
        }
    }

    /// Write `sub`, fitted on some of the block's variants and traits, into
    /// those rows (`variants[r]` for its row `r`) and columns (`traits[c]`
    /// for its column `c`); credible-set members are renumbered the same way.
    /// The ELBO is left to the caller.
    pub fn absorb(&mut self, sub: BlockFitResult, variants: &[usize], traits: &[usize]) {
        for (c, &t) in traits.iter().enumerate() {
            for (r, &j) in variants.iter().enumerate() {
                self.pip[(j, t)] = sub.pip[(r, c)];
                self.posterior_mean[(j, t)] = sub.posterior_mean[(r, c)];
                self.posterior_se[(j, t)] = sub.posterior_se[(r, c)];
            }
        }
        for (&t, sets) in traits.iter().zip(sub.credible_sets) {
            self.credible_sets[t] = sets
                .into_iter()
                .map(|s| CredibleSet {
                    effect: s.effect,
                    members: s
                        .members
                        .into_iter()
                        .map(|(j, a)| (variants[j], a))
                        .collect(),
                })
                .collect();
        }
    }
}

/// The mean ELBO over the traits fitted in a block's sub-fits: add each
/// sub-fit's mean with its count; NaN when nothing was fitted.
#[derive(Default)]
pub struct ElboMean {
    sum: f32,
    count: usize,
}

impl ElboMean {
    /// Add a sub-fit's mean ELBO over `count` fitted traits.
    pub fn add(&mut self, mean: f32, count: usize) {
        if count > 0 {
            self.sum += mean * count as f32;
            self.count += count;
        }
    }

    /// The mean so far (NaN if nothing was fitted).
    pub fn mean(&self) -> f32 {
        match self.count {
            0 => f32::NAN,
            n => self.sum / n as f32,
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
    /// Method-specific columns, each of shape (block variants, traits).
    pub extra: Vec<DMatrix<f32>>,
}

impl BlockTraitFit {
    /// A fit without extra columns.
    pub fn new(traits: Vec<usize>, fit: BlockFitResult, z: DMatrix<f32>) -> Self {
        Self {
            traits,
            fit,
            z,
            extra: Vec::new(),
        }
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
                credible_sets: traits
                    .iter()
                    .map(|&t| result.credible_sets[t].clone())
                    .collect(),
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
#[derive(Debug, Clone)]
pub struct RssParams {
    pub max_rank: usize,
    pub lambda: f64,
    pub ldsc_intercept: bool,
    /// Each effect's starting prior variance; `None`: from the block's own
    /// LDSC h² ([`Self::start_prior_var`]), one per group of traits observing
    /// the same variants, so no block depends on another.
    pub prior_var: Option<f32>,
    /// The scale of a prior variance: n (the GWAS sample size) for z-scores,
    /// 1 for phenotypes.
    pub prior_scale: f32,
}

impl RssParams {
    /// The starting prior variance of one effect when fitting the z-scores
    /// `z` (variants × traits, all observed) of one block whose `n` reference
    /// genotypes have the eigen-decomposition `svd`: the given value, else
    /// h²/L × [`Self::prior_scale`], with h² the block's LDSC estimate averaged
    /// over the traits.
    pub fn start_prior_var(
        &self,
        svd: &RssSvd,
        z: &DMatrix<f32>,
        n: usize,
        num_components: usize,
    ) -> f32 {
        self.prior_var.unwrap_or_else(|| {
            let h2 = svd.block_h2(z, n);
            compute_block_prior_var(&h2, num_components, self.prior_scale)
        })
    }
}

/// Prior variance of one effect: `h2 / num_components`, with `h2` the mean of
/// one LD block's per-trait heritabilities (each block has its own effects),
/// at least 1e-4 so that a zero h² estimate leaves the effects a prior.
/// `scale` is n on the z-score scale, 1 on the phenotype scale.
pub fn compute_block_prior_var(h2: &[f32], num_components: usize, scale: f32) -> f32 {
    let mean = h2.iter().sum::<f32>() / h2.len().max(1) as f32;
    (mean / num_components as f32).max(1e-4) * scale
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
    /// Cached LD eigen bases (`fqtl ld-svd`), used instead of computing them.
    pub ld_svd: Option<Box<str>>,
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
    /// Fill each missing call with its variant's mean dosage as it is read;
    /// else keep it as NaN, for a fit that masks or imputes it.
    pub fill_missing_by_mean: bool,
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
    /// Each effect's starting prior variance; `None`: from each block's own
    /// LDSC h² (per group of traits observing the same variants).
    pub prior_var: Option<f32>,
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
    /// * `basis` - The block's cached LD eigen basis, if any: used for the
    ///   traits observing every variant, instead of an SVD of `x_block`.
    /// * `rss_params` - RSS SVD parameters (max_rank, lambda, ldsc_intercept).
    /// * `seed` - Per-block RNG seed.
    fn fit_block(
        &self,
        x_block: &DMatrix<f32>,
        z_block: &DMatrix<f32>,
        basis: Option<RssEigenBasis>,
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
    /// Cached LD eigen bases, matched to `blocks`.
    pub ld_svd: Option<LdSvdBlocks>,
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

/// Read a PLINK BED region, then apply `keep` / `remove` individual filtering.
pub fn read_genotypes(args: &GenotypeInputParams) -> Result<GenotypeMatrix> {
    let region = GenomicRegion::new(args.chromosome.clone(), args.left_bound, args.right_bound);

    let mut reader = BedReader::new(&args.bed_prefix)?;
    reader.fill_missing_by_mean(args.fill_missing_by_mean);
    let mut geno = reader.read(args.max_individuals, Some(region))?;

    // Apply --keep / --remove individual filtering
    let filter = match (&args.keep, &args.remove) {
        (Some(value), _) => Some(("--keep", value, true)),
        (None, Some(value)) => Some(("--remove", value, false)),
        (None, None) => None,
    };
    if let Some((flag, value, keep)) = filter {
        let (ids, read_as) = parse_individual_ids(value)?;
        let rows: Vec<usize> = (0..geno.num_individuals())
            .filter(|&i| ids.contains(geno.individual_ids[i].as_ref()) == keep)
            .collect();
        ensure!(
            !rows.is_empty(),
            "{flag} {value} (read as {read_as}) leaves no genotyped individual{}",
            match args.max_individuals {
                Some(n) => format!(" among the first {n} (--max-individuals)"),
                None => String::new(),
            }
        );
        let n_before = geno.num_individuals();
        filter_individuals(&mut geno, &rows);
        info!(
            "{flag}: kept {}/{} individuals",
            geno.num_individuals(),
            n_before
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

/// SVD regularization λ for the RSS likelihood: `lambda`, or `0.1 / max_rank`.
pub fn rss_lambda(lambda: Option<f64>, max_rank: usize) -> f64 {
    lambda.unwrap_or(0.1 / max_rank as f64)
}

impl RssRunParams {
    /// Per-block RSS settings for `input`'s reference panel and GWAS.
    pub fn rss_params(&self, input: &SumstatInput) -> RssParams {
        RssParams {
            max_rank: input.max_rank,
            lambda: rss_lambda(self.lambda, input.max_rank),
            ldsc_intercept: self.ldsc_intercept,
            prior_var: self.prior_var,
            prior_scale: input.median_n as f32,
        }
    }
}

/// Split blocks into `num_shards` runs of consecutive blocks of about equal
/// cost (`costs`, any non-negative scale): block `b` goes to the shard its
/// cost midpoint falls in, `⌊N · (C_b + c_b / 2) / C⌋`, with `C_b` the cost of
/// the blocks before it and `C` the total. Each shard covers one stretch of
/// the genome. Returns each block's shard, `0..num_shards`, in order; the same
/// costs give the same shards on any machine. With no cost at all, blocks
/// are split by count.
pub fn compute_block_shards(costs: &[f64], num_shards: usize) -> Vec<usize> {
    let n = num_shards.max(1);
    let total: f64 = costs.iter().sum();
    let (costs, total) = if total > 0.0 {
        (costs.to_vec(), total)
    } else {
        (vec![1.0; costs.len()], costs.len() as f64)
    };
    let mut before = 0.0;
    costs
        .iter()
        .map(|&c| {
            let mid = before + c / 2.0;
            before += c;
            ((n as f64 * mid / total) as usize).min(n - 1)
        })
        .collect()
}

/// Fit the LD blocks `selected` (indices into `blocks`, in order) with `fit`
/// and return `(block index, result)` in block order.
///
/// Blocks with fewer than 10 variants are skipped (all-zero result, ELBO 0); a block
/// whose fit fails is logged and gets an all-zero result with ELBO `-inf`. Runs
/// `num_jobs` blocks at a time.
pub fn fit_blocks<F>(
    blocks: &[LdBlock],
    selected: &[usize],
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
    fit_blocks_with(blocks, selected, num_jobs, zeros, |r| r.avg_elbo, fit)
}

/// [`fit_blocks`] for any per-block result type: `zeros(block index, block, elbo)`
/// builds the result of a skipped or failed block, and `elbo` reads the value to log.
pub fn fit_blocks_with<R, F, Z, E>(
    blocks: &[LdBlock],
    selected: &[usize],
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
        selected
            .iter()
            .map(|&b| fit_block_fn((b, &blocks[b])))
            .collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_jobs)
            .build()?;
        pool.install(|| {
            selected
                .par_iter()
                .map(|&b| fit_block_fn((b, &blocks[b])))
                .collect()
        })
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

/// Run an RSS fitter over the LD blocks `selected` (indices into
/// `input.blocks`), report top hits, and return sorted results.
pub fn run_blocks<F: RssBlockFitter>(
    input: &SumstatInput,
    selected: &[usize],
    fitter: &F,
    run: &RssRunParams,
) -> Result<Vec<(usize, BlockFitResult)>> {
    let t = input.zscores.ncols();
    info!(
        "Fitting {} models for {} of {} blocks ({} jobs)",
        fitter.method_name(),
        selected.len(),
        input.blocks.len(),
        run.num_jobs,
    );
    let rss_params = run.rss_params(input);
    let block_results = fit_blocks(
        &input.blocks,
        selected,
        t,
        run.num_jobs,
        |block_idx, block| {
            let x_block = block_genotypes(&input.geno, block);
            let z_block = input
                .zscores
                .rows(block.snp_start, block.num_snps())
                .clone_owned();
            let seed = run.seed.wrapping_add(block_idx as u64);
            let basis = input.cached_basis(block_idx)?;
            fitter.fit_block(&x_block, &z_block, basis, &rss_params, seed)
        },
    )?;

    input.report_top_hits(&block_results);
    Ok(block_results)
}

/// Write `{output}.results.parquet` and `{output}.credible_sets.parquet` for
/// an RSS run; returns its summary (sizes, the median sample size, the LD
/// rank and λ) for the parameters file.
pub fn write_sumstat_output(
    input: &SumstatInput,
    block_results: &[(usize, BlockFitResult)],
    run: &RssRunParams,
    output: &str,
) -> Result<serde_json::Value> {
    write_fine_mapping(
        output,
        &observed_results(block_results, &input.blocks, &input.zscores),
        &input.blocks,
        &input.trait_names,
        &[],
        &input.geno,
    )?;

    Ok(serde_json::json!({
        "num_individuals": input.geno.num_individuals(),
        "num_snps": input.geno.num_snps(),
        "traits": &input.trait_names,
        "median_n": input.median_n,
        "num_blocks": input.blocks.len(),
        "max_rank": input.max_rank,
        "lambda": rss_lambda(run.lambda, input.max_rank),
    }))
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

/// Parse individual IDs from either a file path or a comma-separated list;
/// also says which of the two `value` was read as.
pub(crate) fn parse_individual_ids(value: &str) -> Result<(HashSet<Box<str>>, &'static str)> {
    if value.contains(',') || !std::path::Path::new(value).is_file() {
        let ids: HashSet<Box<str>> = value
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(Box::from)
            .collect();
        ensure!(!ids.is_empty(), "Empty individual ID list");
        info!("Parsed {} individual IDs from command line", ids.len());
        Ok((ids, "a comma-separated ID list"))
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
        Ok((ids, "a file"))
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
/// trait name, by position and then trait within each block (`results` are
/// in block order), so a block's row group bounds its positions.
fn variant_rows(
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
) -> Vec<VariantRow> {
    let mut rows = Vec::new();
    for (block_idx, res) in results {
        let block = &blocks[*block_idx];
        let cs: Vec<Vec<Option<usize>>> = res
            .fit
            .credible_sets
            .iter()
            .map(|sets| set_of_each_variable(sets, block.num_snps()))
            .collect();
        for j in 0..block.num_snps() {
            rows.extend(res.traits.iter().enumerate().map(|(c, &t)| VariantRow {
                snp_idx: block.snp_start + j,
                labels: vec![trait_names[t].clone()],
                block: *block_idx,
                pip: res.fit.pip[(j, c)],
                cs: cs[c][j],
                posterior_mean: res.fit.posterior_mean[(j, c)],
                posterior_se: res.fit.posterior_se[(j, c)],
                z_marginal: res.z[(j, c)],
                extra: res.extra.iter().map(|m| m[(j, c)]).collect(),
            }));
        }
    }
    rows
}

/// Write a fine-mapping run's `{out}.results.parquet` (with `extra_columns`,
/// the names of each result's [`BlockTraitFit::extra`]) and
/// `{out}.credible_sets.parquet`.
pub fn write_fine_mapping(
    out: &str,
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
    extra_columns: &[&str],
    geno: &GenotypeMatrix,
) -> Result<()> {
    ensure!(
        results
            .iter()
            .all(|(_, r)| r.extra.len() == extra_columns.len()),
        "each result needs one matrix per extra column {extra_columns:?}"
    );
    write_variant_results(
        &output_path(out, RESULTS_FILE),
        &["trait"],
        extra_columns,
        &variant_rows(results, blocks, trait_names),
        geno,
    )?;
    write_credible_sets(
        &output_path(out, CREDIBLE_SETS_FILE),
        &["trait"],
        &credible_set_rows(results, blocks, trait_names),
        geno,
    )
}

/// Credible-set rows: per block, trait and set, its members by decreasing
/// alpha.
fn credible_set_rows(
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
) -> Vec<CredibleSetRow> {
    let mut rows = Vec::new();
    for (block_idx, res) in results {
        let block = &blocks[*block_idx];
        for (&t, sets) in res.traits.iter().zip(&res.fit.credible_sets) {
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
    use crate::linalg::dmatrix::{concatenate_horizontal, concatenate_vertical};

    #[test]
    fn block_prior_var_is_mean_h2_per_effect() {
        // mean h² / L, on the z-score scale times n, floored at 1e-4 per effect
        assert!((compute_block_prior_var(&[0.2, 0.4], 10, 1.0) - 0.03).abs() < 1e-7);
        assert!((compute_block_prior_var(&[0.3], 10, 1000.0) - 30.0).abs() < 1e-4);
        assert!((compute_block_prior_var(&[1e-6], 10, 1.0) - 1e-4).abs() < 1e-9);
        assert!((compute_block_prior_var(&[], 10, 1.0) - 1e-4).abs() < 1e-9);
    }

    /// Genotypes in LD and z-scores of `t` traits driven by variant `causal`
    /// (none when `causal` is None), seeded by `seed`.
    fn block_data(
        n: usize,
        m: usize,
        t: usize,
        causal: Option<usize>,
        seed: u64,
    ) -> (DMatrix<f32>, DMatrix<f32>) {
        use rand::prelude::*;
        let mut rng = StdRng::seed_from_u64(seed);
        let u = DMatrix::<f32>::from_fn(n, m + 1, |_, _| rng.sample(rand_distr::StandardNormal));
        let g = DMatrix::from_fn(n, m, |i, j| u[(i, j)] + 0.7 * u[(i, j + 1)]);
        let x = g.scale_columns();
        let y = DMatrix::<f32>::from_fn(n, t, |i, _| {
            causal.map_or(0.0, |c| 0.3 * x[(i, c)])
                + rng.sample::<f32, _>(rand_distr::StandardNormal)
        });
        let z = x.transpose() * &y / (n as f32).sqrt();
        (g, z)
    }

    /// One input holding the given (genotypes, z-scores) blocks side by side.
    fn input_of(blocks: &[&(DMatrix<f32>, DMatrix<f32>)]) -> SumstatInput {
        let n = blocks[0].0.nrows();
        let g: Vec<_> = blocks.iter().map(|b| b.0.clone()).collect();
        let z: Vec<_> = blocks.iter().map(|b| b.1.clone()).collect();
        let mut start = 0;
        let lds = blocks
            .iter()
            .enumerate()
            .map(|(c, b)| {
                start += b.0.ncols();
                block_at(c, start - b.0.ncols(), b.0.ncols())
            })
            .collect();
        SumstatInput {
            geno: geno(concatenate_horizontal(&g).unwrap()),
            zscores: concatenate_vertical(&z).unwrap(),
            trait_names: (0..blocks[0].1.ncols())
                .map(|t| format!("t{t}").into())
                .collect(),
            blocks: lds,
            median_n: n as u64,
            max_rank: n,
            ld_svd: None,
        }
    }

    fn run_params() -> RssRunParams {
        RssRunParams {
            num_components: 3,
            lambda: None,
            ldsc_intercept: true,
            prior_var: None,
            seed: 1,
            num_jobs: 1,
        }
    }

    /// A shard fits some blocks alone: each block's fit, its starting prior
    /// variance included, must not depend on the other blocks.
    #[test]
    fn a_blocks_fit_does_not_depend_on_the_other_blocks() {
        use crate::susie::ibss::IbssParams;
        use crate::susie::rss::IbssRss;
        let signal = block_data(300, 15, 2, Some(7), 5);
        let null = block_data(300, 20, 2, None, 6);
        let fitter = IbssRss {
            params: IbssParams {
                num_components: 3,
                ..IbssParams::default()
            },
        };
        let alone = run_blocks(&input_of(&[&signal]), &[0], &fitter, &run_params()).unwrap();
        let both_input = input_of(&[&null, &signal]);
        let both = run_blocks(&both_input, &[0, 1], &fitter, &run_params()).unwrap();
        let second = run_blocks(&both_input, &[1], &fitter, &run_params()).unwrap();
        assert_eq!(alone[0].1.pip, both[1].1.pip);
        assert_eq!(alone[0].1.posterior_mean, both[1].1.posterior_mean);
        assert_eq!(alone[0].1.pip.column(0).iamax(), 7);
        // fitted on its own, the second block keeps its index and its fit
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].0, 1);
        assert_eq!(second[0].1.pip, both[1].1.pip);
    }

    #[test]
    fn shards_are_consecutive_blocks_of_about_equal_cost() {
        // total 30, three shards of about 10: midpoints 0.5, 5.5, 12, 17.5,
        // 23.5, 27.5, 29.5 → ⌊3 · mid / 30⌋
        let costs = [1.0, 9.0, 4.0, 7.0, 5.0, 3.0, 1.0];
        assert_eq!(compute_block_shards(&costs, 3), [0, 0, 1, 1, 2, 2, 2]);
        // one shard takes all; more shards than blocks leaves some empty
        assert_eq!(compute_block_shards(&costs, 1), [0; 7]);
        assert_eq!(compute_block_shards(&[2.0, 1.0], 4), [1, 3]);
        // no cost anywhere: split by count
        assert_eq!(compute_block_shards(&[0.0; 4], 2), [0, 0, 1, 1]);
    }

    #[test]
    fn the_starting_prior_comes_from_the_blocks_own_h2_unless_given() {
        let input = input_of(&[&block_data(300, 15, 2, Some(7), 5)]);
        let x = block_genotypes(&input.geno, &input.blocks[0]);
        let svd = RssSvd::from_genotypes(&x, input.max_rank, 0.1 / 300.0).unwrap();
        let null_z = block_data(300, 15, 2, None, 6).1;
        let rss = run_params().rss_params(&input);
        let with_signal = rss.start_prior_var(&svd, &input.zscores, 300, 3);
        let without = rss.start_prior_var(&svd, &null_z, 300, 3);
        assert!(with_signal > 10.0 * without, "{with_signal} vs {without}");
        // h² / L on the z-score scale: 300 × h² / 3
        let h2 = svd.block_h2(&input.zscores, 300);
        let mean = h2.iter().sum::<f32>() / 2.0;
        assert!((with_signal - 100.0 * mean).abs() < 1e-4 * with_signal);
        let given = RssParams {
            prior_var: Some(0.5),
            ..rss
        };
        assert_eq!(given.start_prior_var(&svd, &input.zscores, 300, 3), 0.5);
    }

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

    /// Block `c` of `m` variants, after `c` blocks of the same size.
    /// Block `c`: `m` variants from variant `start`.
    fn block_at(c: usize, start: usize, m: usize) -> LdBlock {
        LdBlock {
            block_idx: c,
            snp_start: start,
            snp_end: start + m,
            chr: "1".into(),
            bp_start: start as u64,
            bp_end: (start + m) as u64,
        }
    }

    fn block(m: usize) -> LdBlock {
        block_at(0, 0, m)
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
