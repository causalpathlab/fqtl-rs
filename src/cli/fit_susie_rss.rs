//! `fit-susie-rss`: SuSiE fine-mapping from GWAS summary statistics and an LD
//! reference panel, fit by IBSS or MCMC on the RSS likelihood, or by the
//! ridge-PRS route (`--prs`: predict phenotypes from z-scores, then fit SuSiE on
//! them with IBSS).

use anyhow::{bail, Result};
use clap::{Args, ValueEnum};
use log::info;
use nalgebra::DMatrix;
use serde::Serialize;

use fqtl_rs::linalg::dmatrix::subset_columns;

use fqtl_rs::finemap::blocks::fit_blocks;
use fqtl_rs::finemap::result::{observed_traits, BlockFitResult};
use fqtl_rs::summary_stats::input::{read_sumstat_input, SumstatInput, SumstatInputParams};
use fqtl_rs::summary_stats::ld_block::block_genotypes;
use fqtl_rs::summary_stats::polygenic_score::compute_all_polygenic_scores_ridge;
use fqtl_rs::summary_stats::rss::RssSvd;
use fqtl_rs::susie::ibss::IbssParams;
use fqtl_rs::susie::rss::{
    compute_block_prior_var, run_blocks, write_sumstat_output, IbssRss, RssParams, RssRunParams,
};
use fqtl_rs::susie::{fit_block_ibss, McmcFitParams, McmcSampler};

use super::common::{
    at_least, non_negative, positive, skipped_json, GeneArgs, GenotypeArgs, LdBlockArgs, RunArgs,
    SeedArgs, ShardArgs, SusieModelArgs,
};

/// Inference algorithm for `fit-susie-rss`.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RssAlgorithm {
    /// Coordinate ascent (IBSS), as susieR's susie_rss
    Ibss,
    /// Gibbs sampling of SuSiE's model, each effect on one variant or off,
    /// with the share of effects off sampled too (not with --prs)
    Mcmc,
}

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(mut_arg("chromosome", |a| a.required(true)))]
pub struct FitSusieRssArgs {
    #[arg(
        long,
        help_heading = "Input",
        help = "GWAS summary statistics file (.sumstats.bed.gz)",
        long_help = "BGZF-compressed summary statistics file in BED-like format.\n\
                     Required columns: chr, end (or pos), z (or zscore).\n\
                     Optional columns: start, snp_id, a1/ea, a2/nea, trait_idx (or trait), n, beta, se, pvalue.\n\
                     The trait column holds column indices (0, 1, ...) or trait names, such as gene ids for --genes.\n\
                     SNPs are matched to the reference panel by chr+position.\n\
                     A SNP without a z-score for a trait is left out of that trait's fit.\n\
                     Strand-ambiguous alleles (A/T, C/G) are automatically dropped."
    )]
    pub sumstat: Box<str>,

    /// LD reference panel.
    #[command(flatten)]
    #[serde(flatten)]
    pub reference: GenotypeArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub ld: LdBlockArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub genes: GeneArgs,

    #[arg(
        value_parser = at_least(1),
        long,
        help_heading = "RSS Eigenspace",
        help = "Max rank for per-block rSVD (default: reference panel sample size n)"
    )]
    pub max_rank: Option<usize>,

    #[arg(
        long,
        value_parser = positive::<f64>(),
        help_heading = "RSS Eigenspace",
        help = "SVD regularization lambda (default: 0.1 / max_rank)"
    )]
    pub lambda: Option<f64>,

    #[arg(
        long,
        help_heading = "RSS Eigenspace",
        help = "LD eigen bases from `fqtl ld-svd`, used instead of an SVD per block",
        long_help = "LD eigen bases written by `fqtl ld-svd` ({output}.ld_svd.safetensors).\n\
                     They are used instead of computing each block's randomized SVD.\n\
                     They must be of the same reference individuals, LD blocks and --max-rank.\n\
                     A trait missing some of a block's z-scores gets its own SVD of its variants."
    )]
    pub ld_svd: Option<Box<str>>,

    #[arg(
        long,
        help_heading = "Z-score Adjustments",
        help = "Disable PVE adjustment on z-scores"
    )]
    pub no_pve_adjust: bool,

    #[arg(
        long,
        help_heading = "Z-score Adjustments",
        help = "Rescale each block's z-scores by its LDSC intercept when above 1 (off by default: a block's intercept also absorbs strong sparse signal)"
    )]
    pub ldsc_intercept: bool,

    #[command(flatten)]
    #[serde(flatten)]
    pub model: SusieModelArgs,

    #[arg(
        long,
        value_enum,
        default_value = "ibss",
        help_heading = "Algorithm",
        help = "Inference algorithm"
    )]
    pub algorithm: RssAlgorithm,

    #[arg(
        long,
        help_heading = "Algorithm",
        help = "Ridge-PRS route: predict phenotypes from z-scores, then fit SuSiE on them"
    )]
    pub prs: bool,

    #[arg(
        long,
        value_parser = positive::<f32>(),
        default_value_t = 0.1,
        help_heading = "Algorithm",
        help = "Ridge regularization λ for --prs: inv(D + λI)"
    )]
    pub ridge_lambda: f32,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 100,
        help_heading = "Algorithm",
        help = "Max IBSS sweeps"
    )]
    pub num_iterations: usize,

    #[arg(
        long,
        value_parser = non_negative::<f64>(),
        default_value_t = 1e-3,
        help_heading = "Algorithm",
        help = "ELBO convergence tolerance (ibss)"
    )]
    pub tol: f64,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 2000,
        help_heading = "MCMC",
        help = "Posterior samples to collect after warmup",
        long_help = "Number of posterior samples to collect after warmup.\n\
                     Total sweeps = warmup + num_mcmc_samples × thin."
    )]
    pub num_mcmc_samples: usize,

    #[arg(
        long,
        default_value_t = 1000,
        help_heading = "MCMC",
        help = "Warmup (burn-in) sweeps before collecting samples"
    )]
    pub warmup: usize,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 2,
        help_heading = "MCMC",
        help = "Thinning interval (collect every N-th sweep)"
    )]
    pub thin: usize,

    #[command(flatten)]
    #[serde(flatten)]
    pub rng: SeedArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub run: RunArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub shard: ShardArgs,
}

impl FitSusieRssArgs {
    /// The algorithm to run, after checking it against `--prs`.
    fn algorithm(&self) -> Result<RssAlgorithm> {
        if self.prs && self.algorithm == RssAlgorithm::Mcmc {
            bail!("--prs runs ibss, not mcmc");
        }
        Ok(self.algorithm)
    }

    fn input_params(&self) -> SumstatInputParams {
        SumstatInputParams {
            sumstat: self.sumstat.clone(),
            reference: (&self.reference).into(),
            ld_blocks: self.ld.to_params(self.rng.seed),
            max_rank: self.max_rank,
            pve_adjust: !self.no_pve_adjust,
            ld_svd: self.ld_svd.clone().filter(|_| self.takes_ld_svd()),
        }
    }

    /// Whether the fit takes an LD SVD: not --prs with a given prior variance.
    fn takes_ld_svd(&self) -> bool {
        !(self.prs && self.model.prior_var.is_some())
    }
}

/// Fit and write the outputs; returns the run summary for the parameters file.
pub fn run(args: &FitSusieRssArgs) -> Result<serde_json::Value> {
    args.run.init()?;
    let algo = args.algorithm()?;
    if args.ld_svd.is_some() && !args.takes_ld_svd() {
        log::warn!("--ld-svd is not used: --prs with --prior-var takes no LD SVD");
    }
    let num_jobs = args.run.num_jobs();
    let run = RssRunParams {
        num_components: args.model.num_components,
        lambda: args.lambda,
        ldsc_intercept: args.ldsc_intercept,
        prior_var: args.model.prior_var,
        seed: args.rng.seed,
        num_jobs,
    };
    info!(
        "Algorithm: {:?}{}, jobs: {}",
        algo,
        if args.prs { " (ridge PRS)" } else { "" },
        run.num_jobs
    );

    let mut input = read_sumstat_input(&args.input_params())?;
    let skipped = assign_traits_to_blocks(args, &mut input)?;

    match run.prior_var {
        Some(v) => info!("prior_var: {v}"),
        None => info!("prior_var: h²/L from each block's own LDSC h²"),
    }

    // a block's cost: its LD SVD, p², and each trait's fit, p × L (both × rank)
    let costs: Vec<f64> = input
        .blocks
        .iter()
        .map(|block| {
            let p = block.num_snps() as f64;
            let z = input.zscores.rows(block.snp_start, block.num_snps());
            let m = observed_traits(&z).len() as f64;
            p * (p + m * run.num_components as f64)
        })
        .collect();
    let blocks = args.shard.blocks(&costs);
    let results = match (algo, args.prs) {
        (RssAlgorithm::Mcmc, _) => fit_mcmc(args, &input, &blocks, &run)?,
        (_, true) => fit_prs(args, &input, &blocks, &run)?,
        (RssAlgorithm::Ibss, false) => fit_ibss(args, &input, &blocks, &run)?,
    };

    let out = args.shard.output(&args.run.output);
    let mut summary = write_sumstat_output(&input, &results, &run, &out)?;
    summary["skipped_traits"] = skipped_json(&input.trait_names, &skipped);
    Ok(summary)
}

type BlockResults = Vec<(usize, BlockFitResult)>;

/// With `--genes`, keep each trait's z-scores only in the LD block holding its
/// gene's TSS: elsewhere they become missing, so the trait is neither fitted
/// nor reported there. Returns the traits left out entirely.
fn assign_traits_to_blocks(
    args: &FitSusieRssArgs,
    input: &mut SumstatInput,
) -> Result<Vec<(usize, String)>> {
    if args.genes.genes.is_none() {
        return Ok(Vec::new());
    }
    let assigned = args.genes.assign(
        &input.blocks,
        &input.geno,
        &input.trait_names,
        args.reference.chromosome.as_deref(),
    )?;
    // everything else, variants outside every block included, is missing
    let z = &input.zscores;
    let mut kept = DMatrix::from_element(z.nrows(), z.ncols(), f32::NAN);
    for (block, traits) in input.blocks.iter().zip(&assigned.per_block) {
        let (start, m) = (block.snp_start, block.num_snps());
        for &k in traits {
            kept.view_mut((start, k), (m, 1))
                .copy_from(&z.view((start, k), (m, 1)));
        }
    }
    input.zscores = kept;
    Ok(assigned.skipped)
}

/// IBSS settings; each block sets the starting prior variance.
fn ibss_params(args: &FitSusieRssArgs, run: &RssRunParams) -> IbssParams {
    info!(
        "IBSS: L={}, num_iterations={}, tol={}",
        run.num_components, args.num_iterations, args.tol
    );
    IbssParams {
        num_components: run.num_components,
        max_iter: args.num_iterations,
        tol: args.tol,
        ..IbssParams::default()
    }
}

/// IBSS on the RSS likelihood.
fn fit_ibss(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    blocks: &[usize],
    run: &RssRunParams,
) -> Result<BlockResults> {
    let fitter = IbssRss {
        params: ibss_params(args, run),
    };
    run_blocks(input, blocks, &fitter, run)
}

/// MCMC (Gibbs sampling of SuSiE's model) on the RSS likelihood.
fn fit_mcmc(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    blocks: &[usize],
    run: &RssRunParams,
) -> Result<BlockResults> {
    info!(
        "MCMC: L={}, num_mcmc_samples={}, warmup={}, thin={}",
        run.num_components, args.num_mcmc_samples, args.warmup, args.thin,
    );

    let fitter = McmcSampler::new(McmcFitParams {
        num_components: run.num_components,
        num_samples: args.num_mcmc_samples,
        warmup: args.warmup,
        thin: args.thin,
    });

    run_blocks(input, blocks, &fitter, run)
}

/// Ridge-PRS route: predict phenotypes from z-scores, then fit SuSiE on them.
fn fit_prs(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    blocks: &[usize],
    run: &RssRunParams,
) -> Result<BlockResults> {
    let t = input.zscores.ncols();
    // a missing z-score counts as no association
    let z0 = input.zscores.map(|z| if z.is_nan() { 0.0 } else { z });
    let yhat = compute_all_polygenic_scores_ridge(
        &input.geno.genotypes,
        &z0,
        &input.blocks,
        args.ridge_lambda,
    )?;
    info!(
        "Ridge PRS: {} x {} (ridge_λ={})",
        yhat.nrows(),
        yhat.ncols(),
        args.ridge_lambda,
    );
    let params = ibss_params(args, run);
    // the predicted phenotypes are on the phenotype scale
    let rss = RssParams {
        prior_scale: 1.0,
        ..run.rss_params(input)
    };
    info!(
        "Fitting individual-level SuSiE for {} of {} blocks ({} jobs)",
        blocks.len(),
        input.blocks.len(),
        run.num_jobs,
    );

    let results = fit_blocks(
        &input.blocks,
        blocks,
        t,
        run.num_jobs,
        |block_idx, block| {
            // only the traits with z-scores in this block (all, without --genes)
            let traits = observed_traits(&input.zscores.rows(block.snp_start, block.num_snps()));
            let y = subset_columns(&yhat, traits.iter().copied())?;
            let x_block = block_genotypes(&input.geno, block);
            // on the phenotype scale: h²/L from this block's own LDSC h²
            // the h² only sets where IBSS starts: a failed SVD leaves the floor
            let prior_variance = match rss.prior_var {
                Some(v) => v,
                None => match input.cached_basis(block_idx).and_then(|basis| {
                    RssSvd::from_basis_or_genotypes(basis, &x_block, rss.max_rank, rss.lambda)
                }) {
                    Ok(svd) => {
                        // missing z-scores count as no association, as in the PRS
                        let z = z0
                            .rows(block.snp_start, block.num_snps())
                            .select_columns(&traits);
                        rss.start_prior_var(
                            &svd.ldsc(&svd.rotate(&z)),
                            z.nrows(),
                            run.num_components,
                        )
                    }
                    Err(e) => {
                        log::warn!(
                            "block {}: no LD SVD ({e:#}); prior starts at the floor",
                            block.block_idx
                        );
                        compute_block_prior_var(&[], run.num_components, 1.0)
                    }
                },
            };
            log::debug!("block {}: prior_var {prior_variance}", block.block_idx);
            let params = IbssParams {
                prior_variance: prior_variance.into(),
                // already on the phenotype scale
                scale_prior_variance: false,
                ..params.clone()
            };
            let fit = fit_block_ibss(&x_block, &y, &params)?;
            // back to every trait's column; the others stay zero
            let mut full = BlockFitResult::zeros(block.num_snps(), t, fit.avg_elbo);
            let variants: Vec<usize> = (0..block.num_snps()).collect();
            full.absorb(fit, &variants, &traits);
            Ok(full)
        },
    )?;

    input.report_top_hits(&results);

    Ok(results)
}
