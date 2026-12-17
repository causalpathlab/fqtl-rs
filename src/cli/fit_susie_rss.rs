//! `fit-susie-rss`: SuSiE fine-mapping from GWAS summary statistics and an LD
//! reference panel, fit by IBSS or MCMC on the RSS likelihood.

use anyhow::{ensure, Result};
use clap::{Args, ValueEnum};
use log::info;
use nalgebra::DMatrix;
use serde::Serialize;

use fqtl_rs::finemap::result::{observed_traits, BlockFitResult};
use fqtl_rs::summary_stats::input::{read_sumstat_input, SumstatInput, SumstatInputParams};
use fqtl_rs::susie::ibss::IbssParams;
use fqtl_rs::susie::rss::{run_blocks, write_sumstat_output, IbssRss, RssRunParams};
use fqtl_rs::susie::{McmcFitParams, McmcSampler};

use super::common::{
    at_least, non_negative, positive, skipped_json, GeneArgs, GenotypeArgs, LdBlockArgs, RunArgs,
    SeedArgs, ShardArgs, SusieModelArgs,
};

/// Inference algorithm for `fit-susie-rss`.
#[derive(ValueEnum, Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RssAlgorithm {
    /// Coordinate ascent (IBSS), as susieR's susie_rss
    Ibss,
    /// Gibbs sampling of SuSiE's model, each effect on one variant or off,
    /// with the share of effects off sampled too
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
                     Its header line, starting with #, names the columns, tab-separated; without one they\n\
                     must be the 12 that fqtl sim writes. Lines starting with ## are comments.\n\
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
    pub ld_svd_rank: Option<usize>,

    #[arg(
        long,
        value_parser = positive::<f64>(),
        help_heading = "RSS Eigenspace",
        help = "SVD regularization lambda (default: 0.1 / the --ld-svd-rank)"
    )]
    pub ld_lambda: Option<f64>,

    #[arg(
        long,
        help_heading = "RSS Eigenspace",
        help = "LD eigen bases from `fqtl ld-svd`, used instead of an SVD per block",
        long_help = "LD eigen bases written by `fqtl ld-svd` ({output}.ld_svd.safetensors).\n\
                     They are used instead of computing each block's randomized SVD.\n\
                     They must be of the same reference individuals, LD blocks and --ld-svd-rank.\n\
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
    fn input_params(&self) -> SumstatInputParams {
        SumstatInputParams {
            sumstat: self.sumstat.clone(),
            reference: (&self.reference).into(),
            ld_blocks: self.ld.to_params(self.rng.seed),
            max_rank: self.ld_svd_rank,
            pve_adjust: !self.no_pve_adjust,
            ld_svd: self.ld_svd.clone(),
        }
    }
}

/// Fit and write the outputs; returns the run summary for the parameters file.
pub fn run(args: &FitSusieRssArgs) -> Result<serde_json::Value> {
    args.run.init()?;
    let num_jobs = args.run.num_threads();
    let run = RssRunParams {
        num_components: args.model.num_components,
        lambda: args.ld_lambda,
        ldsc_intercept: args.ldsc_intercept,
        prior_var: args.model.prior_var,
        seed: args.rng.seed,
        num_jobs,
    };
    info!("Algorithm: {:?}, threads: {}", args.algorithm, run.num_jobs);

    let mut input = read_sumstat_input(&args.input_params())?;
    let skipped = assign_traits_to_blocks(args, &mut input)?;

    match run.prior_var {
        Some(v) => info!("prior_var: {v}"),
        None => info!("prior_var: h²/L from each block's own LDSC h²"),
    }

    // the number of traits with a z-score in each block
    let num_traits: Vec<usize> = (input.blocks.iter())
        .map(|b| observed_traits(&input.zscores.rows(b.snp_start, b.num_snps())).len())
        .collect();
    ensure!(
        num_traits.iter().any(|&m| m > 0),
        "fit-susie-rss: no trait has a z-score in an LD block it would be fitted in"
    );
    // a block's cost: its LD SVD, p², and each trait's fit, p × L (both × rank)
    let costs: Vec<f64> = (input.blocks.iter().zip(&num_traits))
        .map(|(block, &m)| {
            let p = block.num_snps() as f64;
            p * (p + (m * run.num_components) as f64)
        })
        .collect();
    let blocks = args.shard.blocks(&costs);
    let results = match args.algorithm {
        RssAlgorithm::Mcmc => fit_mcmc(args, &input, &blocks, &run)?,
        RssAlgorithm::Ibss => fit_ibss(args, &input, &blocks, &run)?,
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
        vec![],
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

/// IBSS on the RSS likelihood; each block sets the starting prior variance.
fn fit_ibss(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    blocks: &[usize],
    run: &RssRunParams,
) -> Result<BlockResults> {
    info!(
        "IBSS: L={}, num_iterations={}, tol={}",
        run.num_components, args.num_iterations, args.tol
    );
    let fitter = IbssRss {
        params: IbssParams {
            num_components: run.num_components,
            max_iter: args.num_iterations,
            tol: args.tol,
            ..IbssParams::default()
        },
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
