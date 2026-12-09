//! `fit-susie-rss`: SuSiE fine-mapping from GWAS summary statistics and an LD
//! reference panel, fit by CAVI or MCMC on the RSS likelihood, or by the
//! ridge-PRS route (`--prs`: predict phenotypes from z-scores, then fit SuSiE on
//! them with CAVI).

use anyhow::{bail, Context, Result};
use clap::{Args, ValueEnum};
use log::info;
use nalgebra::DMatrix;

use fqtl_rs::linalg::dmatrix::subset_columns;

use fqtl_rs::summary_stats::pipeline::{
    block_genotypes, estimate_adaptive_prior_vars, fit_blocks, observed_traits, read_sumstat_input,
    run_blocks, write_sumstat_output, RssRunParams, SumstatInput, SumstatInputParams,
};
use fqtl_rs::summary_stats::polygenic_score::compute_all_polygenic_scores_ridge;
use fqtl_rs::susie::cavi::{CaviResponse, CaviSusieParams};
use fqtl_rs::susie::{
    fit_block_cavi, median_prior_var, BlockFitResult, CaviRss, McmcFitParams, McmcPriorType,
    McmcSampler,
};

use super::common::{
    skipped_json, GeneArgs, GenotypeArgs, LdBlockArgs, RunArgs, SeedArgs, SusieModelArgs,
};

/// Inference algorithm for `fit-susie-rss`.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RssAlgorithm {
    /// Coordinate ascent (IBSS), as susieR's susie_rss
    Cavi,
    /// Elliptical slice sampling (not with --prs)
    Mcmc,
}

#[derive(Args, Debug, Clone)]
#[command(mut_arg("chromosome", |a| a.required(true)))]
pub struct FitSusieRssArgs {
    #[arg(
        long,
        help_heading = "Input",
        help = "GWAS summary statistics file (.sumstats.bed.gz)",
        long_help = "BGZF-compressed summary statistics file in BED-like format.\n\
                     Required columns: chr, end (or pos), z (or zscore). Optional columns:\n\
                     start, snp_id, a1/ea, a2/nea, trait_idx (or trait), n, beta, se, pvalue.\n\
                     The trait column holds column indices (0, 1, ...) or trait names, such as\n\
                     gene ids for --genes. SNPs are matched to the reference panel by\n\
                     chr+position; a SNP without a z-score for a trait is left out of that\n\
                     trait's fit. Strand-ambiguous alleles (A/T, C/G) are automatically dropped."
    )]
    pub sumstat: Box<str>,

    /// LD reference panel.
    #[command(flatten)]
    pub reference: GenotypeArgs,

    #[command(flatten)]
    pub ld: LdBlockArgs,

    #[command(flatten)]
    pub genes: GeneArgs,

    #[arg(
        long,
        help_heading = "RSS Eigenspace",
        help = "Max rank for per-block rSVD (default: reference panel sample size n)"
    )]
    pub max_rank: Option<usize>,

    #[arg(
        long,
        help_heading = "RSS Eigenspace",
        help = "SVD regularization lambda (default: 0.1 / max_rank)"
    )]
    pub lambda: Option<f64>,

    #[arg(
        long,
        help_heading = "Z-score Adjustments",
        help = "Disable PVE adjustment on z-scores"
    )]
    pub no_pve_adjust: bool,

    #[arg(
        long,
        help_heading = "Z-score Adjustments",
        help = "Disable per-block LDSC intercept correction on z-scores"
    )]
    pub no_ldsc_intercept: bool,

    #[command(flatten)]
    pub model: SusieModelArgs,

    #[arg(
        long,
        value_enum,
        default_value = "cavi",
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
        default_value_t = 0.1,
        help_heading = "Algorithm",
        help = "Ridge regularization λ for --prs: inv(D + λI)"
    )]
    pub ridge_lambda: f32,

    #[arg(
        long,
        default_value_t = 100,
        help_heading = "Algorithm",
        help = "Max CAVI (IBSS) sweeps"
    )]
    pub num_iterations: usize,

    #[arg(
        long,
        default_value_t = 1e-3,
        help_heading = "Algorithm",
        help = "ELBO convergence tolerance (cavi)"
    )]
    pub tol: f64,

    #[arg(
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
        long,
        default_value_t = 2,
        help_heading = "MCMC",
        help = "Thinning interval (collect every N-th sweep)"
    )]
    pub thin: usize,

    #[arg(
        long,
        default_value_t = 1.0,
        help_heading = "MCMC",
        help = "Prior variance on inclusion logits (sets the ESS step size)"
    )]
    pub logit_var: f32,

    #[arg(
        long,
        help_heading = "MCMC",
        help = "Sample the effect-size prior variance (inverse-gamma Gibbs step)",
        long_help = "Sample the effect-size prior variance with a conjugate inverse-gamma\n\
                     Gibbs step, prior InvGamma(0.01, 0.01). Otherwise it stays fixed."
    )]
    pub estimate_prior_var: bool,

    #[command(flatten)]
    pub rng: SeedArgs,

    #[command(flatten)]
    pub run: RunArgs,
}

impl FitSusieRssArgs {
    /// The algorithm to run, after checking it against `--prs`.
    fn algorithm(&self) -> Result<RssAlgorithm> {
        if self.prs && self.algorithm == RssAlgorithm::Mcmc {
            bail!("--prs runs cavi, not mcmc");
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
        }
    }
}

pub fn run(args: &FitSusieRssArgs) -> Result<()> {
    args.run.init()?;
    info!("Starting fit-susie-rss");
    let algo = args.algorithm()?;
    let num_jobs = args.run.num_jobs();
    let run = RssRunParams {
        num_components: args.model.num_components,
        lambda: args.lambda,
        ldsc_intercept: !args.no_ldsc_intercept,
        seed: args.rng.seed,
        num_jobs,
    };
    info!(
        "Algorithm: {:?}{}, jobs: {}",
        algo,
        if args.prs { " (ridge PRS)" } else { "" },
        run.num_jobs
    );

    let input_params = args.input_params();
    let mut input = read_sumstat_input(&input_params)?;
    let skipped = assign_traits_to_blocks(args, &mut input)?;

    let mut prior_vars = args.model.prior_vars()?;
    if prior_vars.is_empty() {
        prior_vars = estimate_adaptive_prior_vars(&input, run.num_components, run.lambda);
    }

    let (results, mut extra_params) = match (algo, args.prs) {
        (RssAlgorithm::Mcmc, _) => fit_mcmc(args, &input, &run, &prior_vars)?,
        (_, true) => fit_prs(args, &input, &run, &prior_vars)?,
        (RssAlgorithm::Cavi, false) => fit_cavi(args, &input, &run, &prior_vars)?,
    };
    extra_params["skipped_traits"] = skipped_json(&input.trait_names, &skipped);

    write_sumstat_output(
        &input,
        &results,
        &input_params,
        &run,
        &args.run.output,
        extra_params,
    )?;
    info!("fit-susie-rss completed successfully");
    Ok(())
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

/// CAVI on the RSS likelihood, at the median of the prior variance grid.
fn fit_cavi(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    run: &RssRunParams,
    prior_vars: &[f32],
) -> Result<(BlockResults, serde_json::Value)> {
    let prior_var = median_prior_var(prior_vars).context("empty prior variance grid")?;
    info!(
        "CAVI: L={}, prior_var={:.4}, num_iterations={}, tol={}",
        run.num_components, prior_var, args.num_iterations, args.tol
    );
    let fitter = CaviRss {
        params: CaviSusieParams {
            num_components: run.num_components,
            max_iter: args.num_iterations,
            tol: args.tol,
            prior_variance: prior_var as f64,
            response: CaviResponse::Rss,
            prior_weights: None,
        },
    };
    let results = run_blocks(input, &fitter, run)?;
    let extra_params = serde_json::json!({
        "command": "fit-susie-rss",
        "algorithm": "cavi",
        "prior_var": prior_var,
        "num_iterations": args.num_iterations,
        "tol": args.tol,
    });
    Ok((results, extra_params))
}

/// MCMC (elliptical slice sampling) on the RSS likelihood.
fn fit_mcmc(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    run: &RssRunParams,
    prior_vars: &[f32],
) -> Result<(BlockResults, serde_json::Value)> {
    let prior_var = median_prior_var(prior_vars).context("empty prior variance grid")?;
    info!("MCMC prior_var: {:.4}", prior_var);

    let prior_type = McmcPriorType::Susie;
    info!(
        "MCMC prior: {:?}, L={}, logit_var={}, num_mcmc_samples={}, warmup={}, thin={}",
        prior_type,
        run.num_components,
        args.logit_var,
        args.num_mcmc_samples,
        args.warmup,
        args.thin,
    );

    let fitter = McmcSampler::new(McmcFitParams {
        prior_type,
        num_components: run.num_components,
        prior_var,
        logit_var: args.logit_var,
        num_samples: args.num_mcmc_samples,
        warmup: args.warmup,
        thin: args.thin,
        estimate_effect_var: args.estimate_prior_var,
    });

    let results = run_blocks(input, &fitter, run)?;

    let extra_params = serde_json::json!({
        "command": "fit-susie-rss",
        "algorithm": "mcmc",
        "model": format!("{:?}", prior_type),
        "prior_var": prior_var,
        "logit_var": args.logit_var,
        "num_mcmc_samples": args.num_mcmc_samples,
        "warmup": args.warmup,
        "thin": args.thin,
        "estimate_prior_var": args.estimate_prior_var,
    });
    Ok((results, extra_params))
}

/// Ridge-PRS route: predict phenotypes from z-scores, then fit SuSiE on them.
fn fit_prs(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    run: &RssRunParams,
    prior_vars: &[f32],
) -> Result<(BlockResults, serde_json::Value)> {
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
    info!(
        "CAVI: L={}, prior_vars={:?}",
        run.num_components, prior_vars,
    );
    info!(
        "Fitting individual-level SuSiE for {} blocks ({} jobs)",
        input.blocks.len(),
        run.num_jobs,
    );

    let results = fit_blocks(&input.blocks, t, run.num_jobs, |_, block| {
        // only the traits with z-scores in this block (all, without --genes)
        let traits = observed_traits(&input.zscores.rows(block.snp_start, block.num_snps()));
        let y = subset_columns(&yhat, traits.iter().copied())?;
        let x_block = block_genotypes(&input.geno, block);
        let mut fit = fit_block_cavi(
            &x_block,
            &y,
            run.num_components,
            args.num_iterations,
            args.tol,
            prior_vars,
        )?;
        // back to every trait's column; the others stay zero
        let mut full = BlockFitResult::zeros(block.num_snps(), t, fit.avg_elbo);
        for (c, &k) in traits.iter().enumerate() {
            full.pip.set_column(k, &fit.pip.column(c));
            full.posterior_mean
                .set_column(k, &fit.posterior_mean.column(c));
            full.posterior_se.set_column(k, &fit.posterior_se.column(c));
            full.credible_sets[k] = std::mem::take(&mut fit.credible_sets[c]);
        }
        Ok(full)
    })?;

    input.report_top_hits(&results);

    let extra_params = serde_json::json!({
        "command": "fit-susie-rss",
        "algorithm": "cavi",
        "prs": true,
        "ridge_lambda": args.ridge_lambda,
        "prior_vars": prior_vars,
    });
    Ok((results, extra_params))
}
