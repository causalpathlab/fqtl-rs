//! `fit-susie-rss`: SuSiE fine-mapping from GWAS summary statistics and an LD
//! reference panel, fit by SGVB or MCMC on the RSS likelihood, or by the
//! ridge-PRS route (`--prs`: predict phenotypes from z-scores, then fit SuSiE on
//! them with CAVI or SGVB).

use anyhow::{bail, Context, Result};
use clap::{Args, ValueEnum};
use fqtl_rs::engine::candle_core::Device;
use log::info;
use nalgebra::DMatrix;
use std::borrow::Cow;

use fqtl_rs::linalg::dmatrix::subset_columns;
use fqtl_rs::summary_stats::rss::ObservedGroup;

use fqtl_rs::summary_stats::pipeline::{
    block_genotypes, estimate_adaptive_prior_vars, fit_blocks, fit_blocks_with, read_sumstat_input,
    report_top_hits, run_blocks, write_sumstat_output, RssRunParams, SumstatInput,
    SumstatInputParams,
};
use fqtl_rs::summary_stats::polygenic_score::compute_all_polygenic_scores_ridge;
use fqtl_rs::summary_stats::LdBlock;
use fqtl_rs::susie::{
    fit_block_cavi, fit_block_rss, fit_block_sgvb, median_prior_var, refine_high_pip_variants,
    BlockFitResult, McmcFitParams, McmcPriorType, McmcSampler, PerPriorFitResult, PriorType,
    RefinementInput, RefinementParams, SgvbFitParams,
};

use super::common::{
    num_iterations, skipped_json, DeviceArgs, GeneArgs, GenotypeArgs, LdBlockArgs, ModelArg,
    RunArgs, SeedArgs, SgvbArgs, SusieModelArgs,
};

/// Inference algorithm for `fit-susie-rss`.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RssAlgorithm {
    /// Stochastic-gradient variational Bayes
    Sgvb,
    /// Elliptical slice sampling (not with --prs)
    Mcmc,
    /// Coordinate ascent (IBSS); only with --prs
    Cavi,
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
        help_heading = "Algorithm",
        help = "Inference algorithm (default: sgvb; with --prs, cavi)"
    )]
    pub algorithm: Option<RssAlgorithm>,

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
        help_heading = "Algorithm",
        help = "Max iterations (default: 1000 per block and prior for sgvb, 100 for cavi)"
    )]
    pub num_iterations: Option<usize>,

    #[arg(
        long,
        default_value_t = 1e-3,
        help_heading = "Algorithm",
        help = "ELBO convergence tolerance (cavi)"
    )]
    pub tol: f64,

    #[command(flatten)]
    pub sgvb: SgvbArgs,

    #[arg(
        long,
        default_value_t = 0.0,
        help_heading = "SGVB",
        help = "Infinitesimal polygenic prior variance (0 = disabled)"
    )]
    pub sigma2_inf: f32,

    #[arg(
        long,
        help_heading = "SGVB",
        help = "Jointly refit high-PIP variants across blocks (sgvb without --prs)"
    )]
    pub refine: bool,

    #[arg(
        long,
        default_value_t = 3000,
        help_heading = "SGVB",
        help = "Max variants in the joint refinement"
    )]
    pub max_refine_variants: usize,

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
    pub device: DeviceArgs,

    #[command(flatten)]
    pub rng: SeedArgs,

    #[command(flatten)]
    pub run: RunArgs,
}

impl FitSusieRssArgs {
    /// The algorithm to run, after checking it against `--prs`, `--model` and `--prior`.
    fn algorithm(&self) -> Result<RssAlgorithm> {
        let algo = match (self.algorithm, self.prs) {
            (None, false) => RssAlgorithm::Sgvb,
            (None, true) => RssAlgorithm::Cavi,
            (Some(RssAlgorithm::Cavi), false) => bail!("--algorithm cavi needs --prs"),
            (Some(RssAlgorithm::Mcmc), true) => bail!("--prs runs cavi or sgvb, not mcmc"),
            (Some(a), _) => a,
        };
        let sgvb_rss = !self.prs && algo == RssAlgorithm::Sgvb;
        let needs = "--algorithm sgvb without --prs";
        self.model.check_sgvb_only(sgvb_rss, needs)?;
        if !sgvb_rss && self.sigma2_inf > 0.0 {
            bail!("--sigma2-inf needs {needs}");
        }
        if !sgvb_rss && self.refine {
            bail!("--refine needs {needs}");
        }
        if self.prs && self.model.model != ModelArg::Susie {
            bail!("--prs fits --model susie only");
        }
        Ok(algo)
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
    let (device, num_jobs) = args.device.resolve(&args.run, algo == RssAlgorithm::Sgvb)?;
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
        (_, true) => fit_prs(args, algo, &input, &run, &prior_vars, &device)?,
        _ => fit_sgvb(args, &input, &run, prior_vars, &device)?,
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
    let t = input.zscores.ncols();
    for (block, traits) in input.blocks.iter().zip(&assigned.per_block) {
        for k in (0..t).filter(|k| !traits.contains(k)) {
            input
                .zscores
                .view_mut((block.snp_start, k), (block.num_snps(), 1))
                .fill(f32::NAN);
        }
    }
    // variants outside every block belong to no trait
    let mut in_block = vec![false; input.zscores.nrows()];
    for b in &input.blocks {
        in_block[b.snp_start..b.snp_end].fill(true);
    }
    for (j, _) in in_block.iter().enumerate().filter(|(_, &b)| !b) {
        input.zscores.row_mut(j).fill(f32::NAN);
    }
    Ok(assigned.skipped)
}

/// SGVB on the RSS likelihood, one fit per block and prior variance.
fn fit_sgvb(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    run: &RssRunParams,
    prior_vars: Vec<f32>,
    device: &Device,
) -> Result<(BlockResults, serde_json::Value)> {
    let t = input.zscores.ncols();
    let fit_config = SgvbFitParams {
        sigma2_inf: args.sigma2_inf,
        ..args.sgvb.to_params(
            &args.model,
            prior_vars,
            num_iterations(args.num_iterations, true),
            input.zscores.nrows(),
            run.seed,
        )
    };
    info!(
        "Model: {:?}, prior: {:?}, L={}, prior_vars={:?}, σ²_inf={:.2e}",
        fit_config.model_type,
        fit_config.prior_type,
        fit_config.num_components,
        fit_config.prior_vars,
        fit_config.sigma2_inf,
    );

    let num_blocks = input.blocks.len();
    info!(
        "Fitting RSS SGVB models for {} blocks ({} jobs)",
        num_blocks, run.num_jobs
    );
    let rss_params = run.rss_params(input.max_rank);
    let num_priors = fit_config.num_prior_results();
    let zeros = |_: usize, block: &LdBlock, elbo: f32| {
        PerPriorFitResult::zeros(block.num_snps(), t, num_priors, elbo)
    };
    let sorted_results = fit_blocks_with(
        &input.blocks,
        run.num_jobs,
        zeros,
        |r| r.best_result().avg_elbo,
        |block_idx, block| {
            let x_block = block_genotypes(&input.geno, block);
            let z_block = input
                .zscores
                .rows(block.snp_start, block.num_snps())
                .clone_owned();
            let block_config = SgvbFitParams {
                seed: fit_config.seed.wrapping_add(block_idx as u64),
                ..fit_config.clone()
            };
            fit_block_rss(&x_block, &z_block, &block_config, &rss_params, device)
        },
    )?;

    // Total ELBO per prior across blocks (logged); each block keeps its own best prior.
    let mut global_elbos = vec![0.0f32; num_priors];
    for (_idx, per_prior) in &sorted_results {
        for (j, f) in per_prior.fits.iter().enumerate() {
            global_elbos[j] += f.elbo;
        }
    }
    if fit_config.prior_type == PriorType::Ash {
        info!("Ash prior ELBO (total): {:.1}", global_elbos[0]);
    } else {
        info!(
            "Prior grid ELBOs (total): {:?}",
            fit_config
                .prior_vars
                .iter()
                .zip(global_elbos.iter())
                .map(|(v, e)| format!("{:.3}:{:.1}", v, e))
                .collect::<Vec<_>>()
        );
    }
    let results: BlockResults = sorted_results
        .iter()
        .map(|(idx, d)| (*idx, d.best_result()))
        .collect();

    report_top_hits(
        &results,
        &input.blocks,
        &input.zscores,
        &input.geno,
        &input.trait_names,
    );

    let results = if args.refine {
        refine_high_pip_variants(
            results,
            &RefinementInput {
                blocks: &input.blocks,
                genotypes: &input.geno.genotypes,
                zscores: &input.zscores,
                snp_ids: &input.geno.snp_ids,
                num_traits: t,
            },
            &fit_config,
            &RefinementParams {
                max_variants: args.max_refine_variants,
                user_lambda: run.lambda,
                ldsc_intercept: run.ldsc_intercept,
            },
            device,
        )?
    } else {
        results
    };

    let extra_params = serde_json::json!({
        "command": "fit-susie-rss",
        "algorithm": "sgvb",
        "model": format!("{:?}", fit_config.model_type),
        "prior": format!("{:?}", fit_config.prior_type),
        "prior_vars": &fit_config.prior_vars,
        "num_mc_samples": fit_config.num_sgvb_samples,
        "learning_rate": fit_config.learning_rate,
        "num_iterations": fit_config.num_iterations,
        "batch_size": fit_config.batch_size,
        "elbo_window": fit_config.elbo_window,
        "sigma2_inf": fit_config.sigma2_inf,
        "refine": args.refine,
        "max_refine_variants": args.max_refine_variants,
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

    let prior_type = match args.model.model {
        ModelArg::SpikeSlab => McmcPriorType::SpikeSlab,
        _ => McmcPriorType::Susie,
    };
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
    algo: RssAlgorithm,
    input: &SumstatInput,
    run: &RssRunParams,
    prior_vars: &[f32],
    device: &Device,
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
        "Method: {:?}, L={}, prior_vars={:?}",
        algo, run.num_components, prior_vars,
    );
    info!(
        "Fitting individual-level SuSiE for {} blocks ({} jobs)",
        input.blocks.len(),
        run.num_jobs,
    );

    let sgvb = algo == RssAlgorithm::Sgvb;
    let num_iterations = num_iterations(args.num_iterations, sgvb);
    let sgvb_config = args.sgvb.to_params(
        &args.model,
        prior_vars.to_vec(),
        num_iterations,
        0,
        run.seed,
    );

    let results = fit_blocks(&input.blocks, t, run.num_jobs, |block_idx, block| {
        // only the traits with z-scores in this block (all, without --genes)
        let z_block = input.zscores.rows(block.snp_start, block.num_snps());
        let traits: Vec<usize> = (0..t)
            .filter(|&k| z_block.column(k).iter().any(|z| !z.is_nan()))
            .collect();
        let y = if traits.len() == t {
            Cow::Borrowed(&yhat)
        } else {
            Cow::Owned(subset_columns(&yhat, traits.iter().copied())?)
        };
        let x_block = block_genotypes(&input.geno, block);
        let fit = match algo {
            RssAlgorithm::Cavi => fit_block_cavi(
                &x_block,
                &y,
                run.num_components,
                num_iterations,
                args.tol,
                prior_vars,
            )?,
            _ => {
                let config = SgvbFitParams {
                    batch_size: args
                        .sgvb
                        .batch_size
                        .unwrap_or_else(|| fqtl_rs::linalg::default_block_size(block.num_snps())),
                    seed: run.seed.wrapping_add(block_idx as u64),
                    ..sgvb_config.clone()
                };
                fit_block_sgvb(&x_block, &y, None, &config, device)?
            }
        };
        if traits.len() == t {
            return Ok(fit);
        }
        // back to every trait's column; the others stay zero
        let group = ObservedGroup {
            rows: (0..block.num_snps()).collect(),
            cols: traits,
        };
        let mut full = BlockFitResult {
            pip: DMatrix::zeros(block.num_snps(), t),
            effect_mean: DMatrix::zeros(block.num_snps(), t),
            effect_std: DMatrix::zeros(block.num_snps(), t),
            avg_elbo: fit.avg_elbo,
        };
        group.scatter(&fit.pip, &mut full.pip);
        group.scatter(&fit.effect_mean, &mut full.effect_mean);
        group.scatter(&fit.effect_std, &mut full.effect_std);
        Ok(full)
    })?;

    report_top_hits(
        &results,
        &input.blocks,
        &input.zscores,
        &input.geno,
        &input.trait_names,
    );

    let extra_params = serde_json::json!({
        "command": "fit-susie-rss",
        "algorithm": format!("{:?}", algo).to_lowercase(),
        "prs": true,
        "ridge_lambda": args.ridge_lambda,
        "prior_vars": prior_vars,
    });
    Ok((results, extra_params))
}
