//! `fit-susie-rss`: SuSiE fine-mapping from GWAS summary statistics and an LD
//! reference panel, fit by SGVB or MCMC on the RSS likelihood, or by the
//! ridge-PRS route (`--prs`: predict phenotypes from z-scores, then fit SuSiE on
//! them with CAVI or SGVB).

use anyhow::{bail, ensure, Result};
use clap::{Args, ValueEnum};
use fqtl_rs::engine::candle_core::Device;
use log::info;
use nalgebra::DMatrix;
use rayon::prelude::*;

use fqtl_rs::summary_stats::pipeline::{
    block_genotypes, estimate_adaptive_prior_vars, fit_blocks, parse_prior_vars,
    read_sumstat_input, report_top_hits, run_blocks, write_sumstat_output, RssRunParams,
    SumstatInput, SumstatInputParams,
};
use fqtl_rs::summary_stats::polygenic_score::compute_all_polygenic_scores_ridge;
use fqtl_rs::summary_stats::LdBlock;
use fqtl_rs::susie::{
    fit_block_cavi, fit_block_rss, fit_block_sgvb, refine_high_pip_variants, BlockFitResult,
    McmcFitParams, McmcPriorType, McmcSampler, ModelType, PerPriorFitResult, PriorType,
    RefinementInput, RefinementParams, RssParams, SgvbFitParams,
};

use super::common::{
    DeviceArgs, GenotypeArgs, LdBlockArgs, ModelArg, PriorArg, RunArgs, SeedArgs, SgvbArgs,
    SusieModelArgs,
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
pub struct FitSusieRssArgs {
    #[arg(
        long,
        help_heading = "Input",
        help = "GWAS summary statistics file (.sumstats.bed.gz)",
        long_help = "BGZF-compressed summary statistics file in BED-like format.\n\
                     Required columns: chr, end (or pos), z (or zscore). Optional columns:\n\
                     start, snp_id, a1/ea, a2/nea, trait_idx, n, beta, se, pvalue.\n\
                     SNPs are matched to the reference panel by chr+position.\n\
                     Strand-ambiguous alleles (A/T, C/G) are automatically dropped."
    )]
    pub sumstat: Box<str>,

    /// LD reference panel.
    #[command(flatten)]
    pub reference: GenotypeArgs,

    #[command(flatten)]
    pub ld: LdBlockArgs,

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
        let not_sgvb_rss = self.prs || algo != RssAlgorithm::Sgvb;
        if not_sgvb_rss && self.model.model == ModelArg::Bisusie {
            bail!("--model bisusie needs --algorithm sgvb without --prs");
        }
        if not_sgvb_rss && self.model.prior == PriorArg::Ash {
            bail!("--prior ash needs --algorithm sgvb without --prs");
        }
        if self.prs && self.model.model != ModelArg::Susie {
            bail!("--prs fits --model susie only");
        }
        if self.prs && self.sigma2_inf > 0.0 {
            bail!("--sigma2-inf needs --algorithm sgvb without --prs");
        }
        if not_sgvb_rss && self.refine {
            bail!("--refine needs --algorithm sgvb without --prs");
        }
        Ok(algo)
    }

    /// Parallel block jobs: one per thread, or one at a time on a GPU.
    fn num_jobs(&self, algo: RssAlgorithm) -> usize {
        if self.run.jobs == 0 && algo == RssAlgorithm::Sgvb && self.device.is_gpu() {
            1
        } else {
            self.run.num_jobs()
        }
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

    fn sgvb_params(&self, prior_vars: Vec<f32>, num_variants: usize) -> SgvbFitParams {
        SgvbFitParams {
            model_type: self.model.model.into(),
            prior_type: self.model.prior.into(),
            num_components: self.model.num_components,
            num_sgvb_samples: self.sgvb.num_mc_samples,
            learning_rate: self.sgvb.learning_rate,
            num_iterations: self.num_iterations.unwrap_or(1000),
            batch_size: self
                .sgvb
                .batch_size
                .unwrap_or_else(|| fqtl_rs::linalg::default_block_size(num_variants)),
            prior_vars,
            elbo_window: self.sgvb.elbo_window,
            seed: self.rng.seed,
            sigma2_inf: self.sigma2_inf,
            prior_alpha: self.sgvb.prior_alpha,
        }
    }
}

pub fn run(args: &FitSusieRssArgs) -> Result<()> {
    args.run.init()?;
    info!("Starting fit-susie-rss");
    ensure!(
        args.reference.chromosome.is_some(),
        "fit-susie-rss needs --chromosome"
    );
    let algo = args.algorithm()?;
    let run = RssRunParams {
        num_components: args.model.num_components,
        lambda: args.lambda,
        ldsc_intercept: !args.no_ldsc_intercept,
        seed: args.rng.seed,
        num_jobs: args.num_jobs(algo),
    };
    info!(
        "Algorithm: {:?}{}, jobs: {}",
        algo,
        if args.prs { " (ridge PRS)" } else { "" },
        run.num_jobs
    );

    let input_params = args.input_params();
    let input = read_sumstat_input(&input_params)?;

    let mut prior_vars = parse_prior_vars(args.model.prior_var.as_deref().unwrap_or_default())?;
    if prior_vars.is_empty() {
        prior_vars = estimate_adaptive_prior_vars(&input, run.num_components, run.lambda);
    }

    let (results, extra_params) = match (algo, args.prs) {
        (RssAlgorithm::Mcmc, _) => fit_mcmc(args, &input, &run, &prior_vars)?,
        (_, true) => fit_prs(args, algo, &input, &run, &prior_vars)?,
        _ => fit_sgvb(args, &input, &run, prior_vars)?,
    };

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

/// SGVB on the RSS likelihood, one fit per block and prior variance.
fn fit_sgvb(
    args: &FitSusieRssArgs,
    input: &SumstatInput,
    run: &RssRunParams,
    prior_vars: Vec<f32>,
) -> Result<(BlockResults, serde_json::Value)> {
    let t = input.zscores.ncols();
    let device = args.device.to_device()?;
    let fit_config = args.sgvb_params(prior_vars, input.zscores.nrows());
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
    let rss_params = RssParams {
        max_rank: input.max_rank,
        lambda: run.lambda.unwrap_or(0.1 / input.max_rank as f64),
        ldsc_intercept: run.ldsc_intercept,
    };

    let fit_block_fn = |(block_idx, block): (usize, &LdBlock)| -> (usize, PerPriorFitResult) {
        let block_m = block.num_snps();
        let num_priors = fit_config.num_prior_results();
        let zeros = |elbo: f32| PerPriorFitResult {
            per_prior_elbos: vec![elbo; num_priors],
            per_prior_pips: vec![DMatrix::<f32>::zeros(block_m, t); num_priors],
            per_prior_effects: vec![DMatrix::<f32>::zeros(block_m, t); num_priors],
            per_prior_stds: vec![DMatrix::<f32>::zeros(block_m, t); num_priors],
        };
        if block_m < 10 {
            return (block_idx, zeros(0.0));
        }

        let x_block = block_genotypes(&input.geno, block);
        let z_block = input.zscores.rows(block.snp_start, block_m).clone_owned();

        let mut block_config = fit_config.clone();
        block_config.seed = fit_config.seed.wrapping_add(block_idx as u64);

        let result = fit_block_rss(&x_block, &z_block, &block_config, &rss_params, &device)
            .unwrap_or_else(|e| {
                log::warn!("Block {} failed: {}, using zeros", block_idx, e);
                zeros(f32::NEG_INFINITY)
            });

        info!(
            "Block {}/{}: {} SNPs, avg_elbo={:.2}",
            block_idx + 1,
            num_blocks,
            block_m,
            result.best_result().avg_elbo,
        );

        (block_idx, result)
    };

    let mut sorted_results: Vec<(usize, PerPriorFitResult)> = if run.num_jobs <= 1 {
        input.blocks.iter().enumerate().map(fit_block_fn).collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(run.num_jobs)
            .build()?;
        pool.install(|| {
            input
                .blocks
                .par_iter()
                .enumerate()
                .map(fit_block_fn)
                .collect()
        })
    };
    sorted_results.sort_by_key(|(idx, _)| *idx);

    // Total ELBO per prior across blocks (logged); each block keeps its own best prior.
    let num_priors = fit_config.num_prior_results();
    let mut global_elbos = vec![0.0f32; num_priors];
    for (_idx, per_prior) in &sorted_results {
        for (j, &e) in per_prior.per_prior_elbos.iter().enumerate() {
            global_elbos[j] += e;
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

    report_top_hits(&results, &input.blocks, &input.zscores, &input.geno, t);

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
            &device,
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
    // MCMC takes a single prior variance: the median of the grid.
    let mut sorted = prior_vars.to_vec();
    sorted.sort_by(f32::total_cmp);
    let prior_var = sorted[sorted.len() / 2];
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
) -> Result<(BlockResults, serde_json::Value)> {
    let t = input.zscores.ncols();
    let yhat = compute_all_polygenic_scores_ridge(
        &input.geno.genotypes,
        &input.zscores,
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

    // CAVI runs on the CPU; only SGVB uses --device.
    let device = match algo {
        RssAlgorithm::Cavi => Device::Cpu,
        _ => args.device.to_device()?,
    };
    let num_iterations = args.num_iterations.unwrap_or(match algo {
        RssAlgorithm::Cavi => 100,
        _ => 1000,
    });

    let results = fit_blocks(&input.blocks, t, run.num_jobs, |block_idx, block| {
        let x_block = block_genotypes(&input.geno, block);
        match algo {
            RssAlgorithm::Cavi => fit_block_cavi(
                &x_block,
                &yhat,
                run.num_components,
                num_iterations,
                args.tol,
                prior_vars,
            ),
            _ => {
                let mut config = args.sgvb_params(prior_vars.to_vec(), block.num_snps());
                config.model_type = ModelType::Susie;
                config.prior_type = PriorType::Single;
                config.num_iterations = num_iterations;
                config.seed = run.seed.wrapping_add(block_idx as u64);
                fit_block_sgvb(&x_block, &yhat, None, &config, &device)
            }
        }
    })?;

    report_top_hits(&results, &input.blocks, &input.zscores, &input.geno, t);

    let extra_params = serde_json::json!({
        "command": "fit-susie-rss",
        "algorithm": format!("{:?}", algo).to_lowercase(),
        "prs": true,
        "ridge_lambda": args.ridge_lambda,
        "prior_vars": prior_vars,
    });
    Ok((results, extra_params))
}
