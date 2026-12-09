//! `fit-susie`: SuSiE fine-mapping on individual-level genotypes and a phenotype,
//! one fit per LD block, by CAVI (IBSS) or SGVB. Covariates are regressed out of
//! the phenotype first; genotypes and the residual phenotype are standardized.

use anyhow::{bail, ensure, Result};
use clap::{Args, ValueEnum};
use fqtl_rs::engine::candle_core::Device;
use log::info;
use nalgebra::{DMatrix, DVector};
use rust_htslib::tpool::ThreadPool;

use fqtl_rs::io::results::{write_parameters, write_variant_results, VariantRow};
use fqtl_rs::summary_stats::pipeline::{
    block_genotypes, filter_individuals, fit_blocks, parse_prior_vars, read_genotypes,
    report_top_hits, select_ld_blocks, GenotypeInputParams,
};
use fqtl_rs::summary_stats::{compute_block_sumstats, compute_yty_diagonal};
use fqtl_rs::susie::{fit_block_cavi, fit_block_sgvb, SgvbFitParams};

use super::common::{
    DeviceArgs, GenotypeArgs, LdBlockArgs, ModelArg, PhenotypeArgs, PriorArg, RunArgs, SeedArgs,
    SgvbArgs, SusieModelArgs,
};

/// Inference algorithm for `fit-susie`.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SusieAlgorithm {
    /// Coordinate ascent (IBSS), the classical SuSiE fit
    Cavi,
    /// Stochastic-gradient variational Bayes
    Sgvb,
}

#[derive(Args, Debug, Clone)]
pub struct FitSusieArgs {
    #[command(flatten)]
    pub genotypes: GenotypeArgs,

    #[command(flatten)]
    pub phenotype: PhenotypeArgs,

    #[command(flatten)]
    pub ld: LdBlockArgs,

    #[command(flatten)]
    pub model: SusieModelArgs,

    #[arg(
        long,
        value_enum,
        default_value = "cavi",
        help_heading = "Algorithm",
        help = "Inference algorithm"
    )]
    pub algorithm: SusieAlgorithm,

    #[arg(
        long,
        help_heading = "Algorithm",
        help = "Max iterations (default: 100 for cavi, 1000 per prior for sgvb)"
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

    #[command(flatten)]
    pub device: DeviceArgs,

    #[command(flatten)]
    pub rng: SeedArgs,

    #[command(flatten)]
    pub run: RunArgs,
}

pub fn run(args: &FitSusieArgs) -> Result<()> {
    args.run.init()?;
    info!("Starting fit-susie");
    ensure!(
        args.genotypes.chromosome.is_some(),
        "fit-susie needs --chromosome (LD blocks are estimated within one chromosome)"
    );
    let cavi = args.algorithm == SusieAlgorithm::Cavi;
    if cavi && args.model.model != ModelArg::Susie {
        bail!("--algorithm cavi fits --model susie only");
    }
    if cavi && args.model.prior != PriorArg::Single {
        bail!("--prior ash needs --algorithm sgvb");
    }

    // ── data ────────────────────────────────────────────────────────────
    let mut geno = read_genotypes(&GenotypeInputParams::from(&args.genotypes))?;
    let pheno = args.phenotype.read(&geno)?;
    filter_individuals(&mut geno, &pheno.keep);
    let n = geno.num_individuals();
    ensure!(n > 2, "fit-susie: only {n} individuals with complete data");
    info!(
        "fit-susie: {} individuals, {} variants, {} covariates",
        n,
        geno.num_snps(),
        pheno.w.ncols()
    );
    let y = residual_phenotype(&pheno.y, &pheno.w)?;
    let blocks = select_ld_blocks(&geno, &args.ld.to_params(args.rng.seed))?;
    info!("Using {} LD blocks", blocks.len());

    // ── fit ─────────────────────────────────────────────────────────────
    let mut prior_vars = parse_prior_vars(args.model.prior_var.as_deref().unwrap_or_default())?;
    if prior_vars.is_empty() && !cavi {
        prior_vars = SgvbFitParams::default().prior_vars;
    }
    let num_iterations = args.num_iterations.unwrap_or(if cavi { 100 } else { 1000 });
    let num_jobs = if args.run.jobs == 0 && !cavi && args.device.is_gpu() {
        1
    } else {
        args.run.num_jobs()
    };
    // CAVI runs on the CPU; only SGVB uses --device.
    let device = if cavi {
        Device::Cpu
    } else {
        args.device.to_device()?
    };
    info!(
        "Algorithm: {:?}, L={}, prior_vars={:?}, jobs: {}",
        args.algorithm, args.model.num_components, prior_vars, num_jobs
    );

    let results = fit_blocks(&blocks, 1, num_jobs, |block_idx, block| {
        let x_block = block_genotypes(&geno, block);
        if cavi {
            fit_block_cavi(
                &x_block,
                &y,
                args.model.num_components,
                num_iterations,
                args.tol,
                &prior_vars,
            )
        } else {
            let config = SgvbFitParams {
                model_type: args.model.model.into(),
                prior_type: args.model.prior.into(),
                num_components: args.model.num_components,
                num_sgvb_samples: args.sgvb.num_mc_samples,
                learning_rate: args.sgvb.learning_rate,
                num_iterations,
                batch_size: args
                    .sgvb
                    .batch_size
                    .unwrap_or_else(|| fqtl_rs::linalg::default_block_size(block.num_snps())),
                prior_vars: prior_vars.clone(),
                elbo_window: args.sgvb.elbo_window,
                seed: args.rng.seed.wrapping_add(block_idx as u64),
                sigma2_inf: 0.0,
                prior_alpha: args.sgvb.prior_alpha,
            };
            fit_block_sgvb(&x_block, &y, None, &config, &device)
        }
    })?;

    // ── output ──────────────────────────────────────────────────────────
    let yty = compute_yty_diagonal(&y);
    let mut z_marginal = DMatrix::<f32>::zeros(geno.num_snps(), 1);
    for block in &blocks {
        let x_block = block_genotypes(&geno, block);
        for rec in compute_block_sumstats(&x_block, &y, &yty, block.snp_start) {
            z_marginal[(rec.snp_idx, 0)] = rec.z;
        }
    }
    report_top_hits(&results, &blocks, &z_marginal, &geno, 1);

    let rows: Vec<VariantRow> = results
        .iter()
        .flat_map(|(block_idx, res)| {
            let block = &blocks[*block_idx];
            let z_marginal = &z_marginal;
            (0..block.num_snps()).map(move |j| {
                let snp_idx = block.snp_start + j;
                VariantRow {
                    snp_idx,
                    labels: vec![],
                    pip: res.pip[(j, 0)],
                    effect_mean: res.effect_mean[(j, 0)],
                    effect_std: res.effect_std[(j, 0)],
                    z_marginal: z_marginal[(snp_idx, 0)],
                }
            })
        })
        .collect();
    let out = &args.run.output;
    let tpool = ThreadPool::new(rayon::current_num_threads().max(1) as u32)?;
    write_variant_results(&format!("{out}.results.bed.gz"), &[], &rows, &geno, &tpool)?;
    write_parameters(
        &format!("{out}.parameters.json"),
        &serde_json::json!({
            "command": "fit-susie",
            "algorithm": format!("{:?}", args.algorithm).to_lowercase(),
            "model": format!("{:?}", args.model.model),
            "prior": format!("{:?}", args.model.prior),
            "num_components": args.model.num_components,
            "prior_vars": prior_vars,
            "num_iterations": num_iterations,
            "num_individuals": n,
            "num_snps": geno.num_snps(),
            "num_covariates": pheno.w.ncols(),
            "num_blocks": blocks.len(),
            "seed": args.rng.seed,
        }),
    )?;
    info!("fit-susie completed successfully");
    Ok(())
}

/// Residual of `y` after least squares on an intercept and the covariates `w`,
/// scaled to unit variance; shape (n, 1).
fn residual_phenotype(y: &[f64], w: &DMatrix<f64>) -> Result<DMatrix<f32>> {
    let n = y.len();
    let design = DMatrix::from_fn(
        n,
        w.ncols() + 1,
        |i, j| if j == 0 { 1.0 } else { w[(i, j - 1)] },
    );
    let yv = DVector::from_column_slice(y);
    let coef = design
        .clone()
        .svd(true, true)
        .solve(&yv, 1e-10)
        .map_err(|e| anyhow::anyhow!("regressing out covariates: {e}"))?;
    let resid = yv - design * coef;
    let sd = (resid.norm_squared() / n as f64).sqrt();
    ensure!(
        sd > 0.0,
        "phenotype has no variance left after regressing out covariates"
    );
    Ok(DMatrix::from_fn(n, 1, |i, _| (resid[i] / sd) as f32))
}
