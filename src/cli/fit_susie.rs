//! `fit-susie`: SuSiE fine-mapping on individual-level genotypes and a phenotype,
//! one fit per LD block, by CAVI (IBSS) or SGVB. Covariates are regressed out of
//! the phenotype first; genotypes and the residual phenotype are standardized.

use anyhow::{bail, ensure, Result};
use clap::{Args, ValueEnum};
use log::{info, warn};
use nalgebra::{DMatrix, DVector};
use rust_htslib::tpool::ThreadPool;

use fqtl_rs::io::results::{write_parameters, write_variant_results, VariantRow};
use fqtl_rs::linalg::dmatrix::subset_columns;
use fqtl_rs::linalg::traits::MatOps;
use fqtl_rs::stats::{is_degenerate, mean_sd, standardize};
use fqtl_rs::summary_stats::pipeline::{
    block_genotypes, filter_individuals, fit_blocks_with, read_genotypes, select_ld_blocks,
    BlockFitResult, GenotypeInputParams,
};
use fqtl_rs::summary_stats::LdBlock;
use fqtl_rs::summary_stats::{compute_block_sumstats, compute_yty_diagonal};
use fqtl_rs::susie::{fit_block_cavi, fit_block_sgvb, SgvbFitParams};

use super::common::{
    log_top_hits, num_iterations, skipped_json, DeviceArgs, GeneArgs, GenotypeArgs, LdBlockArgs,
    ModelArg, PhenotypeArgs, RunArgs, SeedArgs, SgvbArgs, SusieModelArgs,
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
#[command(mut_arg("chromosome", |a| a.required(true)))]
pub struct FitSusieArgs {
    #[command(flatten)]
    pub genotypes: GenotypeArgs,

    #[command(flatten)]
    pub phenotype: PhenotypeArgs,

    #[command(flatten)]
    pub ld: LdBlockArgs,

    #[command(flatten)]
    pub genes: GeneArgs,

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

/// One block's fit of the traits assigned to it.
struct BlockTraits {
    /// Trait indices; the result columns follow this order.
    traits: Vec<usize>,
    /// Marginal z-scores, shape (block variants, traits).
    z: DMatrix<f32>,
    fit: BlockFitResult,
}

pub fn run(args: &FitSusieArgs) -> Result<()> {
    args.run.init()?;
    info!("Starting fit-susie");
    let cavi = args.algorithm == SusieAlgorithm::Cavi;
    args.model.check_sgvb_only(!cavi, "--algorithm sgvb")?;
    if cavi && args.model.model != ModelArg::Susie {
        bail!("--algorithm cavi fits --model susie only");
    }

    // ── data ────────────────────────────────────────────────────────────
    let mut geno = read_genotypes(&GenotypeInputParams::from(&args.genotypes))?;
    let pheno = args.phenotype.read(&geno)?;
    filter_individuals(&mut geno, &pheno.keep);
    let n = geno.num_individuals();
    ensure!(n > 2, "fit-susie: only {n} individuals with complete data");
    info!(
        "fit-susie: {} individuals, {} variants, {} traits, {} covariates",
        n,
        geno.num_snps(),
        pheno.names.len(),
        pheno.w.ncols()
    );
    let names = &pheno.names;
    let (y, mut skipped) = residual_phenotypes(&pheno.y, &pheno.w);
    for (t, why) in &skipped {
        warn!("trait {}: {why}; not fitted", names[*t]);
    }
    let blocks = select_ld_blocks(&geno, &args.ld.to_params(args.rng.seed))?;
    info!("Using {} LD blocks", blocks.len());
    let mut assigned =
        args.genes
            .assign(&blocks, &geno, names, args.genotypes.chromosome.as_deref())?;
    // traits whose phenotype could not be used stay out of every block
    for traits in &mut assigned.per_block {
        traits.retain(|t| !skipped.iter().any(|(s, _)| s == t));
    }
    for (t, why) in assigned.skipped {
        if !skipped.iter().any(|(s, _)| *s == t) {
            skipped.push((t, why));
        }
    }
    let per_block = &assigned.per_block;

    // ── fit ─────────────────────────────────────────────────────────────
    let mut prior_vars = args.model.prior_vars()?;
    if prior_vars.is_empty() && !cavi {
        prior_vars = SgvbFitParams::default().prior_vars;
    }
    let num_iterations = num_iterations(args.num_iterations, !cavi);
    let (device, num_jobs) = args.device.resolve(&args.run, !cavi)?;
    info!(
        "Algorithm: {:?}, L={}, prior_vars={:?}, jobs: {}",
        args.algorithm, args.model.num_components, prior_vars, num_jobs
    );

    // Marginal z-scores of a block's traits (variants × traits), from its
    // standardized genotypes.
    let block_z = |x_block: &DMatrix<f32>, traits: &[usize]| {
        let mut z = DMatrix::<f32>::zeros(x_block.ncols(), traits.len());
        for (c, &t) in traits.iter().enumerate() {
            z.set_column(c, &marginal_z(x_block, &y.column(t).into_owned()));
        }
        z
    };
    let sgvb_config = args.sgvb.to_params(
        &args.model,
        prior_vars.clone(),
        num_iterations,
        0,
        args.rng.seed,
    );
    // a skipped (under 10 variants) or failed block: zero results, but its
    // marginal z-scores are still reported
    let zeros = |block_idx: usize, block: &LdBlock, avg_elbo: f32| {
        let traits = &per_block[block_idx];
        let k = traits.len();
        let z = if k == 0 {
            DMatrix::zeros(block.num_snps(), 0)
        } else {
            block_z(&block_genotypes(&geno, block), traits)
        };
        BlockTraits {
            traits: traits.clone(),
            z,
            fit: BlockFitResult {
                pip: DMatrix::zeros(block.num_snps(), k),
                effect_mean: DMatrix::zeros(block.num_snps(), k),
                effect_std: DMatrix::zeros(block.num_snps(), k),
                avg_elbo,
            },
        }
    };

    let results = fit_blocks_with(
        &blocks,
        num_jobs,
        zeros,
        |r| r.fit.avg_elbo,
        |block_idx, block| {
            let traits = &per_block[block_idx];
            if traits.is_empty() {
                return Ok(zeros(block_idx, block, 0.0));
            }
            let x_block = block_genotypes(&geno, block);
            let z = block_z(&x_block, traits);
            let y_block = subset_columns(&y, traits.iter().copied())?;
            let fit = if cavi {
                fit_block_cavi(
                    &x_block,
                    &y_block,
                    args.model.num_components,
                    num_iterations,
                    args.tol,
                    &prior_vars,
                )?
            } else {
                let config = SgvbFitParams {
                    batch_size: args
                        .sgvb
                        .batch_size
                        .unwrap_or_else(|| fqtl_rs::linalg::default_block_size(block.num_snps())),
                    seed: args.rng.seed.wrapping_add(block_idx as u64),
                    ..sgvb_config.clone()
                };
                fit_block_sgvb(&x_block, &y_block, None, &config, &device)?
            };
            Ok(BlockTraits {
                traits: traits.clone(),
                z,
                fit,
            })
        },
    )?;

    // ── output ──────────────────────────────────────────────────────────
    let mut rows: Vec<VariantRow> = Vec::new();
    for (block_idx, res) in &results {
        let block = &blocks[*block_idx];
        let trait_names: Vec<&str> = res.traits.iter().map(|&t| names[t].as_ref()).collect();
        log_top_hits(block, &trait_names, &res.fit.pip, &geno);
        // by position, then trait, so the file stays sorted for tabix
        for j in 0..block.num_snps() {
            for (c, &t) in res.traits.iter().enumerate() {
                rows.push(VariantRow {
                    snp_idx: block.snp_start + j,
                    labels: vec![names[t].clone()],
                    pip: res.fit.pip[(j, c)],
                    effect_mean: res.fit.effect_mean[(j, c)],
                    effect_std: res.fit.effect_std[(j, c)],
                    z_marginal: res.z[(j, c)],
                });
            }
        }
    }
    let out = &args.run.output;
    let tpool = ThreadPool::new(rayon::current_num_threads().max(1) as u32)?;
    write_variant_results(
        &format!("{out}.results.bed.gz"),
        &["trait"],
        &rows,
        &geno,
        &tpool,
    )?;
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
            "traits": names,
            "skipped_traits": skipped_json(names, &skipped),
            "seed": args.rng.seed,
        }),
    )?;
    info!("fit-susie completed successfully");
    Ok(())
}

/// Each column of `y` (NaN = missing) on its observed rows: the residual after
/// least squares on an intercept and the covariates `w`, scaled to unit
/// variance; NaN where missing. Columns that cannot be used come back as
/// `(column, reason)` and are left all NaN.
fn residual_phenotypes(y: &DMatrix<f64>, w: &DMatrix<f64>) -> (DMatrix<f32>, Vec<(usize, String)>) {
    let mut out = DMatrix::<f32>::from_element(y.nrows(), y.ncols(), f32::NAN);
    let mut skipped = Vec::new();
    for t in 0..y.ncols() {
        let obs: Vec<usize> = (0..y.nrows()).filter(|&i| !y[(i, t)].is_nan()).collect();
        let vals: Vec<f64> = obs.iter().map(|&i| y[(i, t)]).collect();
        let w_obs = DMatrix::from_fn(obs.len(), w.ncols(), |r, c| w[(obs[r], c)]);
        match residual_phenotype(&vals, &w_obs) {
            Ok(r) => {
                for (&i, &v) in obs.iter().zip(r.iter()) {
                    out[(i, t)] = v;
                }
            }
            Err(e) => skipped.push((t, e.to_string())),
        }
    }
    (out, skipped)
}

/// Marginal z-scores of one trait `y` (NaN = missing) on the block's variants,
/// computed on its observed rows (genotypes re-standardized there).
fn marginal_z(x_block: &DMatrix<f32>, y: &DVector<f32>) -> DVector<f32> {
    let obs: Vec<usize> = (0..y.len()).filter(|&i| !y[i].is_nan()).collect();
    let (x, y) = if obs.len() == y.len() {
        (
            x_block.clone(),
            DMatrix::from_column_slice(y.len(), 1, y.as_slice()),
        )
    } else {
        let mut x = DMatrix::from_fn(obs.len(), x_block.ncols(), |r, j| x_block[(obs[r], j)]);
        x.scale_columns_inplace();
        (x, DMatrix::from_fn(obs.len(), 1, |r, _| y[obs[r]]))
    };
    let yty = compute_yty_diagonal(&y);
    let mut z = DVector::<f32>::zeros(x.ncols());
    for rec in compute_block_sumstats(&x, &y, &yty, 0) {
        z[rec.snp_idx] = rec.z;
    }
    z
}

/// Residual of `y` after least squares on an intercept and the covariates `w`,
/// scaled to unit variance; shape (n, 1). Errors when nothing is left.
fn residual_phenotype(y: &[f64], w: &DMatrix<f64>) -> Result<DMatrix<f32>> {
    let n = y.len();
    ensure!(
        n > w.ncols() + 2,
        "only {n} observed values for {} covariates",
        w.ncols()
    );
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
    let mut resid: Vec<f64> = resid.iter().copied().collect();
    let (m, sd) = mean_sd(&resid);
    ensure!(
        !is_degenerate(m, sd),
        "phenotype has no variance left after regressing out covariates"
    );
    standardize(&mut resid);
    Ok(DMatrix::from_fn(n, 1, |i, _| resid[i] as f32))
}
