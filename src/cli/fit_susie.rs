//! `fit-susie`: SuSiE fine-mapping on individual-level genotypes and a phenotype,
//! one fit per LD block, by CAVI (IBSS) or SGVB. Covariates are regressed out of
//! the phenotype first; genotypes and the residual phenotype are standardized.

use anyhow::{bail, ensure, Result};
use clap::{Args, ValueEnum};
use log::{info, warn};
use nalgebra::DMatrix;
use rust_htslib::tpool::ThreadPool;

use fqtl_rs::io::results::{write_credible_sets, write_parameters, write_variant_results};
use fqtl_rs::linalg::dmatrix::{subset_columns, subset_rows};
use fqtl_rs::linalg::traits::MatOps;
use fqtl_rs::stats::{is_degenerate, mean_sd, standardize};
use fqtl_rs::summary_stats::pipeline::{
    block_genotypes, credible_set_rows, filter_individuals, fit_blocks_with, read_genotypes,
    report_top_hits, select_ld_blocks, variant_rows, BlockFitResult, BlockTraitFit,
    GenotypeInputParams,
};
use fqtl_rs::summary_stats::rss::observed_groups;
use fqtl_rs::summary_stats::LdBlock;
use fqtl_rs::summary_stats::{compute_block_sumstats, compute_yty_diagonal};
use fqtl_rs::susie::{fit_block_cavi, fit_block_sgvb, SgvbFitParams};
use std::borrow::Cow;

use super::common::{
    num_iterations, skipped_json, DeviceArgs, GeneArgs, GenotypeArgs, LdBlockArgs, ModelArg,
    PhenotypeArgs, RunArgs, SeedArgs, SgvbArgs, SusieModelArgs,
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

pub fn run(args: &FitSusieArgs) -> Result<()> {
    args.run.init()?;
    info!("Starting fit-susie");
    let cavi = args.algorithm == SusieAlgorithm::Cavi;
    args.model.check_sgvb_only(!cavi, "--algorithm sgvb")?;
    if cavi && args.model.model != ModelArg::Susie {
        bail!("--algorithm cavi fits --model susie only");
    }

    // ── data ────────────────────────────────────────────────────────────
    // missing calls stay missing: each block is standardized on its observed calls
    let mut geno = read_genotypes(&GenotypeInputParams {
        impute_missing: false,
        ..GenotypeInputParams::from(&args.genotypes)
    })?;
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
    let mut is_skipped = vec![false; names.len()];
    for (t, _) in &skipped {
        is_skipped[*t] = true;
    }
    for traits in &mut assigned.per_block {
        traits.retain(|&t| !is_skipped[t]);
    }
    skipped.extend(
        assigned
            .skipped
            .into_iter()
            .filter(|(t, _)| !is_skipped[*t]),
    );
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
        let (m, k) = (block.num_snps(), traits.len());
        let z = if k == 0 {
            DMatrix::zeros(m, 0)
        } else {
            subset_columns(&y, traits.iter().copied())
                .and_then(|y_block| marginal_z(&block_genotypes(&geno, block), &y_block))
                .unwrap_or_else(|_| DMatrix::from_element(m, k, f32::NAN))
        };
        BlockTraitFit::new(traits.clone(), BlockFitResult::zeros(m, k, avg_elbo), z)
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
            let y_block = subset_columns(&y, traits.iter().copied())?;
            let z = marginal_z(&x_block, &y_block)?;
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
            let mut res = BlockTraitFit::new(traits.clone(), fit, z);
            res.set_susie_credible_sets(&x_block);
            Ok(res)
        },
    )?;

    // ── output ──────────────────────────────────────────────────────────
    report_top_hits(&results, &blocks, names, &geno);
    let out = &args.run.output;
    let tpool = ThreadPool::new(rayon::current_num_threads().max(1) as u32)?;
    write_variant_results(
        &format!("{out}.results.bed.gz"),
        &["trait"],
        &[],
        &variant_rows(&results, &blocks, names),
        &geno,
        &tpool,
    )?;
    write_credible_sets(
        &format!("{out}.credible_sets.tsv.gz"),
        &["trait"],
        &credible_set_rows(&results, &blocks, names),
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
/// variance; NaN where missing. Columns missing the same rows share one fit.
/// Columns that cannot be used come back as `(column, reason)`, all NaN.
fn residual_phenotypes(y: &DMatrix<f64>, w: &DMatrix<f64>) -> (DMatrix<f32>, Vec<(usize, String)>) {
    let mut out = DMatrix::<f32>::from_element(y.nrows(), y.ncols(), f32::NAN);
    let mut skipped = Vec::new();
    for group in observed_groups(y) {
        let fitted = (|| {
            let rows = || group.rows.iter().copied();
            let y_obs = subset_rows(&subset_columns(y, group.cols.iter().copied())?, rows())?;
            residual_phenotype(&y_obs, &subset_rows(w, rows())?)
        })();
        match fitted {
            Ok(resids) => {
                for (c, res) in group.cols.iter().zip(resids) {
                    match res {
                        Ok(r) => {
                            for (&i, &v) in group.rows.iter().zip(r.iter()) {
                                out[(i, *c)] = v;
                            }
                        }
                        Err(e) => skipped.push((*c, e.to_string())),
                    }
                }
            }
            Err(e) => skipped.extend(group.cols.iter().map(|&c| (c, e.to_string()))),
        }
    }
    skipped.sort_by_key(|(c, _)| *c);
    (out, skipped)
}

/// Marginal z-scores (variants × traits) of the columns of `y` (NaN = missing)
/// on the block's variants. Each group of traits missing the same rows is
/// computed on those observed rows, with the genotypes re-standardized there.
fn marginal_z(x_block: &DMatrix<f32>, y: &DMatrix<f32>) -> Result<DMatrix<f32>> {
    let mut z = DMatrix::<f32>::zeros(x_block.ncols(), y.ncols());
    for group in observed_groups(y) {
        let x = if group.rows.len() == x_block.nrows() {
            Cow::Borrowed(x_block)
        } else {
            let mut x = subset_rows(x_block, group.rows.iter().copied())?;
            x.scale_columns_inplace();
            Cow::Owned(x)
        };
        let y_obs = subset_rows(
            &subset_columns(y, group.cols.iter().copied())?,
            group.rows.iter().copied(),
        )?;
        let yty = compute_yty_diagonal(&y_obs);
        for rec in compute_block_sumstats(&x, &y_obs, &yty, 0) {
            z[(rec.snp_idx, group.cols[rec.trait_idx])] = rec.z;
        }
    }
    Ok(z)
}

/// Residuals of the columns of `y` (n × k, all observed) after least squares on
/// an intercept and the covariates `w`, each scaled to unit variance (n × 1).
/// One decomposition of the design for all columns; a column with no variance
/// left is an error of its own.
fn residual_phenotype(y: &DMatrix<f64>, w: &DMatrix<f64>) -> Result<Vec<Result<DMatrix<f32>>>> {
    let n = y.nrows();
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
    let svd = design.clone().svd(true, true);
    Ok(y.column_iter()
        .map(|col| {
            let yv = col.into_owned();
            let coef = svd
                .solve(&yv, 1e-10)
                .map_err(|e| anyhow::anyhow!("regressing out covariates: {e}"))?;
            let mut resid: Vec<f64> = (yv - &design * coef).iter().copied().collect();
            let (m, sd) = mean_sd(&resid);
            ensure!(
                !is_degenerate(m, sd),
                "phenotype has no variance left after regressing out covariates"
            );
            standardize(&mut resid);
            Ok(DMatrix::from_fn(n, 1, |i, _| resid[i] as f32))
        })
        .collect())
}
