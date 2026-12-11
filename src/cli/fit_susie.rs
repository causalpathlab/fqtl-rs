//! `fit-susie`: SuSiE fine-mapping on individual-level genotypes and a phenotype,
//! one fit per LD block, as susieR documents for covariates: the covariates
//! and an intercept are regressed out of both the phenotype and the
//! genotypes, then `susie()` runs at its defaults
//! ([`fqtl_rs::susie::individual`]).

use anyhow::{ensure, Result};
use clap::Args;
use log::{info, warn};
use nalgebra::DMatrix;
use serde::Serialize;

use fqtl_rs::finemap::blocks::fit_blocks_with;
use fqtl_rs::finemap::output::{report_top_hits, write_fine_mapping};
use fqtl_rs::finemap::result::{BlockFitResult, BlockTraitFit};
use fqtl_rs::io::genotype::{filter_individuals, read_genotypes, GenotypeInputParams};
use fqtl_rs::summary_stats::ld_block::select_ld_blocks;
use fqtl_rs::summary_stats::LdBlock;
use fqtl_rs::susie::ibss::IbssParams;
use fqtl_rs::susie::individual::{block_marginal_z, fit_block_susie, unusable_traits};

use super::common::{
    at_least, block_costs, non_negative, skipped_json, GeneArgs, GenotypeArgs, LdBlockArgs,
    MissingCallArgs, PhenotypeArgs, RunArgs, SeedArgs, ShardArgs, SusieModelArgs,
};

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(mut_arg("chromosome", |a| a.required(true)))]
pub struct FitSusieArgs {
    #[command(flatten)]
    #[serde(flatten)]
    pub genotypes: GenotypeArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub phenotype: PhenotypeArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub ld: LdBlockArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub missing: MissingCallArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub genes: GeneArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub model: SusieModelArgs,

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
        help = "ELBO convergence tolerance"
    )]
    pub tol: f64,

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

/// Fit and write the outputs; returns the run summary for the parameters file.
pub fn run(args: &FitSusieArgs) -> Result<serde_json::Value> {
    args.run.init()?;

    // ── data ────────────────────────────────────────────────────────────
    // missing calls stay missing (unless --impute-missing): each block fills
    // them with the variant's mean
    let mut geno = read_genotypes(&GenotypeInputParams {
        fill_missing_by_mean: false,
        ..GenotypeInputParams::from(&args.genotypes)
    })?;
    let pheno = args
        .phenotype
        .read(&geno, args.genotypes.chromosome.as_deref())?;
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
    let mut skipped = unusable_traits(&pheno.y, &pheno.w);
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
    let selected = args.shard.blocks(&block_costs(&blocks, per_block));
    args.missing
        .apply(&mut geno, &blocks, per_block, &selected)?;

    // ── fit ─────────────────────────────────────────────────────────────
    let mut params = IbssParams {
        num_components: args.model.num_components,
        max_iter: args.num_iterations,
        tol: args.tol,
        ..IbssParams::default()
    };
    if let Some(v) = args.model.prior_var {
        params.prior_variance = v.into();
    }
    let num_jobs = args.run.num_jobs();
    info!(
        "IBSS: L={}, prior_var={}, jobs: {}",
        params.num_components, params.prior_variance, num_jobs
    );
    // the block's dosages (missing calls NaN) and its traits
    let block_data = |block_idx: usize, block: &LdBlock| {
        let x = geno
            .genotypes
            .columns(block.snp_start, block.num_snps())
            .clone_owned();
        (x, pheno.y.select_columns(&per_block[block_idx]))
    };
    // a skipped (under 10 variants) or failed block: zero results, but its
    // marginal z-scores are still reported
    let zeros = |block_idx: usize, block: &LdBlock, avg_elbo: f32| {
        let traits = &per_block[block_idx];
        let (m, k) = (block.num_snps(), traits.len());
        let z = if k == 0 {
            DMatrix::zeros(m, 0)
        } else {
            let (x, y_block) = block_data(block_idx, block);
            block_marginal_z(&x, &y_block, &pheno.w)
        };
        BlockTraitFit::new(traits.clone(), BlockFitResult::zeros(m, k, avg_elbo), z)
    };

    let results = fit_blocks_with(
        &blocks,
        &selected,
        num_jobs,
        zeros,
        |r| r.fit.avg_elbo,
        |block_idx, block| {
            let traits = &per_block[block_idx];
            if traits.is_empty() {
                return Ok(zeros(block_idx, block, 0.0));
            }
            let (x, y_block) = block_data(block_idx, block);
            let (fit, z) = fit_block_susie(&x, &y_block, &pheno.w, &params)?;
            Ok(BlockTraitFit::new(traits.clone(), fit, z))
        },
    )?;

    // ── output ──────────────────────────────────────────────────────────
    report_top_hits(&results, &blocks, names, &geno);
    let out = args.shard.output(&args.run.output);
    write_fine_mapping(&out, &results, &blocks, names, &[], &geno)?;
    Ok(serde_json::json!({
        "prior_var": params.prior_variance,
        "num_individuals": n,
        "num_snps": geno.num_snps(),
        "num_covariates": pheno.w.ncols(),
        "num_blocks": blocks.len(),
        "traits": names,
        "skipped_traits": skipped_json(names, &skipped),
    }))
}
