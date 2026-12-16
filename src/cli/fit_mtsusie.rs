//! `fit-mtsusie`: multi-trait SuSiE on individual-level genotypes and the
//! traits of one table, fitted together in each LD block after susieR's
//! covariate recipe ([`fqtl_rs::susie::individual::fit_block_mt_susie`]).

use anyhow::Result;
use clap::Args;
use nalgebra::DMatrix;
use serde::Serialize;

use fqtl_rs::finemap::blocks::fit_blocks_with;
use fqtl_rs::finemap::output::{report_top_hits, write_fine_mapping};
use fqtl_rs::finemap::result::{BlockFitResult, BlockTraitFit};
use fqtl_rs::summary_stats::ld_block::LdBlock;
use fqtl_rs::susie::individual::{
    block_marginal_z, estimate_trait_correlation, fit_block_mt_susie,
};
use fqtl_rs::susie::multi_trait::MtSusieParams;

use super::common::{
    at_least, fitted_traits, joint_blocks, positive, report_trait_correlation, skipped_json,
    warn_correlated_traits, GenotypeArgs, IbssArgs, LdBlockArgs, MissingCallArgs, PhenotypeArgs,
    RunArgs, SeedArgs, ShardArgs, SusieData,
};

/// The method's column of the results table.
const EXTRA_COLUMNS: [&str; 1] = ["pip_any"];

/// Warn when the covariates leave more correlation than this between the
/// traits. In null simulations of 5 to 20 traits sharing an environment,
/// false credible sets stayed rare up to here and became common above.
const MAX_TRAIT_CORRELATION: f64 = 0.2;

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(mut_arg("chromosome", |a| a.required(true)))]
pub struct FitMtsusieArgs {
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

    #[arg(
        value_parser = at_least(1),
        short = 'L',
        long,
        default_value_t = 10,
        help_heading = "Model",
        help = "Number of sparse components L (max causal variants per block, over all traits)"
    )]
    pub num_components: usize,

    #[arg(
        long,
        help_heading = "Model",
        value_parser = positive::<f64>(),
        default_value_t = 0.2,
        help = "Prior variance of one effect on a trait, as a fraction of the trait's variance (fixed)"
    )]
    pub prior_var: f64,

    #[command(flatten)]
    #[serde(flatten)]
    pub ibss: IbssArgs,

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
pub fn run(args: &FitMtsusieArgs) -> Result<serde_json::Value> {
    args.run.init()?;

    // ── data ────────────────────────────────────────────────────────────
    let SusieData {
        mut geno,
        pheno,
        skipped,
    } = SusieData::read("fit-mtsusie", &args.genotypes, &args.phenotype)?;
    let (n, names) = (geno.num_individuals(), &pheno.names);
    let traits = fitted_traits("fit-mtsusie", names.len(), &skipped)?;
    let y = pheno.y.select_columns(&traits);
    let correlation = estimate_trait_correlation(&y, &pheno.w)?;
    let correlation = report_trait_correlation(&correlation, |t| &names[traits[t]]);
    if correlation > MAX_TRAIT_CORRELATION {
        warn_correlated_traits(correlation, "expect false credible sets");
    }
    let (blocks, selected) = joint_blocks(
        &mut geno,
        &traits,
        &args.ld,
        &args.missing,
        &args.shard,
        args.rng.seed,
    )?;

    // ── fit ─────────────────────────────────────────────────────────────
    let params = MtSusieParams {
        num_components: args.num_components,
        max_iter: args.ibss.num_iterations,
        tol: args.ibss.tol,
        prior_variance: args.prior_var,
        ..MtSusieParams::default()
    };
    // the block's dosages (missing calls NaN)
    let dosages = |block: &LdBlock| {
        geno.genotypes
            .columns(block.snp_start, block.num_snps())
            .clone_owned()
    };
    // a skipped (under 10 variants) or failed block: zero results, but its
    // marginal z-scores are still reported
    let zeros = |_: usize, block: &LdBlock, avg_elbo: f32| {
        let (m, k) = (block.num_snps(), traits.len());
        BlockTraitFit {
            extra: vec![DMatrix::zeros(m, k)],
            ..BlockTraitFit::new(
                traits.clone(),
                BlockFitResult::zeros(m, k, avg_elbo),
                block_marginal_z(&dosages(block), &y, &pheno.w),
            )
        }
    };
    let results = fit_blocks_with(
        &blocks,
        &selected,
        args.run.num_threads(),
        zeros,
        |r| r.fit.avg_elbo,
        |_, block| {
            let mt = fit_block_mt_susie(&dosages(block), &y, &pheno.w, &params)?;
            Ok(BlockTraitFit {
                extra: vec![DMatrix::from_fn(block.num_snps(), traits.len(), |j, _| {
                    mt.pip_any[j]
                })],
                ..BlockTraitFit::new(traits.clone(), mt.fit, mt.z)
            })
        },
    )?;

    // ── output ──────────────────────────────────────────────────────────
    report_top_hits(&results, &blocks, names, &geno);
    let out = args.shard.output(&args.run.output);
    write_fine_mapping(&out, &results, &blocks, names, &EXTRA_COLUMNS, &geno)?;
    Ok(serde_json::json!({
        "trait_prior": params.trait_prior,
        "null_prior": params.null_prior,
        "trait_correlation": correlation,
        "num_individuals": n,
        "num_snps": geno.num_snps(),
        "num_covariates": pheno.w.ncols(),
        "num_blocks": blocks.len(),
        "traits": names,
        "skipped_traits": skipped_json(names, &skipped),
    }))
}
