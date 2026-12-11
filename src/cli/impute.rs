//! `impute`: missing genotype calls filled from LD, block by block, written
//! as a PLINK BED (`{out}.bed/.bim/.fam`); the calls it cannot make stay
//! missing.

use anyhow::Result;
use clap::Args;
use log::{info, warn};
use serde::Serialize;

use fqtl_rs::io::genotype::{read_genotypes, GenotypeInputParams};
use fqtl_rs::io::plink::write_plink;
use fqtl_rs::summary_stats::ld_block::select_ld_blocks;

use super::common::{GenotypeArgs, LdBlockArgs, LdImputeArgs, RunArgs, SeedArgs};

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(mut_arg("chromosome", |a| a.required(true)))]
pub struct ImputeArgs {
    #[command(flatten)]
    #[serde(flatten)]
    pub genotypes: GenotypeArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub ld: LdBlockArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub impute: LdImputeArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub rng: SeedArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub run: RunArgs,
}

/// Impute and write the BED; returns the run summary for the parameters file.
pub fn run(args: &ImputeArgs) -> Result<serde_json::Value> {
    args.run.init()?;
    let mut geno = read_genotypes(&GenotypeInputParams {
        fill_missing_by_mean: false,
        ..GenotypeInputParams::from(&args.genotypes)
    })?;
    let blocks = select_ld_blocks(&geno, &args.ld.to_params(args.rng.seed))?;
    info!(
        "impute: {} individuals, {} variants, {} LD blocks",
        geno.num_individuals(),
        geno.num_snps(),
        blocks.len()
    );
    let total = geno.genotypes.iter().filter(|v| v.is_nan()).count();
    let counts = args.impute.impute(&mut geno, &blocks)?;
    // imputation fills only the blocks' variants
    let outside = total - counts.missing;
    if outside > 0 {
        warn!("{outside} missing calls are of variants outside every LD block: left missing");
    }
    write_plink(&args.run.output, &geno)?;
    info!("wrote {}.bed/.bim/.fam", args.run.output);
    Ok(serde_json::json!({
        "num_individuals": geno.num_individuals(),
        "num_snps": geno.num_snps(),
        "num_blocks": blocks.len(),
        "missing_calls": total,
        "filled_calls": counts.filled,
        "still_missing_calls": total - counts.filled,
        "outside_blocks_missing_calls": outside,
    }))
}
