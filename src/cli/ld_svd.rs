//! `ld-svd`: each LD block's eigen basis of the reference panel, written once
//! (`{out}.ld_svd.safetensors`) for `fit-susie-rss --ld-svd` to read instead
//! of computing the randomized SVD of every block in every fit.

use anyhow::Result;
use clap::Args;
use log::info;
use serde::Serialize;

use fqtl_rs::io::plink::{read_genotypes, GenotypeInputParams};
use fqtl_rs::io::results::output_path;
use fqtl_rs::summary_stats::ld_block::select_ld_blocks;
use fqtl_rs::summary_stats::ld_svd::{compute_ld_svd, write_ld_svd, LD_SVD_FILE};

use super::common::{at_least, GenotypeArgs, LdBlockArgs, RunArgs, SeedArgs, ShardArgs};

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(mut_arg("chromosome", |a| a.required(true)))]
pub struct LdSvdArgs {
    /// LD reference panel: as fit-susie-rss will read it.
    #[command(flatten)]
    #[serde(flatten)]
    pub reference: GenotypeArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub ld: LdBlockArgs,

    #[arg(
        value_parser = at_least(1),
        long,
        help_heading = "RSS Eigenspace",
        help = "Max rank for per-block rSVD (default: reference panel sample size n)"
    )]
    pub ld_svd_rank: Option<usize>,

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

/// Compute and write the bases; returns the run summary for the parameters file.
pub fn run(args: &LdSvdArgs) -> Result<serde_json::Value> {
    args.run.init()?;
    let geno = read_genotypes(&GenotypeInputParams::from(&args.reference))?;
    let blocks = select_ld_blocks(&geno, &args.ld.to_params(args.rng.seed))?;
    let n = geno.num_individuals();
    let max_rank = args.ld_svd_rank.unwrap_or(n);
    // the randomized SVD of a p-variant block at rank k: about p·n·k
    let costs: Vec<f64> = blocks
        .iter()
        .map(|b| b.num_snps() as f64 * b.num_snps().min(max_rank) as f64)
        .collect();
    let selected = args.shard.blocks(&costs);
    info!(
        "ld-svd: {} individuals, {} variants, {} of {} LD blocks, max rank {max_rank}",
        n,
        geno.num_snps(),
        selected.len(),
        blocks.len()
    );
    let (info, bases) = compute_ld_svd(&geno, &blocks, &selected, max_rank);
    let out = args.shard.output(&args.run.output);
    write_ld_svd(&output_path(&out, LD_SVD_FILE), &info, &bases)?;
    Ok(serde_json::json!({
        "num_individuals": n,
        "num_snps": geno.num_snps(),
        "num_blocks": blocks.len(),
        "max_rank": max_rank,
    }))
}
