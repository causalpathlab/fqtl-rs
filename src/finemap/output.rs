//! The shared fine-mapping output: `{out}.results.parquet` and
//! `{out}.credible_sets.parquet`, and the top hits in the log.

use crate::finemap::result::BlockTraitFit;
use crate::io::genotype::GenotypeMatrix;
use crate::io::results::{
    output_path, write_credible_sets, write_variant_results, CredibleSetRow, VariantRow,
    CREDIBLE_SETS_FILE, RESULTS_FILE,
};
use crate::stats::set_of_each_variable;
use crate::summary_stats::ld_block::LdBlock;
use anyhow::{ensure, Result};
use log::info;

/// Log the variants of each block with PIP >= 0.7 (at most 5 per block), by
/// trait name.
pub fn report_top_hits(
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
    geno: &GenotypeMatrix,
) {
    for (block_idx, res) in results {
        let block = &blocks[*block_idx];
        let mut hits: Vec<(f32, usize, usize)> = Vec::new();
        for (c, col) in res.fit.pip.column_iter().enumerate() {
            for (j, &pip) in col.iter().enumerate() {
                if pip >= 0.7 {
                    hits.push((pip, j, c));
                }
            }
        }
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        for &(pip, j, c) in hits.iter().take(5) {
            info!(
                "  ** {}: trait={}, pip={:.4}, z={:.2}, effect={:.4}",
                geno.snp_ids[block.snp_start + j],
                trait_names[res.traits[c]],
                pip,
                res.z[(j, c)],
                res.fit.posterior_mean[(j, c)],
            );
        }
        if hits.len() > 5 {
            info!("  ... and {} more with pip >= 0.7", hits.len() - 5);
        }
    }
}

/// Result rows: one per variant and fitted trait of each block, labelled by
/// trait name, by position and then trait within each block (`results` are
/// in block order), so a block's row group bounds its positions.
/// [`crate::finemap::switching`] reads the rows by that order.
fn variant_rows(
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
) -> Vec<VariantRow> {
    let mut rows = Vec::new();
    for (block_idx, res) in results {
        let block = &blocks[*block_idx];
        let cs: Vec<Vec<Option<usize>>> = res
            .fit
            .credible_sets
            .iter()
            .map(|sets| set_of_each_variable(sets, block.num_snps()))
            .collect();
        for j in 0..block.num_snps() {
            rows.extend(res.traits.iter().enumerate().map(|(c, &t)| VariantRow {
                snp_idx: block.snp_start + j,
                labels: vec![trait_names[t].clone()],
                block: *block_idx,
                pip: res.fit.pip[(j, c)],
                cs: cs[c][j],
                posterior_mean: res.fit.posterior_mean[(j, c)],
                posterior_se: res.fit.posterior_se[(j, c)],
                z_marginal: res.z[(j, c)],
                extra: res.extra.iter().map(|m| m[(j, c)]).collect(),
            }));
        }
    }
    rows
}

/// Write a fine-mapping run's `{out}.results.parquet` (with `extra_columns`,
/// the names of each result's [`BlockTraitFit::extra`]) and
/// `{out}.credible_sets.parquet`.
pub fn write_fine_mapping(
    out: &str,
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
    extra_columns: &[&str],
    geno: &GenotypeMatrix,
) -> Result<()> {
    ensure!(
        results
            .iter()
            .all(|(_, r)| r.extra.len() == extra_columns.len()),
        "each result needs one matrix per extra column {extra_columns:?}"
    );
    write_variant_results(
        &output_path(out, RESULTS_FILE),
        &["trait"],
        extra_columns,
        &variant_rows(results, blocks, trait_names),
        geno,
    )?;
    write_credible_sets(
        &output_path(out, CREDIBLE_SETS_FILE),
        &["trait"],
        &credible_set_rows(results, blocks, trait_names),
        geno,
    )
}

/// Credible-set rows: per block, trait and set, its members by decreasing
/// alpha.
fn credible_set_rows(
    results: &[(usize, BlockTraitFit)],
    blocks: &[LdBlock],
    trait_names: &[Box<str>],
) -> Vec<CredibleSetRow> {
    let mut rows = Vec::new();
    for (block_idx, res) in results {
        let block = &blocks[*block_idx];
        for (&t, sets) in res.traits.iter().zip(&res.fit.credible_sets) {
            for set in sets {
                let mut cum = 0.0f32;
                rows.extend(set.members.iter().map(|&(j, alpha)| {
                    cum += alpha;
                    CredibleSetRow {
                        labels: vec![trait_names[t].clone()],
                        block: *block_idx,
                        effect: set.effect,
                        snp_idx: block.snp_start + j,
                        alpha,
                        cum_alpha: cum,
                    }
                }));
            }
        }
    }
    rows
}
