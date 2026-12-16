use anyhow::Result;
use clap::Args;
use fqtl_rs::finemap::output::write_fine_mapping;
use fqtl_rs::finemap::result::{BlockFitResult, BlockTraitFit};
use fqtl_rs::io::genotype::GenotypeMatrix;
use fqtl_rs::io::results::{output_path, EFFECTS_FILE, HISTORY_FILE};
use fqtl_rs::natto::{
    block_dosages, bonferroni_cutoff, fit_natto_traits, write_effects, write_history, NattoResult,
    NattoTraits, TraitFit,
};
use fqtl_rs::progress::Progress;
use fqtl_rs::stats::CredibleSet;
use fqtl_rs::summary_stats::ld_block::{select_ld_blocks, LdBlock};
use log::{debug, info, warn};
use nalgebra::DMatrix;
use serde::Serialize;

use super::common::{
    block_costs, skipped_json, GeneArgs, GenotypeArgs, LdBlockArgs, MissingCallArgs, NattoArgs,
    NattoData, PhenotypeArgs, RunArgs, SeedArgs, ShardArgs,
};

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct FitNattoArgs {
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
    pub natto: NattoArgs,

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
pub fn run(args: &FitNattoArgs) -> Result<serde_json::Value> {
    args.run.init()?;

    // ── data ────────────────────────────────────────────────────────────
    let NattoData { mut geno, pheno } =
        NattoData::read("fit-natto", &args.genotypes, &args.phenotype, &args.natto)?;
    let (p, names, w) = (geno.num_snps(), &pheno.names, &pheno.w);
    let blocks = select_ld_blocks(&geno, &args.ld.to_params(args.rng.seed))?;
    info!("Using {} LD blocks", blocks.len());
    let assigned =
        args.genes
            .assign(&blocks, &geno, names, args.genotypes.chromosome.as_deref())?;
    let mut is_skipped = vec![false; names.len()];
    for (t, _) in &assigned.skipped {
        is_skipped[*t] = true;
    }
    // (trait, block, reason) of the traits a block could not fit
    let mut failed: Vec<(usize, usize, String)> = Vec::new();

    // ── fit ─────────────────────────────────────────────────────────────
    // Bonferroni over every variant a trait is tested at: its own block with
    // --genes, else every block
    let everywhere = args.genes.genes.is_none();
    let params = args
        .natto
        .to_params(args.rng.seed, everywhere.then(|| bonferroni_cutoff(p)));
    let mut selected = args
        .shard
        .blocks(&block_costs(&blocks, &assigned.per_block));
    args.missing
        .apply(&mut geno, &blocks, &assigned.per_block, &selected)?;
    let mut fits: Vec<TraitFit> = Vec::new();
    let mut n_rounded = 0usize;
    selected.retain(|&b| !assigned.per_block[b].is_empty());
    // without --genes every block has every trait
    let every_trait = if everywhere {
        Some(NattoTraits::new(&pheno.y, w, &params)?)
    } else {
        None
    };
    let progress = Progress::new("fitted", selected.len(), "blocks");
    for b in selected {
        let (block, traits) = (&blocks[b], &assigned.per_block[b]);
        debug!(
            "Block {}/{}: {} variants, {} traits",
            b + 1,
            blocks.len(),
            block.num_snps(),
            traits.len()
        );
        let (g_block, rounded) = block_dosages(&geno, block);
        n_rounded += rounded;
        let results = match &every_trait {
            Some(natto) => natto.fit_each(&g_block)?,
            None => fit_natto_traits(&pheno.y.select_columns(traits), &g_block, w, &params)?,
        };
        for (&t, res) in traits.iter().zip(results) {
            match res {
                Ok(res) => fits.push(TraitFit {
                    block: b,
                    trait_idx: t,
                    res,
                }),
                // reported once per trait: without --genes a trait that cannot
                // be fitted fails the same way in every block
                Err(e) if !is_skipped[t] => {
                    warn!("trait {} in block {b}: {e}; not fitted", names[t]);
                    failed.push((t, b, e.to_string()));
                    is_skipped[t] = true;
                }
                Err(_) => {}
            }
        }
        progress.tick();
    }

    report_rounded(n_rounded);

    // ── output ──────────────────────────────────────────────────────────
    let out = args.shard.output(&args.run.output);
    write_natto(&out, &fits, None, &blocks, names, &geno)?;

    let per_trait: Vec<serde_json::Value> = fits
        .iter()
        .map(|f| {
            let block = &blocks[f.block];
            serde_json::json!({
                "trait": names[f.trait_idx],
                "block": f.block,
                "num_snps": block.num_snps(),
                "num_effects": f.res.alpha.len(),
                "cutoff": f.res.cutoff,
                "backfit_sweeps_run": f.res.backfit_sweeps_run,
                "settled": f.res.settled,
            })
        })
        .collect();
    Ok(serde_json::json!({
        "num_individuals": geno.num_individuals(),
        "num_snps": p,
        "num_covariates": w.ncols(),
        "num_blocks": blocks.len(),
        "traits": per_trait,
        "skipped_traits": skipped_traits_json(names, &assigned.skipped, &failed),
    }))
}

/// The traits not fitted: those with no block, then those a block could not
/// fit, with that block (the first, in block order).
fn skipped_traits_json(
    names: &[Box<str>],
    skipped: &[(usize, String)],
    failed: &[(usize, usize, String)],
) -> serde_json::Value {
    let mut list = skipped_json(names, skipped);
    if let Some(list) = list.as_array_mut() {
        list.extend(
            failed.iter().map(
                |(t, b, why)| serde_json::json!({"trait": names[*t], "block": b, "reason": why}),
            ),
        );
    }
    list
}

/// Log how many calls were not 0, 1 or 2.
pub(super) fn report_rounded(count: usize) {
    if count > 0 {
        info!("rounded {count} non-integer genotype calls to 0/1/2");
    }
}

/// The extra columns of NATTO's results: each variant's (unshrunk) effect
/// adjusted for the selected effects other than its own, and its IJ se; in a
/// joint fit, then the probability that it acts on some trait.
const EXTRA_COLUMNS: [&str; 3] = ["theta", "theta_se", "pip_any"];

/// Write the fits (in block order): the results and credible sets, the
/// effects and the history. `pip_any`: of a joint fit, each fitted block's
/// probabilities that a variant acts on some trait.
pub(super) fn write_natto(
    out: &str,
    fits: &[TraitFit],
    pip_any: Option<&[Vec<f64>]>,
    blocks: &[LdBlock],
    names: &[Box<str>],
    geno: &GenotypeMatrix,
) -> Result<()> {
    let mut results = block_results(fits, blocks);
    for ((_, block), any) in results.iter_mut().zip(pip_any.unwrap_or_default()) {
        let (p, m) = block.z.shape();
        block
            .extra
            .push(DMatrix::from_fn(p, m, |j, _| any[j] as f32));
    }
    let extra = &EXTRA_COLUMNS[..if pip_any.is_some() { 3 } else { 2 }];
    write_fine_mapping(out, &results, blocks, names, extra, geno)?;
    write_effects(&output_path(out, EFFECTS_FILE), fits, blocks, names, geno)?;
    write_history(&output_path(out, HISTORY_FILE), fits, blocks, names, geno)
}

/// The fits of each block (`fits` are in block order) as one result per block:
/// the posterior moments over the selected effects, the round-1 Wald z, the
/// credible sets, and the adjusted theta and se (the first two
/// [`EXTRA_COLUMNS`]).
fn block_results(fits: &[TraitFit], blocks: &[LdBlock]) -> Vec<(usize, BlockTraitFit)> {
    fits.chunk_by(|a, b| a.block == b.block)
        .map(|fs| {
            let m = blocks[fs[0].block].num_snps();
            let col = |v: fn(&NattoResult) -> &[f64]| {
                DMatrix::from_fn(m, fs.len(), |j, c| v(&fs[c].res)[j] as f32)
            };
            let credible_sets = fs
                .iter()
                .map(|f| {
                    let r = &f.res;
                    r.credible_sets
                        .iter()
                        .enumerate()
                        .filter(|(_, cs)| !cs.is_empty())
                        .map(|(l, cs)| CredibleSet {
                            effect: l,
                            members: cs.iter().map(|&j| (j, r.alpha[l][j] as f32)).collect(),
                        })
                        .collect()
                })
                .collect();
            let fit = BlockTraitFit {
                traits: fs.iter().map(|f| f.trait_idx).collect(),
                fit: BlockFitResult {
                    pip: col(|r| &r.pip),
                    posterior_mean: col(|r| &r.posterior_mean),
                    posterior_se: col(|r| &r.posterior_se),
                    avg_elbo: f32::NAN,
                    credible_sets,
                },
                z: col(|r| &r.first().z_wald),
                extra: vec![col(|r| &r.theta), col(|r| &r.theta_se)],
            };
            (fs[0].block, fit)
        })
        .collect()
}
