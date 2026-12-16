//! `fit-mtnatto`: NATTO on the traits of one table together, in each LD block
//! ([`fqtl_rs::natto::fit_mt_natto`]). With one trait it is `fit-natto`, whose
//! settings, inputs and outputs it shares.

use anyhow::Result;
use clap::Args;
use log::warn;
use serde::Serialize;

use fqtl_rs::natto::{
    block_dosages, bonferroni_cutoff, joint_test_inflation, unusable_outcomes, MtNattoParams,
    NattoTraits, TraitFit,
};
use fqtl_rs::progress::Progress;
use fqtl_rs::stats::multi_trait::trait_correlation;

use super::common::{
    fitted_traits, joint_blocks, report_trait_correlation, skipped_json, warn_correlated_traits,
    GenotypeArgs, LdBlockArgs, MissingCallArgs, NattoArgs, NattoData, PhenotypeArgs, RunArgs,
    SeedArgs, ShardArgs,
};
use super::fit_natto::{report_rounded, write_natto};

/// Warn when the correlation left between the traits may make a false effect
/// more than this many times as likely as the cutoff has it.
const MAX_INFLATION: f64 = 2.0;

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct FitMtnattoArgs {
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
pub fn run(args: &FitMtnattoArgs) -> Result<serde_json::Value> {
    args.run.init()?;

    // ── data ────────────────────────────────────────────────────────────
    let NattoData { mut geno, pheno } =
        NattoData::read("fit-mtnatto", &args.genotypes, &args.phenotype, &args.natto)?;
    let (p, names, w) = (geno.num_snps(), &pheno.names, &pheno.w);
    // Bonferroni over the variants of every block
    let cutoff = args.natto.cutoff.unwrap_or_else(|| bonferroni_cutoff(p));
    let params = MtNattoParams {
        natto: args.natto.to_params(args.rng.seed, Some(cutoff)),
        ..MtNattoParams::default()
    };
    let skipped = unusable_outcomes(&pheno.y, &params.natto)?;
    for (t, why) in &skipped {
        warn!("trait {}: {why}; not fitted", names[*t]);
    }
    let traits = fitted_traits("fit-mtnatto", names.len(), &skipped)?;
    let natto = NattoTraits::new(&pheno.y.select_columns(&traits), w, &params.natto)?;
    // of what the fit itself leaves of the traits, which is not linear in `w`
    let correlation = trait_correlation(&natto.residuals(), 0)?;
    let correlation = report_trait_correlation(&correlation, |t| &names[traits[t]]);
    let inflation = joint_test_inflation(traits.len(), correlation, cutoff);
    if inflation > MAX_INFLATION {
        let consequence = format!("false effects are up to {inflation:.0} times as likely");
        warn_correlated_traits(correlation, &consequence);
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
    let mut fits: Vec<TraitFit> = Vec::new();
    let mut pip_any: Vec<Vec<f64>> = Vec::new();
    let mut per_block: Vec<serde_json::Value> = Vec::new();
    let mut n_rounded = 0usize;
    let progress = Progress::new("fitted", selected.len(), "blocks");
    for b in selected {
        let (g, rounded) = block_dosages(&geno, &blocks[b]);
        n_rounded += rounded;
        let res = natto.fit_together(&g, params.trait_prior)?;
        per_block.push(serde_json::json!({
            "block": b,
            "num_snps": blocks[b].num_snps(),
            "num_effects": res.alpha.len(),
            "backfit_sweeps_run": res.sweeps_run,
            "settled": res.settled,
        }));
        pip_any.push(res.pip_any());
        fits.extend(
            (traits.iter().zip(res.into_traits())).map(|(&trait_idx, res)| TraitFit {
                block: b,
                trait_idx,
                res,
            }),
        );
        progress.tick();
    }
    report_rounded(n_rounded);

    // ── output ──────────────────────────────────────────────────────────
    let out = args.shard.output(&args.run.output);
    write_natto(&out, &fits, Some(&pip_any), &blocks, names, &geno)?;
    Ok(serde_json::json!({
        "trait_prior": params.trait_prior,
        "null_prior": params.natto.null_prior,
        "trait_correlation": correlation,
        "cutoff": cutoff,
        "num_individuals": geno.num_individuals(),
        "num_snps": p,
        "num_covariates": w.ncols(),
        "num_blocks": blocks.len(),
        "traits": names,
        "skipped_traits": skipped_json(names, &skipped),
        "blocks": per_block,
    }))
}
