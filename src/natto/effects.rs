//! NATTO's selected effects, as `{out}.effects.parquet`: which genotypes each
//! one sets apart, and what one and two copies do.

use crate::io::genotype::GenotypeMatrix;
use crate::io::parquet::{write_table_by_block, Column};
use crate::natto::nested::{MODES, NUM_MODES};
use crate::natto::single_trait::TraitFit;
use crate::summary_stats::ld_block::LdBlock;
use anyhow::Result;
use log::info;

/// The mode with the most weight; empty when none could be estimated, or
/// several have as much: without samples of some genotype, they are the same.
fn mode(weights: &[f64; NUM_MODES]) -> &'static str {
    let most = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut heaviest = (weights.iter().zip(MODES)).filter(|(w, _)| **w == most);
    match (heaviest.next(), heaviest.next()) {
        (Some((_, (name, _))), None) => name,
        _ => "",
    }
}

/// One row per selected effect and trait fitted, in block order: the effect's
/// number in its block (`cs`, as in the results) and top variant, the
/// probability that it acts on the trait, the weight of each mode of action
/// (`w_0_12`, `w_01_2`, `w_1_02`, and `w_additive`, NaN without the nested PIP;
/// over all the traits of the fit) and the heaviest (`mode`), and how the trait
/// differs between the copies of the variant's A1: one against none
/// (`effect_1`), two against one (`effect_2v1`) and two against none
/// (`effect_2`), NaN where too few samples have either
/// ([`CopyEffects`](crate::natto::CopyEffects)).
pub fn write_effects(
    path: &str,
    fits: &[TraitFit],
    blocks: &[LdBlock],
    names: &[Box<str>],
    geno: &GenotypeMatrix,
) -> Result<()> {
    let rows: Vec<_> = (fits.iter())
        .flat_map(|f| {
            f.res
                .effects
                .iter()
                .enumerate()
                .map(move |(l, e)| (f, l, e))
        })
        .collect();
    let text = |v: &dyn Fn(usize) -> Box<str>| (0..rows.len()).map(v).collect::<Vec<_>>();
    let trait_name = text(&|r| names[rows[r].0.trait_idx].clone());
    let snp_id = text(&|r| {
        let (f, _, e) = rows[r];
        geno.snp_ids[blocks[f.block].snp_start + e.variant].clone()
    });
    let modes = text(&|r| mode(&rows[r].2.modes).into());
    let block: Vec<i32> = rows.iter().map(|(f, _, _)| f.block as i32).collect();
    let cs: Vec<i32> = rows.iter().map(|(_, l, _)| *l as i32 + 1).collect();
    let of = |v: fn(&super::TraitEffect) -> f64| -> Vec<f32> {
        rows.iter().map(|(_, _, e)| v(e) as f32).collect()
    };
    let values = [
        ("w_0_12", of(|e| e.modes[0])),
        ("w_01_2", of(|e| e.modes[1])),
        ("w_1_02", of(|e| e.modes[2])),
        ("w_additive", of(|e| e.modes[3])),
        ("effect_1", of(|e| e.copies.one.0)),
        ("effect_1_se", of(|e| e.copies.one.1)),
        ("effect_2v1", of(|e| e.copies.second.0)),
        ("effect_2v1_se", of(|e| e.copies.second.1)),
        ("effect_2", of(|e| e.copies.two.0)),
        ("effect_2_se", of(|e| e.copies.two.1)),
    ];
    let trait_prob = of(|e| e.trait_prob);
    let mut columns = vec![
        ("trait", Column::Str(&trait_name)),
        ("block", Column::I32(&block)),
        ("cs", Column::I32(&cs)),
        ("snp_id", Column::Str(&snp_id)),
        ("trait_prob", Column::F32(&trait_prob)),
        ("mode", Column::Str(&modes)),
    ];
    columns.extend(values.iter().map(|(name, v)| (*name, Column::F32(v))));
    write_table_by_block(path, &columns, &["trait", "snp_id"])?;
    info!("wrote {path}");
    Ok(())
}

#[cfg(test)]
mod tests;
