//! NATTO's rounds: every variant's contrast in the first round, in the round
//! that selected each effect and in the last, as `{out}.history.parquet`.

use crate::io::genotype::GenotypeMatrix;
use crate::io::parquet::{Column, ColumnType, TableWriter};
use crate::natto::rounds::NUM_CUTS;
use crate::natto::single_trait::TraitFit;
use crate::summary_stats::ld_block::LdBlock;
use anyhow::Result;
use log::info;

/// Long table: one row per trait × round × variant × {aggregate, cut 1, cut 2},
/// in block order (`block`, as in the results). Round 1 is adjusted for the
/// confounders alone; with effects, round `l + 1` is the one that selected
/// effect `l` (from 1), adjusted for the others, with its `alpha` (of a joint
/// fit, that of acting on the trait too), and one more is adjusted for all of
/// them (`alpha` NaN in the first and the last). `z` is
/// theta / se on every row (0 where the variance is degenerate). On aggregate
/// rows it is that of the ABF-weighted effect, which is anti-conservative under
/// the null (the weights favour the cut with the larger |z|): test with `z_wald`,
/// the joint Wald z of the cuts used for selection, on aggregate rows only (NaN
/// on cut rows).
pub fn write_history(
    path: &str,
    fits: &[TraitFit],
    blocks: &[LdBlock],
    names: &[Box<str>],
    geno: &GenotypeMatrix,
) -> Result<()> {
    let schema = [
        ("trait", ColumnType::Str),
        ("block", ColumnType::I32),
        ("round", ColumnType::I32),
        ("snp_id", ColumnType::Str),
        ("cut", ColumnType::I32),
        ("theta", ColumnType::F32),
        ("se", ColumnType::F32),
        ("z", ColumnType::F32),
        ("z_wald", ColumnType::F32),
        ("w_abf", ColumnType::F32),
        ("alpha", ColumnType::F32),
        ("selectable", ColumnType::I32),
    ];
    let mut writer = TableWriter::create(path, &schema, &["trait", "snp_id"])?;
    // a row group per block: the whole table need not fit in memory
    for fits in fits.chunk_by(|a, b| a.block == b.block) {
        write_block(&mut writer, fits, &blocks[fits[0].block], names, geno)?;
    }
    writer.close()?;
    info!("wrote {path}");
    Ok(())
}

/// The rows of one block's `fits`.
fn write_block(
    writer: &mut TableWriter,
    fits: &[TraitFit],
    ld_block: &LdBlock,
    names: &[Box<str>],
    geno: &GenotypeMatrix,
) -> Result<()> {
    let mut trait_name: Vec<Box<str>> = Vec::new();
    let mut block = Vec::new();
    let mut round = Vec::new();
    let mut snp_id: Vec<Box<str>> = Vec::new();
    let mut cut = Vec::new();
    let mut theta = Vec::new();
    let mut se = Vec::new();
    let mut z = Vec::new();
    let mut z_wald = Vec::new();
    let mut weight = Vec::new();
    let mut alpha = Vec::new();
    let mut selectable = Vec::new();
    for f in fits {
        let (res, offset) = (&f.res, ld_block.snp_start);
        for (l, st) in res.history.iter().enumerate() {
            let a = l.checked_sub(1).and_then(|l| res.alpha.get(l));
            for j in 0..st.theta.len() {
                let aggregate = (0, st.theta[j], st.se[j], st.z[j], st.z_wald[j], 1.0);
                let cuts = (0..NUM_CUTS).map(|c| {
                    (
                        c as i32 + 1,
                        st.theta_cut[c][j],
                        st.se_cut[c][j],
                        st.z_cut[c][j],
                        f64::NAN,
                        st.w_cut[c][j],
                    )
                });
                for (c, t, s, zz, zw, wt) in std::iter::once(aggregate).chain(cuts) {
                    trait_name.push(names[f.trait_idx].clone());
                    block.push(f.block as i32);
                    round.push(l as i32 + 1);
                    snp_id.push(geno.snp_ids[offset + j].clone());
                    cut.push(c);
                    theta.push(t as f32);
                    se.push(s as f32);
                    z.push(zz as f32);
                    z_wald.push(zw as f32);
                    weight.push(wt as f32);
                    alpha.push(a.map_or(f32::NAN, |a| a[j] as f32));
                    selectable.push(st.selectable[j] as i32);
                }
            }
        }
    }
    writer.write_row_group(&[
        Column::Str(&trait_name),
        Column::I32(&block),
        Column::I32(&round),
        Column::Str(&snp_id),
        Column::I32(&cut),
        Column::F32(&theta),
        Column::F32(&se),
        Column::F32(&z),
        Column::F32(&z_wald),
        Column::F32(&weight),
        Column::F32(&alpha),
        Column::I32(&selectable),
    ])
}
