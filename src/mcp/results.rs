//! `results`: a finished run's parameters, credible sets and top variants,
//! read from its output files.

use anyhow::{bail, Result};
use fqtl_rs::io::parquet::ColumnData::{OptI32, Str, F32, I32, I64};
use fqtl_rs::io::parquet::{ensure_format, row_groups};
use fqtl_rs::io::results::{
    output_files, output_path, read_parameters, CREDIBLE_SETS_FILE, RESULTS_FILE,
};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

/// Credible sets listed in full; the count says how many there are.
const MAX_SETS: usize = 200;
/// Members shown per set.
const TOP_PER_SET: usize = 5;
/// Variants with the highest PIPs, over every trait.
const TOP_VARIANTS: usize = 20;

pub fn summarize(out: &str) -> Result<Value> {
    let parameters = read_parameters(out)?;
    let mut summary = json!({ "parameters": parameters, "files": output_files(out)? });

    let sets_file = output_path(out, CREDIBLE_SETS_FILE);
    let results_file = output_path(out, RESULTS_FILE);
    if !Path::new(&results_file).is_file() {
        if Path::new(&output_path(out, "results.bed.gz")).is_file() {
            bail!("{out}: a run from before fqtl wrote parquet results; rerun it");
        }
        return Ok(summary); // not a fine-mapping run
    }
    ensure_format(&results_file)?;
    let (sets, num_sets) = if Path::new(&sets_file).is_file() {
        ensure_format(&sets_file)?;
        read_sets(&sets_file)?
    } else {
        (vec![], 0)
    };
    let (members, top) = read_results(&results_file, &sets)?;
    let mut members = members.into_iter();

    let listed: Vec<Value> = sets
        .iter()
        .map(|s| {
            let top: Vec<Value> = s
                .members
                .iter()
                .map(|(snp, alpha)| {
                    let v = members.next().unwrap_or_default();
                    json!({"snp_id": snp, "chr": v["chr"], "pos": v["pos"],
                           "alpha": json_f32(*alpha), "pip": v["pip"]})
                })
                .collect();
            json!({
                "trait": s.trait_name, "block": s.block, "cs": s.cs,
                "size": s.size, "coverage": json_f32(s.coverage), "top": top,
            })
        })
        .collect();
    summary["num_credible_sets"] = num_sets.into();
    summary["credible_sets"] = listed.into();
    summary["top_variants"] = top.into();
    Ok(summary)
}

struct Set {
    trait_name: Box<str>,
    block: i32,
    cs: i32,
    size: usize,
    /// the first members, (snp_id, α) in decreasing α order
    members: Vec<(Box<str>, f32)>,
    /// cumulative α of the set's last member
    coverage: f32,
}

/// An f32 as JSON, as it prints (0.9, not 0.8999999761581421); null if not
/// finite.
fn json_f32(v: f32) -> Value {
    v.to_string()
        .parse::<f64>()
        .map_or(Value::Null, Value::from)
}

/// The first [`MAX_SETS`] credible sets, each with its first
/// [`TOP_PER_SET`] members, and the number of sets in the file.
fn read_sets(path: &str) -> Result<(Vec<Set>, usize)> {
    let mut sets: Vec<Set> = Vec::new();
    let mut count = 0;
    // the (trait, block, cs) of the set being read
    let mut key: Option<(Box<str>, i32, i32)> = None;
    let names = ["trait", "block", "cs", "snp_id", "alpha", "cum_alpha"];
    for group in row_groups(path, Some(&names))? {
        let group = group?;
        let [(_, Str(traits)), (_, I32(blocks)), (_, I32(cs)), (_, Str(snps)), (_, F32(alpha)), (_, F32(cum))] =
            &group[..]
        else {
            bail!("{path}: columns {names:?} are not of the credible sets' types");
        };
        for i in 0..snps.len() {
            let this = (&*traits[i], blocks[i], cs[i]);
            if key.as_ref().map(|(t, b, c)| (&**t, *b, *c)) != Some(this) {
                count += 1;
                key = Some((traits[i].clone(), blocks[i], cs[i]));
                if count <= MAX_SETS {
                    sets.push(Set {
                        trait_name: traits[i].clone(),
                        block: blocks[i],
                        cs: cs[i],
                        size: 0,
                        members: vec![],
                        coverage: f32::NAN,
                    });
                }
            }
            if count <= MAX_SETS {
                if let Some(set) = sets.last_mut() {
                    set.size += 1;
                    set.coverage = cum[i];
                    if set.members.len() < TOP_PER_SET {
                        set.members.push((snps[i].clone(), alpha[i]));
                    }
                }
            }
        }
    }
    Ok((sets, count))
}

/// The place and PIP of every member listed in `sets` (in their order), and
/// the variants with the highest PIPs, streaming the results file once. A
/// member is null if its block has its name more than once: which one is
/// meant cannot be told.
fn read_results(path: &str, sets: &[Set]) -> Result<(Vec<Value>, Vec<Value>)> {
    // a variant may be in more than one set: one slot per (trait, block, snp)
    let mut position: HashMap<(&str, i32, &str), usize> = HashMap::new();
    let slots: Vec<usize> = sets
        .iter()
        .flat_map(|s| (s.members.iter()).map(|(snp, _)| (&*s.trait_name, s.block, &**snp)))
        .map(|key| {
            let next = position.len();
            *position.entry(key).or_insert(next)
        })
        .collect();
    // the rows of each slot: how many, and the last one
    let mut rows = vec![(0usize, Value::Null); position.len()];
    let mut top: Vec<(f32, Value)> = Vec::new();
    // lowest PIP still in `top` once it is full: anything at or below it is skipped
    let mut floor = f32::NEG_INFINITY;
    let names = [
        "chr",
        "pos",
        "trait",
        "block",
        "snp_id",
        "pip",
        "cs",
        "posterior_mean",
        "posterior_se",
    ];
    for group in row_groups(path, Some(&names))? {
        let group = group?;
        let [(_, Str(chr)), (_, I64(pos)), (_, Str(traits)), (_, I32(blocks)), (_, Str(snps)), (_, F32(pips)), (_, OptI32(cs)), (_, F32(mean)), (_, F32(se))] =
            &group[..]
        else {
            bail!("{path}: columns {names:?} are not of the results' types");
        };
        for i in 0..snps.len() {
            let value = pips[i];
            if let Some(&k) = position.get(&(&*traits[i], blocks[i], &*snps[i])) {
                let row = json!({"chr": chr[i], "pos": pos[i], "pip": json_f32(value)});
                rows[k] = (rows[k].0 + 1, row);
            }
            // a degenerate fit's NaN is no "top" variant
            if !value.is_finite() || value <= floor {
                continue;
            }
            top.push((
                value,
                json!({"trait": traits[i], "block": blocks[i], "chr": chr[i], "pos": pos[i],
                       "snp_id": snps[i], "pip": json_f32(value), "cs": cs[i],
                       "posterior_mean": json_f32(mean[i]),
                       "posterior_se": json_f32(se[i])}),
            ));
            if top.len() >= 4 * TOP_VARIANTS {
                floor = keep_top(&mut top);
            }
        }
    }
    keep_top(&mut top);
    let members = (slots.into_iter())
        .map(|k| match &rows[k] {
            (1, row) => row.clone(),
            _ => Value::Null,
        })
        .collect();
    Ok((members, top.into_iter().map(|(_, v)| v).collect()))
}

/// Keep the [`TOP_VARIANTS`] highest; their lowest value.
fn keep_top(top: &mut Vec<(f32, Value)>) -> f32 {
    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    top.truncate(TOP_VARIANTS);
    top.last().map_or(f32::NEG_INFINITY, |t| t.0)
}
