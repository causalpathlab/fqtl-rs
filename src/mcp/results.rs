//! `results`: a finished run's parameters, credible sets and top variants,
//! read from its output files.

use anyhow::{bail, Context, Result};
use fqtl_rs::io::parquet::{for_each_row_group, ColumnData};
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
        return Ok(summary); // not a fine-mapping run
    }
    let (sets, num_sets) = if Path::new(&sets_file).is_file() {
        read_sets(&sets_file)?
    } else {
        (vec![], 0)
    };
    let (pip, top) = read_results(&results_file, &sets)?;
    let mut pip = pip.into_iter();

    let listed: Vec<Value> = sets
        .iter()
        .map(|s| {
            let top: Vec<Value> = s
                .members
                .iter()
                .map(|(snp, alpha)| {
                    json!({"snp_id": snp, "alpha": alpha,
                           "pip": pip.next().flatten()})
                })
                .collect();
            json!({
                "trait": s.trait_name, "block": s.block, "cs": s.cs,
                "size": s.size, "coverage": s.coverage, "top": top,
            })
        })
        .collect();
    summary["num_credible_sets"] = num_sets.into();
    summary["credible_sets"] = listed.into();
    summary["top_variants"] = top.into();
    Ok(summary)
}

struct Set {
    trait_name: String,
    block: String,
    cs: String,
    size: usize,
    /// the first members, (snp_id, α) in decreasing α order
    members: Vec<(String, f64)>,
    /// cumulative α of the set's last member
    coverage: Option<f64>,
}

/// Stream a parquet table a row group at a time, calling `row` with each
/// row's values of the columns `names` (as text; "" where the table lacks
/// the column). The first `required` names must be columns.
fn for_each_row<const N: usize>(
    path: &str,
    names: [&str; N],
    required: usize,
    mut row: impl FnMut([&str; N]) -> Result<()>,
) -> Result<()> {
    let mut checked = false;
    let mut row_no = 0;
    let mut buf: [String; N] = std::array::from_fn(|_| String::new());
    for_each_row_group(path, Some(&names), |group| {
        // where each name is in the row group's columns
        let at = names.map(|n| group.iter().position(|(c, _)| c.as_ref() == n));
        if !checked {
            if let Some(k) = (0..required).find(|&k| at[k].is_none()) {
                bail!("{path}: no {} column", names[k]);
            }
            checked = true;
        }
        let rows = group.first().map_or(0, |(_, d)| d.as_column().len());
        for i in 0..rows {
            for (k, slot) in at.iter().enumerate() {
                buf[k].clear();
                if let Some(c) = slot {
                    use std::fmt::Write;
                    match &group[*c].1 {
                        ColumnData::Str(d) => buf[k].push_str(&d[i]),
                        ColumnData::F32(d) => write!(buf[k], "{}", d[i])?,
                        ColumnData::I32(d) => write!(buf[k], "{}", d[i])?,
                        ColumnData::I64(d) => write!(buf[k], "{}", d[i])?,
                    }
                }
            }
            row_no += 1;
            row(std::array::from_fn(|k| buf[k].as_str()))
                .with_context(|| format!("{path}: row {row_no}"))?;
        }
        Ok(())
    })
}

/// The first [`MAX_SETS`] credible sets, each with its first
/// [`TOP_PER_SET`] members, and the number of sets in the file.
fn read_sets(path: &str) -> Result<(Vec<Set>, usize)> {
    let mut sets: Vec<Set> = Vec::new();
    let mut count = 0;
    // the (trait, block, cs) of the set being read
    let mut key = [String::new(), String::new(), String::new()];
    let names = ["block", "cs", "snp_id", "alpha", "trait", "cum_alpha"];
    for_each_row(path, names, 4, |[block, cs, snp, alpha, trait_name, cum]| {
        let alpha: f64 = alpha.parse().context("alpha")?;
        if count == 0 || key != [trait_name, block, cs] {
            count += 1;
            key = [trait_name.into(), block.into(), cs.into()];
            if count <= MAX_SETS {
                sets.push(Set {
                    trait_name: trait_name.into(),
                    block: block.into(),
                    cs: cs.into(),
                    size: 0,
                    members: vec![],
                    coverage: None,
                });
            }
        }
        if count <= MAX_SETS {
            if let Some(set) = sets.last_mut() {
                set.size += 1;
                set.coverage = cum.parse().ok();
                if set.members.len() < TOP_PER_SET {
                    set.members.push((snp.into(), alpha));
                }
            }
        }
        Ok(())
    })?;
    Ok((sets, count))
}

/// The PIP of every member listed in `sets` (in their order), and the
/// variants with the highest PIPs, streaming the results file once.
fn read_results(path: &str, sets: &[Set]) -> Result<(Vec<Option<f64>>, Vec<Value>)> {
    // a variant may be in more than one set: one slot per (trait, snp)
    let mut position: HashMap<(&str, &str), usize> = HashMap::new();
    let slots: Vec<usize> = sets
        .iter()
        .flat_map(|s| {
            s.members
                .iter()
                .map(|(snp, _)| (s.trait_name.as_str(), snp.as_str()))
        })
        .map(|key| {
            let next = position.len();
            *position.entry(key).or_insert(next)
        })
        .collect();
    let mut pip = vec![None; position.len()];
    let mut top: Vec<(f64, Value)> = Vec::new();
    // lowest PIP still in `top` once it is full: anything at or below it is skipped
    let mut floor = f64::NEG_INFINITY;
    let names = [
        "snp_id",
        "pip",
        "trait",
        "cs",
        "posterior_mean",
        "posterior_se",
    ];
    for_each_row(path, names, 2, |[snp, value, trait_name, cs, mean, se]| {
        let value: f64 = value.parse().context("pip")?;
        if let Some(&k) = position.get(&(trait_name, snp)) {
            pip[k] = Some(value);
        }
        // a degenerate fit's NaN is no "top" variant
        if !value.is_finite() || value <= floor {
            return Ok(());
        }
        top.push((
            value,
            json!({"trait": trait_name, "snp_id": snp, "pip": value, "cs": cs,
                   "posterior_mean": mean.parse::<f64>().ok(),
                   "posterior_se": se.parse::<f64>().ok()}),
        ));
        if top.len() >= 4 * TOP_VARIANTS {
            floor = keep_top(&mut top);
        }
        Ok(())
    })?;
    keep_top(&mut top);
    let pip = slots.into_iter().map(|k| pip[k]).collect();
    Ok((pip, top.into_iter().map(|(_, v)| v).collect()))
}

/// Keep the [`TOP_VARIANTS`] highest; their lowest value.
fn keep_top(top: &mut Vec<(f64, Value)>) -> f64 {
    top.sort_by(|a, b| b.0.total_cmp(&a.0));
    top.truncate(TOP_VARIANTS);
    top.last().map_or(f64::NEG_INFINITY, |t| t.0)
}
