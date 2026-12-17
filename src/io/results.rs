use crate::io::parquet::{ColumnData, ColumnType, TableWriter};
use anyhow::{ensure, Context, Result};
use log::{info, warn};
use std::path::Path;

use crate::genomics::coordinates::canonical_chr;
use crate::io::genotype::GenotypeMatrix;
use crate::io::plink::PLINK_FILES;

/// A run's parameters: `{out}.parameters.json`.
pub const PARAMETERS_FILE: &str = "parameters.json";
/// A fine-mapping run's per-variant results: `{out}.results.parquet`.
pub const RESULTS_FILE: &str = "results.parquet";
/// A fine-mapping run's credible-set members: `{out}.credible_sets.parquet`.
pub const CREDIBLE_SETS_FILE: &str = "credible_sets.parquet";
/// NATTO's per-round history: `{out}.history.parquet`.
pub const HISTORY_FILE: &str = "history.parquet";
/// NATTO's selected effects: `{out}.effects.parquet`.
pub const EFFECTS_FILE: &str = "effects.parquet";

/// The tables a fine-mapping run may write.
pub const FIT_FILES: [&str; 4] = [RESULTS_FILE, CREDIBLE_SETS_FILE, EFFECTS_FILE, HISTORY_FILE];

/// The path of a run's `file` (one of the `*_FILE` names): `{out}.{file}`.
pub fn output_path(out: &str, file: &str) -> String {
    format!("{out}.{file}")
}

/// Refuse to start a run on `out` if any of its files exist: outputs are
/// never overwritten.
pub fn ensure_no_outputs(out: &str) -> Result<()> {
    let existing = output_files(out)?;
    ensure!(
        existing.is_empty(),
        "outputs are never overwritten, and {} exist on {out}: {}",
        existing.len(),
        existing
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    );
    Ok(())
}

/// The files of the run with prefix `out`: `{out}.*`, but not the files of
/// another run whose prefix starts with it (`{out}.v2.*` beside a
/// `{out}.v2.log`, `.cmd.sh` or `.parameters.json`).
pub fn output_files(out: &str) -> Result<Vec<String>> {
    let names = names_after(out)?;
    // longer prefixes of other runs, each with its own `.`
    let others: Vec<String> = names
        .iter()
        .filter_map(|n| RUN_MARKERS.iter().find_map(|m| n.strip_suffix(m)))
        .map(|p| format!("{p}."))
        .collect();
    Ok(names
        .iter()
        .filter(|n| !others.iter().any(|o| n.starts_with(o.as_str())))
        .map(|n| output_path(out, n))
        .collect())
}

/// The files there are of those a run on `out` would write: `{out}.` and one
/// of `names`, in which a `*` stands for any text.
pub fn existing_outputs(out: &str, names: &[&str]) -> Result<Vec<String>> {
    let mut files = Vec::new();
    for name in names {
        match name.split_once('*') {
            None => files.extend(Some(output_path(out, name)).filter(|f| Path::new(f).exists())),
            // only these need the folder listed
            Some((start, end)) => files.extend(
                (names_after(out)?.iter())
                    .filter(|f| f.strip_prefix(start).is_some_and(|f| f.ends_with(end)))
                    .map(|f| output_path(out, f)),
            ),
        }
    }
    Ok(files)
}

/// The names, after `{out}.`, of the files there are with that prefix, in
/// order.
fn names_after(out: &str) -> Result<Vec<String>> {
    let (dir, base) = match out.rsplit_once('/') {
        None => (".", out),
        Some(("", base)) => ("/", base),
        Some((dir, base)) => (dir, base),
    };
    ensure!(!base.is_empty(), "output '{out}' names no file");
    let dir = Path::new(dir);
    if !dir.is_dir() {
        return Ok(vec![]);
    }
    let prefix = format!("{base}.");
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter_map(|n| n.strip_prefix(&prefix).map(str::to_owned))
        .collect();
    names.sort();
    Ok(names)
}

/// Files every run started here or by fqtl itself leaves: they mark a prefix
/// as a run's.
pub const RUN_MARKERS: [&str; 3] = [".parameters.json", ".log", ".cmd.sh"];

/// A single row of variant-level fine-mapping results.
pub struct VariantRow {
    /// Global SNP index into the GenotypeMatrix
    pub snp_idx: usize,
    /// Label values for context columns (e.g. the trait name)
    pub labels: Vec<Box<str>>,
    /// The LD block (credible-set labels restart in every block).
    pub block: usize,
    pub pip: f32,
    /// The single effect (0-based) whose credible set holds the variant, if
    /// any; written as its number, `effect + 1`, else null.
    pub cs: Option<usize>,
    pub posterior_mean: f32,
    pub posterior_se: f32,
    pub z_marginal: f32,
    /// Method-specific values, one per `extra_columns` entry.
    pub extra: Vec<f32>,
}

/// One member of a credible set.
pub struct CredibleSetRow {
    pub labels: Vec<Box<str>>,
    pub block: usize,
    /// Single effect, 0-based (written as its number, `effect + 1`).
    pub effect: usize,
    pub snp_idx: usize,
    pub alpha: f32,
    /// Sum of the set's alphas up to this member (members by decreasing alpha).
    pub cum_alpha: f32,
}

/// Write `rows` (in block order) as a parquet table of `schema`'s columns,
/// one row group per block (see [`TableWriter`]), with bloom filters on
/// `snp_id` and the label columns; `columns` builds one block's columns from
/// its rows, so only one block is copied at a time.
fn write_rows_by_block<R>(
    out_file: &str,
    schema: &[(&str, ColumnType)],
    label_columns: &[&str],
    rows: &[R],
    block: impl Fn(&R) -> usize,
    columns: impl Fn(&[R]) -> Vec<ColumnData>,
) -> Result<()> {
    let bloom: Vec<&str> = std::iter::once("snp_id")
        .chain(label_columns.iter().copied())
        .collect();
    let mut writer = TableWriter::create(out_file, schema, &bloom)?;
    for group in rows.chunk_by(|a, b| block(a) == block(b)) {
        let group = columns(group);
        writer.write_row_group(&group.iter().map(ColumnData::as_column).collect::<Vec<_>>())?;
    }
    writer.close()
}

/// The columns of `rows`' labels: column `k` holds each row's `k`th label.
fn label_values<R>(rows: &[R], labels: impl Fn(&R) -> &[Box<str>], num: usize) -> Vec<ColumnData> {
    (0..num)
        .map(|k| ColumnData::Str(rows.iter().map(|r| labels(r)[k].clone()).collect()))
        .collect()
}

/// Every row's labels must match the label columns.
fn check_labels<'a>(
    out_file: &str,
    label_columns: &[&str],
    mut labels: impl Iterator<Item = &'a [Box<str>]>,
) -> Result<()> {
    ensure!(
        labels.all(|l| l.len() == label_columns.len()),
        "{out_file}: a row without one label per column {label_columns:?}"
    );
    Ok(())
}

/// The columns of a results table ([`write_variant_results`]): `chr pos
/// snp_id {label_columns...} block pip cs posterior_mean posterior_se
/// z_marginal {extra_columns...}`.
pub fn results_schema<'a>(
    label_columns: &[&'a str],
    extra_columns: &[&'a str],
) -> Vec<(&'a str, ColumnType)> {
    use ColumnType::{OptI32, Str, F32, I32, I64};
    [("chr", Str), ("pos", I64), ("snp_id", Str)]
        .into_iter()
        .chain(label_columns.iter().map(|&n| (n, Str)))
        .chain([
            ("block", I32),
            ("pip", F32),
            ("cs", OptI32),
            ("posterior_mean", F32),
            ("posterior_se", F32),
            ("z_marginal", F32),
        ])
        .chain(extra_columns.iter().map(|&n| (n, F32)))
        .collect()
}

/// The columns of a credible-sets table ([`write_credible_sets`]):
/// `{label_columns...} block cs snp_id alpha cum_alpha`.
pub fn credible_sets_schema<'a>(label_columns: &[&'a str]) -> Vec<(&'a str, ColumnType)> {
    use ColumnType::{Str, F32, I32};
    label_columns
        .iter()
        .map(|&n| (n, Str))
        .chain([
            ("block", I32),
            ("cs", I32),
            ("snp_id", Str),
            ("alpha", F32),
            ("cum_alpha", F32),
        ])
        .collect()
}

/// Write variant-level fine-mapping results as parquet, one row group per
/// LD block, with bloom filters on `snp_id` and the label columns; the
/// columns are [`results_schema`]'s. `pos` is the variant's position as in
/// its `.bim` (1-based); `cs` is the number (1, 2, …) of the effect whose
/// credible set holds the variant, null if none, so (labels, block, cs)
/// names a set.
pub fn write_variant_results(
    out_file: &str,
    label_columns: &[&str],
    extra_columns: &[&str],
    rows: &[VariantRow],
    geno: &GenotypeMatrix,
) -> Result<()> {
    info!("Writing results to {}", out_file);
    check_labels(
        out_file,
        label_columns,
        rows.iter().map(|r| r.labels.as_slice()),
    )?;
    ensure!(
        rows.iter().all(|r| r.extra.len() == extra_columns.len()),
        "{out_file}: a row without one value per column {extra_columns:?}"
    );
    write_rows_by_block(
        out_file,
        &results_schema(label_columns, extra_columns),
        label_columns,
        rows,
        |r| r.block,
        |rows| {
            let f32_of =
                |f: &dyn Fn(&VariantRow) -> f32| ColumnData::F32(rows.iter().map(f).collect());
            let mut cols = vec![
                ColumnData::Str(
                    rows.iter()
                        .map(|r| geno.chromosomes[r.snp_idx].clone())
                        .collect(),
                ),
                ColumnData::I64(
                    rows.iter()
                        .map(|r| geno.positions[r.snp_idx] as i64)
                        .collect(),
                ),
                ColumnData::Str(
                    rows.iter()
                        .map(|r| geno.snp_ids[r.snp_idx].clone())
                        .collect(),
                ),
            ];
            cols.extend(label_values(rows, |r| &r.labels, label_columns.len()));
            cols.extend([
                ColumnData::I32(rows.iter().map(|r| r.block as i32).collect()),
                f32_of(&|r| r.pip),
                ColumnData::OptI32(rows.iter().map(|r| r.cs.map(|l| l as i32 + 1)).collect()),
                f32_of(&|r| r.posterior_mean),
                f32_of(&|r| r.posterior_se),
                f32_of(&|r| r.z_marginal),
            ]);
            cols.extend((0..extra_columns.len()).map(|k| f32_of(&|r| r.extra[k])));
            cols
        },
    )?;
    info!("Results written: {}", out_file);
    Ok(())
}

/// Write credible-set members as parquet, one row group per LD block, with
/// bloom filters on `snp_id` and the label columns; the columns are
/// [`credible_sets_schema`]'s, a set named by its labels, `block` and `cs`
/// (the effect's number, as in the results).
pub fn write_credible_sets(
    out_file: &str,
    label_columns: &[&str],
    rows: &[CredibleSetRow],
    geno: &GenotypeMatrix,
) -> Result<()> {
    check_labels(
        out_file,
        label_columns,
        rows.iter().map(|r| r.labels.as_slice()),
    )?;
    write_rows_by_block(
        out_file,
        &credible_sets_schema(label_columns),
        label_columns,
        rows,
        |r| r.block,
        |rows| {
            let mut cols = label_values(rows, |r| &r.labels, label_columns.len());
            cols.extend([
                ColumnData::I32(rows.iter().map(|r| r.block as i32).collect()),
                ColumnData::I32(rows.iter().map(|r| r.effect as i32 + 1).collect()),
                ColumnData::Str(
                    rows.iter()
                        .map(|r| geno.snp_ids[r.snp_idx].clone())
                        .collect(),
                ),
                ColumnData::F32(rows.iter().map(|r| r.alpha).collect()),
                ColumnData::F32(rows.iter().map(|r| r.cum_alpha).collect()),
            ]);
            cols
        },
    )?;
    info!("Credible sets written: {}", out_file);
    Ok(())
}

/// Write `{out}.parameters.json`: `command`, `version` (this crate's),
/// `args` (the command's arguments, as given or defaulted), then the keys of
/// the run's own `summary` (a JSON object). Written after a run, so nothing in
/// the summary fails it: a summary key that would shadow a shared key, or a
/// summary that is not an object, is left out with a warning.
pub fn write_parameters(
    out: &str,
    command: &str,
    run_key: &str,
    args: serde_json::Value,
    summary: serde_json::Value,
) -> Result<()> {
    let mut params = serde_json::Map::new();
    params.insert("command".into(), command.into());
    params.insert("version".into(), env!("CARGO_PKG_VERSION").into());
    params.insert("run_key".into(), run_key.into());
    params.insert("args".into(), args);
    match summary {
        serde_json::Value::Object(summary) => {
            for (key, value) in summary {
                if params.contains_key(&key) {
                    warn!("{command}: summary key '{key}' is reserved; left out");
                } else {
                    params.insert(key, value);
                }
            }
        }
        other => warn!("{command}: summary is not a JSON object; left out: {other}"),
    }
    write_parameters_json(out, &params.into())
}

/// Write `params` as `{out}.parameters.json`, replacing the empty file of
/// `fqtl`'s claim on the prefix.
pub fn write_parameters_json(out: &str, params: &serde_json::Value) -> Result<()> {
    let param_file = output_path(out, PARAMETERS_FILE);
    std::fs::write(&param_file, serde_json::to_string_pretty(params)?)
        .with_context(|| format!("writing {param_file}"))?;
    info!("Wrote parameters: {param_file}");
    Ok(())
}

/// Read a finished run's `{out}.parameters.json`.
pub fn read_parameters(out: &str) -> Result<serde_json::Value> {
    let path = output_path(out, PARAMETERS_FILE);
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading {path}: has the run finished?"))?;
    ensure!(
        !text.trim().is_empty(),
        "{out}: the run has not finished ({path} is empty until it does)"
    );
    serde_json::from_str(&text).with_context(|| format!("parsing {path}"))
}

/// Arguments that say where a run writes, which part of it runs, or how fast,
/// but not what it computes: left out of the run key, so the shards of one
/// run share it.
pub const NOT_IN_RUN_KEY: [&str; 3] = ["output", "shard", "threads"];

/// Arguments that take the output prefix of a finished run, whose parameters
/// file is then an input.
const RUN_PREFIX_ARGS: [&str; 2] = ["single-trait", "multi-trait"];

/// Stands for the fitted chromosome (the `chromosome` argument) in an input
/// path, e.g. a leave-one-chromosome-out covariate table.
pub const CHROMOSOME_PLACEHOLDER: &str = "{chr}";

/// A key naming what a run computes: a hash of the command, this version,
/// its arguments (but for `NOT_IN_RUN_KEY`) and the size and modification
/// time of each input file they name. A string argument names an input file
/// if it is a file, or a PLINK prefix with `.bed`, `.bim` or `.fam` files,
/// once [`CHROMOSOME_PLACEHOLDER`] is replaced by the `chromosome` argument;
/// those that take a finished run's prefix name its parameters file. Shards of one run on the same inputs share it.
pub fn compute_run_key(command: &str, args: &serde_json::Value) -> String {
    let mut args = args.clone();
    if let Some(map) = args.as_object_mut() {
        for key in NOT_IN_RUN_KEY {
            map.remove(key);
        }
    }
    let inputs: Vec<serde_json::Value> = (input_files(&args).into_iter())
        .filter_map(|path| {
            let meta = std::fs::metadata(&path).ok()?;
            let mtime = (meta.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .unwrap_or_default();
            Some(serde_json::json!([
                path,
                meta.len(),
                mtime.as_secs(),
                mtime.subsec_nanos()
            ]))
        })
        .collect();
    let key = serde_json::json!({
        "command": command,
        "version": env!("CARGO_PKG_VERSION"),
        "args": args,
        "inputs": inputs,
    });
    compute_fnv_key(key.to_string().bytes())
}

/// FNV-1a (64 bits, in hex) of `bytes`: stable across builds and platforms,
/// unlike std's hasher.
pub fn compute_fnv_key(bytes: impl IntoIterator<Item = u8>) -> String {
    let hash = bytes.into_iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// `path` with [`CHROMOSOME_PLACEHOLDER`] replaced by the canonical name of
/// `chromosome` (`chr1` → `1`, `23` → `X`), as genotypes name it.
pub fn resolve_chromosome_path(path: &str, chromosome: &str) -> String {
    path.replace(CHROMOSOME_PLACEHOLDER, canonical_chr(chromosome))
}

/// Every file the strings in a command's `args` name (see
/// [`compute_run_key`]), but for those of its output prefix.
pub fn input_files(args: &serde_json::Value) -> Vec<String> {
    let mut inputs = Vec::new();
    for (key, value) in args.as_object().into_iter().flatten() {
        if NOT_IN_RUN_KEY.contains(&key.as_str()) {
            continue;
        }
        if RUN_PREFIX_ARGS.contains(&key.as_str()) {
            inputs.extend((value.as_str()).map(|prefix| output_path(prefix, PARAMETERS_FILE)));
        } else {
            collect_input_files(value, args["chromosome"].as_str(), &mut inputs);
        }
    }
    inputs
}

fn collect_input_files(
    value: &serde_json::Value,
    chromosome: Option<&str>,
    inputs: &mut Vec<String>,
) {
    use serde_json::Value;
    match value {
        Value::String(s) => {
            let s = chromosome.map_or_else(|| s.clone(), |c| resolve_chromosome_path(s, c));
            let plink = PLINK_FILES.map(|f| output_path(&s, f));
            let names = std::iter::once(s).chain(plink);
            inputs.extend(names.filter(|p| Path::new(p).is_file()));
        }
        Value::Array(values) => values
            .iter()
            .for_each(|v| collect_input_files(v, chromosome, inputs)),
        Value::Object(map) => map
            .values()
            .for_each(|v| collect_input_files(v, chromosome, inputs)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parameters_hold_command_version_args_then_the_summary() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("run").to_str().unwrap().to_owned();
        write_parameters(
            &out,
            "fit-x",
            "k",
            json!({"seed": 1}),
            json!({"num_blocks": 2}),
        )
        .unwrap();
        let text = std::fs::read_to_string(format!("{out}.parameters.json")).unwrap();
        let got: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            got,
            json!({"command": "fit-x", "version": env!("CARGO_PKG_VERSION"),
                   "run_key": "k", "args": {"seed": 1}, "num_blocks": 2})
        );
    }

    #[test]
    fn a_summary_cannot_shadow_the_shared_keys() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("run").to_str().unwrap().to_owned();
        let read = || -> serde_json::Value {
            serde_json::from_str(
                &std::fs::read_to_string(format!("{out}.parameters.json")).unwrap(),
            )
            .unwrap()
        };
        write_parameters(
            &out,
            "fit-x",
            "k",
            json!({"seed": 1}),
            json!({"args": 2, "n": 3}),
        )
        .unwrap();
        assert_eq!(read()["args"], json!({"seed": 1}));
        assert_eq!(read()["n"], 3);
        write_parameters(&out, "fit-x", "k", json!({}), json!([1])).unwrap();
        assert_eq!(read().as_object().unwrap().len(), 4);
    }

    #[test]
    fn the_run_key_follows_what_a_run_computes() {
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("in.tsv");
        std::fs::write(&input, "a").unwrap();
        let input = input.to_str().unwrap();
        let key = |args: serde_json::Value| compute_run_key("fit-x", &args);
        let base = key(json!({"pheno": input, "seed": 1, "output": "a", "threads": 1}));
        assert_eq!(
            base,
            key(json!({"pheno": input, "seed": 1, "output": "b", "threads": 8, "shard": "2/4"}))
        );
        assert_ne!(base, key(json!({"pheno": input, "seed": 2})));
        assert_ne!(
            base,
            compute_run_key("fit-y", &json!({"pheno": input, "seed": 1}))
        );
        std::fs::write(input, "ab").unwrap();
        assert_ne!(
            base,
            key(json!({"pheno": input, "seed": 1})),
            "the input changed"
        );
    }

    #[test]
    fn a_chr_path_names_the_fitted_chromosomes_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = |c: &str| dir.path().join(format!("pcs.loco-{c}.tsv"));
        std::fs::write(path("22"), "a").unwrap();
        let template = path("{chr}").to_str().unwrap().to_owned();
        let key = || {
            compute_run_key(
                "fit-x",
                &json!({"covar": [template], "chromosome": "chr22"}),
            )
        };
        let before = key();
        std::fs::write(path("21"), "ab").unwrap();
        assert_eq!(before, key(), "another chromosome's file");
        std::fs::write(path("22"), "ab").unwrap();
        assert_ne!(before, key());
    }

    #[test]
    fn a_plink_prefix_is_an_input() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("geno").to_str().unwrap().to_owned();
        std::fs::write(format!("{prefix}.bim"), "a").unwrap();
        let key = || compute_run_key("fit-x", &json!({"bed-prefix": prefix}));
        let before = key();
        std::fs::write(format!("{prefix}.bim"), "ab").unwrap();
        assert_ne!(before, key());
    }

    #[test]
    fn a_finished_fit_is_an_input_of_a_command_that_takes_one() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("fit").to_str().unwrap().to_owned();
        let file = output_path(&prefix, PARAMETERS_FILE);
        std::fs::write(&file, "a").unwrap();
        let key = |flag: &str| compute_run_key("switch", &json!({flag: prefix}));
        let before = ["single-trait", "multi-trait", "bed-prefix"].map(key);
        std::fs::write(&file, "ab").unwrap();
        let after = ["single-trait", "multi-trait", "bed-prefix"].map(key);
        assert_ne!(before[0], after[0]);
        assert_ne!(before[1], after[1]);
        // its genotypes may share the prefix, but the run is not one's input
        assert_eq!(before[2], after[2]);
    }
}
