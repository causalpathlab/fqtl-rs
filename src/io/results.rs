use crate::io::text::{open_bgzf_writer, open_buf_reader};
use anyhow::{bail, ensure, Context, Result};
use log::{info, warn};
use rust_htslib::tpool::ThreadPool;
use std::io::{BufRead, Write};
use std::path::Path;

use crate::io::genotype::GenotypeMatrix;

/// A run's parameters: `{out}.parameters.json`.
pub const PARAMETERS_FILE: &str = "parameters.json";
/// A fine-mapping run's per-variant results: `{out}.results.bed.gz`.
pub const RESULTS_FILE: &str = "results.bed.gz";
/// A fine-mapping run's credible-set members: `{out}.credible_sets.tsv.gz`.
pub const CREDIBLE_SETS_FILE: &str = "credible_sets.tsv.gz";
/// NATTO's per-round history: `{out}.history.parquet`.
pub const HISTORY_FILE: &str = "history.parquet";

/// The path of a run's `file` (one of the `*_FILE` names): `{out}.{file}`.
pub fn output_path(out: &str, file: &str) -> String {
    format!("{out}.{file}")
}

/// The files of the run with prefix `out`: `{out}.*`, but not the files of
/// another run whose prefix starts with it (`{out}.v2.*` beside a
/// `{out}.v2.log`, `.cmd.sh` or `.parameters.json`).
pub fn output_files(out: &str) -> Result<Vec<String>> {
    let path = Path::new(out);
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    };
    let Some(base) = path.file_name().and_then(|b| b.to_str()) else {
        bail!("output '{out}' names no file");
    };
    if !dir.is_dir() {
        return Ok(vec![]);
    }
    let prefix = format!("{base}.");
    let names: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| format!("listing {}", dir.display()))?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with(&prefix))
        .collect();
    // longer prefixes of other runs, each with its own `.`
    let others: Vec<String> = names
        .iter()
        .filter_map(|n| RUN_MARKERS.iter().find_map(|m| n.strip_suffix(m)))
        .filter(|p| *p != base)
        .map(|p| format!("{p}."))
        .collect();
    let mut files: Vec<String> = names
        .into_iter()
        .filter(|n| !others.iter().any(|o| n.starts_with(o.as_str())))
        .map(|n| dir.join(n).to_string_lossy().into_owned())
        .collect();
    files.sort();
    Ok(files)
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
    /// any; written `L{effect + 1}`, else `.`.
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
    /// Single effect, 0-based (written `L{effect + 1}`).
    pub effect: usize,
    pub snp_idx: usize,
    pub alpha: f32,
    /// Sum of the set's alphas up to this member (members by decreasing alpha).
    pub cum_alpha: f32,
}

/// A credible-set label: `L{effect + 1}`, or `.` for none.
struct CsLabel(Option<usize>);

impl std::fmt::Display for CsLabel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(l) => write!(f, "L{}", l + 1),
            None => f.write_str("."),
        }
    }
}

/// Write variant-level fine-mapping results to a BED.GZ file.
///
/// Columns: `#chr start end snp_id {label_columns...} block pip cs
/// posterior_mean posterior_se z_marginal {extra_columns...}`; a credible
/// set is named by its labels, `block` and `cs`.
pub fn write_variant_results(
    out_file: &str,
    label_columns: &[&str],
    extra_columns: &[&str],
    rows: &[VariantRow],
    geno: &GenotypeMatrix,
    tpool: &ThreadPool,
) -> Result<()> {
    info!("Writing results to {}", out_file);

    let mut writer = open_bgzf_writer(out_file, Some(tpool))?;

    write!(writer, "#chr\tstart\tend\tsnp_id")?;
    for col in label_columns {
        write!(writer, "\t{}", col)?;
    }
    write!(
        writer,
        "\tblock\tpip\tcs\tposterior_mean\tposterior_se\tz_marginal"
    )?;
    for col in extra_columns {
        write!(writer, "\t{}", col)?;
    }
    writeln!(writer)?;

    for row in rows {
        let chr = &geno.chromosomes[row.snp_idx];
        let pos = geno.positions[row.snp_idx];
        let snp_id = &geno.snp_ids[row.snp_idx];

        write!(writer, "{}\t{}\t{}\t{}", chr, pos, pos + 1, snp_id)?;
        for label in &row.labels {
            write!(writer, "\t{}", label)?;
        }
        write!(
            writer,
            "\t{}\t{:.6}\t{}\t{:.6}\t{:.6}\t{:.4}",
            row.block,
            row.pip,
            CsLabel(row.cs),
            row.posterior_mean,
            row.posterior_se,
            row.z_marginal,
        )?;
        for v in &row.extra {
            write!(writer, "\t{:.6}", v)?;
        }
        writeln!(writer)?;
    }

    writer.flush()?;
    info!("Results written: {}", out_file);
    Ok(())
}

/// Write credible-set members to a TSV.GZ file.
///
/// Columns: `{label_columns...} block cs snp_id alpha cum_alpha`; a set is
/// identified by its labels, block and `cs`.
pub fn write_credible_sets(
    out_file: &str,
    label_columns: &[&str],
    rows: &[CredibleSetRow],
    geno: &GenotypeMatrix,
    tpool: &ThreadPool,
) -> Result<()> {
    let mut writer = open_bgzf_writer(out_file, Some(tpool))?;
    for col in label_columns {
        write!(writer, "{}\t", col)?;
    }
    writeln!(writer, "block\tcs\tsnp_id\talpha\tcum_alpha")?;
    for row in rows {
        for label in &row.labels {
            write!(writer, "{}\t", label)?;
        }
        writeln!(
            writer,
            "{}\t{}\t{}\t{:.6}\t{:.6}",
            row.block,
            CsLabel(Some(row.effect)),
            geno.snp_ids[row.snp_idx],
            row.alpha,
            row.cum_alpha,
        )?;
    }
    writer.flush()?;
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
const NOT_IN_RUN_KEY: [&str; 3] = ["output", "shard", "jobs"];

/// A key naming what a run computes: a hash of the command, this version,
/// its arguments (but for [`NOT_IN_RUN_KEY`]) and the size and modification
/// time of each input file they name. A string argument names an input file
/// if it is a file, or a PLINK prefix with `.bed`, `.bim` or `.fam` files.
/// Shards of one run on the same inputs share it.
pub fn compute_run_key(command: &str, args: &serde_json::Value) -> String {
    let mut args = args.clone();
    if let Some(map) = args.as_object_mut() {
        for key in NOT_IN_RUN_KEY {
            map.remove(key);
        }
    }
    let mut inputs = Vec::new();
    collect_input_files(&args, &mut inputs);
    let key = serde_json::json!({
        "command": command,
        "version": env!("CARGO_PKG_VERSION"),
        "args": args,
        "inputs": inputs,
    });
    // FNV-1a: stable across builds and platforms, unlike std's hasher
    let hash = key
        .to_string()
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    format!("{hash:016x}")
}

/// `[path, size, mtime seconds, mtime nanoseconds]` of every file the
/// strings in `value` name (see [`compute_run_key`]).
fn collect_input_files(value: &serde_json::Value, inputs: &mut Vec<serde_json::Value>) {
    use serde_json::Value;
    match value {
        Value::String(s) => {
            let names = [
                s.clone(),
                format!("{s}.bed"),
                format!("{s}.bim"),
                format!("{s}.fam"),
            ];
            for path in names {
                let Ok(meta) = std::fs::metadata(&path) else {
                    continue;
                };
                if !meta.is_file() {
                    continue;
                }
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .unwrap_or_default();
                inputs.push(serde_json::json!([
                    path,
                    meta.len(),
                    mtime.as_secs(),
                    mtime.subsec_nanos()
                ]));
            }
        }
        Value::Array(values) => values.iter().for_each(|v| collect_input_files(v, inputs)),
        Value::Object(map) => map.values().for_each(|v| collect_input_files(v, inputs)),
        _ => {}
    }
}

/// Merge the tables `inputs` (gzipped text with one header line, rows in
/// order of a `block` column) into `output`, rows in block order: each
/// block's rows as one input holds them. The headers must agree, and a block
/// may be in one input only. Returns the number of rows written.
pub fn merge_tables_by_block(
    inputs: &[String],
    output: &str,
    tpool: Option<&ThreadPool>,
) -> Result<usize> {
    ensure!(!inputs.is_empty(), "no tables to merge into {output}");
    let mut readers = Vec::with_capacity(inputs.len());
    let mut header: Option<String> = None;
    for path in inputs {
        let mut reader = open_buf_reader(path)?;
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .with_context(|| format!("reading {path}"))?;
        match &header {
            None => header = Some(line),
            Some(h) => ensure!(*h == line, "{path}: header differs from {}'s", inputs[0]),
        }
        readers.push(reader);
    }
    let header = header.unwrap_or_default();
    let block_col = header
        .trim_end_matches(['\n', '\r'])
        .split('\t')
        .position(|c| c == "block")
        .with_context(|| format!("{}: no block column", inputs[0]))?;

    // the next row of each input and its block
    let next_row = |i: usize, reader: &mut Box<dyn BufRead>| -> Result<Option<(usize, String)>> {
        let mut line = String::new();
        if reader
            .read_line(&mut line)
            .with_context(|| format!("reading {}", inputs[i]))?
            == 0
        {
            return Ok(None);
        }
        let block = line
            .trim_end_matches(['\n', '\r'])
            .split('\t')
            .nth(block_col)
            .and_then(|b| b.parse::<usize>().ok())
            .with_context(|| format!("{}: a row without a block: {line}", inputs[i]))?;
        Ok(Some((block, line)))
    };
    let mut heads = Vec::with_capacity(readers.len());
    for (i, reader) in readers.iter_mut().enumerate() {
        heads.push(next_row(i, reader)?);
    }

    let mut writer = open_bgzf_writer(output, tpool)?;
    writer.write_all(header.as_bytes())?;
    let mut rows = 0usize;
    // the block written last and the input it came from
    let mut last: Option<(usize, usize)> = None;
    // ties go to the first input, so a block in two inputs comes out of them
    // one after the other
    while let Some(i) = (0..heads.len())
        .filter(|&i| heads[i].is_some())
        .min_by_key(|&i| heads[i].as_ref().map(|(b, _)| *b))
    {
        // the input's rows of its next block, all at once
        while let Some((block, line)) = heads[i].take() {
            if let Some((b, j)) = last {
                ensure!(
                    b != block || i == j,
                    "block {block} is in both {} and {}",
                    inputs[j],
                    inputs[i]
                );
            }
            writer.write_all(line.as_bytes())?;
            rows += 1;
            last = Some((block, i));
            heads[i] = next_row(i, &mut readers[i])?;
            match &heads[i] {
                Some((next, _)) if *next == block => {}
                Some((next, _)) => {
                    ensure!(
                        *next > block,
                        "{}: rows are not in block order ({next} after {block})",
                        inputs[i]
                    );
                    break;
                }
                None => break,
            }
        }
    }
    writer.flush()?;
    info!("Merged {} tables into {output}: {rows} rows", inputs.len());
    Ok(rows)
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
        let base = key(json!({"pheno": input, "seed": 1, "output": "a", "jobs": 1}));
        assert_eq!(
            base,
            key(json!({"pheno": input, "seed": 1, "output": "b", "jobs": 8, "shard": "2/4"}))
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
    fn a_plink_prefix_is_an_input() {
        let dir = tempfile::tempdir().unwrap();
        let prefix = dir.path().join("geno").to_str().unwrap().to_owned();
        std::fs::write(format!("{prefix}.bim"), "a").unwrap();
        let key = || compute_run_key("fit-x", &json!({"bed-prefix": prefix}));
        let before = key();
        std::fs::write(format!("{prefix}.bim"), "ab").unwrap();
        assert_ne!(before, key());
    }

    fn write_gz(path: &str, text: &str) {
        crate::io::test_support::write_gz_members(Path::new(path), text, 1, true);
    }

    fn read_gz(path: &str) -> String {
        let mut text = String::new();
        std::io::Read::read_to_string(&mut open_buf_reader(path).unwrap(), &mut text).unwrap();
        text
    }

    #[test]
    fn tables_merge_in_block_order() {
        let dir = tempfile::tempdir().unwrap();
        let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
        write_gz(&p("a.gz"), "x\tblock\nr0\t0\nr0b\t0\nr3\t3\n");
        write_gz(&p("b.gz"), "x\tblock\nr1\t1\nr2\t2\nr4\t4\n");
        write_gz(&p("c.gz"), "x\tblock\n");
        let rows =
            merge_tables_by_block(&[p("a.gz"), p("b.gz"), p("c.gz")], &p("m.gz"), None).unwrap();
        assert_eq!(rows, 6);
        assert_eq!(
            read_gz(&p("m.gz")),
            "x\tblock\nr0\t0\nr0b\t0\nr1\t1\nr2\t2\nr3\t3\nr4\t4\n"
        );
    }

    #[test]
    fn tables_with_a_shared_block_or_another_header_are_not_merged() {
        let dir = tempfile::tempdir().unwrap();
        let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
        write_gz(&p("a.gz"), "x\tblock\nr0\t0\nr1\t1\n");
        write_gz(&p("b.gz"), "x\tblock\nr1\t1\n");
        write_gz(&p("c.gz"), "y\tblock\nr2\t2\n");
        write_gz(&p("d.gz"), "x\tblock\nr3\t3\nr2\t2\n");
        let merge = |inputs: &[&str]| {
            let inputs: Vec<String> = inputs.iter().map(|f| p(f)).collect();
            merge_tables_by_block(&inputs, &p("m.gz"), None)
                .unwrap_err()
                .to_string()
        };
        assert!(merge(&["a.gz", "b.gz"]).contains("block 1 is in both"));
        assert!(merge(&["a.gz", "c.gz"]).contains("header differs"));
        assert!(merge(&["a.gz", "d.gz"]).contains("not in block order"));
    }
}
