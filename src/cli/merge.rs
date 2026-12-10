//! `merge`: join the shards of one run (`--shard I/N`) into that run's
//! outputs, as if it had run whole.

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

use fqtl_rs::io::parquet::merge_tables_by_block as merge_parquet_by_block;
use fqtl_rs::io::results::{
    merge_tables_by_block, output_files, output_path, read_parameters, RUN_MARKERS,
};

use super::common::Shard;

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct MergeArgs {
    #[arg(
        required = true,
        num_args = 1..,
        value_name = "SHARD_PREFIX",
        help = "Output prefix of every shard: {output}.shard-I-of-N"
    )]
    pub shards: Vec<Box<str>>,

    #[arg(
        short,
        long,
        help_heading = "Run",
        help = "Output file prefix of the merged run"
    )]
    pub output: Box<str>,
}

/// The parameters keys every run has; the rest are the run's own summary.
const SHARED_KEYS: [&str; 4] = ["command", "version", "run_key", "args"];

/// Check the shards, merge their files into `{output}.*`, and return the
/// merged parameters: the shards' own, with `args.shard` null, `args.output`
/// the merged prefix, and `shards` the number of shards.
pub fn run(args: &MergeArgs) -> Result<Value> {
    let mut shards = args
        .shards
        .iter()
        .map(|prefix| read_shard(prefix))
        .collect::<Result<Vec<_>>>()?;
    let count = check_shards(&shards)?;
    shards.sort_by_key(|s| s.shard.index);
    let out = args.output.as_ref();

    let params: Vec<&Value> = shards.iter().map(|s| &s.params).collect();
    let mut merged = merge_parameters(&params)?;
    merged["args"]["shard"] = Value::Null;
    merged["args"]["output"] = out.into();
    merged["shards"] = count.into();

    let files = shard_files(&shards)?;
    let tpool = rust_htslib::tpool::ThreadPool::new(rayon::current_num_threads().max(1) as u32)?;
    for (k, file) in files.iter().enumerate() {
        let inputs: Vec<String> = shards
            .iter()
            .map(|s| output_path(&s.prefix, file))
            .collect();
        let merged_file = output_path(out, file);
        let done = if file.ends_with(".parquet") {
            merge_parquet_by_block(&inputs, &merged_file)
        } else {
            merge_tables_by_block(&inputs, &merged_file, Some(&tpool))
        };
        if let Err(e) = done {
            // no partial run left behind
            for file in &files[..=k] {
                let _ = std::fs::remove_file(output_path(out, file));
            }
            return Err(e);
        }
    }
    log::info!("merged {count} shards into {out}");
    Ok(merged)
}

/// The files the shards wrote, by name after the prefix (`results.bed.gz`),
/// but for those every run has (parameters, MCP's log and replay script).
/// Every shard must have the same ones, each a block-ordered table: gzipped
/// text or parquet.
fn shard_files(shards: &[ShardRun]) -> Result<Vec<String>> {
    let names = |prefix: &str| -> Result<BTreeSet<String>> {
        let base = Path::new(prefix)
            .file_name()
            .and_then(|b| b.to_str())
            .with_context(|| format!("shard '{prefix}' names no file"))?;
        let prefix_dot = format!("{base}.");
        Ok(output_files(prefix)?
            .iter()
            .filter_map(|f| {
                Path::new(f)
                    .file_name()?
                    .to_str()?
                    .strip_prefix(&prefix_dot)
            })
            .filter(|name| !RUN_MARKERS.contains(&format!(".{name}").as_str()))
            .map(str::to_owned)
            .collect())
    };
    let Some(first) = shards.first() else {
        bail!("no shards to merge");
    };
    let files = names(&first.prefix)?;
    for s in &shards[1..] {
        let other = names(&s.prefix)?;
        if let Some(f) = files.symmetric_difference(&other).next() {
            bail!(
                "{} and {} wrote different files ({f} is in one only)",
                first.prefix,
                s.prefix
            );
        }
    }
    if let Some(f) = files
        .iter()
        .find(|f| !f.ends_with(".gz") && !f.ends_with(".parquet"))
    {
        bail!(
            "{}.{f}: only gzipped text and parquet tables merge",
            first.prefix
        );
    }
    ensure!(!files.is_empty(), "{}: no files to merge", first.prefix);
    Ok(files.into_iter().collect())
}

/// One shard's prefix, its `I/N` and its parameters.
struct ShardRun {
    prefix: String,
    shard: Shard,
    params: Value,
}

fn read_shard(prefix: &str) -> Result<ShardRun> {
    let params = read_parameters(prefix)?;
    let shard = params["args"]["shard"]
        .as_str()
        .with_context(|| format!("{prefix} is not a shard of a run (no --shard)"))?
        .parse::<Shard>()?;
    Ok(ShardRun {
        prefix: prefix.to_owned(),
        shard,
        params,
    })
}

/// The shards must be of one run (the same command, version and run key) and
/// be all of it, each once. Returns the number of shards.
fn check_shards(shards: &[ShardRun]) -> Result<usize> {
    let Some(first) = shards.first() else {
        bail!("no shards to merge");
    };
    for s in shards {
        for key in ["command", "version", "run_key"] {
            ensure!(
                s.params[key] == first.params[key],
                "{} and {} are not shards of one run: their {key} differs ({} vs {}){}",
                first.prefix,
                s.prefix,
                first.params[key],
                s.params[key],
                differing_args(&first.params["args"], &s.params["args"])
            );
        }
        ensure!(
            s.shard.count == first.shard.count,
            "{} is shard {} but {} is shard {}",
            first.prefix,
            first.shard,
            s.prefix,
            s.shard
        );
    }
    let count = first.shard.count;
    let mut seen: HashMap<usize, &str> = HashMap::default();
    for s in shards {
        if let Some(other) = seen.insert(s.shard.index, &s.prefix) {
            bail!("shard {} is given twice: {other} and {}", s.shard, s.prefix);
        }
    }
    let missing: Vec<String> = (1..=count)
        .filter(|i| !seen.contains_key(i))
        .map(|index| Shard { index, count }.to_string())
        .collect();
    ensure!(
        missing.is_empty(),
        "missing shard {} (of {} given)",
        missing.join(", "),
        shards.len()
    );
    Ok(count)
}

/// `; arguments differ: a, b` naming the arguments (but `shard`) that differ.
fn differing_args(a: &Value, b: &Value) -> String {
    let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
        return String::new();
    };
    let keys: Vec<&str> = a
        .keys()
        .chain(b.keys().filter(|k| !a.contains_key(*k)))
        .filter(|k| k.as_str() != "shard" && a.get(*k) != b.get(*k))
        .map(String::as_str)
        .collect();
    if keys.is_empty() {
        String::new()
    } else {
        format!("; arguments that differ: {}", keys.join(", "))
    }
}

/// The first shard's parameters, with each summary key the shards disagree on
/// merged: lists are joined, each item once, and items of a block in block
/// order (as one whole run lists them). Any other disagreement is an error.
fn merge_parameters(params: &[&Value]) -> Result<Value> {
    let mut merged = params
        .first()
        .and_then(|p| p.as_object())
        .context("a shard's parameters are not a JSON object")?
        .clone();
    let keys: BTreeSet<&String> = merged.keys().collect();
    for p in params {
        let other: BTreeSet<&String> = p
            .as_object()
            .context("a shard's parameters are not a JSON object")?
            .keys()
            .collect();
        if let Some(key) = keys.symmetric_difference(&other).next() {
            bail!("the shards' parameters differ: {key} is in some only");
        }
    }
    for (key, value) in merged.iter_mut() {
        if SHARED_KEYS.contains(&key.as_str()) || params.iter().all(|p| p[key] == *value) {
            continue;
        }
        let mut seen: HashSet<String> = HashSet::default();
        let mut items: Vec<Value> = Vec::new();
        for p in params {
            let list = p[key]
                .as_array()
                .with_context(|| format!("the shards disagree on {key}"))?;
            for item in list {
                if seen.insert(item.to_string()) {
                    items.push(item.clone());
                }
            }
        }
        // stable: a block's items keep their order
        items.sort_by_key(|item| item.get("block").and_then(Value::as_u64));
        if key == "skipped_traits" {
            // a whole run skips a trait once, at the first block it fails in
            let mut traits: HashSet<String> = HashSet::default();
            items.retain(|item| traits.insert(item["trait"].to_string()));
        }
        *value = Value::Array(items);
    }
    Ok(Value::Object(merged))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn shard(prefix: &str, i: usize, n: usize, run_key: &str) -> ShardRun {
        ShardRun {
            prefix: prefix.into(),
            shard: Shard { index: i, count: n },
            params: json!({"command": "fit-x", "version": "1", "run_key": run_key,
                           "args": {"seed": run_key, "shard": format!("{i}/{n}")}}),
        }
    }

    #[test]
    fn shards_must_be_one_whole_run_each_once() {
        let err = |shards: &[ShardRun]| check_shards(shards).unwrap_err().to_string();
        assert_eq!(
            check_shards(&[shard("a", 2, 2, "k"), shard("b", 1, 2, "k")]).unwrap(),
            2
        );
        assert!(err(&[shard("a", 1, 3, "k")]).contains("missing shard 2/3, 3/3"));
        let twice = err(&[shard("a", 1, 2, "k"), shard("b", 1, 2, "k")]);
        assert!(
            twice.contains("shard 1/2 is given twice: a and b"),
            "{twice}"
        );
        let other = err(&[shard("a", 1, 2, "k"), shard("b", 2, 2, "j")]);
        assert!(other.contains("run_key differs"), "{other}");
        assert!(other.contains("arguments that differ: seed"), "{other}");
        assert!(err(&[shard("a", 1, 2, "k"), shard("b", 2, 3, "k")]).contains("shard 2/3"));
    }

    #[test]
    fn summaries_merge_lists_in_block_order() {
        let a = json!({"command": "c", "args": {"shard": "1/2"}, "num_blocks": 3,
                       "traits": [{"block": 0, "trait": "t"}, {"block": 2, "trait": "t"}],
                       "skipped_traits": [{"trait": "u"}]});
        let b = json!({"command": "c", "args": {"shard": "2/2"}, "num_blocks": 3,
                       "traits": [{"block": 1, "trait": "t"}],
                       "skipped_traits": [{"trait": "u"}]});
        let merged = merge_parameters(&[&a, &b]).unwrap();
        assert_eq!(merged["num_blocks"], 3);
        assert_eq!(
            merged["traits"],
            json!([{"block": 0, "trait": "t"}, {"block": 1, "trait": "t"},
                   {"block": 2, "trait": "t"}])
        );
        assert_eq!(merged["skipped_traits"], json!([{"trait": "u"}]));
        let c = json!({"command": "c", "args": {}, "num_blocks": 4, "traits": [],
                       "skipped_traits": []});
        let err = merge_parameters(&[&a, &c]).unwrap_err().to_string();
        assert!(err.contains("disagree on num_blocks"), "{err}");
        let d = json!({"command": "c", "args": {}, "num_blocks": 3});
        let err = merge_parameters(&[&a, &d]).unwrap_err().to_string();
        assert!(err.contains("traits is in some only"), "{err}");
    }

    #[test]
    fn a_trait_is_skipped_once_at_its_first_failing_block() {
        let shard = |skipped: Value| json!({"command": "c", "skipped_traits": skipped});
        let a = shard(json!([{"trait": "u", "reason": "no gene"},
                             {"trait": "t", "block": 2, "reason": "constant"}]));
        let b = shard(json!([{"trait": "u", "reason": "no gene"},
                             {"trait": "t", "block": 1, "reason": "constant"},
                             {"trait": "v", "block": 3, "reason": "constant"}]));
        assert_eq!(
            merge_parameters(&[&a, &b]).unwrap()["skipped_traits"],
            json!([{"trait": "u", "reason": "no gene"},
                   {"trait": "t", "block": 1, "reason": "constant"},
                   {"trait": "v", "block": 3, "reason": "constant"}])
        );
    }
}
