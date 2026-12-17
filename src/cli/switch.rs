//! `switch`: after a single-trait and a multi-trait fit of one method, each
//! trait's result in each LD block from one of the two.

use anyhow::{ensure, Result};
use clap::Args;
use fqtl_rs::finemap::switching::{switch_fits, SHARED_SETS_FILE};
use fqtl_rs::io::results::{read_parameters, FIT_FILES, NOT_IN_RUN_KEY};
use log::{info, warn};
use serde::Serialize;
use serde_json::{json, Value};

use super::common::output_prefix;

/// Each method's single-trait and multi-trait command.
const METHODS: [[&str; 2]; 2] = [["fit-susie", "fit-mtsusie"], ["fit-natto", "fit-mtnatto"]];

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct SwitchArgs {
    #[arg(
        long,
        value_name = "PREFIX",
        help_heading = "Input",
        help = "Output prefix of the single-trait fit (fit-susie or fit-natto)"
    )]
    pub single_trait: Box<str>,

    #[arg(
        long,
        value_name = "PREFIX",
        help_heading = "Input",
        help = "Output prefix of the same method's multi-trait fit (fit-mtsusie or fit-mtnatto) \
                of the same data"
    )]
    pub multi_trait: Box<str>,

    #[arg(
        short,
        long,
        value_parser = output_prefix,
        help_heading = "Run",
        help = "Output file prefix"
    )]
    pub output: Box<str>,
}

/// The files that must not be there, as names after the output prefix: those
/// it writes, and any other a fit would.
pub fn files() -> Vec<&'static str> {
    [&FIT_FILES[..], &[SHARED_SETS_FILE]].concat()
}

pub fn run(args: &SwitchArgs) -> Result<Value> {
    let prefixes = [args.single_trait.as_ref(), args.multi_trait.as_ref()];
    let [single, multi] = [read_parameters(prefixes[0])?, read_parameters(prefixes[1])?];
    let commands = [&single, &multi].map(|run| run["command"].as_str().unwrap_or_default());
    ensure!(
        METHODS.contains(&commands),
        "--single-trait and --multi-trait take the two fits of one method (fit-susie and \
         fit-mtsusie, or fit-natto and fit-mtnatto), not {} and {}",
        commands[0],
        commands[1]
    );
    for (run, prefix) in [&single, &multi].into_iter().zip(prefixes) {
        ensure!(
            run["args"]["shard"].is_null(),
            "{prefix} is one shard of a run: merge its shards first"
        );
    }
    let individuals = [&single, &multi].map(|run| &run["num_individuals"]);
    ensure!(
        individuals[0] == individuals[1],
        "{} and {} are of {} and {} individuals: give a single-trait and a multi-trait fit of the \
         same data",
        prefixes[0],
        prefixes[1],
        individuals[0],
        individuals[1]
    );
    let differing = differing_args(&single["args"], &multi["args"]);
    if !differing.is_empty() {
        warn!(
            "the two fits had different settings ({}): what differs between their results may \
             come from those",
            differing.join(", ")
        );
    }
    let counts = switch_fits(prefixes[0], prefixes[1], &args.output)?;
    info!(
        "{} LD blocks: the single-trait result for {} traits, the multi-trait one for {}",
        counts.num_blocks, counts.num_single_trait, counts.num_multi_trait
    );
    let source = |run: &Value| json!({"command": run["command"], "run_key": run["run_key"]});
    Ok(json!({
        "single_trait": source(&single),
        "multi_trait": source(&multi),
        "differing_args": differing,
        "num_blocks": counts.num_blocks,
        "num_single_trait": counts.num_single_trait,
        "num_multi_trait": counts.num_multi_trait,
    }))
}

/// The arguments both runs have that say what they compute, and differ; but
/// for the prior variance, which fit-susie estimates and fit-mtsusie is given.
fn differing_args(a: &Value, b: &Value) -> Vec<String> {
    let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
        return vec![];
    };
    (a.iter())
        .filter(|(key, _)| !NOT_IN_RUN_KEY.contains(&key.as_str()) && *key != "prior-var")
        .filter(|(key, value)| b.get(*key).is_some_and(|other| other != *value))
        .map(|(key, _)| key.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fqtl_rs::io::results::{input_files, output_path, PARAMETERS_FILE};

    /// The run key follows both fits, by the names this command's flags have.
    #[test]
    fn both_fits_are_inputs() {
        let args = SwitchArgs {
            single_trait: "one".into(),
            multi_trait: "all".into(),
            output: "out".into(),
        };
        let inputs = input_files(&serde_json::to_value(args).unwrap());
        assert_eq!(
            inputs,
            ["one", "all"].map(|p| output_path(p, PARAMETERS_FILE))
        );
    }
}
