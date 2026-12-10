use crate::io::text::open_bgzf_writer;
use anyhow::{Context, Result};
use log::{info, warn};
use rust_htslib::tpool::ThreadPool;
use std::io::Write;

use crate::io::genotype::GenotypeMatrix;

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
    args: serde_json::Value,
    summary: serde_json::Value,
) -> Result<()> {
    let mut params = serde_json::Map::new();
    params.insert("command".into(), command.into());
    params.insert("version".into(), env!("CARGO_PKG_VERSION").into());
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
    let param_file = format!("{out}.parameters.json");
    std::fs::write(&param_file, serde_json::to_string_pretty(&params)?)
        .with_context(|| format!("writing {param_file}"))?;
    info!("Wrote parameters: {param_file}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parameters_hold_command_version_args_then_the_summary() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("run").to_str().unwrap().to_owned();
        write_parameters(&out, "fit-x", json!({"seed": 1}), json!({"num_blocks": 2})).unwrap();
        let text = std::fs::read_to_string(format!("{out}.parameters.json")).unwrap();
        let got: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            got,
            json!({"command": "fit-x", "version": env!("CARGO_PKG_VERSION"),
                   "args": {"seed": 1}, "num_blocks": 2})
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
            json!({"seed": 1}),
            json!({"args": 2, "n": 3}),
        )
        .unwrap();
        assert_eq!(read()["args"], json!({"seed": 1}));
        assert_eq!(read()["n"], 3);
        write_parameters(&out, "fit-x", json!({}), json!([1])).unwrap();
        assert_eq!(read().as_object().unwrap().len(), 3);
    }
}
