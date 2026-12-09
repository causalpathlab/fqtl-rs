use crate::io::text::open_bgzf_writer;
use anyhow::Result;
use log::info;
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

/// Write parameters JSON.
pub fn write_parameters(param_file: &str, params: &serde_json::Value) -> Result<()> {
    std::fs::write(param_file, serde_json::to_string_pretty(params)?)?;
    info!("Wrote parameters: {}", param_file);
    Ok(())
}
