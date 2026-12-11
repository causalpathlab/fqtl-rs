//! `pcs`: principal components to use as covariates, written as a covariate
//! table (`iid PC1 .. PCk`) for `--covar`: ancestry PCs of a PLINK BED (one
//! set per chromosome with `--loco`), or expression PCs of a phenotype table.

use anyhow::{ensure, Result};
use clap::Args;
use fqtl_rs::io::genotype::{GenotypeMatrix, GenotypeReader};
use fqtl_rs::io::plink::BedReader;
use fqtl_rs::io::results::output_path;
use fqtl_rs::linalg::masked::center_scale_observed;
use fqtl_rs::linalg::traits::MatOps;
use fqtl_rs::natto::compute_pcs;
use log::info;
use nalgebra::DMatrix;
use serde::Serialize;

use super::common::{at_least, RunArgs};
use fqtl_rs::io::text::{read_id_table, write_id_table};

/// The PC table's file name after the output prefix.
pub const PCS_FILE: &str = "pcs.tsv.gz";

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(group(clap::ArgGroup::new("source").required(true).args(["bed_prefix", "pheno"])))]
pub struct PcsArgs {
    #[arg(
        long,
        help_heading = "Input",
        help = "PLINK BED prefix: ancestry PCs of its variants",
        long_help = "PLINK BED prefix: ancestry PCs of its standardized variants, over every individual in it.\n\
                     A missing call is set at the variant's mean.\n\
                     Every variant is used: give an LD-pruned set, as is usual for ancestry PCs.\n\
                     (fit-natto --pc-bed computes them over the fit's own individuals.)"
    )]
    pub bed_prefix: Option<Box<str>>,

    #[arg(
        long,
        requires = "bed_prefix",
        help_heading = "Input",
        help = "One set of PCs per chromosome, each leaving that chromosome out",
        long_help = "One set of PCs per chromosome of --bed-prefix, each from the variants of every other chromosome.\n\
                     So the variants being fine-mapped never enter their own PCs.\n\
                     Writes {output}.loco-{chr}.pcs.tsv.gz.\n\
                     A fit picks its chromosome's set with --covar {output}.loco-{chr}.pcs.tsv.gz."
    )]
    pub loco: bool,

    #[arg(
        long,
        help_heading = "Input",
        help = "Phenotype table (header, first column = individual id): expression PCs",
        long_help = "Phenotype table (header, first column = individual id): PCs of its columns.\n\
                     Formats by extension: parquet (.parquet), comma-separated (.csv, .csv.gz), otherwise tab- or whitespace-separated (gzipped or not).\n\
                     Each column is standardized on its observed values.\n\
                     A missing value (NA or a non-numeric cell) is set at its column's mean.\n\
                     Each gene's own expression enters these PCs."
    )]
    pub pheno: Option<Box<str>>,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 10,
        help_heading = "PCs",
        help = "Number of PCs"
    )]
    pub num_pcs: usize,

    #[command(flatten)]
    #[serde(flatten)]
    pub run: RunArgs,
}

/// One table of PCs to write.
struct PcSet {
    file: String,
    /// What the PCs are of, for the log.
    label: String,
    /// The chromosome left out, with --loco.
    left_out: Option<Box<str>>,
    /// Standardized columns of the set.
    z: DMatrix<f64>,
}

/// Compute and write the PCs; returns the run summary for the parameters file.
pub fn run(args: &PcsArgs) -> Result<serde_json::Value> {
    args.run.init()?;
    let out = args.run.output.as_ref();
    let (ids, sets) = match &args.pheno {
        Some(path) => {
            let t = read_id_table(path)?;
            let rows: Vec<&[f64]> = t.ids.iter().map(|id| t.rows[id].as_slice()).collect();
            let mut z = DMatrix::from_fn(rows.len(), t.names.len(), |r, c| rows[r][c]);
            center_scale_observed(&mut z);
            let set = PcSet {
                file: output_path(out, PCS_FILE),
                label: format!("expression PCs of {} traits", t.names.len()),
                left_out: None,
                z,
            };
            (t.ids, vec![set])
        }
        None => {
            let prefix = args.bed_prefix.as_deref().unwrap_or_default();
            let geno = BedReader::new(prefix)?.read(None, None)?;
            ancestry_sets(geno, args.loco, prefix, out)?
        }
    };
    let mut summaries = Vec::new();
    for set in sets {
        let pcs = compute_pcs(&set.z, args.num_pcs)?;
        write_id_table(&set.file, &ids, &pc_names(args.num_pcs), &pcs.scores)?;
        let total: f64 = pcs.variance_explained.iter().sum();
        info!(
            "{} × {} individuals: {} PCs explain {:.1}% (PC1 {:.1}%)",
            set.label,
            ids.len(),
            args.num_pcs,
            100.0 * total,
            100.0 * pcs.variance_explained[0]
        );
        summaries.push(serde_json::json!({
            "left_out": set.left_out,
            "num_columns": set.z.ncols(),
            "variance_explained": pcs.variance_explained,
            "file": set.file,
        }));
    }
    Ok(serde_json::json!({
        "source": if args.pheno.is_some() { "pheno" } else { "bed" },
        "num_individuals": ids.len(),
        "sets": summaries,
    }))
}

/// The individuals and the ancestry PC sets of `geno`: one over every
/// variant, or with `loco` one per chromosome leaving it out. Each variant is
/// standardized once; a set takes its columns.
fn ancestry_sets(
    geno: GenotypeMatrix,
    loco: bool,
    prefix: &str,
    out: &str,
) -> Result<(Vec<Box<str>>, Vec<PcSet>)> {
    let mut z = geno.genotypes.map(f64::from);
    z.scale_columns_inplace();
    if !loco {
        let set = PcSet {
            file: output_path(out, PCS_FILE),
            label: format!("ancestry PCs of {} variants", z.ncols()),
            left_out: None,
            z,
        };
        return Ok((geno.individual_ids, vec![set]));
    }
    let chromosomes = distinct_chromosomes(&geno);
    ensure!(
        chromosomes.len() > 1,
        "--loco: {prefix} has one chromosome, so leaving it out leaves no variant"
    );
    let sets = chromosomes
        .into_iter()
        .map(|chr| {
            let cols: Vec<usize> = (0..geno.num_snps())
                .filter(|&j| geno.chromosomes[j].as_ref() != chr)
                .collect();
            PcSet {
                file: output_path(out, &format!("loco-{chr}.{PCS_FILE}")),
                label: format!(
                    "ancestry PCs of {} variants leaving chromosome {chr} out",
                    cols.len()
                ),
                left_out: Some(chr.into()),
                z: z.select_columns(&cols),
            }
        })
        .collect();
    Ok((geno.individual_ids, sets))
}

/// `PC1 .. PCk`.
fn pc_names(k: usize) -> Vec<Box<str>> {
    (1..=k).map(|c| format!("PC{c}").into()).collect()
}

/// The chromosomes of `geno`, in the order they first appear.
fn distinct_chromosomes(geno: &GenotypeMatrix) -> Vec<&str> {
    let mut seen: Vec<&str> = Vec::new();
    for c in &geno.chromosomes {
        if !seen.contains(&c.as_ref()) {
            seen.push(c);
        }
    }
    seen
}
