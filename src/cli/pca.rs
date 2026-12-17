//! `pca`: principal components to use as covariates, written as a covariate
//! table (`iid PC1 .. PCk`) for `--covar`: ancestry PCs of a PLINK BED, or
//! expression PCs of a phenotype table; with `--loco`, one set per
//! chromosome, leaving its variants or genes out.

use anyhow::{ensure, Context, Result};
use clap::Args;
use fqtl_rs::genomics::annotations::match_genes;
use fqtl_rs::genomics::coordinates::canonical_chr;
use fqtl_rs::io::genotype::GenotypeReader;
use fqtl_rs::io::plink::BedReader;
use fqtl_rs::io::results::output_path;
use fqtl_rs::linalg::dmatrix::scale_columns_inplace;
use fqtl_rs::linalg::masked::center_scale_observed;
use fqtl_rs::natto::compute_pcs;
use log::{info, warn};
use nalgebra::DMatrix;
use serde::Serialize;

use super::common::{at_least, read_genes, table_formats, RunArgs};
use fqtl_rs::io::text::{read_id_table, write_id_table};

/// The PC table's file name after the output prefix.
pub const PCS_FILE: &str = "pcs.tsv.gz";

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(group(clap::ArgGroup::new("source").required(true).args(["bed_prefix", "pheno"])))]
pub struct PcaArgs {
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
        help_heading = "Input",
        help = "One set of PCs per chromosome, each leaving that chromosome out",
        long_help = "One set of PCs per chromosome, each from the variants (--bed-prefix) or genes (--pheno, with --genes) of every other chromosome.\n\
                     So neither the variants being fine-mapped nor the gene they are tested on enter the PCs.\n\
                     Writes {output}.loco-{chr}.pcs.tsv.gz.\n\
                     A fit picks its chromosome's set with --covar {output}.loco-{chr}.pcs.tsv.gz."
    )]
    pub loco: bool,

    #[arg(
        long,
        help_heading = "Input",
        help = "Phenotype table (header, first column = individual id): expression PCs",
        long_help = concat!(
            "Phenotype table (header, first column = individual id): PCs of its columns.\n",
            table_formats!(),
            "\nEach column is standardized on its observed values.\n\
                     A missing value (NA or a non-numeric cell) is set at its column's mean.\n\
                     Each gene's own expression enters these PCs, unless --loco leaves its chromosome out.\n\
                     A PC that holds the tested gene can absorb its genetic effect."
        )
    )]
    pub pheno: Option<Box<str>>,

    #[arg(
        long,
        requires_all = ["pheno", "loco"],
        help_heading = "Input",
        help = "Gene annotations for --pheno --loco (GTF/GFF, or BED: chr start end gene_id [name [strand]])",
        long_help = "Gene annotations that give each column of --pheno its chromosome, for --loco.\n\
                     GTF/GFF, or BED with columns chr, start, end, gene_id and optionally gene_name and strand.\n\
                     Columns are matched to genes by Ensembl id (version ignored) or gene name.\n\
                     A column that matches no gene enters no PC."
    )]
    pub genes: Option<Box<str>>,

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

/// The columns whose PCs are computed.
struct Source {
    ids: Vec<Box<str>>,
    /// Standardized, individuals × columns.
    z: DMatrix<f64>,
    /// With --loco, each column's chromosome, if known.
    chromosomes: Option<Vec<Option<Box<str>>>>,
    /// What the PCs and the columns are, for the log.
    what: (&'static str, &'static str),
}

/// The files a run may write, as names after its output prefix.
pub const FILES: [&str; 2] = [PCS_FILE, "loco-*.pcs.tsv.gz"];

/// Compute and write the PCs; returns the run summary for the parameters file.
pub fn run(args: &PcaArgs) -> Result<serde_json::Value> {
    args.run.init()?;
    let out = args.run.output.as_ref();
    let Source {
        ids,
        z,
        chromosomes,
        what: (what, columns),
    } = match &args.pheno {
        Some(path) => expression(path, args.loco, args.genes.as_deref())?,
        None => ancestry(args.bed_prefix.as_deref().unwrap_or_default(), args.loco)?,
    };
    let mut summaries = Vec::new();
    let mut write_set = |z: &DMatrix<f64>, left_out: Option<&str>| -> Result<()> {
        let (file, leaving) = match left_out {
            Some(chr) => (
                format!("loco-{chr}.{PCS_FILE}"),
                format!(" leaving chromosome {chr} out"),
            ),
            None => (PCS_FILE.to_owned(), String::new()),
        };
        let file = output_path(out, &file);
        let pcs = compute_pcs(z, args.num_pcs)?;
        write_id_table(&file, &ids, &pc_names(args.num_pcs), &pcs.scores)?;
        let total: f64 = pcs.variance_explained.iter().sum();
        info!(
            "{what} of {} {columns}{leaving} × {} individuals: {} PCs explain {:.1}% (PC1 {:.1}%)",
            z.ncols(),
            ids.len(),
            args.num_pcs,
            100.0 * total,
            100.0 * pcs.variance_explained[0]
        );
        summaries.push(serde_json::json!({
            "left_out": left_out,
            "num_columns": z.ncols(),
            "variance_explained": pcs.variance_explained,
            "file": file,
        }));
        Ok(())
    };
    match &chromosomes {
        None => write_set(&z, None)?,
        Some(chromosomes) => {
            let distinct = distinct_chromosomes(chromosomes);
            ensure!(
                distinct.len() > 1,
                "--loco: the {columns} are on {} chromosome(s), so leaving one out leaves none",
                distinct.len()
            );
            for chr in distinct {
                // a column of unknown chromosome is in no set
                let others: Vec<usize> = (0..z.ncols())
                    .filter(|&j| chromosomes[j].as_deref().is_some_and(|c| c != chr))
                    .collect();
                write_set(&z.select_columns(&others), Some(chr))?;
            }
        }
    }
    Ok(serde_json::json!({
        "source": if args.pheno.is_some() { "pheno" } else { "bed" },
        "num_individuals": ids.len(),
        "sets": summaries,
    }))
}

/// The variants of the BED at `prefix`.
fn ancestry(prefix: &str, loco: bool) -> Result<Source> {
    let geno = BedReader::new(prefix)?.read(None, None)?;
    let mut z = geno.genotypes.map(f64::from);
    scale_columns_inplace(&mut z);
    Ok(Source {
        ids: geno.individual_ids,
        z,
        chromosomes: loco.then(|| geno.chromosomes.into_iter().map(Some).collect()),
        what: ("ancestry PCs", "variants"),
    })
}

/// The traits of the phenotype table at `path`; with `loco`, on the
/// chromosomes of the genes they name in the annotations `genes`.
fn expression(path: &str, loco: bool, genes: Option<&str>) -> Result<Source> {
    let t = read_id_table(path)?;
    let chromosomes = if loco {
        let genes = genes.context("--pheno --loco needs --genes, for each gene's chromosome")?;
        Some(gene_chromosomes(&t.names, genes)?)
    } else {
        None
    };
    let rows: Vec<&[f64]> = t.ids.iter().map(|id| t.rows[id].as_slice()).collect();
    let mut z = DMatrix::from_fn(rows.len(), t.names.len(), |r, c| rows[r][c]);
    center_scale_observed(&mut z);
    Ok(Source {
        ids: t.ids,
        z,
        chromosomes,
        what: ("expression PCs", "traits"),
    })
}

/// The chromosome of the gene each of `names` names, from the annotations at
/// `path`; none, with a warning, for a name that matches no gene.
fn gene_chromosomes(names: &[Box<str>], path: &str) -> Result<Vec<Option<Box<str>>>> {
    let genes = read_genes(path, None)?;
    let chromosomes: Vec<Option<Box<str>>> = match_genes(names, &genes)
        .into_iter()
        .map(|g| g.map(|g| canonical_chr(&g.chromosome).into()))
        .collect();
    let unknown = chromosomes.iter().filter(|c| c.is_none()).count();
    if unknown > 0 {
        warn!(
            "--genes {path}: {unknown} of {} traits match no gene and enter no PC",
            names.len()
        );
    }
    Ok(chromosomes)
}

/// The known chromosomes, in the order they first appear.
fn distinct_chromosomes(chromosomes: &[Option<Box<str>>]) -> Vec<&str> {
    let mut distinct: Vec<&str> = Vec::new();
    for c in chromosomes.iter().flatten() {
        if !distinct.contains(&c.as_ref()) {
            distinct.push(c);
        }
    }
    distinct
}

/// `PC1 .. PCk`.
fn pc_names(k: usize) -> Vec<Box<str>> {
    (1..=k).map(|c| format!("PC{c}").into()).collect()
}
