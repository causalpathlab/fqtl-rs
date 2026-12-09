//! Argument groups shared by the commands, and their conversion into library settings.

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, ValueEnum};
use fqtl_rs::engine::candle_core::Device;
use fqtl_rs::genomics::annotations::read_gene_annotations;
use fqtl_rs::io::genotype::GenotypeMatrix;
use fqtl_rs::io::text::{read_lines_of_words, read_lines_of_words_delim};
use fqtl_rs::linalg::masked::{fill_missing_with_means, Masked, MaskedMatOps};
use fqtl_rs::summary_stats::pipeline::{parse_prior_vars, GenotypeInputParams, LdBlockInputParams};
use fqtl_rs::summary_stats::{assign_traits, LdBlock, LdBlockParams, TraitAssignment};
use fqtl_rs::susie::{ModelType, PriorType, SgvbFitParams};
use log::{info, warn};
use nalgebra::{DMatrix, DVector};
use rustc_hash::FxHashMap as HashMap;

// ── Run: output, threads, seed ───────────────────────────────────────────────

/// Output prefix and thread count; every fit command takes these.
#[derive(Args, Debug, Clone)]
pub struct RunArgs {
    #[arg(
        short,
        long,
        help_heading = "Run",
        help = "Output file prefix",
        long_help = "Prefix for every file this run writes.\n\
                     Parent directories are created if they do not exist."
    )]
    pub output: Box<str>,

    #[arg(
        long,
        default_value_t = 0,
        help_heading = "Run",
        help = "Number of threads (0 = all cores)"
    )]
    pub jobs: usize,
}

impl RunArgs {
    /// Create the output directory and size the global thread pool from `--jobs`.
    pub fn init(&self) -> Result<()> {
        fqtl_rs::io::text::mkdir_parent(&self.output)?;
        if self.jobs > 0 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(self.jobs)
                .build_global()
                .context("setting --jobs")?;
        }
        Ok(())
    }

    /// Number of threads in use: `--jobs`, or all cores.
    pub fn num_jobs(&self) -> usize {
        rayon::current_num_threads()
    }
}

/// Random seed, for commands whose randomness can be seeded.
#[derive(Args, Debug, Clone)]
pub struct SeedArgs {
    #[arg(long, default_value_t = 42, help_heading = "Run", help = "Random seed")]
    pub seed: u64,
}

// ── Device ───────────────────────────────────────────────────────────────────

/// Hardware backend for SGVB.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Cuda,
    Metal,
}

/// Compute device for SGVB fits.
#[derive(Args, Debug, Clone)]
pub struct DeviceArgs {
    #[arg(
        long,
        value_enum,
        default_value = "cpu",
        help_heading = "Device",
        help = "Compute device for SGVB"
    )]
    pub device: DeviceKind,

    #[arg(
        long,
        default_value_t = 0,
        help_heading = "Device",
        help = "GPU index, for cuda or metal"
    )]
    pub device_id: usize,
}

impl DeviceArgs {
    pub fn to_device(&self) -> Result<Device> {
        Ok(match self.device {
            DeviceKind::Cpu => Device::Cpu,
            DeviceKind::Cuda => Device::new_cuda(self.device_id)?,
            DeviceKind::Metal => Device::new_metal(self.device_id)?,
        })
    }

    pub fn is_gpu(&self) -> bool {
        self.device != DeviceKind::Cpu
    }

    /// Device and number of parallel block fits. Only SGVB (`sgvb`) runs on `--device`;
    /// on a GPU it fits one block at a time unless `--jobs` is set. Other fitters run
    /// on the CPU with every thread.
    pub fn resolve(&self, run: &RunArgs, sgvb: bool) -> Result<(Device, usize)> {
        if !sgvb {
            return Ok((Device::Cpu, run.num_jobs()));
        }
        let num_jobs = if run.jobs == 0 && self.is_gpu() {
            1
        } else {
            run.num_jobs()
        };
        Ok((self.to_device()?, num_jobs))
    }
}

// ── Genotypes ────────────────────────────────────────────────────────────────

/// A PLINK BED region and the individuals to use from it.
#[derive(Args, Debug, Clone)]
pub struct GenotypeArgs {
    #[arg(
        long,
        help_heading = "Genotypes",
        help = "PLINK BED file prefix (without .bed/.bim/.fam)"
    )]
    pub bed_prefix: Box<str>,

    #[arg(
        long,
        help_heading = "Genotypes",
        help = "Chromosome to analyze (must match the .bim)"
    )]
    pub chromosome: Option<Box<str>>,

    #[arg(
        long,
        help_heading = "Genotypes",
        help = "Left genomic position bound in bp (inclusive)"
    )]
    pub left_bound: Option<u64>,

    #[arg(
        long,
        help_heading = "Genotypes",
        help = "Right genomic position bound in bp (inclusive)"
    )]
    pub right_bound: Option<u64>,

    #[arg(
        long,
        help_heading = "Genotypes",
        help = "Subsample to at most N individuals"
    )]
    pub max_individuals: Option<usize>,

    #[arg(
        long,
        help_heading = "Genotypes",
        conflicts_with = "remove",
        help = "Keep only these individuals (file or comma-separated IIDs)",
        long_help = "Keep only these individuals (like plink --keep).\n\n\
            Accepts a file path or a comma-separated list of IIDs.\n\
            File format: one individual per line, either \"FID IID\" or \"IID\".\n\
            Lines starting with # are skipped. Gzipped files (.gz) are supported."
    )]
    pub keep: Option<Box<str>>,

    #[arg(
        long,
        help_heading = "Genotypes",
        conflicts_with = "keep",
        help = "Remove these individuals (file or comma-separated IIDs)",
        long_help = "Remove these individuals (like plink --remove).\n\n\
            Accepts a file path or a comma-separated list of IIDs.\n\
            File format: one individual per line, either \"FID IID\" or \"IID\".\n\
            Lines starting with # are skipped. Gzipped files (.gz) are supported."
    )]
    pub remove: Option<Box<str>>,
}

impl From<&GenotypeArgs> for GenotypeInputParams {
    fn from(a: &GenotypeArgs) -> Self {
        Self {
            bed_prefix: a.bed_prefix.clone(),
            chromosome: a.chromosome.clone(),
            left_bound: a.left_bound,
            right_bound: a.right_bound,
            max_individuals: a.max_individuals,
            keep: a.keep.clone(),
            remove: a.remove.clone(),
            impute_missing: true,
        }
    }
}

// ── LD blocks ────────────────────────────────────────────────────────────────

/// LD blocks: read from a file, or estimated from the genotypes.
#[derive(Args, Debug, Clone)]
pub struct LdBlockArgs {
    #[arg(
        long,
        help_heading = "LD Blocks",
        help = "LD block file (BED: chr, start, end); estimated if omitted",
        long_help = "LD block file in BED format (chr, start, end).\n\
                     Each block is fine-mapped independently. If omitted, blocks are\n\
                     estimated from the genotypes via Nystrom and rSVD embedding distances."
    )]
    pub ld_blocks: Option<Box<str>>,

    #[arg(
        long,
        default_value_t = 500,
        help_heading = "LD Blocks",
        help = "Number of landmark SNPs for Nystrom LD block estimation"
    )]
    pub num_landmarks: usize,

    #[arg(
        long,
        default_value_t = 20,
        help_heading = "LD Blocks",
        help = "rSVD rank for LD block estimation"
    )]
    pub ld_rank: usize,

    #[arg(
        long,
        default_value_t = 200,
        help_heading = "LD Blocks",
        help = "Minimum LD block size in SNPs (smaller blocks are merged)"
    )]
    pub min_block_snps: usize,

    #[arg(
        long,
        default_value_t = 5000,
        help_heading = "LD Blocks",
        help = "Maximum LD block size in SNPs (larger blocks are split)",
        long_help = "Maximum LD block size in SNPs. Larger estimated blocks are split.\n\
                     Only applies when blocks are estimated, not to --ld-blocks."
    )]
    pub max_block_snps: usize,
}

impl LdBlockArgs {
    pub fn to_params(&self, seed: u64) -> LdBlockInputParams {
        LdBlockInputParams {
            file: self.ld_blocks.clone(),
            estimate: LdBlockParams {
                num_landmarks: self.num_landmarks,
                num_components: self.ld_rank,
                min_block_snps: Some(self.min_block_snps),
                max_block_snps: Some(self.max_block_snps),
                seed,
            },
        }
    }
}

// ── SuSiE model ──────────────────────────────────────────────────────────────

/// Sparse model for fine-mapping.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArg {
    /// Sum of single effects
    Susie,
    /// Bivariate SuSiE: separate predictor and outcome selection (SGVB only)
    Bisusie,
    /// Independent per-SNP Bernoulli inclusion
    SpikeSlab,
}

impl From<ModelArg> for ModelType {
    fn from(m: ModelArg) -> Self {
        match m {
            ModelArg::Susie => ModelType::Susie,
            ModelArg::Bisusie => ModelType::BiSusie,
            ModelArg::SpikeSlab => ModelType::SpikeSlab,
        }
    }
}

/// Prior family for effect sizes.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriorArg {
    /// One Gaussian; grid search over --prior-var, best ELBO kept
    Single,
    /// Mixture of Gaussians over the --prior-var grid, learned weights (SGVB only)
    Ash,
}

impl From<PriorArg> for PriorType {
    fn from(p: PriorArg) -> Self {
        match p {
            PriorArg::Single => PriorType::Single,
            PriorArg::Ash => PriorType::Ash,
        }
    }
}

/// SuSiE model settings shared by `fit-susie` and `fit-susie-rss`.
#[derive(Args, Debug, Clone)]
pub struct SusieModelArgs {
    #[arg(
        short = 'L',
        long,
        default_value_t = 10,
        help_heading = "Model",
        help = "Number of sparse components L (max causal variants per block)"
    )]
    pub num_components: usize,

    #[arg(
        long,
        value_enum,
        default_value = "susie",
        help_heading = "Model",
        help = "Sparse model"
    )]
    pub model: ModelArg,

    #[arg(
        long,
        value_enum,
        default_value = "single",
        help_heading = "Model",
        help = "Prior family for effect sizes"
    )]
    pub prior: PriorArg,

    #[arg(
        long,
        help_heading = "Model",
        help = "Prior variance(s) for effect sizes, comma-separated",
        long_help = "Prior variance(s) for effect sizes, comma-separated.\n\
                     Default: fit-susie-rss builds an adaptive grid from the LDSC h² estimate;\n\
                     fit-susie uses 0.2 (of the phenotype variance) for cavi and a fixed\n\
                     grid for sgvb. SGVB fits each grid value and keeps the best ELBO;\n\
                     CAVI and MCMC use its median."
    )]
    pub prior_var: Option<Box<str>>,
}

impl SusieModelArgs {
    /// `--prior-var` as a list (empty when not given).
    pub fn prior_vars(&self) -> Result<Vec<f32>> {
        parse_prior_vars(self.prior_var.as_deref().unwrap_or_default())
    }

    /// Reject the model and prior that only SGVB fits when `sgvb` is false;
    /// `needs` names the required setting in the error.
    pub fn check_sgvb_only(&self, sgvb: bool, needs: &str) -> Result<()> {
        if !sgvb && self.model == ModelArg::Bisusie {
            bail!("--model bisusie needs {needs}");
        }
        if !sgvb && self.prior == PriorArg::Ash {
            bail!("--prior ash needs {needs}");
        }
        Ok(())
    }
}

// ── SGVB training ────────────────────────────────────────────────────────────

/// Stochastic-gradient variational Bayes settings.
#[derive(Args, Debug, Clone)]
pub struct SgvbArgs {
    #[arg(
        long,
        default_value_t = 20,
        help_heading = "SGVB",
        help = "Monte Carlo samples per gradient step"
    )]
    pub num_mc_samples: usize,

    #[arg(
        long,
        default_value_t = 0.01,
        help_heading = "SGVB",
        help = "AdamW learning rate"
    )]
    pub learning_rate: f64,

    #[arg(
        long,
        help_heading = "SGVB",
        help = "Row minibatch size; omit to auto-scale by variant count",
        long_help = "Row minibatch size. Omit it to auto-scale by variant count.\n\
                     The full batch is used when N <= this value."
    )]
    pub batch_size: Option<usize>,

    #[arg(
        long,
        default_value_t = 50,
        help_heading = "SGVB",
        help = "Trailing window for averaging the ELBO"
    )]
    pub elbo_window: usize,

    #[arg(
        long,
        default_value_t = 1.0,
        help_heading = "SGVB",
        help = "Dirichlet concentration of the SuSiE selection prior (1 = uniform)"
    )]
    pub prior_alpha: f64,
}

/// `--num-iterations`, or its default: 1000 gradient steps for SGVB, 100 sweeps for CAVI.
pub fn num_iterations(num_iterations: Option<usize>, sgvb: bool) -> usize {
    num_iterations.unwrap_or(if sgvb { 1000 } else { 100 })
}

impl SgvbArgs {
    /// SGVB settings for one fit over `num_variants` variants, without the
    /// infinitesimal prior (`sigma2_inf` = 0).
    pub fn to_params(
        &self,
        model: &SusieModelArgs,
        prior_vars: Vec<f32>,
        num_iterations: usize,
        num_variants: usize,
        seed: u64,
    ) -> SgvbFitParams {
        SgvbFitParams {
            model_type: model.model.into(),
            prior_type: model.prior.into(),
            num_components: model.num_components,
            num_sgvb_samples: self.num_mc_samples,
            learning_rate: self.learning_rate,
            num_iterations,
            batch_size: self
                .batch_size
                .unwrap_or_else(|| fqtl_rs::linalg::default_block_size(num_variants)),
            prior_vars,
            elbo_window: self.elbo_window,
            seed,
            sigma2_inf: 0.0,
            prior_alpha: self.prior_alpha,
        }
    }
}

// ── Genes ────────────────────────────────────────────────────────────────────

/// Gene annotations that place each trait (gene) in an LD block.
#[derive(Args, Debug, Clone)]
pub struct GeneArgs {
    #[arg(
        long,
        help_heading = "Genes",
        help = "Gene annotations (GTF/GFF, or BED: chr start end gene_id [name [strand]])",
        long_help = "Gene annotations: GTF/GFF, or BED with columns chr, start, end, gene_id\n\
                     and optionally gene_name and strand. Traits are matched to genes by\n\
                     Ensembl id (version ignored) or gene name, and each is fitted only in\n\
                     the LD block holding its TSS, on every variant of that block. Without\n\
                     this, every trait is fitted in every block."
    )]
    pub genes: Option<Box<str>>,
}

impl GeneArgs {
    /// Assign the traits `names` to `blocks`: by TSS with `--genes`, else every
    /// trait to every block. Skipped traits are logged.
    pub fn assign(
        &self,
        blocks: &[LdBlock],
        geno: &GenotypeMatrix,
        names: &[Box<str>],
        chromosome: Option<&str>,
    ) -> Result<TraitAssignment> {
        let genes = match self.genes.as_deref() {
            None => None,
            Some(path) => {
                let genes = read_gene_annotations(path, chromosome, None, None, 0)?.genes;
                ensure!(
                    !genes.is_empty(),
                    "--genes {path}: no genes read{} (BED files must end in .bed or .bed.gz)",
                    chromosome.map_or(String::new(), |c| format!(" on chromosome {c}"))
                );
                Some(genes)
            }
        };
        let out = assign_traits(
            blocks,
            &geno.chromosomes,
            &geno.positions,
            names,
            genes.as_deref(),
        );
        for (t, why) in &out.skipped {
            warn!("trait {}: {why}; not fitted", names[*t]);
        }
        if genes.is_some() {
            let placed: usize = out.per_block.iter().map(Vec::len).sum();
            ensure!(
                placed > 0,
                "--genes: no trait matched a gene in the LD blocks (traits match by Ensembl id or gene name)"
            );
            info!(
                "--genes: {placed} of {} traits placed in {} blocks",
                names.len(),
                out.per_block.iter().filter(|b| !b.is_empty()).count()
            );
        }
        Ok(out)
    }
}

/// Traits that were not fitted, with the reason, for the parameters JSON.
pub fn skipped_json(names: &[Box<str>], skipped: &[(usize, String)]) -> serde_json::Value {
    skipped
        .iter()
        .map(|(t, why)| serde_json::json!({"trait": names[*t], "reason": why}))
        .collect()
}

// ── Phenotypes ───────────────────────────────────────────────────────────────

/// Phenotype and covariate tables for individual-level fits.
#[derive(Args, Debug, Clone)]
pub struct PhenotypeArgs {
    #[arg(
        long,
        help_heading = "Phenotype",
        help = "Phenotype table: header, first column = individual id"
    )]
    pub pheno: Box<str>,

    #[arg(
        long,
        value_delimiter = ',',
        help_heading = "Phenotype",
        help = "Phenotype columns to fit, comma-separated (default: every data column)",
        long_help = "Phenotype columns to fit, comma-separated (default: every data column).\n\
                     A missing value (NA or any non-numeric cell) leaves that individual out\n\
                     of that trait's fit only."
    )]
    pub pheno_cols: Vec<Box<str>>,

    #[arg(
        long,
        help_heading = "Phenotype",
        help = "Covariate table: header, first column = individual id",
        long_help = "Covariate table: header, first column = individual id.\n\
                     A missing covariate (NA, a non-numeric cell, or no row for the individual)\n\
                     is filled with that covariate's observed mean, and a 0/1 indicator column\n\
                     per missing pattern joins the covariates, so no individual is dropped."
    )]
    pub covar: Option<Box<str>>,
}

/// Phenotypes and covariates of the individuals used.
pub struct Phenotype {
    /// Rows of the genotype matrix that are used, in order.
    pub keep: Vec<usize>,
    /// Phenotypes, shape (keep.len(), num traits); NaN where missing.
    pub y: DMatrix<f64>,
    /// Trait (phenotype column) names.
    pub names: Vec<Box<str>>,
    /// Covariates, shape (keep.len(), num covariates); zero columns if none.
    pub w: DMatrix<f64>,
}

impl PhenotypeArgs {
    /// Read the tables and keep the genotyped individuals with at least one
    /// observed phenotype. Other missing phenotypes stay NaN: each trait leaves
    /// them out of its own fit. Missing covariates are filled as
    /// [`covariates_with_indicators`] does.
    pub fn read(&self, geno: &GenotypeMatrix) -> Result<Phenotype> {
        let pheno = read_id_table(&self.pheno)?;
        if pheno.names.is_empty() {
            bail!("{} has no phenotype column after the id column", self.pheno);
        }
        let cols: Vec<usize> = if self.pheno_cols.is_empty() {
            (0..pheno.names.len()).collect()
        } else {
            self.pheno_cols
                .iter()
                .map(|c| {
                    pheno
                        .names
                        .iter()
                        .position(|n| n == c)
                        .with_context(|| format!("no column '{c}' in {}", self.pheno))
                })
                .collect::<Result<_>>()?
        };
        let covar = self.covar.as_deref().map(read_id_table).transpose()?;

        let keep: Vec<usize> = (0..geno.num_individuals())
            .filter(|&i| {
                pheno
                    .rows
                    .get(&geno.individual_ids[i])
                    .is_some_and(|r| cols.iter().any(|&c| r[c].is_finite()))
            })
            .collect();
        let no_pheno = geno.num_individuals() - keep.len();
        if no_pheno > 0 {
            info!("dropped {no_pheno} genotyped individuals with no observed phenotype");
        }
        let n = keep.len();
        if n == 0 {
            bail!("no genotyped individual has a phenotype in {}", self.pheno);
        }
        // each kept individual's table rows, looked up once
        let ids = || keep.iter().map(|&i| &geno.individual_ids[i]);
        let y_rows: Vec<&[f64]> = ids().map(|id| pheno.rows[id].as_slice()).collect();
        let y = DMatrix::from_fn(n, cols.len(), |r, c| {
            let v = y_rows[r][cols[c]];
            if v.is_finite() {
                v
            } else {
                f64::NAN
            }
        });
        let w = match &covar {
            Some(t) => {
                let w_rows: Vec<Option<&Vec<f64>>> = ids().map(|id| t.rows.get(id)).collect();
                let no_row = w_rows.iter().filter(|r| r.is_none()).count();
                ensure!(
                    no_row < n,
                    "no individual with a phenotype has a row in {}; do its ids match the \
                     genotypes' individual ids?",
                    self.covar.as_deref().unwrap_or_default()
                );
                if no_row > 0 {
                    warn!(
                        "{no_row} individuals have no covariate row; their covariates are missing"
                    );
                }
                let raw = DMatrix::from_fn(n, t.names.len(), |r, c| {
                    w_rows[r].map_or(f64::NAN, |row| row[c])
                });
                covariates_with_indicators(&raw, &t.names)?
            }
            None => DMatrix::zeros(n, 0),
        };
        let names = cols.iter().map(|&c| pheno.names[c].clone()).collect();
        Ok(Phenotype { keep, y, names, w })
    }
}

/// Covariates `w` (NaN = missing) with each missing value filled by its
/// covariate's observed mean, followed by one 0/1 indicator column per
/// distinct missing pattern (two covariates missing for the same individuals
/// share one). Propensities and regressions on these balance the observed
/// covariates and the missingness pattern (Rosenbaum & Rubin, 1984), which
/// assumes no unmeasured confounding given both. A covariate observed for no
/// one is dropped.
fn covariates_with_indicators(w: &DMatrix<f64>, names: &[Box<str>]) -> Result<DMatrix<f64>> {
    let masked = Masked::<DMatrix<f64>>::from_nan(w)?;
    let counts = masked.column_counts()?;
    let mut filled = w.clone();
    fill_missing_with_means(&mut filled);
    let mut cols: Vec<DVector<f64>> = Vec::new();
    let mut num_filled = 0.0;
    for (j, name) in names.iter().enumerate() {
        if counts[j] == 0.0 {
            warn!("covariate '{name}' has no observed value; dropped");
            continue;
        }
        num_filled += w.nrows() as f64 - counts[j];
        cols.push(filled.column(j).into_owned());
    }
    // one indicator per missing pattern; an all-missing (dropped) covariate's
    // is all ones
    let mut patterns: Vec<DVector<f64>> = Vec::new();
    for ind in masked.missing_indicators()?.column_iter() {
        let ind = ind.into_owned();
        if !ind.iter().all(|&v| v == 1.0) && !patterns.contains(&ind) {
            patterns.push(ind);
        }
    }
    if !patterns.is_empty() {
        info!(
            "{num_filled} missing covariate values filled with their means; \
             {} missing-pattern indicator columns added",
            patterns.len()
        );
    }
    cols.extend(patterns);
    Ok(if cols.is_empty() {
        DMatrix::zeros(w.nrows(), 0)
    } else {
        DMatrix::from_columns(&cols)
    })
}

/// A numeric table keyed by its first column (individual id).
struct IdTable {
    /// Data column names (the id column excluded).
    names: Vec<Box<str>>,
    rows: HashMap<Box<str>, Vec<f64>>,
}

/// Read a table with a header whose first column is the individual id. A
/// tab-separated table keeps empty cells (missing values) in place; a table
/// without tabs is split on whitespace. Every row must have one cell per column.
fn read_id_table(path: &str) -> Result<IdTable> {
    let tab = read_lines_of_words_delim(path, &['\t'][..], 0)?;
    let tab = if tab.header.len() > 1 {
        tab
    } else {
        read_lines_of_words(path, 0)?
    };
    let names: Vec<Box<str>> = tab.header.iter().skip(1).cloned().collect();
    let mut rows = HashMap::default();
    let mut bad = 0usize;
    for line in tab.lines {
        if line.iter().all(|c| c.is_empty()) {
            continue;
        }
        if line.len() != names.len() + 1 {
            bail!(
                "{path}: row '{}' has {} cells, the header {}",
                line[0],
                line.len(),
                names.len() + 1
            );
        }
        let vals: Vec<f64> = line[1..]
            .iter()
            .map(|v| {
                v.parse::<f64>().unwrap_or_else(|_| {
                    bad += 1;
                    f64::NAN
                })
            })
            .collect();
        if rows.insert(line[0].clone(), vals).is_some() {
            bail!("duplicate id '{}' in {}", line[0], path);
        }
    }
    if bad > 0 {
        warn!("{path}: {bad} non-numeric cells read as missing");
    }
    info!("read {} rows from {path}", rows.len());
    Ok(IdTable { names, rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn table(dir: &tempfile::TempDir, name: &str, text: &str) -> Box<str> {
        let path = dir.path().join(name);
        std::fs::File::create(&path)
            .unwrap()
            .write_all(text.as_bytes())
            .unwrap();
        path.to_str().unwrap().into()
    }

    fn geno(ids: &[&str]) -> GenotypeMatrix {
        GenotypeMatrix {
            genotypes: DMatrix::zeros(ids.len(), 0),
            individual_ids: ids.iter().map(|&s| s.into()).collect(),
            snp_ids: vec![],
            chromosomes: vec![],
            positions: vec![],
            allele1: vec![],
            allele2: vec![],
        }
    }

    #[test]
    fn missing_phenotypes_stay_missing_per_trait() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(
            &dir,
            "p.tsv",
            "id\ta\tb\ni1\t1\t2\ni2\tNA\t3\ni3\tNA\tNA\ni4\t4\t5\ni6\t6\t7\n",
        );
        let covar = table(
            &dir,
            "c.tsv",
            "id\tq\ni1\t0.1\ni2\t0.2\ni3\t0.3\ni4\tNA\ni6\t0.6\n",
        );
        let args = PhenotypeArgs {
            pheno,
            pheno_cols: vec![],
            covar: Some(covar),
        };
        // i5 has no phenotype row; i3 has no phenotype value; i4 lacks a
        // covariate, so it is kept with the covariate at its mean and a
        // missing indicator
        let got = args
            .read(&geno(&["i6", "i1", "i2", "i3", "i4", "i5"]))
            .unwrap();
        assert_eq!(got.keep, vec![0, 1, 2, 4]);
        assert_eq!(got.names, vec!["a".into(), "b".into()] as Vec<Box<str>>);
        assert_eq!(got.y.shape(), (4, 2));
        assert_eq!((got.y[(0, 0)], got.y[(0, 1)]), (6.0, 7.0));
        assert!(got.y[(2, 0)].is_nan());
        assert_eq!(got.y[(2, 1)], 3.0);
        assert_eq!(got.w.shape(), (4, 2));
        let mean = (0.6 + 0.1 + 0.2) / 3.0;
        for (r, want) in [0.6, 0.1, 0.2, mean].into_iter().enumerate() {
            assert!((got.w[(r, 0)] - want).abs() < 1e-12);
        }
        assert_eq!(got.w.column(1).as_slice(), &[0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn a_covariate_table_matching_no_individual_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(&dir, "p.tsv", "id\ta\ni1\t1\ni2\t2\n");
        let covar = table(&dir, "c.tsv", "id\tq\nf1\t1\nf2\t2\n");
        let args = PhenotypeArgs {
            pheno,
            pheno_cols: vec![],
            covar: Some(covar),
        };
        let e = args.read(&geno(&["i1", "i2"])).err().unwrap().to_string();
        assert!(e.contains("no individual"), "{e}");
    }

    #[test]
    fn missing_covariates_share_one_indicator_per_pattern() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(&dir, "p.tsv", "id\ta\ni1\t1\ni2\t2\ni3\t3\ni4\t4\n");
        // i3 has no covariate row, so q and r share one missing pattern; t is
        // also missing for i2; s is never observed
        let covar = table(
            &dir,
            "c.tsv",
            "id\tq\tr\ts\tt\ni1\t1\t5\tNA\t1\ni2\t2\t6\tNA\tNA\ni4\t4\t7\tNA\t3\n",
        );
        let args = PhenotypeArgs {
            pheno,
            pheno_cols: vec![],
            covar: Some(covar),
        };
        let got = args.read(&geno(&["i1", "i2", "i3", "i4"])).unwrap();
        assert_eq!(got.keep, vec![0, 1, 2, 3]);
        // q, r, t filled at their means (s dropped), then one indicator per
        // missing pattern
        assert_eq!(got.w.shape(), (4, 5));
        assert_eq!(got.w.column(0).as_slice(), &[1.0, 2.0, 7.0 / 3.0, 4.0]);
        assert_eq!(got.w.column(1).as_slice(), &[5.0, 6.0, 6.0, 7.0]);
        assert_eq!(got.w.column(2).as_slice(), &[1.0, 2.0, 2.0, 3.0]);
        assert_eq!(got.w.column(3).as_slice(), &[0.0, 0.0, 1.0, 0.0]);
        assert_eq!(got.w.column(4).as_slice(), &[0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn an_empty_cell_is_missing_in_its_own_column() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(&dir, "p.tsv", "id\ta\tb\ni1\t\t3\ni2\t1\t2\n");
        let args = PhenotypeArgs {
            pheno,
            pheno_cols: vec![],
            covar: None,
        };
        let got = args.read(&geno(&["i1", "i2"])).unwrap();
        assert!(got.y[(0, 0)].is_nan());
        assert_eq!(got.y[(0, 1)], 3.0);
    }

    #[test]
    fn a_row_with_too_few_cells_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(&dir, "p.tsv", "id a b\ni1 3\n");
        let args = PhenotypeArgs {
            pheno,
            pheno_cols: vec![],
            covar: None,
        };
        assert!(args.read(&geno(&["i1"])).is_err());
    }

    #[test]
    fn chosen_columns_are_read_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(&dir, "p.tsv", "id\ta\tb\tc\ni1\t1\t2\t3\ni2\t4\tNA\t6\n");
        let args = PhenotypeArgs {
            pheno: pheno.clone(),
            pheno_cols: vec!["c".into(), "b".into()],
            covar: None,
        };
        let got = args.read(&geno(&["i1", "i2"])).unwrap();
        assert_eq!(got.names, vec!["c".into(), "b".into()] as Vec<Box<str>>);
        assert_eq!(
            got.y.row(0).iter().copied().collect::<Vec<_>>(),
            vec![3.0, 2.0]
        );
        assert!(got.y[(1, 1)].is_nan());
        assert_eq!(got.w.ncols(), 0);

        let bad = PhenotypeArgs {
            pheno,
            pheno_cols: vec!["z".into()],
            covar: None,
        };
        assert!(bad.read(&geno(&["i1"])).is_err());
    }
}
