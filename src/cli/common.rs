//! Argument groups shared by the commands, and their conversion into library settings.

use anyhow::{anyhow, bail, ensure, Context, Result};
use candle_core::Device;
use clap::{Args, ValueEnum};
use fqtl_rs::finemap::blocks::compute_block_shards;
use fqtl_rs::genomics::annotations::{read_gene_annotations, Gene};
use fqtl_rs::genomics::impute::{impute_ld_blocks, ImputeCounts, LdImputeParams};
use fqtl_rs::io::genotype::{filter_individuals, GenotypeMatrix, GenotypeReader};
use fqtl_rs::io::plink::{read_genotypes, BedReader, GenotypeInputParams};
use fqtl_rs::io::results::{resolve_chromosome_path, CHROMOSOME_PLACEHOLDER};
use fqtl_rs::io::text::read_id_table;
use fqtl_rs::linalg::masked::{fill_missing_with_means, Masked, MaskedMatOps};
use fqtl_rs::natto::{compute_ancestry_pcs, Estimator, LogitParams, NattoParams, PipModel};
use fqtl_rs::stats::multi_trait::TraitCorrelation;
use fqtl_rs::summary_stats::ld_block::{
    assign_traits, select_ld_blocks, LdBlock, LdBlockInputParams, LdBlockParams, TraitAssignment,
};
use fqtl_rs::susie::individual::unusable_traits;
use log::{info, warn};
use nalgebra::{DMatrix, DVector};
use serde::Serialize;
use std::collections::HashSet;
use std::ops::Bound::Excluded;

// ── Run: output, threads, seed ───────────────────────────────────────────────

/// Output prefix and thread count; every fit command takes these.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct RunArgs {
    #[arg(
        short,
        long,
        value_parser = output_prefix,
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
    pub threads: usize,
}

impl RunArgs {
    /// Create the output directory and size the global thread pool from `--threads`.
    pub fn init(&self) -> Result<()> {
        fqtl_rs::io::text::mkdir_parent(&self.output)?;
        if self.threads > 0 {
            rayon::ThreadPoolBuilder::new()
                .num_threads(self.threads)
                .build_global()
                .context("setting --threads")?;
        }
        Ok(())
    }

    /// Number of threads in use: `--threads`, or all cores.
    pub fn num_threads(&self) -> usize {
        rayon::current_num_threads()
    }
}

/// One of `count` shards of a run: `index` in `1..=count`. Written `I/N`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shard {
    pub index: usize,
    pub count: usize,
}

impl std::str::FromStr for Shard {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        let (i, n) = s
            .split_once('/')
            .with_context(|| format!("'{s}' is not I/N, e.g. 2/8"))?;
        let parse = |v: &str| {
            v.trim()
                .parse::<usize>()
                .with_context(|| format!("'{s}' is not I/N, e.g. 2/8"))
        };
        let (index, count) = (parse(i)?, parse(n)?);
        ensure!(
            (1..=count).contains(&index),
            "shard {s}: I counts from 1 to N"
        );
        Ok(Shard { index, count })
    }
}

impl std::fmt::Display for Shard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.index, self.count)
    }
}

impl Serialize for Shard {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

/// `--shard`: fit a share of the LD blocks, for runs split across jobs.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct ShardArgs {
    #[arg(
        long,
        value_parser = |s: &str| s.parse::<Shard>(),
        help_heading = "Run",
        help = "Fit shard I of N (I/N, from 1): its stretch of the LD blocks",
        long_help = "Fit shard I of N (written I/N, I from 1 to N).\n\
                     A shard fits a stretch of consecutive LD blocks; the N stretches have about equal expected cost.\n\
                     What the blocks share still comes from the whole input: the blocks themselves, the traits of each block, NATTO's default cutoff.\n\
                     So every shard repeats that work: estimated LD blocks (give --ld-blocks to skip it) and the NATTO fits' --pc-bed PCs.\n\
                     Outputs go to {output}.shard-I-of-N.*.\n\
                     `fqtl merge -o {output} {output}.shard-*-of-N` joins them into the outputs of one run."
    )]
    pub shard: Option<Shard>,
}

impl ShardArgs {
    /// The prefix this run writes to: `{output}.shard-I-of-N`, or `output`.
    pub fn output(&self, output: &str) -> String {
        match self.shard {
            Some(Shard { index, count }) => format!("{output}.shard-{index}-of-{count}"),
            None => output.to_owned(),
        }
    }

    /// The blocks this run fits, in order, given every block's expected cost:
    /// all of them, or this shard's stretch.
    pub fn blocks(&self, costs: &[f64]) -> Vec<usize> {
        let Some(shard) = self.shard else {
            return (0..costs.len()).collect();
        };
        let blocks: Vec<usize> = compute_block_shards(costs, shard.count)
            .into_iter()
            .enumerate()
            .filter(|&(_, k)| k + 1 == shard.index)
            .map(|(b, _)| b)
            .collect();
        info!("shard {shard}: {} of {} blocks", blocks.len(), costs.len());
        blocks
    }
}

/// Each block's expected cost for an individual-level fit: variants × traits
/// (the sample size, and SuSiE's L, are the same for every block).
pub fn block_costs(blocks: &[LdBlock], per_block: &[Vec<usize>]) -> Vec<f64> {
    blocks
        .iter()
        .zip(per_block)
        .map(|(block, traits)| (block.num_snps() * traits.len()) as f64)
        .collect()
}

/// Random seed, for commands whose randomness can be seeded.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct SeedArgs {
    #[arg(long, default_value_t = 42, help_heading = "Run", help = "Random seed")]
    pub seed: u64,
}

// ── Device ───────────────────────────────────────────────────────────────────

/// Hardware backend for SGVB (fit-regression).
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DeviceKind {
    Cpu,
    Cuda,
    Metal,
}

/// Compute device for SGVB fits (fit-regression).
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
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
}

// ── Genotypes ────────────────────────────────────────────────────────────────

/// A PLINK BED region and the individuals to use from it.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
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
        value_parser = at_least(1),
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
            fill_missing_by_mean: true,
        }
    }
}

// ── LD blocks ────────────────────────────────────────────────────────────────

/// LD blocks: read from a file, or estimated from the genotypes.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct LdBlockArgs {
    #[arg(
        long,
        help_heading = "LD Blocks",
        help = "LD block file (BED: chr, start, end); estimated if omitted",
        long_help = "LD block file in BED format (chr, start, end).\n\
                     Each block is fine-mapped independently; variants in none are left out, with a warning.\n\
                     If omitted, blocks are estimated from the genotypes via Nystrom and rSVD embedding distances."
    )]
    pub ld_blocks: Option<Box<str>>,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 500,
        help_heading = "LD Blocks",
        help = "Number of landmark SNPs for Nystrom LD block estimation"
    )]
    pub num_landmarks: usize,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 20,
        help_heading = "LD Blocks",
        help = "rSVD rank for LD block estimation"
    )]
    pub block_rank: usize,

    #[arg(
        long,
        default_value_t = 200,
        help_heading = "LD Blocks",
        help = "Minimum LD block size in SNPs (smaller blocks are merged)"
    )]
    pub min_block_snps: usize,

    #[arg(
        value_parser = at_least(1),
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
                num_components: self.block_rank,
                min_block_snps: Some(self.min_block_snps),
                max_block_snps: Some(self.max_block_snps),
                seed,
            },
        }
    }
}

// ── Missing genotype calls ───────────────────────────────────────────────────

/// How a fit treats missing genotype calls.
#[derive(ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MissingCalls {
    /// Leave them to the fit: the NATTO fits leave each out of its variant's fit; fit-susie and fit-mtsusie fill each with its variant's mean
    #[default]
    None,
    /// Fill them from LD first, as `fqtl impute` does, among the fit's individuals; the calls it cannot make go to the fit as missing
    Ld,
}

/// LD imputation of missing calls: `fqtl impute`, and the fits'
/// `--impute-missing ld`.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct LdImputeArgs {
    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = LdImputeParams::default().num_neighbours,
        help_heading = "Imputation",
        help = "Neighbours a variant's missing calls are predicted from: its most correlated in the LD block"
    )]
    pub num_neighbours: usize,

    #[arg(
        value_parser = positive::<f64>(),
        long,
        default_value_t = LdImputeParams::default().ridge,
        help_heading = "Imputation",
        help = "Ridge on the neighbours' standardized coefficients, per called individual"
    )]
    pub ridge: f64,

    #[arg(
        value_parser = within(0.0..0.5),
        long,
        default_value_t = LdImputeParams::default().max_distance,
        help_heading = "Imputation",
        help = "A predicted dosage within this of 0, 1 or 2 becomes that call; else the call stays missing"
    )]
    pub max_distance: f64,

    #[arg(
        value_parser = within(0.0..=1.0),
        long,
        default_value_t = LdImputeParams::default().min_r2,
        help_heading = "Imputation",
        help = "The share of a variant's variance its neighbours must explain (R² over its calls) for any of its missing calls to be filled"
    )]
    pub min_r2: f64,
}

impl LdImputeArgs {
    fn params(&self) -> LdImputeParams {
        LdImputeParams {
            num_neighbours: self.num_neighbours,
            ridge: self.ridge,
            max_distance: self.max_distance,
            min_r2: self.min_r2,
        }
    }

    /// Fill the missing calls of `blocks` of `geno` from LD, logging how
    /// many of their missing calls were filled.
    pub fn impute<'a>(
        &self,
        geno: &mut GenotypeMatrix,
        blocks: impl IntoIterator<Item = &'a LdBlock>,
    ) -> Result<ImputeCounts> {
        let ranges: Vec<_> = blocks.into_iter().map(|b| b.snp_start..b.snp_end).collect();
        let counts = impute_ld_blocks(&mut geno.genotypes, &ranges, &self.params())?;
        info!(
            "LD imputation: {} of {} missing calls filled",
            counts.filled, counts.missing
        );
        Ok(counts)
    }
}

/// `--impute-missing`, with its LD settings, of a fit on genotypes.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(
    mut_arg("num_neighbours", |a| a.long("impute-num-neighbours")),
    mut_arg("ridge", |a| a.long("impute-ridge")),
    mut_arg("max_distance", |a| a.long("impute-max-distance")),
    mut_arg("min_r2", |a| a.long("impute-min-r2")),
)]
pub struct MissingCallArgs {
    #[arg(
        long,
        value_enum,
        default_value_t = MissingCalls::None,
        help_heading = "Imputation",
        help = "Missing genotype calls: left to the fit (none), or filled from LD first (ld)"
    )]
    pub impute_missing: MissingCalls,

    #[command(flatten)]
    #[serde(flatten, serialize_with = "serialize_impute_flags")]
    pub ld: LdImputeArgs,
}

/// The LD settings under their flags in a fit, `impute-*`.
fn serialize_impute_flags<S: serde::Serializer>(
    ld: &LdImputeArgs,
    s: S,
) -> Result<S::Ok, S::Error> {
    let flags = serde_json::to_value(ld).map_err(serde::ser::Error::custom)?;
    let flags = flags.as_object().into_iter().flatten();
    s.collect_map(flags.map(|(flag, v)| (format!("impute-{flag}"), v)))
}

impl MissingCallArgs {
    /// Fill the missing calls of `geno` from LD, with `--impute-missing ld`,
    /// in the blocks a fit fits: those `selected` with traits in
    /// `per_block`. The counts are logged, not summarized: they differ from
    /// shard to shard.
    pub fn apply(
        &self,
        geno: &mut GenotypeMatrix,
        blocks: &[LdBlock],
        per_block: &[Vec<usize>],
        selected: &[usize],
    ) -> Result<()> {
        if self.impute_missing == MissingCalls::Ld {
            let fitted = selected
                .iter()
                .filter(|&&b| !per_block[b].is_empty())
                .map(|&b| &blocks[b]);
            self.ld.impute(geno, fitted)?;
        }
        Ok(())
    }
}

// ── SuSiE model ──────────────────────────────────────────────────────────────

/// SuSiE model settings shared by `fit-susie` and `fit-susie-rss`.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct SusieModelArgs {
    #[arg(
        value_parser = at_least(1),
        short = 'L',
        long,
        default_value_t = 10,
        help_heading = "Model",
        help = "Number of sparse components L (max causal variants per block)"
    )]
    pub num_components: usize,

    #[arg(
        long,
        help_heading = "Model",
        value_parser = positive::<f32>(),
        help = "Prior variance of one effect",
        long_help = "Prior variance of one effect.\n\
                     IBSS starts each effect there and then estimates its own prior variance, as susieR (an effect estimated at 0 is inactive).\n\
                     MCMC starts there and samples it, by a conjugate inverse-gamma Gibbs step (prior InvGamma(1, 0.01) on the z-score scale).\n\
                     Default: fit-susie uses 0.2, of the phenotype variance.\n\
                     fit-susie-rss uses h²/L in each LD block, on the z-score scale.\n\
                     There h² is that block's own LDSC estimate: the mean over the traits observing the same variants, fitted together."
    )]
    pub prior_var: Option<f32>,
}

/// IBSS settings shared by `fit-susie` and `fit-mtsusie`.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct IbssArgs {
    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 100,
        help_heading = "Algorithm",
        help = "Max IBSS sweeps"
    )]
    pub num_iterations: usize,

    #[arg(
        long,
        value_parser = non_negative::<f64>(),
        default_value_t = 1e-3,
        help_heading = "Algorithm",
        help = "ELBO convergence tolerance"
    )]
    pub tol: f64,
}

// ── Value checks (clap reports a failure with the flag's name) ─────────────

/// An output prefix: the start of file names, not a folder.
pub fn output_prefix(s: &str) -> Result<Box<str>> {
    ensure!(
        !s.is_empty() && !s.ends_with('/'),
        "must end in the start of file names, like '{s}run'"
    );
    Ok(s.into())
}

/// A count of at least `min`.
pub fn at_least(min: usize) -> impl Fn(&str) -> Result<usize> + Clone + Send + Sync + 'static {
    move |s| {
        let v: usize = s.parse()?;
        ensure!(v >= min, "must be at least {min}");
        Ok(v)
    }
}

/// A finite number in `range`, e.g. `(Excluded(0.0), Excluded(1.0))` or
/// `0.0..0.5`.
pub fn within<T, R>(range: R) -> impl Fn(&str) -> Result<T> + Clone + Send + Sync + 'static
where
    T: num_traits::Float + std::str::FromStr + std::fmt::Display + Send + Sync + 'static,
    T::Err: std::error::Error + Send + Sync + 'static,
    R: std::ops::RangeBounds<T> + Clone + Send + Sync + 'static,
{
    use std::ops::Bound::*;
    let lower = match range.start_bound() {
        Included(a) => format!("[{a}"),
        Excluded(a) => format!("({a}"),
        Unbounded => "(-inf".into(),
    };
    let upper = match range.end_bound() {
        Included(b) => format!("{b}]"),
        Excluded(b) => format!("{b})"),
        Unbounded => "inf)".into(),
    };
    move |s| {
        let v: T = s.parse()?;
        ensure!(
            v.is_finite() && range.contains(&v),
            "must be a finite number in {lower}, {upper}"
        );
        Ok(v)
    }
}

/// A finite number above 0.
pub fn positive<T>() -> impl Fn(&str) -> Result<T> + Clone + Send + Sync + 'static
where
    T: num_traits::Float + std::str::FromStr + std::fmt::Display + Send + Sync + 'static,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    within((
        std::ops::Bound::Excluded(T::zero()),
        std::ops::Bound::Unbounded,
    ))
}

/// A finite number of at least 0.
pub fn non_negative<T>() -> impl Fn(&str) -> Result<T> + Clone + Send + Sync + 'static
where
    T: num_traits::Float + std::str::FromStr + std::fmt::Display + Send + Sync + 'static,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    within(T::zero()..)
}

// ── Genes ────────────────────────────────────────────────────────────────────

/// Gene annotations that place each trait (gene) in an LD block.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct GeneArgs {
    #[arg(
        long,
        help_heading = "Genes",
        help = "Gene annotations (GTF/GFF, or BED: chr start end gene_id [name [strand]])",
        long_help = "Gene annotations: GTF/GFF, or BED with columns chr, start, end, gene_id and optionally gene_name and strand.\n\
                     Traits are matched to genes by Ensembl id (version ignored) or gene name.\n\
                     Each trait is fitted only in the LD block holding its TSS, on every variant of that block.\n\
                     Without this, every trait is fitted in every block."
    )]
    pub genes: Option<Box<str>>,
}

/// The genes of the `--genes` file `path`, on `chromosome` if given; an error
/// if there are none.
pub fn read_genes(path: &str, chromosome: Option<&str>) -> Result<Vec<Gene>> {
    let genes = read_gene_annotations(path, chromosome, None, None, 0)?.genes;
    ensure!(
        !genes.is_empty(),
        "--genes {path}: no genes read{} (BED files must end in .bed or .bed.gz)",
        chromosome.map_or(String::new(), |c| format!(" on chromosome {c}"))
    );
    Ok(genes)
}

impl GeneArgs {
    /// Assign the traits `names` to `blocks`: by TSS with `--genes`, else every
    /// trait to every block. The `unusable` ones, which cannot be fitted (with
    /// the reasons), go to none, and lead the skipped ones; those skipped here
    /// are logged. An error if no trait is left.
    pub fn assign(
        &self,
        blocks: &[LdBlock],
        geno: &GenotypeMatrix,
        names: &[Box<str>],
        chromosome: Option<&str>,
        unusable: Vec<(usize, String)>,
    ) -> Result<TraitAssignment> {
        let genes = match self.genes.as_deref() {
            None => None,
            Some(path) => Some(read_genes(path, chromosome)?),
        };
        let mut out = assign_traits(
            blocks,
            &geno.chromosomes,
            &geno.positions,
            names,
            genes.as_deref(),
        );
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
        let is_unusable: HashSet<usize> = unusable.iter().map(|&(t, _)| t).collect();
        for traits in &mut out.per_block {
            traits.retain(|t| !is_unusable.contains(t));
        }
        out.skipped.retain(|(t, _)| !is_unusable.contains(t));
        warn_skipped(names, &out.skipped);
        out.skipped.splice(0..0, unusable);
        if out.per_block.iter().all(Vec::is_empty) {
            return Err(no_trait(names, &out.skipped));
        }
        Ok(out)
    }
}

/// Log the `skipped` traits, with the reasons.
pub fn warn_skipped(names: &[Box<str>], skipped: &[(usize, String)]) {
    for (t, why) in skipped {
        warn!("trait {}: {why}; not fitted", names[*t]);
    }
}

/// The error of a run whose traits are all `skipped`, with the first reason.
fn no_trait(names: &[Box<str>], skipped: &[(usize, String)]) -> anyhow::Error {
    let why = skipped.first().map_or(String::new(), |(t, why)| {
        format!(" (trait {}: {why})", names[*t])
    });
    anyhow!("no trait can be fitted{why}")
}

/// Traits that were not fitted, with the reason, for the parameters JSON.
pub fn skipped_json(names: &[Box<str>], skipped: &[(usize, String)]) -> serde_json::Value {
    skipped
        .iter()
        .map(|(t, why)| serde_json::json!({"trait": names[*t], "reason": why}))
        .collect()
}

// ── Phenotypes ───────────────────────────────────────────────────────────────

/// The help text's lines on the table formats `read_id_table` reads.
macro_rules! table_formats {
    () => {
        "The format follows the extension, in any case:\n\
         parquet (.parquet, .pq), with the id first or as pandas' named index, and every other column numeric;\n\
         comma-separated (.csv, .csv.gz), with no comma inside a quoted field;\n\
         otherwise tab- or whitespace-separated, gzipped or not.\n\
         A first column with an empty header (R's or pandas' row names) is dropped."
    };
}
pub(crate) use table_formats;

/// Phenotype and covariate tables for individual-level fits.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct PhenotypeArgs {
    #[arg(
        long,
        help_heading = "Phenotype",
        help = "Phenotype table: header, first column = individual id",
        long_help = concat!(
            "Phenotype table: a header, and the individual id in its first column.\n",
            table_formats!()
        )
    )]
    pub pheno: Box<str>,

    #[arg(
        long,
        value_delimiter = ',',
        help_heading = "Phenotype",
        help = "Phenotype columns to fit, comma-separated (default: every data column)",
        long_help = "Phenotype columns to fit, comma-separated (default: every data column).\n\
                     A missing value (NA or any non-numeric cell) leaves that individual out of that trait's fit only."
    )]
    pub pheno_cols: Vec<Box<str>>,

    #[arg(
        long,
        value_delimiter = ',',
        help_heading = "Phenotype",
        help = "Covariate tables, comma-separated: header, first column = individual id",
        long_help = concat!(
            "Covariate tables, comma-separated (paths cannot contain commas).\n\
             Each has a header and the individual id in its first column.\n",
            table_formats!(),
            "\nTheir columns are joined by id: known covariates, `fqtl pca` ancestry or expression PCs.\n\
                     {chr} in a path stands for --chromosome.\n\
                     For example, pcs.loco-{chr}.pcs.tsv.gz picks the PCs that leave the fitted chromosome out.\n\
                     A missing covariate (NA, a non-numeric cell, or no row for the individual) is filled with that covariate's observed mean.\n\
                     A 0/1 indicator column per missing pattern joins the covariates, so no individual is dropped."
        )
    )]
    pub covar: Vec<Box<str>>,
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

/// The genotypes (a missing call is NaN) and phenotypes of the individuals
/// with both.
fn read_individuals(
    genotypes: &GenotypeArgs,
    phenotype: &PhenotypeArgs,
) -> Result<(GenotypeMatrix, Phenotype)> {
    let mut geno = read_genotypes(&GenotypeInputParams {
        fill_missing_by_mean: false,
        ..GenotypeInputParams::from(genotypes)
    })?;
    let pheno = phenotype.read(&geno, genotypes.chromosome.as_deref())?;
    filter_individuals(&mut geno, &pheno.keep);
    Ok((geno, pheno))
}

/// The genotypes and phenotypes of a SuSiE fit on individual-level data.
pub struct SusieData {
    /// The genotypes of the individuals kept; a missing call is NaN.
    pub geno: GenotypeMatrix,
    pub pheno: Phenotype,
    /// Traits that cannot be fitted ([`unusable_traits`]), with the reason.
    pub skipped: Vec<(usize, String)>,
}

impl SusieData {
    /// Read the tables for `command`, warning of the traits skipped. Missing
    /// calls stay missing: each block fills them with the variant's mean.
    pub fn read(
        command: &str,
        genotypes: &GenotypeArgs,
        phenotype: &PhenotypeArgs,
    ) -> Result<Self> {
        let (geno, pheno) = read_individuals(genotypes, phenotype)?;
        let n = geno.num_individuals();
        ensure!(n > 2, "{command}: only {n} individuals with complete data");
        info!(
            "{command}: {} individuals, {} variants, {} traits, {} covariates",
            n,
            geno.num_snps(),
            pheno.names.len(),
            pheno.w.ncols()
        );
        let skipped = unusable_traits(&pheno.y, &pheno.w);
        warn_skipped(&pheno.names, &skipped);
        Ok(Self {
            geno,
            pheno,
            skipped,
        })
    }
}

impl PhenotypeArgs {
    /// Read the tables and keep the genotyped individuals with at least one
    /// observed phenotype. Other missing phenotypes stay NaN: each trait leaves
    /// them out of its own fit. Missing covariates are filled as
    /// [`covariates_with_indicators`] does. `chromosome` fills `{chr}` in a
    /// covariate path.
    pub fn read(&self, geno: &GenotypeMatrix, chromosome: Option<&str>) -> Result<Phenotype> {
        let pheno = read_id_table(&self.pheno)?;
        if pheno.names.is_empty() {
            bail!("{} has no phenotype column after the id column", self.pheno);
        }
        if let Some(c) = first_repeated(&self.pheno_cols) {
            bail!("--pheno-cols names '{c}' twice");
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
        let asked: HashSet<_> = cols.iter().map(|&c| &pheno.names[c]).collect();
        if let Some(name) = first_repeated(pheno.names.iter().filter(|n| asked.contains(n))) {
            bail!("{} has a column '{name}' twice", self.pheno);
        }
        let paths = self
            .covar
            .iter()
            .map(|path| covariate_path(path, chromosome))
            .collect::<Result<Vec<_>>>()?;
        if let Some(path) = first_repeated(&paths) {
            bail!("--covar {path} is given twice");
        }
        let covar = paths
            .into_iter()
            .map(|path| Ok((read_id_table(&path)?, path)))
            .collect::<Result<Vec<_>>>()?;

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
        if let Some(id) = first_repeated(ids()) {
            bail!(
                "the genotypes have the individual id '{id}' twice: the phenotype is joined by \
                 individual id alone (not family id), so each must be unique"
            );
        }
        let y_rows: Vec<&[f64]> = ids().map(|id| pheno.rows[id].as_slice()).collect();
        let y = DMatrix::from_fn(n, cols.len(), |r, c| {
            let v = y_rows[r][cols[c]];
            if v.is_finite() {
                v
            } else {
                f64::NAN
            }
        });
        // each table's columns, joined by id
        let mut raw: Vec<DVector<f64>> = Vec::new();
        let mut covar_names: Vec<Box<str>> = Vec::new();
        for (t, path) in &covar {
            let w_rows: Vec<Option<&Vec<f64>>> = ids().map(|id| t.rows.get(id)).collect();
            let no_row = w_rows.iter().filter(|r| r.is_none()).count();
            ensure!(
                no_row < n,
                "no individual with a phenotype has a row in {path}; do its ids match the \
                 genotypes' individual ids?"
            );
            if no_row > 0 {
                warn!("{no_row} individuals have no row in {path}; their covariates are missing");
            }
            raw.extend((0..t.names.len()).map(|c| {
                DVector::from_iterator(n, w_rows.iter().map(|r| r.map_or(f64::NAN, |row| row[c])))
            }));
            covar_names.extend(t.names.iter().cloned());
        }
        let w = if raw.is_empty() {
            DMatrix::zeros(n, 0)
        } else {
            covariates_with_indicators(&DMatrix::from_columns(&raw), &covar_names)?
        };
        let names = cols.iter().map(|&c| pheno.names[c].clone()).collect();
        Ok(Phenotype { keep, y, names, w })
    }
}

/// The first item seen before.
fn first_repeated<T: std::hash::Hash + Eq + Copy>(items: impl IntoIterator<Item = T>) -> Option<T> {
    let mut seen = HashSet::new();
    items.into_iter().find(|&x| !seen.insert(x))
}

/// A `--covar` path with `{chr}` replaced by the fitted chromosome's
/// canonical name, as `fqtl pca --loco` names its files.
fn covariate_path(path: &str, chromosome: Option<&str>) -> Result<String> {
    if !path.contains(CHROMOSOME_PLACEHOLDER) {
        return Ok(path.to_owned());
    }
    let chr = chromosome.with_context(|| {
        format!(
            "--covar {path}: {CHROMOSOME_PLACEHOLDER} stands for --chromosome, which is not given"
        )
    })?;
    Ok(resolve_chromosome_path(path, chr))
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

// ── Traits fitted together ───────────────────────────────────────────────────

/// Warn when one pair of traits is correlated above this: a few near-copies
/// among many traits hardly move the typical correlation.
const MAX_PAIR_CORRELATION: f64 = 0.5;

/// The traits that are fitted: all of `names` but the `skipped`, and an error
/// if that leaves none.
pub fn fitted_traits(names: &[Box<str>], skipped: &[(usize, String)]) -> Result<Vec<usize>> {
    let traits: Vec<usize> = (0..names.len())
        .filter(|t| skipped.iter().all(|(s, _)| s != t))
        .collect();
    if traits.is_empty() {
        return Err(no_trait(names, skipped));
    }
    Ok(traits)
}

/// The LD blocks of `geno`, each to fit `traits` in, and the numbers of those
/// this shard fits, whose missing calls are filled as `missing` says.
pub fn joint_blocks(
    geno: &mut GenotypeMatrix,
    traits: &[usize],
    ld: &LdBlockArgs,
    missing: &MissingCallArgs,
    shard: &ShardArgs,
    seed: u64,
) -> Result<(Vec<LdBlock>, Vec<usize>)> {
    let blocks = select_ld_blocks(geno, &ld.to_params(seed))?;
    info!("Using {} LD blocks", blocks.len());
    let per_block = vec![traits.to_vec(); blocks.len()];
    let selected = shard.blocks(&block_costs(&blocks, &per_block));
    missing.apply(geno, &blocks, &per_block, &selected)?;
    Ok((blocks, selected))
}

/// Log the typical correlation the covariates leave between the traits and
/// return it, with a warning of a pair of near-copies; `name` gives a trait's
/// name.
pub fn report_trait_correlation<'a>(
    correlation: &TraitCorrelation,
    name: impl Fn(usize) -> &'a str,
) -> f64 {
    info!(
        "correlation the covariates leave between traits: {:.2}",
        correlation.typical
    );
    if let Some((s, t, size)) = correlation.closest.filter(|c| c.2 > MAX_PAIR_CORRELATION) {
        warn!(
            "traits {} and {} have a correlation of {size:.2} given the covariates: near-copies \
             count the same evidence more than once, and can give false credible sets",
            name(s),
            name(t)
        );
    }
    // rounded: the shards of a run, on different machines, must agree
    (correlation.typical * 1e4).round() / 1e4
}

/// Warn that the correlation left between the traits, which a joint fit takes
/// as independent, is too high, with what it does to the fit.
pub fn warn_correlated_traits(correlation: f64, consequence: &str) {
    warn!(
        "the covariates leave a correlation of {correlation:.2} between traits, which the model \
         takes as independent: if it is an environment they share, {consequence}. Add covariates \
         that carry it, e.g. expression PCs of other genes (fqtl pca --pheno --loco)"
    );
}

// ── NATTO ────────────────────────────────────────────────────────────────────

/// How each cut's contrast adjusts for the outcome.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NattoEstimator {
    /// With a cross-fitted kernel-ridge expected outcome shared by both arms
    Aipw,
    /// With a constant expected outcome: the Hájek contrast
    Hajek,
}

impl From<NattoEstimator> for Estimator {
    fn from(e: NattoEstimator) -> Self {
        match e {
            NattoEstimator::Aipw => Estimator::Aipw,
            NattoEstimator::Hajek => Estimator::Hajek,
        }
    }
}

/// What gives the variants' Bayes factors, and so the PIPs.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NattoPip {
    /// Both cuts' contrasts jointly, as asymptotically normal estimates
    AsymptoticNormality,
    /// The variant's propensity with the trait against without it, over four
    /// modes of action: 0|12, 01|2, 1|02 and additive
    Nested,
}

impl From<NattoPip> for PipModel {
    fn from(p: NattoPip) -> Self {
        match p {
            NattoPip::AsymptoticNormality => PipModel::AsymptoticNormality,
            NattoPip::Nested => PipModel::Nested,
        }
    }
}

/// NATTO's settings, shared by `fit-natto` and `fit-mtnatto`.
#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct NattoArgs {
    #[arg(
        long,
        help_heading = "Ancestry",
        help = "PLINK BED prefix of genome-wide variants; its top PCs join the covariates"
    )]
    pub pc_bed: Option<Box<str>>,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 5,
        help_heading = "Ancestry",
        help = "Number of PCs from --pc-bed"
    )]
    pub num_pcs: usize,

    #[arg(
        value_parser = at_least(1),
        short = 'L',
        long,
        default_value_t = 10,
        help_heading = "NATTO",
        help = "Maximum number of selections L"
    )]
    pub num_components: usize,

    #[arg(
        value_parser = at_least(2),
        long,
        default_value_t = 5,
        help_heading = "NATTO",
        help = "Cross-fitting folds"
    )]
    pub num_folds: usize,

    #[arg(
        long,
        value_parser = within((Excluded(0.0), Excluded(1.0))),
        default_value_t = 0.95,
        help_heading = "NATTO",
        help = "Credible-set coverage"
    )]
    pub coverage: f64,

    #[arg(
        long,
        value_parser = positive::<f64>(),
        help_heading = "NATTO",
        help = "Stopping cutoff on |z| (default: Bonferroni, qnorm(1 - 0.05/(2p)))",
        long_help = "Stopping cutoff on |z|.\n\
                     Default: Bonferroni, qnorm(1 - 0.05/(2p)).\n\
                     Here p is the number of variants each trait is tested at: all variants, or with --genes the variants of the trait's block."
    )]
    pub cutoff: Option<f64>,

    #[arg(
        long,
        value_parser = positive::<f64>(),
        default_value_t = 0.2,
        help_heading = "NATTO",
        help = "ABF prior sd of an effect, as a fraction of sd(y)"
    )]
    pub prior_sd_ratio: f64,

    #[arg(
        long,
        default_value_t = 10,
        help_heading = "NATTO",
        help = "Drop a cut if an arm has fewer samples in a training fold"
    )]
    pub min_arm: usize,

    #[arg(
        long,
        default_value_t = 20.0,
        help_heading = "NATTO",
        help = "Drop a cut if its smaller arm's effective sample size under overlap weights is below this"
    )]
    pub min_arm_ess: f64,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = LogitParams::default().max_iter,
        help_heading = "NATTO",
        help = "Newton iterations a propensity fit takes at most; a cut whose fit needs more is left out"
    )]
    pub propensity_num_iterations: usize,

    #[arg(
        long,
        value_parser = positive::<f64>(),
        default_value_t = LogitParams::default().tol,
        help_heading = "NATTO",
        help = "Propensity fits stop once a Newton step changes the penalized log-likelihood by at most this times 1 + |log-likelihood|"
    )]
    pub propensity_tol: f64,

    #[arg(
        long,
        default_value_t = NattoParams::default().backfit_sweeps,
        help_heading = "NATTO",
        help = "Backfitting sweeps after the forward rounds, at most (0 = off): they stop once one changes no effect"
    )]
    pub backfit_sweeps: usize,

    #[arg(
        long,
        value_enum,
        default_value_t = NattoEstimator::Aipw,
        help_heading = "NATTO",
        help = "Contrast of each cut"
    )]
    pub estimator: NattoEstimator,

    #[arg(
        long,
        value_enum,
        default_value_t = NattoPip::AsymptoticNormality,
        help_heading = "NATTO",
        help = "What the PIPs are computed from, and so which variants are selected; each effect is estimated and tested the same way",
    )]
    pub pip: NattoPip,
}

impl NattoArgs {
    /// The library's settings, with `cutoff` where `--cutoff` is not given.
    pub fn to_params(&self, seed: u64, cutoff: Option<f64>) -> NattoParams {
        NattoParams {
            num_components: self.num_components,
            num_folds: self.num_folds,
            coverage: self.coverage,
            cutoff: self.cutoff.or(cutoff),
            prior_sd_ratio: self.prior_sd_ratio,
            min_arm: self.min_arm,
            min_arm_ess: self.min_arm_ess,
            propensity_max_iter: self.propensity_num_iterations,
            propensity_tol: self.propensity_tol,
            seed,
            backfit_sweeps: self.backfit_sweeps,
            estimator: self.estimator.into(),
            pip: self.pip.into(),
            ..NattoParams::default()
        }
    }
}

/// The genotypes, phenotypes and covariates of a NATTO fit.
pub struct NattoData {
    /// The genotypes of the individuals kept. A missing call is NaN (unless
    /// imputed): it is left out of its own variant's fits.
    pub geno: GenotypeMatrix,
    /// With the PCs of `--pc-bed` among its covariates.
    pub pheno: Phenotype,
}

impl NattoData {
    /// Read the tables for `command`.
    pub fn read(
        command: &str,
        genotypes: &GenotypeArgs,
        phenotype: &PhenotypeArgs,
        natto: &NattoArgs,
    ) -> Result<Self> {
        let (geno, mut pheno) = read_individuals(genotypes, phenotype)?;
        info!(
            "{command}: {} individuals, {} variants, {} traits",
            geno.num_individuals(),
            geno.num_snps(),
            pheno.names.len()
        );
        if let Some(prefix) = &natto.pc_bed {
            let gw = BedReader::new(prefix)?.read(None, None)?;
            let pcs = compute_ancestry_pcs(&gw, &geno, natto.num_pcs)
                .with_context(|| format!("--pc-bed {prefix}"))?;
            let q = pheno.w.ncols();
            pheno.w = pheno.w.resize_horizontally(q + pcs.ncols(), 0.0);
            pheno.w.columns_mut(q, pcs.ncols()).copy_from(&pcs);
        }
        Ok(Self { geno, pheno })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use std::io::Write;

    #[derive(Parser)]
    struct Model {
        #[command(flatten)]
        model: SusieModelArgs,
    }

    #[derive(Parser)]
    struct Sharded {
        #[command(flatten)]
        shard: ShardArgs,
    }

    #[test]
    fn a_shard_is_i_of_n_from_one() {
        let parse = |s: &str| Sharded::try_parse_from(["x", "--shard", s]).map(|a| a.shard);
        let shard = parse("2/8").unwrap();
        assert_eq!(shard.shard, Some(Shard { index: 2, count: 8 }));
        assert_eq!(shard.output("run"), "run.shard-2-of-8");
        assert_eq!(serde_json::to_value(&shard).unwrap()["shard"], "2/8");
        for bad in ["0/8", "9/8", "1/0", "2", "a/8", "-1/8"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let whole = Sharded::try_parse_from(["x"]).unwrap().shard;
        assert_eq!(whole.output("run"), "run");
        assert_eq!(whole.blocks(&[1.0, 2.0, 3.0]), [0, 1, 2]);
    }

    #[test]
    fn the_shards_of_a_run_fit_every_block_once() {
        let costs = [5.0, 1.0, 8.0, 2.0, 2.0, 0.0, 7.0];
        let mut seen = Vec::new();
        for index in 1..=3 {
            let shard = ShardArgs {
                shard: Some(Shard { index, count: 3 }),
            };
            let blocks = shard.blocks(&costs);
            assert!(blocks.windows(2).all(|w| w[0] < w[1]), "in order");
            seen.extend(blocks);
        }
        seen.sort();
        assert_eq!(seen, (0..costs.len()).collect::<Vec<_>>());
    }

    #[test]
    fn value_checks_reject_what_is_out_of_range() {
        let unit = within((
            std::ops::Bound::Excluded(0.0),
            std::ops::Bound::Excluded(1.0),
        ));
        assert_eq!(unit("0.5").unwrap(), 0.5);
        assert!(unit("0").is_err() && unit("1").is_err() && unit("nan").is_err());
        let half = within(0.0..0.5);
        assert!(half("0").is_ok() && half("0.5").is_err());
        assert_eq!(
            unit("2").unwrap_err().to_string(),
            "must be a finite number in (0, 1)",
        );
        let two = at_least(2);
        assert_eq!(two("2").unwrap(), 2);
        assert!(two("1").is_err() && two("x").is_err() && two("-1").is_err());
        assert_eq!(positive::<f32>()("0.5").unwrap(), 0.5);
        for bad in ["0", "-1", "nan", "inf", "x"] {
            assert!(positive::<f64>()(bad).is_err(), "{bad}");
        }
        assert_eq!(non_negative::<f64>()("0").unwrap(), 0.0);
        for bad in ["-0.1", "nan", "inf"] {
            assert!(non_negative::<f32>()(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn prior_var_is_one_number() {
        let m = Model::try_parse_from(["fqtl", "--prior-var", "0.5"]).unwrap();
        assert_eq!(m.model.prior_var, Some(0.5));
        assert!(Model::try_parse_from(["fqtl", "--prior-var", "0.1,0.2"]).is_err());
        for bad in ["0", "-1", "nan", "inf"] {
            let arg = format!("--prior-var={bad}");
            assert!(
                Model::try_parse_from(["fqtl", &arg]).is_err(),
                "{bad} accepted"
            );
        }
        assert_eq!(
            Model::try_parse_from(["fqtl"]).unwrap().model.prior_var,
            None
        );
    }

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
            covar: vec![covar],
        };
        // i5 has no phenotype row; i3 has no phenotype value; i4 lacks a
        // covariate, so it is kept with the covariate at its mean and a
        // missing indicator
        let got = args
            .read(&geno(&["i6", "i1", "i2", "i3", "i4", "i5"]), None)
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
            covar: vec![covar],
        };
        let e = args
            .read(&geno(&["i1", "i2"]), None)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("no individual"), "{e}");
    }

    #[test]
    fn covariate_tables_join_by_id_in_the_order_given() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(&dir, "p.tsv", "id\ty\ni1\t1\ni2\t2\ni3\t3\n");
        let one = table(
            &dir,
            "all.tsv",
            "id\tq\tPC1\tPC2\ni1\t0.1\t5\t-1\ni2\t0.2\t6\t0\ni3\t0.4\t8\t2\n",
        );
        let q = table(&dir, "q.tsv", "id\tq\ni3\t0.4\ni1\t0.1\ni2\t0.2\n");
        let pcs = table(
            &dir,
            "pcs.tsv",
            "iid\tPC1\tPC2\ni2\t6\t0\ni1\t5\t-1\ni3\t8\t2\n",
        );
        let read = |covar: Vec<Box<str>>| {
            PhenotypeArgs {
                pheno: pheno.clone(),
                pheno_cols: vec![],
                covar,
            }
            .read(&geno(&["i1", "i2", "i3"]), None)
            .unwrap()
            .w
        };
        assert_eq!(read(vec![q, pcs]), read(vec![one]));
    }

    #[test]
    fn a_chr_in_a_covariate_path_is_the_fitted_chromosome() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(&dir, "p.tsv", "id\ty\ni1\t1\ni2\t2\n");
        table(&dir, "pcs.loco-22.tsv", "iid\tPC1\ni1\t22\ni2\t-22\n");
        table(&dir, "pcs.loco-21.tsv", "iid\tPC1\ni1\t21\ni2\t-21\n");
        let args = PhenotypeArgs {
            pheno,
            pheno_cols: vec![],
            covar: vec![dir
                .path()
                .join("pcs.loco-{chr}.tsv")
                .to_str()
                .unwrap()
                .into()],
        };
        let g = geno(&["i1", "i2"]);
        assert_eq!(args.read(&g, Some("22")).unwrap().w[(0, 0)], 22.0);
        assert_eq!(args.read(&g, Some("chr21")).unwrap().w[(0, 0)], 21.0);
        let e = args.read(&g, None).err().unwrap().to_string();
        assert!(e.contains("--chromosome"), "{e}");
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
            covar: vec![covar],
        };
        let got = args.read(&geno(&["i1", "i2", "i3", "i4"]), None).unwrap();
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
            covar: vec![],
        };
        let got = args.read(&geno(&["i1", "i2"]), None).unwrap();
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
            covar: vec![],
        };
        assert!(args.read(&geno(&["i1"]), None).is_err());
    }

    #[test]
    fn chosen_columns_are_read_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let pheno = table(&dir, "p.tsv", "id\ta\tb\tc\ni1\t1\t2\t3\ni2\t4\tNA\t6\n");
        let args = PhenotypeArgs {
            pheno: pheno.clone(),
            pheno_cols: vec!["c".into(), "b".into()],
            covar: vec![],
        };
        let got = args.read(&geno(&["i1", "i2"]), None).unwrap();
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
            covar: vec![],
        };
        assert!(bad.read(&geno(&["i1"]), None).is_err());
    }
}
