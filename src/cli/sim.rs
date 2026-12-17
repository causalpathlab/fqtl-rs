//! `sim`: one simulator built from shared parts (genotypes, causal effects,
//! confounders, mediation, noise), with presets for NATTO, SuSiE and
//! mediation benchmarks.

use anyhow::{ensure, Result};
use clap::{Args, ValueEnum};
use fqtl_rs::genomics::annotations::read_gene_annotations;
use fqtl_rs::io::genotype::GenotypeMatrix;
use fqtl_rs::io::plink::{read_genotypes, write_plink, GenotypeInputParams, PLINK_FILES};
use fqtl_rs::io::results::output_path;
use fqtl_rs::linalg::rand::mix_seed;
use fqtl_rs::simulation::effects::{CausalParams, EffectMode, EffectSizes};
use fqtl_rs::simulation::genotypes::{simulate_wright_fisher, AdmixtureParams, WrightFisherParams};
use fqtl_rs::simulation::noise::NoiseModel;
use fqtl_rs::simulation::observation::{
    TraitType, DEFAULT_DISPERSION, DEFAULT_MEAN_COUNT, DEFAULT_PREVALENCE,
};
use fqtl_rs::simulation::writer::{
    write_covar, write_genetic_covariance, write_ground_truth, write_mediation, write_pheno,
    write_sumstats, ColliderSelection, SumstatOutputs,
};
use fqtl_rs::simulation::{simulate, stream, GenotypeSource, MediationParams, SimParams};
use fqtl_rs::summary_stats::{ld_block::select_ld_blocks, writer::write_ld_blocks};
use log::info;
use serde::Serialize;
use std::ops::Bound::Excluded;

use super::common::{at_least, positive, within, LdBlockArgs, RunArgs, SeedArgs};

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Preset {
    /// One trait, three causal variants (additive, dominant, recessive) in admixed genotypes, ancestry acting on genotypes and phenotype
    Natto,
    /// Ten traits sharing causal variants in one LD block, GWAS summary statistics
    Susie,
    /// SNP → expression → phenotype with confounders, GWAS and eQTL summary statistics
    Mediation,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GenotypeModel {
    /// Admixed dosages in independent LD blocks of --block-snps variants
    Admixture,
    /// Wright–Fisher forward simulation (LD decays with distance, and blocks are estimated;
    /// its LD reaches across blocks, which inflates null GWAS z-scores)
    WrightFisher,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EffectSizesArg {
    /// N(0, 1), or the genetic-factor model with --num-genetic-factors
    Normal,
    /// ±U(0.5, 1): no causal effect is tiny
    Uniform,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModeArg {
    Additive,
    Dominant,
    Recessive,
    /// One copy against none or two
    Heterozygous,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TraitTypeArg {
    /// The simulated liability itself
    Continuous,
    /// Cases (1) are the --prevalence of individuals with the highest liability
    Binary,
    /// Poisson counts, log rate shifted by the liability (mean about --mean-count)
    Poisson,
    /// Negative binomial counts: Poisson's rate, extra variance --dispersion × rate²
    Negbin,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NoiseArg {
    Gaussian,
    /// Student t with 3 degrees of freedom (heavy tails)
    T3,
    /// Centered chi-square with 1 degree of freedom
    Skewed,
    /// Gaussian whose sd depends on --num-vqtl null variants
    Vqtl,
}

impl From<EffectSizesArg> for EffectSizes {
    fn from(a: EffectSizesArg) -> Self {
        match a {
            EffectSizesArg::Normal => EffectSizes::Normal,
            EffectSizesArg::Uniform => EffectSizes::Uniform,
        }
    }
}

impl From<ModeArg> for EffectMode {
    fn from(a: ModeArg) -> Self {
        match a {
            ModeArg::Additive => EffectMode::Additive,
            ModeArg::Dominant => EffectMode::Dominant,
            ModeArg::Recessive => EffectMode::Recessive,
            ModeArg::Heterozygous => EffectMode::Heterozygous,
        }
    }
}

impl From<NoiseArg> for NoiseModel {
    fn from(a: NoiseArg) -> Self {
        match a {
            NoiseArg::Gaussian => NoiseModel::Gaussian,
            NoiseArg::T3 => NoiseModel::StudentT,
            NoiseArg::Skewed => NoiseModel::Skewed,
            NoiseArg::Vqtl => NoiseModel::VarianceQtl,
        }
    }
}

const BY_PRESET: &str = "[default: by --preset]";

#[derive(Args, Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
#[command(after_long_help = "\
Defaults by preset (an explicit flag overrides its preset's value):
                            natto                  susie     mediation
  --num-snps                40                     1000      5000
  --block-snps              10                     100       100
  --fst                     0.15                   0         0
  --num-traits              1                      10        1
  --num-causal-blocks       3                      1         0
  --num-shared-causal       1                      5         1
  --num-independent-causal  0                      3         0
  --effect-sizes            uniform                normal    normal
  --h2                      0.2                    0.4       0
  --pve-ancestry            0.2 (admixed, 2+ pops) 0         0
  --num-confounders         0                      0         5
  --num-hidden-factors      5                      5         3
  --mediation               off                    off       on
  --write-sumstat                 off                    on        on
  --modes: additive,dominant,recessive for natto; additive for susie and mediation.

Files written under the output prefix:
  .bed/.bim/.fam            the genotypes, when simulated (.bg.bed/.bim/.fam: --num-background-snps)
  .pheno.tsv.gz             iid, trait1.. (as --trait-type observes them)
  .covar.tsv.gz             iid, ancestry q1.., confounders conf1.., null covariates null1..
  .ground_truth.tsv.gz      trait, snp_id, chr, pos, causal, mode, effect, theta_cut1, theta_cut2
  .genetic_covariance.tsv.gz  traits × traits, Σ_j β_j β_j' over the causal variants
  .ld_blocks.bed.gz         the LD blocks
  with --write-sumstat: .sumstats.bed.gz and .ld_scores.bed.gz
  with --mediation: .mediation_truth.tsv.gz, .genes.bed.gz and .expression.tsv.gz (observed genes),
    plus with --write-sumstat: .eqtl.sumstats.bed.gz (or .eqtl.discovery/.eqtl.replication with --num-discovery)
    and .collider_biased.sumstats.bed.gz with --induce-collider-bias")]
pub struct SimArgs {
    #[arg(long, value_enum, default_value_t = Preset::Natto, help_heading = "Run", help = "Defaults for a kind of benchmark (see below)")]
    pub preset: Preset,

    #[command(flatten)]
    #[serde(flatten)]
    pub run: RunArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub seed: SeedArgs,

    // ── genotypes ───────────────────────────────────────────────────────
    #[arg(long, value_enum, default_value_t = GenotypeModel::Admixture, help_heading = "Genotypes", help = "Genotype simulator (ignored with --bed-prefix)")]
    pub genotypes: GenotypeModel,

    #[arg(
        long,
        help_heading = "Genotypes",
        help = "Use the genotypes of this PLINK BED prefix instead of simulating them"
    )]
    pub bed_prefix: Option<Box<str>>,

    #[arg(
        long,
        help_heading = "Genotypes",
        help = "Chromosome: the one to read with --bed-prefix, else the simulated variants' label [default: 1]"
    )]
    pub chromosome: Option<Box<str>>,

    #[arg(
        long,
        requires = "bed_prefix",
        help_heading = "Genotypes",
        help = "Left genomic position bound in bp (inclusive), with --bed-prefix"
    )]
    pub left_bound: Option<u64>,

    #[arg(
        long,
        requires = "bed_prefix",
        help_heading = "Genotypes",
        help = "Right genomic position bound in bp (inclusive), with --bed-prefix"
    )]
    pub right_bound: Option<u64>,

    #[arg(long, value_parser = at_least(1), requires = "bed_prefix", help_heading = "Genotypes", help = "Subsample to at most N individuals, with --bed-prefix")]
    pub max_individuals: Option<usize>,

    #[arg(
        long,
        requires = "bed_prefix",
        conflicts_with = "remove",
        help_heading = "Genotypes",
        help = "Keep only these individuals (file or comma-separated IIDs), with --bed-prefix"
    )]
    pub keep: Option<Box<str>>,

    #[arg(
        long,
        requires = "bed_prefix",
        conflicts_with = "keep",
        help_heading = "Genotypes",
        help = "Remove these individuals (file or comma-separated IIDs), with --bed-prefix"
    )]
    pub remove: Option<Box<str>>,

    #[arg(long, value_parser = at_least(1), default_value_t = 2000, help_heading = "Genotypes", help = "Number of individuals")]
    pub num_individuals: usize,

    #[arg(long, value_parser = at_least(1), help_heading = "Genotypes", help = format!("Number of variants {BY_PRESET}"))]
    pub num_snps: Option<usize>,

    #[arg(long, value_parser = at_least(1), help_heading = "Genotypes", help = format!("Variants per LD block, admixture {BY_PRESET}"))]
    pub block_snps: Option<usize>,

    #[arg(long, value_parser = within(0.0..1.0), default_value_t = 0.7, help_heading = "Genotypes", help = "AR(1) correlation of the haplotype latent within a block, admixture")]
    pub ld_rho: f64,

    #[arg(long, value_parser = at_least(1), default_value_t = 3, help_heading = "Genotypes", help = "Number of ancestral populations, admixture")]
    pub num_pops: usize,

    #[arg(long, value_parser = within(0.0..1.0), help_heading = "Genotypes", help = format!("Balding–Nichols Fst, admixture (0: ancestry does not act on genotypes) {BY_PRESET}"))]
    pub fst: Option<f64>,

    #[arg(long, value_parser = positive::<f64>(), default_value_t = 0.5, help_heading = "Genotypes", help = "Dirichlet concentration of admixture")]
    pub admix_alpha: f64,

    #[arg(long, value_parser = within(0.0..0.5), default_value_t = 0.1, help_heading = "Genotypes", help = "Minimum initial allele frequency")]
    pub maf_min: f64,

    #[arg(long, value_parser = within(0.0..=0.5), default_value_t = 0.5, help_heading = "Genotypes", help = "Maximum initial allele frequency")]
    pub maf_max: f64,

    #[arg(
        long,
        value_parser = clap::value_parser!(u64).range(1..),
        default_value_t = 1000,
        help_heading = "Genotypes",
        help = "Base pairs between adjacent simulated variants"
    )]
    pub snp_spacing: u64,

    #[arg(
        long,
        default_value_t = 0,
        help_heading = "Genotypes",
        help = "Unlinked variants from the same ancestry for PCs, admixture, written to {output}.bg.bed"
    )]
    pub num_background_snps: usize,

    #[arg(long, value_parser = at_least(1), help_heading = "Genotypes", help = "Effective population size, Wright–Fisher (at least --num-individuals) [default: 1000 or --num-individuals, the larger]")]
    pub ne: Option<usize>,

    #[arg(
        long,
        default_value_t = 100,
        help_heading = "Genotypes",
        help = "Number of generations, Wright–Fisher"
    )]
    pub num_generations: usize,

    #[arg(long, value_parser = within(0.0..=1.0), default_value_t = 1e-8, help_heading = "Genotypes", help = "Recombination rate per bp per generation, Wright–Fisher")]
    pub recombination_rate: f64,

    #[command(flatten)]
    #[serde(flatten)]
    pub ld: LdBlockArgs,

    // ── causal effects ──────────────────────────────────────────────────
    #[arg(long, value_parser = at_least(1), help_heading = "Causal effects", help = format!("Number of traits {BY_PRESET}"))]
    pub num_traits: Option<usize>,

    #[arg(long, help_heading = "Causal effects", help = format!("LD blocks holding causal variants, drawn at random {BY_PRESET}"))]
    pub num_causal_blocks: Option<usize>,

    #[arg(long, help_heading = "Causal effects", help = format!("Shared causal variants per causal block {BY_PRESET}"))]
    pub num_shared_causal: Option<usize>,

    #[arg(
        long,
        value_parser = within(0.0..=1.0),
        default_value_t = 1.0,
        help_heading = "Causal effects",
        help = "Probability that a shared variant acts on a given trait (1: every trait)",
        long_help = "Probability that a shared causal variant acts on a given trait.\n\n\
                     Each shared variant acts on each trait with this probability, redrawn until it acts on at least one,\n\
                     so its traits are a random non-empty subset: m q / (1 - (1 - q)^m) of m traits on average.\n\
                     At 1 (the default) it acts on every trait. Must be above 0."
    )]
    pub share_prob: f64,

    #[arg(long, help_heading = "Causal effects", help = format!("Causal variants per causal block for each trait alone {BY_PRESET}"))]
    pub num_independent_causal: Option<usize>,

    #[arg(
        long,
        default_value_t = 0,
        help_heading = "Causal effects",
        help = "Genetic factors behind the shared effects (0: independent per trait)",
        long_help = "Number of latent genetic factors shared across traits.\n\n\
                     At 0, shared causal variants get effect sizes drawn independently for each trait.\n\
                     They share loci but not effects, so the genetic correlation is zero in expectation.\n\n\
                     Above 0, shared effects follow beta_j = Lambda f_j with a genome-wide Lambda, giving Cov_g = Lambda F F' Lambda'.\n\
                     This is what produces a nonzero genetic correlation, and what any multi-trait method needs in order to be tested.\n\
                     Fewer factors than traits means low-rank pleiotropy; 1 gives a single shared axis.\n\
                     Needs --effect-sizes normal."
    )]
    pub num_genetic_factors: usize,

    #[arg(long, value_enum, help_heading = "Causal effects", help = format!("Causal effect sizes {BY_PRESET}"))]
    pub effect_sizes: Option<EffectSizesArg>,

    #[arg(long, value_enum, value_delimiter = ',', help_heading = "Causal effects", help = format!("Effect modes, cycled over the causal variants in genome order {BY_PRESET}"))]
    pub modes: Option<Vec<ModeArg>>,

    #[arg(long, value_parser = within(0.0..=1.0), help_heading = "Causal effects", help = format!("Phenotype variance explained by the causal variants {BY_PRESET}"))]
    pub h2: Option<f64>,

    #[arg(long, value_parser = within(0.0..=1.0), default_value_t = 0.0, help_heading = "Causal effects", help = "Phenotype variance explained by dense N(0, 1/p) effects at every variant")]
    pub h2_polygenic: f64,

    // ── confounders ─────────────────────────────────────────────────────
    #[arg(long, value_parser = within(0.0..=1.0), help_heading = "Confounders", help = format!("Phenotype variance explained by ancestry directly, admixture {BY_PRESET}"))]
    pub pve_ancestry: Option<f64>,

    #[arg(long, help_heading = "Confounders", help = format!("Measured low-rank confounders, written as covariates {BY_PRESET}"))]
    pub num_confounders: Option<usize>,

    #[arg(long, value_parser = at_least(1), help_heading = "Confounders", help = format!("Hidden factors generating the confounders {BY_PRESET}"))]
    pub num_hidden_factors: Option<usize>,

    #[arg(long, value_parser = within(0.0..=1.0), default_value_t = 0.1, help_heading = "Confounders", help = "Phenotype variance explained by the confounders")]
    pub pve_confounders: f64,

    #[arg(
        long,
        default_value_t = 0,
        help_heading = "Confounders",
        help = "Covariates that affect nothing"
    )]
    pub num_null_covariates: usize,

    // ── noise ───────────────────────────────────────────────────────────
    #[arg(long, value_enum, default_value_t = NoiseArg::Gaussian, help_heading = "Noise", help = "Phenotype noise")]
    pub noise: NoiseArg,

    #[arg(
        long,
        default_value_t = 3,
        help_heading = "Noise",
        help = "Variance-QTL variants for --noise vqtl, one in each of as many blocks without a causal variant"
    )]
    pub num_vqtl: usize,

    #[arg(
        long,
        default_value_t = 0.4,
        help_heading = "Noise",
        help = "Log-sd change per allele of each variance QTL"
    )]
    pub vqtl_effect: f64,

    #[arg(
        long,
        value_parser = within(0.0..=1.0),
        default_value_t = 0.0,
        help_heading = "Noise",
        help = "Correlation of the noise between every two traits through a shared, unmeasured environment",
        long_help = "Correlation of the noise between every two traits through a shared, unmeasured environment.\n\n\
                     Each trait's noise is sqrt(rho) u + sqrt(1 - rho) e, with u an environment shared by every trait of an\n\
                     individual and e the trait's own. u does not depend on the genotypes and no covariate carries it. It acts\n\
                     on the noise's share of the variance only. With one trait it does nothing."
    )]
    pub env_correlation: f64,

    // ── observed trait ──────────────────────────────────────────────────
    #[arg(
        long,
        value_enum,
        default_value_t = TraitTypeArg::Continuous,
        help_heading = "Observed trait",
        help = "How each trait is observed from its simulated liability (ground truth: effect on the liability scale, theta_cut on the observed scale)"
    )]
    pub trait_type: TraitTypeArg,

    #[arg(
        long,
        value_parser = within((Excluded(0.0), Excluded(1.0))),
        help_heading = "Observed trait",
        help = format!("Fraction of cases, --trait-type binary [default: {DEFAULT_PREVALENCE}]")
    )]
    pub prevalence: Option<f64>,

    #[arg(
        long,
        value_parser = positive::<f64>(),
        help_heading = "Observed trait",
        help = format!("Mean count, --trait-type poisson or negbin [default: {DEFAULT_MEAN_COUNT}]")
    )]
    pub mean_count: Option<f64>,

    #[arg(
        long,
        value_parser = positive::<f64>(),
        help_heading = "Observed trait",
        help = format!("Overdispersion (variance rate + dispersion × rate²), --trait-type negbin [default: {DEFAULT_DISPERSION}]")
    )]
    pub dispersion: Option<f64>,

    // ── mediation ───────────────────────────────────────────────────────
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        help_heading = "Mediation",
        help = format!("Simulate gene expression and a phenotype mediated by it (one trait) {BY_PRESET}")
    )]
    pub mediation: Option<bool>,

    #[arg(
        long,
        help_heading = "Mediation",
        help = "Gene annotations (GTF/GFF or BED) to place the genes; simulated if omitted"
    )]
    pub genes: Option<Box<str>>,

    #[arg(long, value_parser = at_least(1), default_value_t = 100, help_heading = "Mediation", help = "Number of simulated genes (without --genes)")]
    pub num_genes: usize,

    #[arg(
        long,
        default_value_t = 1_000_000,
        help_heading = "Mediation",
        help = "Cis window in bp around each gene's TSS"
    )]
    pub cis_window: u64,

    #[arg(
        long,
        default_value_t = 3,
        help_heading = "Mediation",
        help = "Cis-eQTL variants per gene"
    )]
    pub num_eqtl_per_gene: usize,

    #[arg(
        long,
        default_value_t = 10,
        help_heading = "Mediation",
        help = "Mediator genes (SNP → expression → phenotype)"
    )]
    pub num_mediator_genes: usize,

    #[arg(
        long,
        help_heading = "Mediation",
        help = "Mediator genes with expression in the outputs [default: all]"
    )]
    pub num_observed_mediators: Option<usize>,

    #[arg(long, value_parser = within(0.0..=1.0), default_value_t = 0.2, help_heading = "Mediation", help = "Phenotype variance explained through the mediator genes")]
    pub h2_mediated: f64,

    #[arg(long, value_parser = within(0.0..=1.0), default_value_t = 0.3, help_heading = "Mediation", help = "Expression variance explained by cis-eQTLs")]
    pub h2_eqtl: f64,

    #[arg(long, value_parser = within(0.0..=1.0), default_value_t = 0.1, help_heading = "Mediation", help = "Expression variance explained by the confounders")]
    pub pve_confounders_expression: f64,

    #[arg(
        long,
        default_value_t = 0,
        help_heading = "Mediation",
        help = "Non-mediator genes whose expression shares the phenotype's confounders (colliders)"
    )]
    pub num_collider_genes: usize,

    #[arg(long, value_parser = within(0.0..=1.0), default_value_t = 0.8, help_heading = "Mediation", help = "Correlation of a collider gene's confounder weights with the phenotype's")]
    pub collider_confounder_correlation: f64,

    #[arg(
        long,
        help_heading = "Mediation",
        help = "Also write a GWAS of the individuals selected on collider-gene expression"
    )]
    pub induce_collider_bias: bool,

    #[arg(long, value_parser = at_least(1), default_value_t = 1, help_heading = "Mediation", help = "Collider genes whose summed expression is the selection liability")]
    pub num_conditioned_colliders: usize,

    #[arg(long, value_parser = within(0.0..1.0), default_value_t = 0.5, help_heading = "Mediation", help = "Keep individuals at or above this quantile of the liability")]
    pub collider_selection_quantile: f64,

    #[arg(long, value_parser = at_least(1), help_heading = "Mediation", help = "eQTL statistics from a discovery subset of this size and the rest (winner's curse)")]
    pub num_discovery: Option<usize>,

    #[arg(long, value_parser = within(0.0..=1.0), default_value_t = 5e-8, help_heading = "Mediation", help = "Discovery p-value at which an eQTL counts as selected (logged)")]
    pub eqtl_pvalue_threshold: f64,

    // ── outputs ─────────────────────────────────────────────────────────
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "true",
        help_heading = "Summary statistics",
        help = format!("Also write GWAS summary statistics and LD scores (and eQTL statistics with --mediation) {BY_PRESET}")
    )]
    pub write_sumstat: Option<bool>,
}

/// The settings that depend on the preset, as resolved.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
struct Resolved {
    num_snps: usize,
    block_snps: usize,
    fst: f64,
    num_traits: usize,
    num_causal_blocks: usize,
    num_shared_causal: usize,
    num_independent_causal: usize,
    effect_sizes: EffectSizesArg,
    modes: Vec<ModeArg>,
    h2: f64,
    pve_ancestry: f64,
    num_confounders: usize,
    num_hidden_factors: usize,
    mediation: bool,
    sumstat: bool,
}

/// The files a simulation may write beside its genotypes.
const FILES: [&str; 17] = [
    "bg.bed",
    "bg.bim",
    "bg.fam",
    "pheno.tsv.gz",
    "covar.tsv.gz",
    "ground_truth.tsv.gz",
    "genetic_covariance.tsv.gz",
    "ld_blocks.bed.gz",
    "mediation_truth.tsv.gz",
    "genes.bed.gz",
    "expression.tsv.gz",
    "ld_scores.bed.gz",
    "sumstats.bed.gz",
    "eqtl.sumstats.bed.gz",
    "eqtl.discovery.sumstats.bed.gz",
    "eqtl.replication.sumstats.bed.gz",
    "collider_biased.sumstats.bed.gz",
];

impl SimArgs {
    /// The files the run may write, as names after its output prefix: no
    /// genotypes if they are given, for those may have the same prefix.
    pub fn files(&self) -> Vec<&'static str> {
        let genotypes: &[&str] = match self.bed_prefix {
            Some(_) => &[],
            None => &PLINK_FILES,
        };
        [genotypes, &FILES].concat()
    }

    fn admixture(&self) -> bool {
        self.bed_prefix.is_none() && self.genotypes == GenotypeModel::Admixture
    }

    fn resolve(&self) -> Resolved {
        use ModeArg::*;
        use Preset::*;
        let p = self.preset;
        let pick = |natto, susie, mediation| match p {
            Natto => natto,
            Susie => susie,
            Mediation => mediation,
        };
        Resolved {
            num_snps: self.num_snps.unwrap_or(pick(40, 1000, 5000)),
            block_snps: self.block_snps.unwrap_or(pick(10, 100, 100)),
            // ancestry structure in the genotypes is NATTO's benchmark; it
            // would confound the GWAS of the others
            fst: self.fst.unwrap_or(if p == Natto { 0.15 } else { 0.0 }),
            num_traits: self.num_traits.unwrap_or(pick(1, 10, 1)),
            num_causal_blocks: self.num_causal_blocks.unwrap_or(pick(3, 1, 0)),
            num_shared_causal: self.num_shared_causal.unwrap_or(pick(1, 5, 1)),
            num_independent_causal: self.num_independent_causal.unwrap_or(pick(0, 3, 0)),
            effect_sizes: self.effect_sizes.unwrap_or(match p {
                Natto => EffectSizesArg::Uniform,
                Susie | Mediation => EffectSizesArg::Normal,
            }),
            modes: self.modes.clone().unwrap_or(match p {
                Natto => vec![Additive, Dominant, Recessive],
                Susie | Mediation => vec![Additive],
            }),
            h2: self.h2.unwrap_or(match p {
                Natto => 0.2,
                Susie => 0.4,
                Mediation => 0.0,
            }),
            // ancestry acts on the phenotype only with admixed genotypes of
            // more than one population
            pve_ancestry: self.pve_ancestry.unwrap_or(
                if p == Natto && self.admixture() && self.num_pops > 1 {
                    0.2
                } else {
                    0.0
                },
            ),
            num_confounders: self.num_confounders.unwrap_or(pick(0, 0, 5)),
            num_hidden_factors: self.num_hidden_factors.unwrap_or(pick(5, 5, 3)),
            mediation: self.mediation.unwrap_or(p == Mediation),
            sumstat: self.write_sumstat.unwrap_or(p != Natto),
        }
    }

    /// The trait type with its parameters; a parameter the type does not
    /// use is an error, not silently ignored.
    fn trait_type(&self) -> Result<TraitType> {
        use TraitTypeArg::*;
        let tt = self.trait_type;
        let unused = |given: bool, flag: &str, types: &str| {
            ensure!(!given, "{flag} applies to --trait-type {types} only");
            Ok(())
        };
        unused(
            self.prevalence.is_some() && tt != Binary,
            "--prevalence",
            "binary",
        )?;
        let counts = matches!(tt, Poisson | Negbin);
        unused(
            self.mean_count.is_some() && !counts,
            "--mean-count",
            "poisson or negbin",
        )?;
        unused(
            self.dispersion.is_some() && tt != Negbin,
            "--dispersion",
            "negbin",
        )?;
        let mean = self.mean_count.unwrap_or(DEFAULT_MEAN_COUNT);
        let kind = match tt {
            Continuous => TraitType::Continuous,
            Binary => TraitType::Binary {
                prevalence: self.prevalence.unwrap_or(DEFAULT_PREVALENCE),
            },
            Poisson => TraitType::Poisson { mean },
            Negbin => TraitType::NegativeBinomial {
                mean,
                dispersion: self.dispersion.unwrap_or(DEFAULT_DISPERSION),
            },
        };
        Ok(kind)
    }

    fn chromosome(&self) -> Box<str> {
        self.chromosome.clone().unwrap_or_else(|| "1".into())
    }
}

/// Simulate and write the outputs; returns the run summary for the parameters file.
pub fn run(args: &SimArgs) -> Result<serde_json::Value> {
    args.run.init()?;
    let out = args.run.output.as_ref();
    let r = args.resolve();
    let seed = args.seed.seed;
    let trait_type = args.trait_type()?;
    ensure!(
        !(args.induce_collider_bias || args.num_discovery.is_some()) || (r.mediation && r.sumstat),
        "--induce-collider-bias and --num-discovery need --mediation and --write-sumstat"
    );
    ensure!(
        args.num_background_snps == 0 || args.admixture(),
        "--num-background-snps needs admixture genotypes"
    );

    let source = if let Some(prefix) = &args.bed_prefix {
        let geno = read_genotypes(&GenotypeInputParams {
            bed_prefix: prefix.clone(),
            chromosome: args.chromosome.clone(),
            left_bound: args.left_bound,
            right_bound: args.right_bound,
            max_individuals: args.max_individuals,
            keep: args.keep.clone(),
            remove: args.remove.clone(),
            fill_missing_by_mean: true,
        })?;
        given(geno, args)?
    } else if args.genotypes == GenotypeModel::WrightFisher {
        let geno = simulate_wright_fisher(&WrightFisherParams {
            num_individuals: args.num_individuals,
            num_snps: r.num_snps,
            ne: args.ne.unwrap_or(args.num_individuals.max(1000)),
            num_generations: args.num_generations,
            recombination_rate: args.recombination_rate,
            snp_spacing: args.snp_spacing,
            maf_min: args.maf_min as f32,
            maf_max: args.maf_max as f32,
            chromosome: args.chromosome(),
            seed: mix_seed(seed, stream::GENOTYPES),
        })?;
        given(geno, args)?
    } else {
        let a = AdmixtureParams {
            num_individuals: args.num_individuals,
            num_snps: r.num_snps,
            block_snps: r.block_snps,
            ld_rho: args.ld_rho,
            num_pops: args.num_pops,
            fst: r.fst,
            admix_alpha: args.admix_alpha,
            maf_min: args.maf_min,
            maf_max: args.maf_max,
            num_background_snps: args.num_background_snps,
            chromosome: args.chromosome(),
            snp_spacing: args.snp_spacing,
        };
        GenotypeSource::Admixture(a)
    };

    let mediation = if r.mediation {
        let genes = match &args.genes {
            Some(path) => Some(read_gene_annotations(
                path,
                args.chromosome.as_deref(),
                args.left_bound,
                args.right_bound,
                args.cis_window,
            )?),
            None => None,
        };
        Some(MediationParams {
            genes,
            num_genes: args.num_genes,
            cis_window: args.cis_window,
            num_eqtl_per_gene: args.num_eqtl_per_gene,
            num_mediator_genes: args.num_mediator_genes,
            num_observed_mediators: args.num_observed_mediators,
            num_collider_genes: args.num_collider_genes,
            collider_confounder_correlation: args.collider_confounder_correlation as f32,
            h2_eqtl: args.h2_eqtl as f32,
            pve_confounders_expression: args.pve_confounders_expression as f32,
            h2_mediated: args.h2_mediated,
        })
    } else {
        None
    };

    let params = SimParams {
        causal: CausalParams {
            num_traits: r.num_traits,
            num_causal_blocks: r.num_causal_blocks,
            num_shared_causal: r.num_shared_causal,
            share_prob: args.share_prob,
            num_independent_causal: r.num_independent_causal,
            num_genetic_factors: args.num_genetic_factors,
            effect_sizes: r.effect_sizes.into(),
            modes: r.modes.iter().map(|&m| m.into()).collect(),
        },
        h2: r.h2,
        h2_polygenic: args.h2_polygenic,
        pve_ancestry: r.pve_ancestry,
        pve_confounders: args.pve_confounders,
        num_confounders: r.num_confounders,
        num_hidden_factors: r.num_hidden_factors,
        num_null_covariates: args.num_null_covariates,
        noise: args.noise.into(),
        env_correlation: args.env_correlation,
        trait_type,
        num_vqtl: args.num_vqtl,
        vqtl_effect: args.vqtl_effect,
        mediation,
        seed,
    };
    let sim = simulate(source, &params)?;
    let geno = &sim.geno;
    let outputs = r.sumstat.then(|| SumstatOutputs {
        collider: args.induce_collider_bias.then_some(ColliderSelection {
            num_conditioned: args.num_conditioned_colliders,
            quantile: args.collider_selection_quantile,
        }),
        num_discovery: args.num_discovery,
        eqtl_pvalue_threshold: args.eqtl_pvalue_threshold,
        seed,
    });
    if let Some(o) = &outputs {
        o.check(&sim)?;
    }

    if args.bed_prefix.is_none() {
        write_plink(out, geno)?;
    }
    if let Some(bg) = &sim.background {
        write_plink(&output_path(out, "bg"), bg)?;
    }
    write_pheno(&output_path(out, "pheno.tsv.gz"), &sim)?;
    write_covar(&output_path(out, "covar.tsv.gz"), &sim)?;
    write_ground_truth(&output_path(out, "ground_truth.tsv.gz"), &sim)?;
    write_genetic_covariance(&output_path(out, "genetic_covariance.tsv.gz"), &sim)?;
    write_ld_blocks(&output_path(out, "ld_blocks.bed.gz"), &sim.blocks)?;
    write_mediation(out, &sim)?;
    let counts = outputs.map(|o| write_sumstats(out, &sim, &o)).transpose()?;

    let causal: Vec<&str> = (sim.causal.iter())
        .map(|c| geno.snp_ids[c.snp].as_ref())
        .collect();
    info!(
        "sim: {} individuals × {} variants in {} LD blocks, {} {} trait(s); {} causal effects; wrote {out}.*",
        geno.num_individuals(),
        geno.num_snps(),
        sim.blocks.len(),
        r.num_traits,
        trait_type.name(),
        causal.len()
    );
    Ok(serde_json::json!({
        "settings": r,
        "trait_type": trait_type,
        "num_individuals": geno.num_individuals(),
        "num_snps": geno.num_snps(),
        "num_blocks": sim.blocks.len(),
        "causal": causal,
        "collider_selected": counts.as_ref().and_then(|c| c.collider_selected),
        "eqtl_selected": counts.as_ref().and_then(|c| c.eqtl_selected),
    }))
}

/// Genotypes from elsewhere, with their LD blocks from --ld-blocks or
/// estimated.
fn given(geno: GenotypeMatrix, args: &SimArgs) -> Result<GenotypeSource> {
    let blocks = select_ld_blocks(&geno, &args.ld.to_params(args.seed.seed))?;
    Ok(GenotypeSource::Given { geno, blocks })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Sim {
        #[command(flatten)]
        sim: SimArgs,
    }

    fn resolve(args: &[&str]) -> Resolved {
        let argv = ["fqtl", "-o", "x"].iter().chain(args);
        Sim::try_parse_from(argv).unwrap().sim.resolve()
    }

    #[test]
    fn only_the_natto_preset_structures_the_genotypes() {
        assert_eq!(resolve(&["--preset", "natto"]).fst, 0.15);
        assert_eq!(resolve(&["--preset", "susie"]).fst, 0.0);
        assert_eq!(resolve(&["--preset", "mediation"]).fst, 0.0);
        assert_eq!(resolve(&["--preset", "susie", "--fst", "0.1"]).fst, 0.1);
    }

    #[test]
    fn ancestry_acts_only_with_two_populations_or_more() {
        assert_eq!(resolve(&[]).pve_ancestry, 0.2);
        assert_eq!(resolve(&["--num-pops", "1"]).pve_ancestry, 0.0);
        let wf = ["--genotypes", "wright-fisher"];
        assert_eq!(resolve(&wf).pve_ancestry, 0.0);
    }

    #[test]
    fn trait_types_take_their_parameters() {
        let parse = |args: &[&str]| {
            let argv = ["fqtl", "-o", "x"].iter().chain(args);
            Sim::try_parse_from(argv).unwrap().sim.trait_type()
        };
        assert_eq!(parse(&[]).unwrap(), TraitType::Continuous);
        assert_eq!(
            parse(&["--trait-type", "binary", "--prevalence", "0.3"]).unwrap(),
            TraitType::Binary { prevalence: 0.3 }
        );
        assert_eq!(
            parse(&["--trait-type", "negbin", "--mean-count", "2"]).unwrap(),
            TraitType::NegativeBinomial {
                mean: 2.0,
                dispersion: 0.5
            }
        );
        // a parameter of another type, or out of range
        assert!(parse(&["--prevalence", "0.3"]).is_err());
        assert!(parse(&["--trait-type", "poisson", "--dispersion", "1"]).is_err());
        for bad in [
            ["binary", "--prevalence", "0"],
            ["poisson", "--mean-count", "0"],
        ] {
            let argv = ["fqtl", "-o", "x", "--trait-type"].into_iter().chain(bad);
            assert!(Sim::try_parse_from(argv).is_err(), "{bad:?}");
        }
    }
}
