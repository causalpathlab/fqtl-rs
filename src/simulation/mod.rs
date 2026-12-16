//! One generative model built from shared parts: genotypes ([`genotypes`]),
//! causal effects ([`effects`]), confounders ([`confounders`]), mediation
//! ([`mediation`]) and noise ([`noise`]); [`writer`] writes the results.
//!
//! Each trait `t` is a sum of terms, each standardized on the sample and
//! scaled to its share of the variance:
//!
//! ```text
//! y_t = √h2 G_t + √h2_polygenic P_t + √h2_mediated M + √pve_ancestry A
//!     + √pve_confounders C γ_t + √(1 − the shares) ε_t
//! ```
//!
//! - `G_t`: sparse causal variants ([`effects`]), with additive, dominant or
//!   recessive modes;
//! - `P_t`: dense `N(0, 1/p)` effects at every variant;
//! - `M`: the mediated term `Σ_g β_g M_g` (with `mediation`; one trait);
//! - `A`: a nonlinear function of the admixture proportions (admixed
//!   genotypes only);
//! - `C γ_t`: low-rank confounders, mixed per trait;
//! - `ε_t`: noise ([`noise`]); with `env_correlation = ρ` and more than one
//!   trait, `√ρ u + √(1 − ρ) e_t` with `u` an unmeasured environment, one
//!   draw per individual shared by every trait, so every two traits' noise
//!   has correlation ρ. It does not depend on the genotypes (unlike ancestry)
//!   and no covariate carries it.
//!
//! That sum is each trait's liability; [`observation`] turns it into the
//! observed trait (continuous, binary or counts). Effects in the ground truth
//! are on the liability scale.
//!
//! A term that is constant on the sample (none of its kind asked for)
//! contributes nothing. Each part draws from its own random stream, so turning
//! one part on or off does not change the draws of the others.

pub mod confounders;
pub mod effects;
pub mod genotypes;
pub mod mediation;
pub mod noise;
pub mod observation;
pub mod writer;

use crate::genomics::annotations::GeneAnnotations;
use crate::io::genotype::GenotypeMatrix;
use crate::linalg::rand::mix_seed;
use crate::stats::{is_degenerate, mean_sd};
use crate::summary_stats::ld_block::{compute_uniform_ld_blocks, LdBlock};
use anyhow::{ensure, Result};
use confounders::{ancestry_effect, sample_confounders, sample_mixing, sample_null_covariates};
use effects::{
    genetic_covariance, genetic_values, polygenic_values, sample_effect_sizes, sample_sites,
    CausalParams, CausalSite, EffectMode,
};
use genotypes::{simulate_admixture, AdmixtureParams};
use log::{info, warn};
use mediation::{
    mediated_values, sample_mediation_effects, simulate_gene_annotations,
    simulate_gene_expressions, ExpressionParams, MediationEffectParams, MediationGeneEffects,
};
use nalgebra::{DMatrix, DVector};
use noise::{sample_noise, vqtl_scale, NoiseModel};
use observation::{Observer, TraitType};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

/// Where the genotypes come from.
pub enum GenotypeSource {
    /// Admixed dosages in independent LD blocks of `block_snps` variants.
    Admixture(AdmixtureParams),
    /// Genotypes read or simulated elsewhere, with their LD blocks.
    Given {
        geno: GenotypeMatrix,
        blocks: Vec<LdBlock>,
    },
}

#[derive(Debug, Clone)]
pub struct MediationParams {
    /// Genes from an annotation file; `None` simulates `num_genes` genes over
    /// the variants' span.
    pub genes: Option<GeneAnnotations>,
    pub num_genes: usize,
    pub cis_window: u64,
    pub num_eqtl_per_gene: usize,
    pub num_mediator_genes: usize,
    /// Mediators with expression in the outputs (`None`: all).
    pub num_observed_mediators: Option<usize>,
    pub num_collider_genes: usize,
    pub collider_confounder_correlation: f32,
    pub h2_eqtl: f32,
    pub pve_confounders_expression: f32,
    /// Phenotype variance explained through the mediators' expression.
    pub h2_mediated: f64,
}

impl Default for MediationParams {
    fn default() -> Self {
        Self {
            genes: None,
            num_genes: 100,
            cis_window: 1_000_000,
            num_eqtl_per_gene: 3,
            num_mediator_genes: 10,
            num_observed_mediators: None,
            num_collider_genes: 0,
            collider_confounder_correlation: 0.8,
            h2_eqtl: 0.3,
            pve_confounders_expression: 0.1,
            h2_mediated: 0.2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SimParams {
    pub causal: CausalParams,
    pub h2: f64,
    pub h2_polygenic: f64,
    pub pve_ancestry: f64,
    pub pve_confounders: f64,
    pub num_confounders: usize,
    pub num_hidden_factors: usize,
    pub num_null_covariates: usize,
    pub noise: NoiseModel,
    /// Correlation of the noise between every two traits through an
    /// unmeasured environment they share, in [0, 1].
    pub env_correlation: f64,
    /// How each trait is observed from its liability.
    pub trait_type: TraitType,
    /// Variance QTLs, for [`NoiseModel::VarianceQtl`]: one null variant in
    /// each of as many blocks without a causal variant.
    pub num_vqtl: usize,
    /// Log-sd change per allele of each variance QTL.
    pub vqtl_effect: f64,
    pub mediation: Option<MediationParams>,
    pub seed: u64,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            causal: CausalParams::default(),
            h2: 0.2,
            h2_polygenic: 0.0,
            pve_ancestry: 0.2,
            pve_confounders: 0.0,
            num_confounders: 0,
            num_hidden_factors: 5,
            num_null_covariates: 0,
            noise: NoiseModel::Gaussian,
            env_correlation: 0.0,
            trait_type: TraitType::Continuous,
            num_vqtl: 3,
            vqtl_effect: 0.4,
            mediation: None,
            seed: 42,
        }
    }
}

/// One causal variant's effect on one trait.
#[derive(Debug, Clone)]
pub struct CausalEffect {
    pub trait_idx: usize,
    pub snp: usize,
    pub mode: EffectMode,
    /// Per unit of `mode.h(G)`, on the trait's scale.
    pub effect: f64,
    /// Hájek targets of the two cuts (`G ≥ 1`, `G ≥ 2`) on the observed
    /// trait's scale, under Hardy–Weinberg: given each individual's ancestry
    /// for admixed genotypes, else at the sample allele frequency, every
    /// individual alike; NATTO's effects weigh them by overlap instead.
    /// (`effect` is on the liability scale.)
    pub theta_cut: [f64; 2],
}

#[derive(Debug, Clone)]
pub struct MediationSim {
    pub genes: GeneAnnotations,
    pub effects: Vec<MediationGeneEffects>,
    /// One expression vector per gene.
    pub expression: Vec<DVector<f32>>,
}

#[derive(Debug, Clone)]
pub struct Simulation {
    pub geno: GenotypeMatrix,
    pub blocks: Vec<LdBlock>,
    /// Individuals × traits, as observed ([`SimParams::trait_type`]).
    pub pheno: DMatrix<f64>,
    pub trait_names: Vec<Box<str>>,
    /// Measured covariates: ancestry `q1..`, confounders `conf1..`, null
    /// covariates `null1..`.
    pub covar: DMatrix<f64>,
    pub covar_names: Vec<Box<str>>,
    /// In genome order, then by trait.
    pub causal: Vec<CausalEffect>,
    /// Variance-QTL variants (none unless [`NoiseModel::VarianceQtl`]).
    pub vqtl: Vec<usize>,
    /// Background variants for ancestry PCs ([`genotypes::Admixed::background`]);
    /// admixed genotypes only.
    pub background: Option<GenotypeMatrix>,
    /// `Σ_j β_j β_j'` over the causal variants, traits × traits.
    pub genetic_covariance: DMatrix<f64>,
    pub mediation: Option<MediationSim>,
}

impl Simulation {
    /// Trait `t`'s values.
    pub fn trait_values(&self, t: usize) -> Vec<f64> {
        self.pheno.column(t).iter().copied().collect()
    }

    /// Trait `t`'s causal variants.
    pub fn causal_snps(&self, t: usize) -> Vec<usize> {
        let mut snps: Vec<usize> = (self.causal.iter())
            .filter(|c| c.trait_idx == t)
            .map(|c| c.snp)
            .collect();
        snps.dedup();
        snps
    }
}

/// Random streams, one per part.
/// The parts that draw random numbers, each from its own stream
/// ([`mod@stream`]), so changing one part leaves the others' draws alone.
pub mod stream {
    pub const SITES: u64 = 1;
    pub const GENOTYPES: u64 = 2;
    pub const EFFECTS: u64 = 3;
    pub const POLYGENIC: u64 = 4;
    pub const CONFOUNDERS: u64 = 5;
    pub const NULL_COVARIATES: u64 = 6;
    pub const NOISE: u64 = 7;
    pub const MEDIATION: u64 = 8;
    pub const VQTL: u64 = 9;
    pub const COLLIDERS: u64 = 10;
    pub const DISCOVERY: u64 = 11;
    pub const OBSERVATION: u64 = 12;
    pub const SHARED_ENV: u64 = 13;
}

/// The random stream of `part` (one of [`mod@stream`]'s) under `seed`.
pub fn stream(seed: u64, part: u64) -> StdRng {
    StdRng::seed_from_u64(mix_seed(seed, part))
}

/// Add `share` of the variance as `v` standardized on the sample; returns the
/// factor `v` was multiplied by (0 for a constant `v`).
fn add_term(y: &mut [f64], v: &[f64], share: f64, what: &str) -> f64 {
    if share <= 0.0 {
        return 0.0;
    }
    let (m, sd) = mean_sd(v);
    if is_degenerate(m, sd) {
        warn!("{what} is constant on the sample: its share {share} is left out");
        return 0.0;
    }
    let f = share.sqrt() / sd;
    for (yi, vi) in y.iter_mut().zip(v) {
        *yi += (vi - m) * f;
    }
    f
}

/// Each individual's frequency of a causal allele: the sample's, or each
/// individual's own given their ancestry.
enum AlleleFreq {
    Sample(f64),
    Individual(DVector<f64>),
}

/// The two cuts' (`G ≥ 1`, `G ≥ 2`) contrasts of a trait whose expected
/// value is `f[g]` at genotype `g`, under Hardy–Weinberg at frequency `p`.
fn hw_contrasts(f: [f64; 3], p: f64) -> [f64; 2] {
    let (p0, p1, p2) = ((1.0 - p).powi(2), 2.0 * p * (1.0 - p), p * p);
    [
        (p1 * f[1] + p2 * f[2]) / (p1 + p2) - f[0],
        f[2] - (p0 * f[0] + p1 * f[1]) / (p0 + p1),
    ]
}

/// The two cuts' Hájek targets for an effect `b` of mode `mode` on the
/// observed trait's scale: each individual's liability with the variant set
/// to 0, 1 or 2 (the rest unchanged), through `obs`'s expected trait, then
/// [`hw_contrasts`] at the individual's frequency, averaged over
/// individuals. For a continuous trait this is `b` times the contrasts of
/// `h`, with no need to visit the individuals.
fn cut_targets(
    mode: EffectMode,
    b: f64,
    freq: &AlleleFreq,
    dosage: &[f32],
    liability: &[f64],
    obs: &Observer,
) -> [f64; 2] {
    let h = [mode.h(0.0), mode.h(1.0), mode.h(2.0)];
    let mean = |terms: &mut dyn Iterator<Item = [f64; 2]>| {
        let (sum, count) = terms.fold(([0.0, 0.0], 0usize), |(s, k), t| {
            ([s[0] + t[0], s[1] + t[1]], k + 1)
        });
        sum.map(|v| v / count.max(1) as f64)
    };
    if obs.is_liability() {
        let contrasts = match freq {
            AlleleFreq::Sample(p) => hw_contrasts(h, *p),
            AlleleFreq::Individual(ps) => mean(&mut ps.iter().map(|&p| hw_contrasts(h, p))),
        };
        return contrasts.map(|c| b * c);
    }
    mean(
        &mut (dosage.iter().zip(liability).enumerate()).map(|(i, (&g, &l))| {
            let p = match freq {
                AlleleFreq::Sample(p) => *p,
                AlleleFreq::Individual(ps) => ps[i],
            };
            let rest = l - b * mode.h(f64::from(g));
            hw_contrasts(h.map(|hk| obs.expected(rest + b * hk)), p)
        }),
    )
}

/// One null variant in each of `count` blocks holding no causal variant.
fn sample_vqtl(
    blocks: &[LdBlock],
    sites: &[CausalSite],
    count: usize,
    rng: &mut StdRng,
) -> Result<Vec<usize>> {
    let mut free: Vec<&LdBlock> = (blocks.iter())
        .filter(|b| {
            !sites
                .iter()
                .any(|s| (b.snp_start..b.snp_end).contains(&s.snp))
        })
        .collect();
    ensure!(
        free.len() >= count,
        "{count} variance QTLs need as many blocks without a causal variant; there are {}",
        free.len()
    );
    free.shuffle(rng);
    let mut v: Vec<usize> = (free[..count].iter())
        .map(|b| rng.random_range(b.snp_start..b.snp_end))
        .collect();
    v.sort_unstable();
    Ok(v)
}

pub fn simulate(source: GenotypeSource, params: &SimParams) -> Result<Simulation> {
    let t = params.causal.num_traits;
    params.trait_type.check()?;
    // the shares of the terms the phenotype has
    let h2_mediated = params.mediation.as_ref().map_or(0.0, |m| m.h2_mediated);
    let pve_confounders = if params.num_confounders > 0 {
        params.pve_confounders
    } else {
        0.0
    };
    let shares = [
        params.h2,
        params.h2_polygenic,
        h2_mediated,
        params.pve_ancestry,
        pve_confounders,
    ];
    ensure!(
        shares.iter().all(|s| (0.0..=1.0).contains(s)) && shares.iter().sum::<f64>() <= 1.0 + 1e-9,
        "the variance shares (h2, h2-polygenic, h2-mediated, pve-ancestry, pve-confounders) must be in [0, 1] and sum to at most 1"
    );
    let rho = params.env_correlation;
    ensure!(
        (0.0..=1.0).contains(&rho),
        "env-correlation must be in [0, 1], got {rho}"
    );
    ensure!(
        params.mediation.is_none() || t == 1,
        "mediation simulates one trait; got {t}"
    );
    let seed = params.seed;

    // blocks, then the causal sites in them, then (admixture) genotypes
    // whose causal variants are common
    let (source, blocks) = match source {
        GenotypeSource::Admixture(a) => {
            let positions = a.positions();
            let chromosomes = vec![a.chromosome.clone(); a.num_snps];
            let blocks = compute_uniform_ld_blocks(
                a.num_snps,
                a.block_snps.max(1),
                &positions,
                &chromosomes,
            );
            (GenotypeSource::Admixture(a), blocks)
        }
        GenotypeSource::Given { geno, blocks } => (
            GenotypeSource::Given {
                geno,
                blocks: Vec::new(),
            },
            blocks,
        ),
    };
    let sites = sample_sites(&blocks, &params.causal, &mut stream(seed, stream::SITES))?;
    let (geno, ancestry, background) = match source {
        GenotypeSource::Admixture(a) => {
            let common: Vec<usize> = sites.iter().map(|s| s.snp).collect();
            let gseed = stream(seed, stream::GENOTYPES).random();
            let adm = simulate_admixture(&a, &common, gseed)?;
            (adm.geno, Some(adm.ancestry), adm.background)
        }
        GenotypeSource::Given { geno, .. } => (geno, None, None),
    };
    let n = geno.num_individuals();
    let has_ancestry = ancestry.as_ref().is_some_and(|a| a.proportions.ncols() > 1);
    ensure!(
        params.pve_ancestry == 0.0 || has_ancestry,
        "pve-ancestry needs simulated admixed genotypes with more than one population"
    );
    let vqtl = if params.noise == NoiseModel::VarianceQtl {
        sample_vqtl(
            &blocks,
            &sites,
            params.num_vqtl,
            &mut stream(seed, stream::VQTL),
        )?
    } else {
        Vec::new()
    };
    info!(
        "{n} individuals × {} variants in {} LD blocks; {} causal variants for {t} trait(s)",
        geno.num_snps(),
        blocks.len(),
        sites.len()
    );

    let b = sample_effect_sizes(&sites, &params.causal, &mut stream(seed, stream::EFFECTS))?;
    let g = genetic_values(&geno.genotypes, &sites, &b);
    let poly = (params.h2_polygenic > 0.0)
        .then(|| polygenic_values(&geno.genotypes, t, &mut stream(seed, stream::POLYGENIC)));

    let mut rng = stream(seed, stream::CONFOUNDERS);
    let conf = sample_confounders(
        n,
        params.num_confounders,
        params.num_hidden_factors,
        &mut rng,
    );
    let gamma = sample_mixing(params.num_confounders, t, &mut rng);
    let conf_terms = &conf * &gamma;

    let mediation = match &params.mediation {
        None => None,
        Some(m) => Some(simulate_mediation(&geno, &conf, &gamma, m, seed)?),
    };

    let anc = ancestry.as_ref().map(|a| ancestry_effect(&a.proportions));
    let vscale = vqtl_scale(&geno.genotypes, &vqtl, params.vqtl_effect);
    let mut noise_rng = stream(seed, stream::NOISE);
    let shared = (rho > 0.0 && t > 1).then(|| {
        let mut rng = stream(seed, stream::SHARED_ENV);
        sample_noise(params.noise, &vscale, &mut rng)
    });
    let med = mediation
        .as_ref()
        .map(|m| mediated_values(&m.effects, &m.expression, n));
    let mut pheno = DMatrix::<f64>::zeros(n, t);
    // each trait's terms, then noise for the variance they leave (an absent
    // or constant term's share goes to the noise); the factor the causal
    // genetic term was scaled by
    let g_scale: Vec<f64> = (0..t)
        .map(|tt| {
            let mut y = pheno.column_mut(tt);
            let y = y.as_mut_slice();
            let mut used = 0.0;
            let mut add = |v: &[f64], share: f64, what: &str| {
                let f = add_term(y, v, share, what);
                if f > 0.0 {
                    used += share;
                }
                f
            };
            let g_scale = add(
                g.column(tt).as_slice(),
                params.h2,
                "the causal genetic term",
            );
            if let Some(p) = &poly {
                add(
                    p.column(tt).as_slice(),
                    params.h2_polygenic,
                    "the polygenic term",
                );
            }
            if let Some(med) = &med {
                add(med, h2_mediated, "the mediated term");
            }
            if let Some(a) = &anc {
                add(a, params.pve_ancestry, "the ancestry term");
            }
            if params.num_confounders > 0 {
                add(
                    conf_terms.column(tt).as_slice(),
                    params.pve_confounders,
                    "the confounder term",
                );
            }
            let mut e = sample_noise(params.noise, &vscale, &mut noise_rng);
            if let Some(u) = &shared {
                let (own, common) = ((1.0 - rho).sqrt(), rho.sqrt());
                for (e, u) in e.iter_mut().zip(u) {
                    *e = own * *e + common * u;
                }
            }
            add_term(y, &e, (1.0 - used).max(0.0), "the noise");
            g_scale
        })
        .collect();
    // ground truth on the liability, then each trait observed from it: the
    // effects on the liability's scale, the cut targets on the trait's
    let observers: Vec<Observer> = (pheno.column_iter())
        .map(|l| Observer::new(l.as_slice(), params.trait_type))
        .collect::<Result<_>>()?;
    let b_y = DMatrix::from_fn(b.nrows(), t, |c, tt| b[(c, tt)] * g_scale[tt]);
    let causal: Vec<CausalEffect> = (sites.par_iter().enumerate())
        .flat_map_iter(|(c, site)| {
            let freq = match &ancestry {
                Some(a) => AlleleFreq::Individual(a.individual_freq(site.snp)),
                None => {
                    let mean = geno.genotypes.column(site.snp).mean() as f64;
                    AlleleFreq::Sample((mean / 2.0).clamp(1e-6, 1.0 - 1e-6))
                }
            };
            let dosage = geno.genotypes.column(site.snp);
            let (pheno, observers, b_y) = (&pheno, &observers, &b_y);
            site.traits.iter().map(move |&tt| {
                let effect = b_y[(c, tt)];
                CausalEffect {
                    trait_idx: tt,
                    snp: site.snp,
                    mode: site.mode,
                    effect,
                    theta_cut: cut_targets(
                        site.mode,
                        effect,
                        &freq,
                        dosage.as_slice(),
                        pheno.column(tt).as_slice(),
                        &observers[tt],
                    ),
                }
            })
        })
        .collect();
    let mut rng = stream(seed, stream::OBSERVATION);
    for (mut col, obs) in pheno.column_iter_mut().zip(&observers) {
        obs.observe(col.as_mut_slice(), &mut rng)?;
    }

    // measured covariates: ancestry q (one column fewer than populations),
    // confounders and null covariates
    let null = sample_null_covariates(
        n,
        params.num_null_covariates,
        &mut stream(seed, stream::NULL_COVARIATES),
    );
    let q = ancestry.as_ref().map(|a| {
        let k = a.proportions.ncols().saturating_sub(1);
        a.proportions.columns(0, k)
    });
    let parts = [
        ("q", q),
        ("conf", Some(conf.columns(0, conf.ncols()))),
        ("null", Some(null.columns(0, null.ncols()))),
    ];
    let (mut covar_names, mut columns) = (Vec::new(), Vec::new());
    for (prefix, m) in parts.iter().filter_map(|(p, m)| Some((p, m.as_ref()?))) {
        for (l, c) in m.column_iter().enumerate() {
            covar_names.push(format!("{prefix}{}", l + 1).into());
            columns.push(c);
        }
    }
    let covar = if columns.is_empty() {
        DMatrix::zeros(n, 0)
    } else {
        DMatrix::from_columns(&columns)
    };

    Ok(Simulation {
        geno,
        blocks,
        pheno,
        trait_names: (1..=t).map(|k| format!("trait{k}").into()).collect(),
        covar,
        covar_names,
        causal,
        vqtl,
        background,
        genetic_covariance: genetic_covariance(&b_y),
        mediation,
    })
}

fn simulate_mediation(
    geno: &GenotypeMatrix,
    conf: &DMatrix<f64>,
    gamma: &DMatrix<f64>,
    m: &MediationParams,
    seed: u64,
) -> Result<MediationSim> {
    let mut rng = stream(seed, stream::MEDIATION);
    let genes = match &m.genes {
        Some(genes) => genes.clone(),
        None => {
            // genes along the first chromosome's variants
            let chr: Box<str> = geno
                .chromosomes
                .first()
                .cloned()
                .unwrap_or_else(|| "1".into());
            let on_chr = || {
                (geno.positions.iter().zip(&geno.chromosomes))
                    .filter(|(_, c)| **c == chr)
                    .map(|(&p, _)| p)
            };
            let lo = on_chr().min().unwrap_or(0);
            let hi = on_chr().max().unwrap_or(0).max(lo + 1);
            simulate_gene_annotations(m.num_genes, &chr, lo, hi, m.cis_window, rng.random())
        }
    };
    let effects = sample_mediation_effects(&MediationEffectParams {
        genes: &genes,
        snp_positions: &geno.positions,
        snp_chromosomes: &geno.chromosomes,
        num_eqtl_per_gene: m.num_eqtl_per_gene,
        num_causal: m.num_mediator_genes,
        num_observed_causal: m.num_observed_mediators.unwrap_or(m.num_mediator_genes),
        num_collider: m.num_collider_genes,
        seed: rng.random(),
    })?;
    let gamma_y: Vec<f64> = gamma.column(0).iter().copied().collect();
    let expression = simulate_gene_expressions(&ExpressionParams {
        genotypes: &geno.genotypes,
        effects: &effects,
        confounders: conf,
        gamma_y: &gamma_y,
        h2_eqtl: m.h2_eqtl,
        h2_conf_m: m.pve_confounders_expression,
        collider_correlation: m.collider_confounder_correlation,
        seed: rng.random(),
    })?;
    Ok(MediationSim {
        genes,
        effects,
        expression,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(v: &[f64]) -> f64 {
        let (_, sd) = mean_sd(v);
        sd * sd
    }

    /// Each individual's genetic value (liability scale), from the reported
    /// effects.
    fn genetic_value(sim: &Simulation) -> Vec<f64> {
        (0..sim.geno.num_individuals())
            .map(|i| {
                (sim.causal.iter())
                    .map(|c| c.effect * c.mode.h(sim.geno.genotypes[(i, c.snp)] as f64))
                    .sum()
            })
            .collect()
    }

    #[test]
    fn shares_hold_on_the_sample() {
        let sim = simulate(
            // without ancestry acting on genotypes, the terms are independent
            GenotypeSource::Admixture(AdmixtureParams {
                num_individuals: 3000,
                fst: 0.0,
                ..Default::default()
            }),
            &SimParams::default(),
        )
        .unwrap();
        let y = sim.trait_values(0);
        assert!((var(&y) - 1.0).abs() < 0.05, "var {}", var(&y));
        // the causal term explains h2 of the variance, recomputed from the
        // reported effects
        let g = genetic_value(&sim);
        assert!((var(&g) - 0.2).abs() < 1e-9, "genetic var {}", var(&g));
        assert_eq!(sim.covar_names, ["q1", "q2"].map(Box::<str>::from));
    }

    #[test]
    fn an_absent_terms_share_goes_to_the_noise() {
        // a confounder share without confounders: the trait still has
        // variance 1 and the causal term still its h2
        let sim = simulate(
            GenotypeSource::Admixture(AdmixtureParams {
                num_individuals: 3000,
                fst: 0.0,
                ..Default::default()
            }),
            &SimParams {
                pve_confounders: 0.3,
                num_confounders: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let y = sim.trait_values(0);
        assert!((var(&y) - 1.0).abs() < 0.05, "var {}", var(&y));
    }

    #[test]
    fn continuous_cut_targets_are_the_effect_times_the_mode_contrasts() {
        // the closed form: b times the Hardy–Weinberg contrasts of h,
        // averaged over the individuals' frequencies
        let freq = [0.1, 0.3, 0.5, 0.2];
        let ind = AlleleFreq::Individual(DVector::from_row_slice(&freq));
        let dosage = [0.0f32, 1.0, 2.0, 1.0];
        let liability = [0.3, -1.0, 2.0, 0.5];
        let obs = Observer::new(&liability, TraitType::Continuous).unwrap();
        for mode in [
            EffectMode::Additive,
            EffectMode::Dominant,
            EffectMode::Recessive,
            EffectMode::Heterozygous,
        ] {
            let b = 0.7;
            let got = cut_targets(mode, b, &ind, &dosage, &liability, &obs);
            let h = [mode.h(0.0), mode.h(1.0), mode.h(2.0)];
            let mut want = [0.0, 0.0];
            for &p in &freq {
                let (p0, p1, p2) = ((1.0 - p) * (1.0 - p), 2.0 * p * (1.0 - p), p * p);
                want[0] += b * ((p1 * h[1] + p2 * h[2]) / (p1 + p2) - h[0]) / 4.0;
                want[1] += b * (h[2] - (p0 * h[0] + p1 * h[1]) / (p0 + p1)) / 4.0;
            }
            for k in 0..2 {
                assert!(
                    (got[k] - want[k]).abs() < 1e-12,
                    "{}: {got:?} vs {want:?}",
                    mode.name()
                );
            }
        }
    }

    #[test]
    fn binary_cut_targets_are_risk_differences() {
        // cases are the top half of liabilities 0..10 (5 and up); a variant
        // of additive effect 3 at no copies in anyone
        let liability: Vec<f64> = (0..10).map(f64::from).collect();
        let dosage = [0.0f32; 10];
        let obs = Observer::new(&liability, TraitType::Binary { prevalence: 0.5 }).unwrap();
        let targets =
            |freq| cut_targets(EffectMode::Additive, 3.0, &freq, &dosage, &liability, &obs);
        let [t1, t2] = targets(AlleleFreq::Sample(0.5));
        // the sample's frequency is everyone's
        let each = targets(AlleleFreq::Individual(DVector::from_element(10, 0.5)));
        assert_eq!([t1, t2], each);
        assert!(t1 > 0.0 && t1 <= 1.0 && t2 > 0.0 && t2 <= 1.0, "{t1} {t2}");
        // everyone at 0 copies: 5 cases; at 1 copy (+3): 8; at 2 (+6): 10
        let (r0, r1, r2) = (0.5, 0.8, 1.0);
        let (p0, p1, p2) = (0.25, 0.5, 0.25);
        assert!((t1 - ((p1 * r1 + p2 * r2) / (p1 + p2) - r0)).abs() < 1e-12);
        assert!((t2 - (r2 - (p0 * r0 + p1 * r1) / (p0 + p1))).abs() < 1e-12);
    }

    #[test]
    fn binary_traits_keep_the_causal_signal() {
        let sim = simulate(
            GenotypeSource::Admixture(AdmixtureParams {
                num_individuals: 3000,
                fst: 0.0,
                ..Default::default()
            }),
            &SimParams {
                h2: 0.5,
                pve_ancestry: 0.0,
                trait_type: TraitType::Binary { prevalence: 0.2 },
                ..Default::default()
            },
        )
        .unwrap();
        let y = sim.trait_values(0);
        assert_eq!(y.iter().filter(|&&v| v == 1.0).count(), 600);
        // cases carry more of the genetic value than controls
        let g = genetic_value(&sim);
        let mean_in = |case: f64| {
            let v: Vec<f64> = (0..y.len())
                .filter(|&i| y[i] == case)
                .map(|i| g[i])
                .collect();
            v.iter().sum::<f64>() / v.len() as f64
        };
        assert!(
            mean_in(1.0) - mean_in(0.0) > 0.5,
            "{} vs {}",
            mean_in(1.0),
            mean_in(0.0)
        );
    }

    #[test]
    fn natto_defaults_put_one_common_causal_variant_in_three_blocks() {
        let sim = simulate(
            GenotypeSource::Admixture(AdmixtureParams::default()),
            &SimParams::default(),
        )
        .unwrap();
        let snps = sim.causal_snps(0);
        assert_eq!(snps.len(), 3);
        let blocks: std::collections::BTreeSet<usize> = snps.iter().map(|s| s / 10).collect();
        assert_eq!(blocks.len(), 3);
        let modes: Vec<&str> = sim.causal.iter().map(|c| c.mode.name()).collect();
        assert_eq!(modes, ["additive", "dominant", "recessive"]);
        for c in &sim.causal {
            // ancestral frequency 0.3–0.5, spread by Fst 0.15 across
            // populations
            let maf = sim.geno.genotypes.column(c.snp).mean() / 2.0;
            assert!(maf > 0.1, "causal allele frequency {maf}");
        }
    }

    #[test]
    fn recessive_targets_favour_the_second_cut() {
        let sim = simulate(
            GenotypeSource::Admixture(AdmixtureParams {
                num_individuals: 500,
                num_snps: 30,
                ..Default::default()
            }),
            &SimParams {
                causal: CausalParams {
                    num_causal_blocks: 1,
                    modes: vec![EffectMode::Recessive],
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let [t1, t2] = sim.causal[0].theta_cut;
        assert!(t2.abs() > t1.abs());
    }

    #[test]
    fn parts_draw_from_their_own_streams() {
        let run = |num_null_covariates| {
            simulate(
                GenotypeSource::Admixture(AdmixtureParams {
                    num_individuals: 200,
                    ..Default::default()
                }),
                &SimParams {
                    num_null_covariates,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let (a, b) = (run(0), run(3));
        assert_eq!(a.pheno, b.pheno);
        assert_eq!(b.covar.ncols(), a.covar.ncols() + 3);
    }

    #[test]
    fn vqtl_variants_are_null() {
        let sim = simulate(
            GenotypeSource::Admixture(AdmixtureParams::default()),
            &SimParams {
                noise: NoiseModel::VarianceQtl,
                num_vqtl: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(sim.vqtl.len(), 1);
        assert!(!sim.causal_snps(0).contains(&sim.vqtl[0]));
    }

    #[test]
    fn ancestry_needs_admixed_genotypes() {
        let a = simulate(
            GenotypeSource::Admixture(AdmixtureParams::default()),
            &SimParams::default(),
        )
        .unwrap();
        let given = GenotypeSource::Given {
            geno: a.geno.clone(),
            blocks: a.blocks.clone(),
        };
        assert!(simulate(given, &SimParams::default()).is_err());
    }

    #[test]
    fn mediation_adds_expression() {
        let sim = simulate(
            GenotypeSource::Admixture(AdmixtureParams {
                num_individuals: 500,
                num_snps: 400,
                block_snps: 50,
                ..Default::default()
            }),
            &SimParams {
                causal: CausalParams {
                    num_causal_blocks: 0,
                    ..Default::default()
                },
                h2: 0.0,
                pve_ancestry: 0.0,
                pve_confounders: 0.1,
                num_confounders: 4,
                mediation: Some(MediationParams {
                    num_genes: 10,
                    num_mediator_genes: 3,
                    cis_window: 50_000,
                    h2_mediated: 0.3,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .unwrap();
        let m = sim.mediation.as_ref().unwrap();
        assert_eq!(m.expression.len(), 10);
        assert_eq!(m.effects.iter().filter(|e| e.is_mediator()).count(), 3);
        assert!(sim.causal.is_empty());
        assert_eq!(sim.covar_names.len(), 2 + 4);
    }
}
