//! Causal variants and their effects on one or more traits.
//!
//! `num_causal_blocks` LD blocks are drawn at random among those with room
//! for the causal variants. In each, `num_shared_causal` variants act on every
//! trait, and each trait gets `num_independent_causal` variants of its own
//! from the rest of the block. Effect modes are cycled over the causal
//! variants in genome order.
//!
//! Effect sizes, per trait at each variant it acts on:
//! - [`EffectSizes::Normal`]: `N(0, 1)`; with `num_genetic_factors = H > 0`
//!   the shared variants' effects follow `β_j = Λ f_j`, with one genome-wide
//!   `Λ` (traits × H, entries `N(0, 1/H)`) and `f_j ~ N(0, I_H)`, so the
//!   genetic covariance `Σ_j β_j β_j'` is low-rank and nonzero off the
//!   diagonal. A genetic factor belongs to the traits, not to a locus, so `Λ`
//!   is drawn once.
//! - [`EffectSizes::Uniform`]: `±U(0.5, 1)`, so that no causal effect is tiny.
//!
//! Scales do not matter here: each trait's genetic value is rescaled to its
//! heritability when the phenotype is composed.

use crate::genomics::alleles::exposed;
use crate::summary_stats::ld_block::LdBlock;
use anyhow::{ensure, Result};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::RngExt;
use rand_distr::{Distribution, Normal, StandardNormal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectMode {
    Additive,
    Dominant,
    Recessive,
}

impl EffectMode {
    /// Effect of dosage `g` on the outcome, per unit effect size.
    pub fn h(self, g: f64) -> f64 {
        match self {
            EffectMode::Additive => g,
            EffectMode::Dominant => exposed(g, 0) as u8 as f64,
            EffectMode::Recessive => exposed(g, 1) as u8 as f64,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            EffectMode::Additive => "additive",
            EffectMode::Dominant => "dominant",
            EffectMode::Recessive => "recessive",
        }
    }
}

/// Distribution of causal effect sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectSizes {
    /// `N(0, 1)`, or the genetic-factor model.
    Normal,
    /// `±U(0.5, 1)`.
    Uniform,
}

#[derive(Debug, Clone)]
pub struct CausalParams {
    pub num_traits: usize,
    pub num_causal_blocks: usize,
    /// Causal variants per causal block that act on every trait.
    pub num_shared_causal: usize,
    /// Causal variants per causal block for each trait alone.
    pub num_independent_causal: usize,
    /// Genetic factors behind the shared effects (0: independent per trait).
    pub num_genetic_factors: usize,
    pub effect_sizes: EffectSizes,
    /// Cycled over the causal variants.
    pub modes: Vec<EffectMode>,
}

impl Default for CausalParams {
    fn default() -> Self {
        Self {
            num_traits: 1,
            num_causal_blocks: 3,
            num_shared_causal: 1,
            num_independent_causal: 0,
            num_genetic_factors: 0,
            effect_sizes: EffectSizes::Uniform,
            modes: vec![
                EffectMode::Additive,
                EffectMode::Dominant,
                EffectMode::Recessive,
            ],
        }
    }
}

/// One causal variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CausalSite {
    pub snp: usize,
    pub mode: EffectMode,
    /// Acts on every trait (else on `traits` alone).
    pub shared: bool,
    /// The traits it acts on, in increasing order.
    pub traits: Vec<usize>,
}

/// Draw the causal variants: blocks first, then variants within them.
pub fn sample_sites(
    blocks: &[LdBlock],
    params: &CausalParams,
    rng: &mut StdRng,
) -> Result<Vec<CausalSite>> {
    let t = params.num_traits;
    ensure!(t > 0, "need at least one trait");
    ensure!(!params.modes.is_empty(), "no effect modes");
    let per_block = params.num_shared_causal + params.num_independent_causal;
    if params.num_causal_blocks == 0 || per_block == 0 {
        return Ok(Vec::new());
    }
    let mut eligible: Vec<usize> = (0..blocks.len())
        .filter(|&b| blocks[b].num_snps() >= per_block)
        .collect();
    ensure!(
        eligible.len() >= params.num_causal_blocks,
        "{} causal blocks asked for, but only {} of {} LD blocks hold {per_block} variants",
        params.num_causal_blocks,
        eligible.len(),
        blocks.len()
    );
    eligible.shuffle(rng);
    let mut chosen = eligible[..params.num_causal_blocks].to_vec();
    chosen.sort_unstable();

    let mut sites: Vec<CausalSite> = Vec::new();
    for &b in &chosen {
        let block = &blocks[b];
        let mut local: Vec<usize> = (block.snp_start..block.snp_end).collect();
        local.shuffle(rng);
        let (shared, rest) = local.split_at(params.num_shared_causal);
        sites.extend(shared.iter().map(|&snp| CausalSite {
            snp,
            mode: EffectMode::Additive,
            shared: true,
            traits: (0..t).collect(),
        }));
        let mut own: Vec<(usize, usize)> = Vec::new(); // (snp, trait)
        for tt in 0..t {
            let mut pool = rest.to_vec();
            pool.shuffle(rng);
            own.extend(
                pool[..params.num_independent_causal]
                    .iter()
                    .map(|&s| (s, tt)),
            );
        }
        own.sort_unstable();
        for (snp, tt) in own {
            match sites.last_mut() {
                Some(s) if s.snp == snp && !s.shared => s.traits.push(tt),
                _ => sites.push(CausalSite {
                    snp,
                    mode: EffectMode::Additive,
                    shared: false,
                    traits: vec![tt],
                }),
            }
        }
    }
    sites.sort_by_key(|s| s.snp);
    for (c, s) in sites.iter_mut().enumerate() {
        s.mode = params.modes[c % params.modes.len()];
    }
    Ok(sites)
}

/// Raw effect sizes, sites × traits (0 where a site does not act on a trait).
pub fn sample_effect_sizes(
    sites: &[CausalSite],
    params: &CausalParams,
    rng: &mut StdRng,
) -> Result<DMatrix<f64>> {
    let t = params.num_traits;
    let h = params.num_genetic_factors;
    ensure!(
        h == 0 || params.effect_sizes == EffectSizes::Normal,
        "genetic factors need normal effect sizes"
    );
    let lambda = (h > 0).then(|| {
        let normal = Normal::new(0.0, (1.0 / h as f64).sqrt()).expect("finite sd");
        DMatrix::from_fn(t, h, |_, _| normal.sample(rng))
    });
    let draw = |rng: &mut StdRng| -> f64 {
        match params.effect_sizes {
            EffectSizes::Normal => StandardNormal.sample(rng),
            EffectSizes::Uniform => {
                let s = if rng.random::<bool>() { 1.0 } else { -1.0 };
                s * rng.random_range(0.5..1.0)
            }
        }
    };
    let mut b = DMatrix::<f64>::zeros(sites.len(), t);
    for (c, site) in sites.iter().enumerate() {
        match (&lambda, site.shared) {
            (Some(lambda), true) => {
                let f = nalgebra::DVector::from_fn(h, |_, _| StandardNormal.sample(rng));
                b.row_mut(c).copy_from(&(lambda * f).transpose());
            }
            _ => {
                for &tt in &site.traits {
                    b[(c, tt)] = draw(rng);
                }
            }
        }
    }
    Ok(b)
}

/// Genetic values, individuals × traits: `Σ_c h_c(G_ic) b_ct`.
pub fn genetic_values(geno: &DMatrix<f32>, sites: &[CausalSite], b: &DMatrix<f64>) -> DMatrix<f64> {
    let mut g = DMatrix::<f64>::zeros(geno.nrows(), b.ncols());
    for (c, site) in sites.iter().enumerate() {
        let col = geno.column(site.snp);
        for tt in 0..b.ncols() {
            let bc = b[(c, tt)];
            if bc != 0.0 {
                for (gi, &x) in g.column_mut(tt).iter_mut().zip(col.iter()) {
                    *gi += bc * site.mode.h(x as f64);
                }
            }
        }
    }
    g
}

/// Dense infinitesimal genetic values, individuals × traits: `X β` with
/// `β ~ N(0, 1/p)` at every variant.
pub fn polygenic_values(geno: &DMatrix<f32>, num_traits: usize, rng: &mut StdRng) -> DMatrix<f64> {
    let p = geno.ncols();
    let normal = Normal::new(0.0, (1.0 / p.max(1) as f32).sqrt()).expect("finite sd");
    let beta = DMatrix::<f32>::from_fn(p, num_traits, |_, _| normal.sample(rng));
    (geno * beta).map(|x| x as f64)
}

/// Genetic covariance of per-variant effects, `Σ_j β_j β_j'` (traits × traits).
pub fn genetic_covariance(b: &DMatrix<f64>) -> DMatrix<f64> {
    b.transpose() * b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::summary_stats::ld_block::compute_uniform_ld_blocks;
    use rand::SeedableRng;

    fn blocks(p: usize, size: usize) -> Vec<LdBlock> {
        let pos: Vec<u64> = (1..=p as u64).collect();
        compute_uniform_ld_blocks(p, size, &pos, &vec!["1".into(); p])
    }

    #[test]
    fn shared_and_own_variants_per_block() {
        let prm = CausalParams {
            num_traits: 3,
            num_causal_blocks: 2,
            num_shared_causal: 2,
            num_independent_causal: 1,
            ..Default::default()
        };
        let bl = blocks(100, 20);
        let sites = sample_sites(&bl, &prm, &mut StdRng::seed_from_u64(1)).unwrap();
        let shared: Vec<&CausalSite> = sites.iter().filter(|s| s.shared).collect();
        assert_eq!(shared.len(), 4);
        for tt in 0..3 {
            let own = sites.iter().filter(|s| !s.shared && s.traits.contains(&tt));
            assert_eq!(own.count(), 2, "trait {tt}");
        }
        // the causal variants sit in exactly two blocks, in genome order,
        // with the modes cycled along them
        let used: std::collections::BTreeSet<usize> = sites.iter().map(|s| s.snp / 20).collect();
        assert_eq!(used.len(), 2);
        assert!(sites.windows(2).all(|w| w[0].snp < w[1].snp));
        let modes: Vec<EffectMode> = sites.iter().map(|s| s.mode).collect();
        for (c, m) in modes.iter().enumerate() {
            assert_eq!(*m, prm.modes[c % 3]);
        }
    }

    #[test]
    fn too_few_blocks_is_an_error() {
        let prm = CausalParams {
            num_causal_blocks: 6,
            ..Default::default()
        };
        assert!(sample_sites(&blocks(50, 10), &prm, &mut StdRng::seed_from_u64(1)).is_err());
    }

    #[test]
    fn uniform_sizes_are_not_small() {
        let prm = CausalParams {
            num_traits: 2,
            num_causal_blocks: 5,
            ..Default::default()
        };
        let mut rng = StdRng::seed_from_u64(2);
        let sites = sample_sites(&blocks(100, 10), &prm, &mut rng).unwrap();
        let b = sample_effect_sizes(&sites, &prm, &mut rng).unwrap();
        assert!(b.iter().all(|x| (0.5..1.0).contains(&x.abs())));
    }

    /// Shared loci with independent per-trait effects give no genetic
    /// correlation; a genome-wide Λ does.
    #[test]
    fn genetic_factors_correlate_traits() {
        let mean_abs_r = |h: usize| {
            let prm = CausalParams {
                num_traits: 8,
                num_causal_blocks: 40,
                num_shared_causal: 5,
                num_genetic_factors: h,
                effect_sizes: EffectSizes::Normal,
                ..Default::default()
            };
            let mut rng = StdRng::seed_from_u64(3);
            let sites = sample_sites(&blocks(2000, 50), &prm, &mut rng).unwrap();
            let cov = genetic_covariance(&sample_effect_sizes(&sites, &prm, &mut rng).unwrap());
            let mut s = 0.0;
            for i in 0..8 {
                for j in (i + 1)..8 {
                    s += (cov[(i, j)] / (cov[(i, i)] * cov[(j, j)]).sqrt()).abs();
                }
            }
            s / 28.0
        };
        let (none, one) = (mean_abs_r(0), mean_abs_r(1));
        assert!(none < 0.15, "independent effects: mean |r_g| {none}");
        assert!(one > 0.9, "one factor: mean |r_g| {one}");
    }

    #[test]
    fn genetic_values_follow_the_modes() {
        let geno = DMatrix::from_row_slice(3, 1, &[0f32, 1.0, 2.0]);
        let b = DMatrix::from_element(1, 1, 2.0);
        let site = |mode| CausalSite {
            snp: 0,
            mode,
            shared: true,
            traits: vec![0],
        };
        let g = |mode| {
            genetic_values(&geno, &[site(mode)], &b)
                .column(0)
                .iter()
                .copied()
                .collect::<Vec<f64>>()
        };
        assert_eq!(g(EffectMode::Additive), vec![0.0, 2.0, 4.0]);
        assert_eq!(g(EffectMode::Dominant), vec![0.0, 2.0, 2.0]);
        assert_eq!(g(EffectMode::Recessive), vec![0.0, 0.0, 2.0]);
    }
}
