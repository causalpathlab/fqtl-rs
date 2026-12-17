//! Simulation: does SuSiE-RSS (IBSS) recover true causal SNPs from summary statistics?
//!
//! Uses the simulator's effect sampler (`fqtl sim`):
//! 1. Generate X with block-LD structure
//! 2. Sample shared causal effects in one block via `simulation::effects`
//! 3. Compose phenotype, compute z-scores = X'y / sqrt(n)
//! 4. SuSiE-RSS fine-mapping of the causal block's z-scores
//! 5. Assert causal SNPs have high PIPs
//!
//! Run: cargo test -p fqtl-rs --test rss_susie_recovery -- --nocapture

use anyhow::Result;
use fqtl_rs::linalg::dmatrix::{rnorm_seeded, scale_columns_inplace};
use fqtl_rs::simulation::effects::{
    sample_effect_sizes, sample_sites, CausalParams, EffectMode, EffectSizes,
};
use fqtl_rs::summary_stats::ld_block::{compute_uniform_ld_blocks, LdBlock};
use fqtl_rs::susie::ibss::IbssParams;
use fqtl_rs::susie::rss::{IbssRss, RssBlockFitter, RssParams};
use nalgebra::DMatrix;
use rand::prelude::*;
use rand_distr::Normal;
use rustc_hash::FxHashSet as HashSet;

/// Shared causal variants of one block: their indices within the block and
/// their effects (traits × variants), from the simulator's effect sampler.
struct SharedEffects {
    shared_causal_indices: Vec<usize>,
    shared_effect_sizes: DMatrix<f32>,
}

fn sample_shared_effects(
    block: &LdBlock,
    t: usize,
    num_shared: usize,
    seed: u64,
) -> Result<SharedEffects> {
    let prm = CausalParams {
        num_traits: t,
        num_causal_blocks: 1,
        num_shared_causal: num_shared,
        share_prob: 1.0,
        num_independent_causal: 0,
        num_genetic_factors: 0,
        effect_sizes: EffectSizes::Normal,
        modes: vec![EffectMode::Additive],
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let sites = sample_sites(std::slice::from_ref(block), &prm, &mut rng)?;
    let b = sample_effect_sizes(&sites, &prm, &mut rng)?;
    Ok(SharedEffects {
        shared_causal_indices: sites.iter().map(|s| s.snp - block.snp_start).collect(),
        shared_effect_sizes: b.transpose().map(|v| v as f32),
    })
}

/// Generate X (n × p) with block-LD structure.
fn generate_x_with_ld(n: usize, p: usize, block_size: usize, rng: &mut StdRng) -> DMatrix<f32> {
    let normal = Normal::new(0.0f32, 1.0).unwrap();
    let mut x = DMatrix::zeros(n, p);
    for i in 0..n {
        let mut j = 0;
        while j < p {
            let end = (j + block_size).min(p);
            let base: f32 = normal.sample(rng);
            for jj in j..end {
                x[(i, jj)] = 0.7 * base + (1.0 - 0.49f32).sqrt() * normal.sample(rng);
            }
            j = end;
        }
    }
    scale_columns_inplace(&mut x);
    x
}

/// One simulated GWAS: `n` individuals, `p` variants in LD blocks of
/// `block_size`, and two shared causal variants in block `causal_block`
/// explaining `h2_sparse` of the phenotype, over a dense background of
/// effects on every variant explaining `h2_poly`.
struct Scenario {
    n: usize,
    p: usize,
    block_size: usize,
    causal_block: usize,
    h2_sparse: f32,
    h2_poly: f32,
    seed: u64,
}

impl Scenario {
    /// How many of the causal variants SuSiE-RSS ranks among the `top`
    /// highest PIPs, fitted on the causal block's z-scores alone.
    fn recovered(&self, top: usize) -> Result<usize> {
        let (n, p) = (self.n, self.p);
        let mut rng = StdRng::seed_from_u64(self.seed);
        let x = generate_x_with_ld(n, p, self.block_size, &mut rng);
        let positions: Vec<u64> = (0..p as u64).map(|j| j * 1000).collect();
        let blocks =
            compute_uniform_ld_blocks(p, self.block_size, &positions, &vec![Box::from("1"); p]);
        let block = &blocks[self.causal_block];
        let block_m = block.num_snps();
        let effects = sample_shared_effects(block, 1, 2, self.seed)?;
        let causal: HashSet<usize> = effects.shared_causal_indices.iter().copied().collect();
        println!(
            "\n  n={n}, p={p}, block of {block_m} (SNPs {}-{}), h2_sparse={}, h2_poly={}",
            block.snp_start, block.snp_end, self.h2_sparse, self.h2_poly,
        );

        let x_block = x.columns(block.snp_start, block_m).clone_owned();
        let mut g = DMatrix::zeros(n, 1);
        for (j, &snp) in effects.shared_causal_indices.iter().enumerate() {
            for i in 0..n {
                g[(i, 0)] += x_block[(i, snp)] * effects.shared_effect_sizes[(0, j)];
            }
        }
        scale_columns_inplace(&mut g);
        let mut y = g * self.h2_sparse.sqrt();
        if self.h2_poly > 0.0 {
            // polygenic effects: beta_j ~ N(0, 1/p) on every variant
            let normal = Normal::new(0.0f32, (1.0 / p as f32).sqrt()).unwrap();
            let beta = DMatrix::from_fn(p, 1, |_, _| normal.sample(&mut rng));
            let mut g_poly = &x * &beta;
            scale_columns_inplace(&mut g_poly);
            y += g_poly * self.h2_poly.sqrt();
        }
        let mut noise = rnorm_seeded::<f32>(n, 1, 1);
        scale_columns_inplace(&mut noise);
        y += noise * (1.0 - self.h2_sparse - self.h2_poly).max(0.0).sqrt();

        // z_j = x_j' y / sqrt(n) of the causal block
        let z_block = x_block.tr_mul(&y) / (n as f32).sqrt();
        for &c in &effects.shared_causal_indices {
            println!("  z[{c}] = {:.3}", z_block[(c, 0)]);
        }
        let pip = run_rss_ibss(&x_block, &z_block, 10, 0.5 * n as f64)?;
        let ranked = ranked(&pip);
        for &(j, v) in ranked.iter().take(10) {
            let marker = if causal.contains(&j) { " *CAUSAL*" } else { "" };
            println!("    SNP {j:>3}: PIP={v:.4}{marker}");
        }
        let recovered = ranked[..top]
            .iter()
            .filter(|(j, _)| causal.contains(j))
            .count();
        println!("  causal in top-{top}: {recovered} of {}", causal.len());
        Ok(recovered)
    }
}

#[test]
fn test_rss_susie_recovers_causal_snps() -> Result<()> {
    let scenario = Scenario {
        n: 500,
        p: 200,
        block_size: 20,
        causal_block: 3,
        h2_sparse: 0.4,
        h2_poly: 0.0,
        seed: 42,
    };
    assert!(scenario.recovered(5)? >= 1);
    Ok(())
}

/// n < p within the fitted block: the LD SVD keeps rank n of its variants,
/// regularized by λ.
#[test]
fn test_rss_susie_n_less_than_p() -> Result<()> {
    let scenario = Scenario {
        n: 100,
        p: 450,
        block_size: 150,
        causal_block: 1,
        h2_sparse: 0.4,
        h2_poly: 0.0,
        seed: 77,
    };
    assert!(scenario.recovered(5)? >= 1);
    Ok(())
}

/// Sparse causal effects over a dense polygenic background, which acts as
/// correlated noise for fine-mapping: the hard case.
#[test]
fn test_rss_susie_with_polygenic_background() -> Result<()> {
    let scenario = Scenario {
        n: 500,
        p: 200,
        block_size: 20,
        causal_block: 4,
        h2_sparse: 0.2,
        h2_poly: 0.3,
        seed: 123,
    };
    assert!(scenario.recovered(10)? >= 1);
    Ok(())
}

/// RSS IBSS SuSiE ([`IbssRss`]) on a block's genotypes (standardized here)
/// and z-scores, with a prior variance on the z-score scale; per-SNP PIPs.
fn run_rss_ibss(
    x_block: &DMatrix<f32>,
    z_block: &DMatrix<f32>,
    num_components: usize,
    prior_variance: f64,
) -> Result<Vec<f32>> {
    let mut x = x_block.clone();
    scale_columns_inplace(&mut x);
    let n = x.nrows();
    let fitter = IbssRss {
        params: IbssParams {
            num_components,
            max_iter: 200,
            tol: 1e-6,
            ..IbssParams::default()
        },
    };
    let rss = RssParams {
        max_rank: n,
        lambda: 0.1 / n as f64,
        ldsc_intercept: false,
        prior_var: Some(prior_variance as f32),
        num_samples: n as f32,
    };
    let fit = fitter.fit_block(&x, z_block, None, &rss, 0)?;
    Ok(fit.pip.column(0).iter().copied().collect())
}

/// (variant, PIP) from the highest PIP down.
fn ranked(pip: &[f32]) -> Vec<(usize, f32)> {
    let mut ranked: Vec<(usize, f32)> = pip.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
}
