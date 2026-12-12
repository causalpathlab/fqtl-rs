//! Simulation: does prs-susie recover true causal SNPs from summary statistics?
//!
//! Uses the simulator's effect sampler (`fqtl sim`):
//! 1. Generate X with block-LD structure
//! 2. Sample shared causal effects in one block via `simulation::effects`
//! 3. Compose phenotype, compute z-scores = X'y / sqrt(n)
//! 4. Ridge PRS: yhat = U inv(D+λI) V' z
//! 5. SuSiE fine-mapping: yhat ~ X * beta
//! 6. Assert causal SNPs have high PIPs
//!
//! Run: cargo test -p fqtl-rs --test prs_susie_recovery -- --nocapture

use anyhow::Result;
use candle_core::Device;
use fqtl_rs::linalg::traits::{ConvertMatOps, MatOps, SampleOps};
use fqtl_rs::simulation::effects::{
    sample_effect_sizes, sample_sites, CausalParams, EffectMode, EffectSizes,
};
use fqtl_rs::summary_stats::ld_block::LdBlock;
use fqtl_rs::summary_stats::polygenic_score::{
    compute_all_polygenic_scores_ridge, compute_block_polygenic_scores_ridge,
};
use fqtl_rs::susie::ibss::{fit_susie_ibss, IbssParams};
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
    x.scale_columns_inplace();
    x
}

/// Compute z-scores: z_j = X_j' y / sqrt(n) for each trait.
fn compute_zscores(x: &DMatrix<f32>, y: &DMatrix<f32>) -> DMatrix<f32> {
    let n = x.nrows();
    let n_sqrt = (n as f32).sqrt();
    x.tr_mul(y) / n_sqrt
}

/// Build uniform LD blocks from block_size.
fn make_blocks(p: usize, block_size: usize) -> Vec<LdBlock> {
    let mut blocks = Vec::new();
    let mut start = 0;
    let mut idx = 0;
    while start < p {
        let end = (start + block_size).min(p);
        blocks.push(LdBlock {
            block_idx: idx,
            snp_start: start,
            snp_end: end,
            chr: Box::from("1"),
            bp_start: start as u64 * 1000,
            bp_end: end as u64 * 1000,
        });
        start = end;
        idx += 1;
    }
    blocks
}

#[test]
fn test_prs_susie_recovers_causal_snps() -> Result<()> {
    let n = 500;
    let p = 200;
    let t = 1; // single trait for clarity
    let block_size = 20;
    let num_shared_causal = 2;
    let h2 = 0.4f32;

    let mut rng = StdRng::seed_from_u64(42);
    let x = generate_x_with_ld(n, p, block_size, &mut rng);
    let blocks = make_blocks(p, block_size);

    // Pick block 3 (SNPs 60-79) as the causal block
    let causal_block_idx = 3;
    let causal_block = &blocks[causal_block_idx];
    let block_m = causal_block.num_snps();

    // Sample causal effects with the simulator's effect sampler
    let effects = sample_shared_effects(causal_block, t, num_shared_causal, 42)?;

    println!("\n{:=<60}", "");
    println!(
        "  PRS-SuSiE recovery test (n={}, p={}, T={}, h²={})",
        n, p, t, h2,
    );
    println!("{:=<60}", "");

    // Print causal SNPs (global indices)
    let causal_global: Vec<usize> = effects
        .shared_causal_indices
        .iter()
        .map(|&local| causal_block.snp_start + local)
        .collect();
    println!(
        "  Causal block: {} (SNPs {}-{})",
        causal_block_idx, causal_block.snp_start, causal_block.snp_end
    );
    println!("  Causal SNPs (global): {:?}", causal_global);

    // Compute genetic values: G = X_block * beta
    let x_block = x.columns(causal_block.snp_start, block_m).clone_owned();
    let mut g = DMatrix::zeros(n, t);
    for (j, &snp_idx) in effects.shared_causal_indices.iter().enumerate() {
        for i in 0..n {
            for tt in 0..t {
                g[(i, tt)] += x_block[(i, snp_idx)] * effects.shared_effect_sizes[(tt, j)];
            }
        }
    }

    // Compose phenotype: y = sqrt(h2)*std(G) + sqrt(1-h2)*noise
    g.scale_columns_inplace();
    g *= h2.sqrt();
    let mut noise = DMatrix::<f32>::rnorm(n, t);
    noise.scale_columns_inplace();
    noise *= (1.0 - h2).sqrt();
    let y = &g + &noise;

    // Compute z-scores
    let z = compute_zscores(&x, &y);

    // Show z-scores at causal SNPs
    for &c in &causal_global {
        println!("  z[{}] = {:.3}", c, z[(c, 0)]);
    }

    // ── Ridge PRS ─────────────────────────────────────────────────────────
    let lambda = 0.1f32;
    let yhat = compute_all_polygenic_scores_ridge(&x, &z, &blocks, lambda)?;

    let corr = correlation(&yhat.column(0), &y.column(0));
    println!("\n  Ridge PRS-y correlation: {:.4}", corr);
    assert!(
        corr > 0.2,
        "Ridge PRS should correlate with true y, got {:.4}",
        corr
    );

    // ── IBSS SuSiE: yhat ~ X_causal_block * beta ─────────────────────────
    // Fine-map only the causal block (mimicking per-block fitting)
    let pip_ibss = run_ibss(&x_block, &yhat, 10, 0.5)?;

    println!(
        "\n  IBSS SuSiE top PIPs (within causal block, SNPs {}-{}):",
        causal_block.snp_start, causal_block.snp_end
    );
    print_top_pips(
        &pip_ibss,
        &effects.shared_causal_indices.iter().copied().collect(),
        10,
    );

    // Check: causal SNPs (local indices) should be in top-5
    let local_causal_set: HashSet<usize> = effects.shared_causal_indices.iter().copied().collect();
    let ibss_recovered = num_in_top(&pip_ibss, &local_causal_set, 5);

    println!(
        "\n  Causal SNPs in top-5 PIPs: {}/{}",
        ibss_recovered,
        local_causal_set.len(),
    );

    // ── RSS IBSS SuSiE ────────────────────────────────────────────────────
    let z_block = z.rows(causal_block.snp_start, block_m).clone_owned();
    let pip_rss_ibss = run_rss_ibss(&x_block, &z_block, 10, 0.5 * n as f64)?;

    println!("\n  RSS IBSS top PIPs:");
    print_top_pips(&pip_rss_ibss, &local_causal_set, 10);

    let rss_ibss_recovered = num_in_top(&pip_rss_ibss, &local_causal_set, 5);

    println!(
        "\n  Summary — causal in top-5: IBSS(PRS)={}, RSS-IBSS={}  (of {})",
        ibss_recovered,
        rss_ibss_recovered,
        local_causal_set.len(),
    );

    assert!(
        ibss_recovered >= 1,
        "IBSS should recover ≥1 causal SNP in top-5, got {}",
        ibss_recovered,
    );
    assert!(
        rss_ibss_recovered >= 1,
        "RSS IBSS should recover ≥1 causal SNP in top-5, got {}",
        rss_ibss_recovered,
    );

    Ok(())
}

/// Truncated-pseudo-inverse PRS: Ŷ = U diag(1/d, thresholded) V' z.
///
/// The library only ships the ridge weighting, since that is what `fit-prs-susie`
/// uses. This local copy exists so the test can pin ridge against the limiting
/// truncation behaviour it is supposed to approach as λ → 0.
fn block_prs_truncated(x_block: &DMatrix<f32>, z_block: &DMatrix<f32>) -> DMatrix<f32> {
    const TRUNCATION_RATIO: f32 = 1e-4;

    let n = x_block.nrows();
    let mut x_scaled = x_block.clone();
    x_scaled.scale_columns_inplace();
    x_scaled *= 1.0 / (n as f32).sqrt();

    let svd = x_scaled.svd(true, true);
    let u = svd.u.as_ref().expect("SVD U");
    let vt = svd.v_t.as_ref().expect("SVD V'");
    let d = &svd.singular_values;

    let max_sv = d.iter().cloned().fold(0.0f32, f32::max);
    let mut weighted = vt * z_block;
    for i in 0..d.len() {
        let w = if d[i] > max_sv * TRUNCATION_RATIO {
            1.0 / d[i]
        } else {
            0.0
        };
        weighted.row_mut(i).scale_mut(w);
    }
    u * weighted
}

#[test]
fn test_ridge_vs_truncation_prs() -> Result<()> {
    let n = 200;
    let p = 50;
    let mut rng = StdRng::seed_from_u64(99);
    let x = generate_x_with_ld(n, p, 10, &mut rng);
    let z = DMatrix::<f32>::rnorm(p, 1);

    let yhat_ridge = compute_block_polygenic_scores_ridge(&x, &z, 0.1)?;
    let yhat_trunc = block_prs_truncated(&x, &z);

    assert_eq!(yhat_ridge.nrows(), n);
    assert_eq!(yhat_ridge.ncols(), 1);

    // Correlated but not identical
    let corr = correlation(&yhat_ridge.column(0), &yhat_trunc.column(0));
    println!("Ridge vs truncation PRS correlation: {:.4}", corr);
    assert!(corr > 0.5);

    // Ridge with lambda≈0 should match truncation
    let yhat_ridge_0 = compute_block_polygenic_scores_ridge(&x, &z, 1e-8)?;
    let corr_0 = correlation(&yhat_ridge_0.column(0), &yhat_trunc.column(0));
    println!("Ridge(λ≈0) vs truncation correlation: {:.4}", corr_0);
    assert!(corr_0 > 0.95);

    Ok(())
}

/// n < p regime: more SNPs than individuals.
///
/// Ridge regularization is essential here — without it, D has many near-zero
/// singular values and the PRS explodes. Tests IBSS on the PRS and on the
/// summary statistics (RSS).
#[test]
fn test_prs_susie_n_less_than_p() -> Result<()> {
    let n = 100;
    let p = 500;
    let t = 1;
    let block_size = 50;
    let h2 = 0.4f32;
    let num_shared_causal = 2;

    let mut rng = StdRng::seed_from_u64(77);
    let x = generate_x_with_ld(n, p, block_size, &mut rng);
    let blocks = make_blocks(p, block_size);

    // Causal block 2 (SNPs 100-149)
    let causal_block_idx = 2;
    let causal_block = &blocks[causal_block_idx];
    let block_m = causal_block.num_snps();

    let effects = sample_shared_effects(causal_block, t, num_shared_causal, 77)?;

    println!("\n{:=<60}", "");
    println!("  n < p test (n={}, p={}, T={}, h²={})", n, p, t, h2,);
    println!("{:=<60}", "");

    let causal_global: Vec<usize> = effects
        .shared_causal_indices
        .iter()
        .map(|&local| causal_block.snp_start + local)
        .collect();
    println!("  Causal SNPs (global): {:?}", causal_global);

    // Genetic values
    let x_block = x.columns(causal_block.snp_start, block_m).clone_owned();
    let mut g = DMatrix::zeros(n, t);
    for (j, &snp_idx) in effects.shared_causal_indices.iter().enumerate() {
        for i in 0..n {
            g[(i, 0)] += x_block[(i, snp_idx)] * effects.shared_effect_sizes[(0, j)];
        }
    }

    g.scale_columns_inplace();
    g *= h2.sqrt();
    let mut noise = DMatrix::<f32>::rnorm(n, t);
    noise.scale_columns_inplace();
    noise *= (1.0 - h2).sqrt();
    let y = &g + &noise;

    let z = compute_zscores(&x, &y);
    for &c in &causal_global {
        println!("  z[{}] = {:.3}", c, z[(c, 0)]);
    }

    // Ridge PRS — lambda matters more when n < p
    let lambda = 0.5f32;
    let yhat = compute_all_polygenic_scores_ridge(&x, &z, &blocks, lambda)?;
    let corr = correlation(&yhat.column(0), &y.column(0));
    println!("\n  Ridge PRS-y correlation (λ={}): {:.4}", lambda, corr);

    let local_causal_set: HashSet<usize> = effects.shared_causal_indices.iter().copied().collect();

    // ── IBSS ────────────────────────────────────────────────────────────
    let pip_ibss = run_ibss(&x_block, &yhat, 10, 0.5)?;

    println!("\n  IBSS top PIPs (n<p):");
    print_top_pips(&pip_ibss, &local_causal_set, 10);

    let ibss_recovered = num_in_top(&pip_ibss, &local_causal_set, 5);

    // ── RSS IBSS ─────────────────────────────────────────────────────────
    let z_block = z.rows(causal_block.snp_start, block_m).clone_owned();
    let pip_rss_ibss = run_rss_ibss(&x_block, &z_block, 10, 0.5 * n as f64)?;

    println!("\n  RSS IBSS top PIPs (n<p):");
    print_top_pips(&pip_rss_ibss, &local_causal_set, 10);

    let rss_ibss_recovered = num_in_top(&pip_rss_ibss, &local_causal_set, 5);

    println!(
        "\n  Causal in top-5: IBSS(PRS)={}, RSS-IBSS={}  (of {})",
        ibss_recovered,
        rss_ibss_recovered,
        local_causal_set.len(),
    );

    assert!(
        ibss_recovered >= 1,
        "IBSS n<p: should recover ≥1 causal in top-5, got {}",
        ibss_recovered,
    );

    Ok(())
}

/// Polygenic background: sparse causal + dense infinitesimal effects.
///
/// h2_sparse=0.2 (2 causal SNPs) + h2_poly=0.3 (all SNPs contribute).
/// The polygenic signal acts as correlated noise for SuSiE fine-mapping.
/// This is the hard case — tests whether the sparse signal survives.
#[test]
fn test_prs_susie_with_polygenic_background() -> Result<()> {
    let n = 500;
    let p = 200;
    let t = 1;
    let block_size = 20;
    let h2_sparse = 0.2f32;
    let h2_poly = 0.3f32;
    let num_shared_causal = 2;

    let mut rng = StdRng::seed_from_u64(123);
    let x = generate_x_with_ld(n, p, block_size, &mut rng);
    let blocks = make_blocks(p, block_size);

    let causal_block_idx = 4;
    let causal_block = &blocks[causal_block_idx];
    let block_m = causal_block.num_snps();

    let effects = sample_shared_effects(causal_block, t, num_shared_causal, 123)?;

    println!("\n{:=<60}", "");
    println!(
        "  Polygenic background (n={}, p={}, h2_sparse={}, h2_poly={})",
        n, p, h2_sparse, h2_poly,
    );
    println!("{:=<60}", "");

    let causal_global: Vec<usize> = effects
        .shared_causal_indices
        .iter()
        .map(|&local| causal_block.snp_start + local)
        .collect();
    println!("  Causal SNPs (global): {:?}", causal_global);

    // Sparse genetic values
    let x_block = x.columns(causal_block.snp_start, block_m).clone_owned();
    let mut g_sparse = DMatrix::zeros(n, t);
    for (j, &snp_idx) in effects.shared_causal_indices.iter().enumerate() {
        for i in 0..n {
            g_sparse[(i, 0)] += x_block[(i, snp_idx)] * effects.shared_effect_sizes[(0, j)];
        }
    }
    g_sparse.scale_columns_inplace();
    g_sparse *= h2_sparse.sqrt();

    // Polygenic effects: beta_j ~ N(0, 1/p) for all SNPs
    let normal_poly = Normal::new(0.0f32, (1.0 / p as f32).sqrt()).unwrap();
    let beta_poly = DMatrix::from_fn(p, t, |_, _| normal_poly.sample(&mut rng));
    let mut g_poly = &x * &beta_poly;
    g_poly.scale_columns_inplace();
    g_poly *= h2_poly.sqrt();

    // Noise
    let pve_noise = (1.0 - h2_sparse - h2_poly).max(0.0);
    let mut noise = DMatrix::<f32>::rnorm(n, t);
    noise.scale_columns_inplace();
    noise *= pve_noise.sqrt();

    let y = &g_sparse + &g_poly + &noise;

    let z = compute_zscores(&x, &y);
    for &c in &causal_global {
        println!("  z[{}] = {:.3}", c, z[(c, 0)]);
    }

    let lambda = 0.1f32;
    let yhat = compute_all_polygenic_scores_ridge(&x, &z, &blocks, lambda)?;
    let corr = correlation(&yhat.column(0), &y.column(0));
    println!(
        "\n  Ridge PRS-y correlation: {:.4} (h2_total={})",
        corr,
        h2_sparse + h2_poly,
    );

    let local_causal_set: HashSet<usize> = effects.shared_causal_indices.iter().copied().collect();

    // ── IBSS (no polygenic correction) ──────────────────────────────────
    let pip_ibss = run_ibss(&x_block, &yhat, 10, 0.5)?;

    println!("\n  IBSS top PIPs (with polygenic background):");
    print_top_pips(&pip_ibss, &local_causal_set, 10);

    let ibss_recovered = num_in_top(&pip_ibss, &local_causal_set, 10);

    // ── RSS IBSS ─────────────────────────────────────────────────────────
    let z_block = z.rows(causal_block.snp_start, block_m).clone_owned();
    let pip_rss_ibss = run_rss_ibss(&x_block, &z_block, 10, 0.5 * n as f64)?;

    println!("\n  RSS IBSS top PIPs (polygenic):");
    print_top_pips(&pip_rss_ibss, &local_causal_set, 10);

    let rss_ibss_recovered = num_in_top(&pip_rss_ibss, &local_causal_set, 10);

    println!(
        "\n  Causal in top-10: IBSS(PRS)={}, RSS-IBSS={}  (of {})",
        ibss_recovered,
        rss_ibss_recovered,
        local_causal_set.len(),
    );

    let best = ibss_recovered.max(rss_ibss_recovered);
    assert!(
        best >= 1,
        "At least one method should recover ≥1 causal in top-10 (polygenic)",
    );

    Ok(())
}

/// IBSS SuSiE of the first predicted phenotype `yhat` on a block's
/// genotypes; per-SNP PIPs.
fn run_ibss(
    x_block: &DMatrix<f32>,
    yhat: &DMatrix<f32>,
    num_components: usize,
    prior_variance: f64,
) -> Result<Vec<f32>> {
    let x = x_block.to_tensor(&Device::Cpu)?;
    let y: Vec<f32> = yhat.column(0).iter().copied().collect();
    let y = candle_core::Tensor::from_slice(&y, (y.len(),), &Device::Cpu)?;
    let params = IbssParams {
        num_components,
        max_iter: 200,
        tol: 1e-6,
        prior_variance,
        // on the phenotype scale already
        scale_prior_variance: false,
        ..IbssParams::default()
    };
    let fit = fit_susie_ibss(&x, &y, &params)?;
    Ok(fit.pip.iter().map(|&v| v as f32).collect())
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
    x.scale_columns_inplace();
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
        prior_scale: n as f32,
        num_samples: n as f32,
    };
    let fit = fitter.fit_block(&x, z_block, None, &rss, 0)?;
    Ok(fit.pip.column(0).iter().copied().collect())
}

/// How many of the `causal` variables are among the `k` highest PIPs.
fn num_in_top(pip: &[f32], causal: &HashSet<usize>, k: usize) -> usize {
    let top = top_k_indices(pip, k);
    causal.iter().filter(|c| top.contains(c)).count()
}

// ── Helpers ─────────────────────────────────────────────────────────────────

fn correlation(a: &nalgebra::DVectorView<f32>, b: &nalgebra::DVectorView<f32>) -> f32 {
    let n = a.len() as f32;
    let mean_a = a.sum() / n;
    let mean_b = b.sum() / n;
    let mut cov = 0.0f32;
    let mut var_a = 0.0f32;
    let mut var_b = 0.0f32;
    for i in 0..a.len() {
        let da = a[i] - mean_a;
        let db = b[i] - mean_b;
        cov += da * db;
        var_a += da * da;
        var_b += db * db;
    }
    cov / (var_a * var_b).sqrt()
}

fn top_k_indices(pip: &[f32], k: usize) -> Vec<usize> {
    let mut sorted: Vec<(usize, f32)> = pip.iter().enumerate().map(|(j, &v)| (j, v)).collect();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    sorted.iter().take(k).map(|&(j, _)| j).collect()
}

fn print_top_pips(pip: &[f32], causal_set: &HashSet<usize>, k: usize) {
    let mut sorted: Vec<(usize, f32)> = pip.iter().enumerate().map(|(j, &v)| (j, v)).collect();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for &(j, v) in sorted.iter().take(k) {
        let marker = if causal_set.contains(&j) {
            " *CAUSAL*"
        } else {
            ""
        };
        println!("    SNP {:>3}: PIP={:.4}{}", j, v, marker);
    }
}
