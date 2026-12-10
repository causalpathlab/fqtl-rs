//! Simulation: does over-specifying L in SuSiE lead to false positives?
//!
//! Setup: n=500, p=200, 2 true causal SNPs (h²≈0.4), LD blocks of 10.
//! Sweep L ∈ {1, 2, 5, 10, 20, 50} for CAVI SuSiE on individual-level data
//! and on summary statistics (RSS).
//!
//! Run: cargo test -p fqtl-rs --test num_components_fp -- --nocapture

use anyhow::Result;
use fqtl_rs::engine::candle_core::{Device, Tensor};
use fqtl_rs::linalg::traits::{ConvertMatOps, MatOps};
use fqtl_rs::summary_stats::pipeline::RssBlockFitter;
use fqtl_rs::susie::cavi::{fit_susie_cavi, CaviSusieParams};
use fqtl_rs::susie::{CaviRss, RssParams};
use nalgebra::DMatrix;
use rand::prelude::*;
use rand_distr::Normal;
use rustc_hash::FxHashSet as HashSet;

/// Generate X (n × p) with block-LD structure.
/// Within each block of `block_size` SNPs, pairwise r² ≈ 0.5.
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

struct SimResult {
    l: usize,
    tp: usize,
    fp: usize,
    top5: Vec<(usize, f32, bool)>, // (idx, pip, is_causal)
}

fn count_discoveries(
    pip: &[f32],
    causal_set: &HashSet<usize>,
    threshold: f32,
) -> (usize, usize, Vec<(usize, f32, bool)>) {
    let mut tp = 0;
    let mut fp = 0;
    for (j, &p) in pip.iter().enumerate() {
        if p > threshold {
            if causal_set.contains(&j) {
                tp += 1;
            } else {
                fp += 1;
            }
        }
    }
    let mut sorted: Vec<(usize, f32)> = pip.iter().enumerate().map(|(j, &v)| (j, v)).collect();
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let top5: Vec<(usize, f32, bool)> = sorted
        .iter()
        .take(5)
        .map(|&(j, v)| (j, v, causal_set.contains(&j)))
        .collect();
    (tp, fp, top5)
}

fn print_table(method: &str, results: &[SimResult], threshold: f32) {
    println!("\n  {} (PIP > {}):", method, threshold);
    println!(
        "  {:>4}  {:>3}  {:>3}  {:>36}",
        "L", "TP", "FP", "top 5 PIPs (idx:pip, *=causal)"
    );
    println!("  {:-<52}", "");
    for r in results {
        let top_str: String = r
            .top5
            .iter()
            .map(|(j, v, c)| {
                let marker = if *c { "*" } else { "" };
                format!("{}{}: {:.3}", j, marker, v)
            })
            .collect::<Vec<_>>()
            .join("  ");
        println!("  {:>4}  {:>3}  {:>3}  {}", r.l, r.tp, r.fp, top_str);
    }
}

const N: usize = 500;
const P: usize = 200;
const CAUSAL: [usize; 2] = [42, 137];
const EFFECT: f32 = 0.5;
const THRESHOLD: f32 = 0.5;
const L_VALUES: [usize; 6] = [1, 2, 5, 10, 20, 50];

/// Standardized genotypes with LD blocks of 10, and
/// y = EFFECT * (x_42 + x_137) + N(0, 1).
fn simulate() -> (DMatrix<f32>, DMatrix<f32>) {
    let mut rng = StdRng::seed_from_u64(12345);
    let x = generate_x_with_ld(N, P, 10, &mut rng);
    let normal = Normal::new(0.0f32, 1.0).unwrap();
    let y = DMatrix::from_fn(N, 1, |i, _| {
        CAUSAL.iter().map(|&c| EFFECT * x[(i, c)]).sum::<f32>() + normal.sample(&mut rng)
    });
    (x, y)
}

/// Fit every L with `fit` (L → PIPs), print the table and check that each
/// finds a causal variant and no other.
fn sweep(method: &str, mut fit: impl FnMut(usize) -> Result<Vec<f32>>) -> Result<()> {
    let causal_set: HashSet<usize> = CAUSAL.iter().copied().collect();
    let mut results = Vec::new();
    for l in L_VALUES {
        let (tp, fp, top5) = count_discoveries(&fit(l)?, &causal_set, THRESHOLD);
        results.push(SimResult { l, tp, fp, top5 });
    }
    println!("\n{:=<60}", "");
    println!("  {method} FP vs L  (n={N}, p={P}, causal={CAUSAL:?}, effect={EFFECT}, noise=1)");
    println!("{:=<60}", "");
    print_table(method, &results, THRESHOLD);
    for r in &results {
        assert!(
            r.tp >= 1,
            "L={}: no causal variant with PIP > {THRESHOLD}",
            r.l
        );
        // unused effects get prior variance 0, so a large L adds no hits
        assert_eq!(r.fp, 0, "L={}: false positives", r.l);
    }
    Ok(())
}

#[test]
fn test_cavi_fp_vs_num_components() -> Result<()> {
    let (x, y) = simulate();
    let x_t = x.to_tensor(&Device::Cpu)?;
    let y_t = Tensor::from_slice(y.as_slice(), N, &Device::Cpu)?;
    sweep("CAVI SuSiE", |l| {
        let params = CaviSusieParams {
            num_components: l,
            max_iter: 200,
            tol: 1e-6,
            prior_variance: 1.0,
            scale_prior_variance: false,
            ..CaviSusieParams::default()
        };
        let fit = fit_susie_cavi(&x_t, &y_t, &params)?;
        Ok(fit.pip.iter().map(|&v| v as f32).collect())
    })
}

#[test]
fn test_rss_cavi_fp_vs_num_components() -> Result<()> {
    let (x, y) = simulate();
    // marginal z-scores of the standardized genotypes
    let z = x.transpose() * &y / (N as f32).sqrt();
    let rss = RssParams {
        max_rank: N,
        lambda: 0.1 / N as f64,
        ldsc_intercept: false,
        // z-scale: 0.2 of the phenotype variance per effect
        prior_var: Some(0.2 * N as f32),
        prior_scale: N as f32,
    };
    sweep("CAVI SuSiE-RSS", |l| {
        let fitter = CaviRss {
            params: CaviSusieParams {
                num_components: l,
                max_iter: 200,
                tol: 1e-6,
                ..CaviSusieParams::default()
            },
        };
        let fit = fitter.fit_block(&x, &z, &rss, 0)?;
        Ok(fit.pip.column(0).iter().copied().collect())
    })
}
