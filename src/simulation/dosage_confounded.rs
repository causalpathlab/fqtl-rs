//! Simulator for NATTO: 0/1/2 dosages with population structure, LD blocks,
//! non-additive causal effects, and ancestry acting on the outcome directly.
//!
//! - Ancestry: `K` populations; ancestral frequency `f_j ~ U(maf_min, maf_max)`
//!   (causal variants `U(0.3, 0.5)` so recessive effects are visible);
//!   population frequencies `~ Balding–Nichols(f_j, fst)`; admixture
//!   `q_i ~ Dirichlet(admix_alpha)`; individual frequency `p_ij = q_i · f_.j`.
//!   `fst = 0` removes the ancestry → genotype path.
//! - LD: each haplotype draws an AR(1) Gaussian latent along each block
//!   (correlation `ld_rho`); allele `= 1[Phi(u) < p_ij]`; `G` sums two haplotypes.
//!   Given ancestry, each haplotype allele is Bernoulli(`p_ij`), so
//!   Hardy–Weinberg holds given `q`.
//! - Outcome: `Y = genetic + confounding + noise` with variance shares
//!   `h2`, `pve_conf` and the rest. Confounding is a nonlinear function of the
//!   standardized ancestry (`sin(2x)`, `x^2/2`, `x/2`, cycled); `pve_conf = 0`
//!   removes the ancestry → outcome path.
//! - Noise ([`NoiseModel`]): Gaussian; Student t (3 df, heavy tails);
//!   centered chi-square with 1 df (skewed); or Gaussian whose sd depends on
//!   `num_vqtl` null variants (variance QTLs: they change the spread of `Y`,
//!   not its mean). Every model is scaled to the same noise variance.
//! - Effects: one causal variant in the middle of each of the first
//!   `n_causal` blocks, mode additive `b G`, dominant `b 1[G>=1]` or
//!   recessive `b 1[G=2]`.

use crate::causal::rounds::exposed;
use crate::genotype::GenotypeMatrix;
use anyhow::{ensure, Result};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Beta, Distribution, Gamma, StandardNormal, StudentT};
use statrs::distribution::{ContinuousCDF, Normal};
use std::str::FromStr;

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

impl FromStr for EffectMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "a" | "add" | "additive" => Ok(EffectMode::Additive),
            "d" | "dom" | "dominant" => Ok(EffectMode::Dominant),
            "r" | "rec" | "recessive" => Ok(EffectMode::Recessive),
            other => anyhow::bail!("unknown effect mode '{other}'"),
        }
    }
}

/// Distribution of the outcome noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseModel {
    Gaussian,
    /// Student t with 3 degrees of freedom.
    StudentT,
    /// Centered chi-square with 1 degree of freedom.
    Skewed,
    /// Gaussian with sd `exp(vqtl_effect * sum_v (G_v - mean))`, rescaled.
    VarianceQtl,
}

impl NoiseModel {
    pub fn name(self) -> &'static str {
        match self {
            NoiseModel::Gaussian => "gaussian",
            NoiseModel::StudentT => "t3",
            NoiseModel::Skewed => "skewed",
            NoiseModel::VarianceQtl => "vqtl",
        }
    }
}

impl FromStr for NoiseModel {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gaussian" | "normal" => Ok(NoiseModel::Gaussian),
            "t" | "t3" | "student" => Ok(NoiseModel::StudentT),
            "skewed" | "chisq" => Ok(NoiseModel::Skewed),
            "vqtl" | "variance-qtl" => Ok(NoiseModel::VarianceQtl),
            other => anyhow::bail!("unknown noise model '{other}' (gaussian, t3, skewed, vqtl)"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DosageSimParams {
    pub num_individuals: usize,
    pub num_snps: usize,
    pub block_size: usize,
    pub ld_rho: f64,
    pub num_pops: usize,
    pub fst: f64,
    pub admix_alpha: f64,
    pub maf_min: f64,
    pub maf_max: f64,
    pub num_causal: usize,
    pub h2: f64,
    pub pve_conf: f64,
    /// Cycled over the causal variants.
    pub modes: Vec<EffectMode>,
    pub num_noise_covar: usize,
    /// Unlinked genome-wide variants from the same ancestry (for PCs; never causal).
    pub num_background_snps: usize,
    pub noise: NoiseModel,
    /// Null variants that scale the noise sd (`NoiseModel::VarianceQtl` only),
    /// one per block after the causal blocks.
    pub num_vqtl: usize,
    /// Log-sd change per allele of each variance QTL.
    pub vqtl_effect: f64,
    pub chromosome: Box<str>,
    pub snp_spacing: u64,
    pub seed: u64,
}

impl Default for DosageSimParams {
    fn default() -> Self {
        Self {
            num_individuals: 2000,
            num_snps: 40,
            block_size: 10,
            ld_rho: 0.7,
            num_pops: 3,
            fst: 0.15,
            admix_alpha: 0.5,
            maf_min: 0.1,
            maf_max: 0.5,
            num_causal: 3,
            h2: 0.2,
            pve_conf: 0.2,
            modes: vec![
                EffectMode::Additive,
                EffectMode::Dominant,
                EffectMode::Recessive,
            ],
            num_noise_covar: 0,
            num_background_snps: 0,
            noise: NoiseModel::Gaussian,
            num_vqtl: 3,
            vqtl_effect: 0.4,
            chromosome: "1".into(),
            snp_spacing: 1000,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DosageSim {
    pub geno: GenotypeMatrix,
    pub y: Vec<f64>,
    /// Measured confounders: `q_1..q_{K-1}` then noise covariates.
    pub covar: DMatrix<f64>,
    pub covar_names: Vec<Box<str>>,
    pub causal: Vec<usize>,
    pub modes: Vec<EffectMode>,
    /// Effect size per unit of `mode.h(G)`, on the scale of `y`.
    pub beta: Vec<f64>,
    /// True Hájek targets of the two cuts (`G>=1`, `G>=2`), given the ancestry.
    pub theta_cut: Vec<[f64; 2]>,
    /// Background dosages (n × `num_background_snps`), independent of the
    /// tested variants given ancestry; empty when not requested.
    pub background: DMatrix<f64>,
    /// Variance-QTL variants (empty unless `NoiseModel::VarianceQtl`).
    pub vqtl: Vec<usize>,
}

/// Mean and population standard deviation.
fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    (
        m,
        (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n).sqrt(),
    )
}

fn standardize(v: &mut [f64]) {
    let (m, s) = mean_sd(v);
    let s = if s > 1e-12 { s } else { 1.0 };
    for x in v.iter_mut() {
        *x = (*x - m) / s;
    }
}

pub fn simulate_dosage_confounded(params: &DosageSimParams) -> Result<DosageSim> {
    let n = params.num_individuals;
    let p = params.num_snps;
    let bs = params.block_size.max(1);
    let k = params.num_pops.max(1);
    ensure!(n > 0 && p > 0, "need individuals and SNPs");
    ensure!(
        params.num_causal <= p.div_ceil(bs),
        "at most one causal variant per block: {} blocks",
        p.div_ceil(bs)
    );
    ensure!(!params.modes.is_empty(), "no effect modes");
    ensure!(
        0.0 < params.maf_min && params.maf_min < params.maf_max && params.maf_max < 1.0,
        "need 0 < maf_min < maf_max < 1"
    );
    ensure!(
        params.h2 + params.pve_conf < 1.0,
        "h2 + pve_conf must be below 1"
    );
    let mut rng = StdRng::seed_from_u64(params.seed);

    let causal: Vec<usize> = (0..params.num_causal)
        .map(|b| (b * bs + bs / 2).min(p - 1))
        .collect();
    let vqtl: Vec<usize> = if params.noise == NoiseModel::VarianceQtl {
        ensure!(
            params.num_causal + params.num_vqtl <= p.div_ceil(bs),
            "num_causal + num_vqtl must not exceed the number of blocks"
        );
        (params.num_causal..params.num_causal + params.num_vqtl)
            .map(|b| (b * bs + bs / 2).min(p - 1))
            .collect()
    } else {
        Vec::new()
    };

    // ── allele frequencies ──────────────────────────────────────────────
    let mut freq = DMatrix::<f64>::zeros(k, p); // population × variant
    for j in 0..p {
        let f = if causal.contains(&j) {
            rng.random_range(0.3..0.5)
        } else {
            rng.random_range(params.maf_min..params.maf_max)
        };
        // Balding–Nichols: population frequencies ~ Beta around f
        let bn = if params.fst > 0.0 && k > 1 {
            let c = (1.0 - params.fst) / params.fst;
            Some(Beta::new(f * c, (1.0 - f) * c)?)
        } else {
            None
        };
        for kk in 0..k {
            freq[(kk, j)] = bn.map_or(f, |b| b.sample(&mut rng).clamp(0.01, 0.99));
        }
    }

    // ── admixture ───────────────────────────────────────────────────────
    let gamma = Gamma::new(params.admix_alpha, 1.0)?;
    let mut q = DMatrix::<f64>::zeros(n, k);
    for i in 0..n {
        let draws: Vec<f64> = (0..k).map(|_| gamma.sample(&mut rng)).collect();
        let tot: f64 = draws.iter().sum::<f64>().max(1e-300);
        for kk in 0..k {
            q[(i, kk)] = draws[kk] / tot;
        }
    }
    let pind = &q * &freq; // n × p
    let phi = Normal::new(0.0, 1.0)?;
    // allele = 1[Phi(u) < p] = 1[u < Phi^-1(p)]; one quantile per (i, j)
    let thresh = pind.map(|pij| phi.inverse_cdf(pij));

    // ── genotypes ───────────────────────────────────────────────────────
    let rho = params.ld_rho.clamp(0.0, 0.999);
    let innov = (1.0 - rho * rho).sqrt();
    let mut g = DMatrix::<f64>::zeros(n, p);
    for i in 0..n {
        for _hap in 0..2 {
            let mut u = 0.0;
            for j in 0..p {
                let z: f64 = StandardNormal.sample(&mut rng);
                u = if j % bs == 0 { z } else { rho * u + innov * z };
                if u < thresh[(i, j)] {
                    g[(i, j)] += 1.0;
                }
            }
        }
    }

    // ── outcome ─────────────────────────────────────────────────────────
    let modes: Vec<EffectMode> = (0..causal.len())
        .map(|c| params.modes[c % params.modes.len()])
        .collect();
    let raw_b: Vec<f64> = causal
        .iter()
        .map(|_| {
            let s = if rng.random::<bool>() { 1.0 } else { -1.0 };
            s * rng.random_range(0.5..1.0)
        })
        .collect();
    let mut genetic: Vec<f64> = (0..n)
        .map(|i| {
            causal
                .iter()
                .zip(&modes)
                .zip(&raw_b)
                .map(|((&j, m), b)| b * m.h(g[(i, j)]))
                .sum()
        })
        .collect();
    let (gm, gsd) = mean_sd(&genetic);
    let gscale = if gsd > 1e-12 && params.h2 > 0.0 {
        params.h2.sqrt() / gsd
    } else {
        0.0
    };
    for x in genetic.iter_mut() {
        *x = (*x - gm) * gscale;
    }
    let beta: Vec<f64> = raw_b.iter().map(|b| b * gscale).collect();

    let mut conf = vec![0.0; n];
    if params.pve_conf > 0.0 && k > 1 {
        let fns: [fn(f64) -> f64; 3] = [|x| (2.0 * x).sin(), |x| x * x / 2.0, |x| x / 2.0];
        for kk in 0..k - 1 {
            let mut s: Vec<f64> = q.column(kk).iter().copied().collect();
            standardize(&mut s);
            for i in 0..n {
                conf[i] += fns[kk % 3](s[i]);
            }
        }
        standardize(&mut conf);
        let sc = params.pve_conf.sqrt();
        conf.iter_mut().for_each(|x| *x *= sc);
    }
    let noise_sd = (1.0 - params.h2 - params.pve_conf).sqrt();
    // per-sample sd multiplier, mean square 1 (variance QTLs only)
    let scale: Vec<f64> = if vqtl.is_empty() {
        vec![1.0; n]
    } else {
        let mut ls = vec![0.0; n];
        for &v in &vqtl {
            let m = g.column(v).mean();
            for (i, l) in ls.iter_mut().enumerate() {
                *l += params.vqtl_effect * (g[(i, v)] - m);
            }
        }
        let s: Vec<f64> = ls.iter().map(|l| l.exp()).collect();
        let rms = (s.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
        s.iter().map(|x| x / rms).collect()
    };
    let t3 = StudentT::new(3.0)?;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let e: f64 = match params.noise {
                NoiseModel::Gaussian | NoiseModel::VarianceQtl => StandardNormal.sample(&mut rng),
                // t_3 has variance 3
                NoiseModel::StudentT => t3.sample(&mut rng) / 3f64.sqrt(),
                NoiseModel::Skewed => {
                    let z: f64 = StandardNormal.sample(&mut rng);
                    (z * z - 1.0) / 2f64.sqrt()
                }
            };
            genetic[i] + conf[i] + noise_sd * scale[i] * e
        })
        .collect();

    // ── true cut targets (Hardy–Weinberg given ancestry) ────────────────
    let theta_cut: Vec<[f64; 2]> = causal
        .iter()
        .zip(&modes)
        .zip(&beta)
        .map(|((&j, &m), &b)| {
            let (f0, f1, f2) = (m.h(0.0), m.h(1.0), m.h(2.0));
            let (mut t1, mut t2) = (0.0, 0.0);
            for i in 0..n {
                let pi = pind[(i, j)];
                let (p0, p1, p2) = ((1.0 - pi).powi(2), 2.0 * pi * (1.0 - pi), pi * pi);
                t1 += (p1 * f1 + p2 * f2) / (p1 + p2) - f0;
                t2 += f2 - (p0 * f0 + p1 * f1) / (p0 + p1);
            }
            [b * t1 / n as f64, b * t2 / n as f64]
        })
        .collect();

    // ── measured confounders ────────────────────────────────────────────
    let nq = k.saturating_sub(1);
    let nc = nq + params.num_noise_covar;
    let mut covar = DMatrix::<f64>::zeros(n, nc);
    let mut covar_names = Vec::with_capacity(nc);
    for kk in 0..nq {
        covar.set_column(kk, &q.column(kk));
        covar_names.push(format!("q{}", kk + 1).into_boxed_str());
    }
    for c in 0..params.num_noise_covar {
        for i in 0..n {
            covar[(i, nq + c)] = StandardNormal.sample(&mut rng);
        }
        covar_names.push(format!("noise{}", c + 1).into_boxed_str());
    }

    // ── background variants (drawn last: the rest is unchanged by them) ─
    let m = params.num_background_snps;
    let mut background = DMatrix::<f64>::zeros(n, m);
    for b in 0..m {
        let f = rng.random_range(params.maf_min..params.maf_max);
        let bn = if params.fst > 0.0 && k > 1 {
            let c = (1.0 - params.fst) / params.fst;
            Some(Beta::new(f * c, (1.0 - f) * c)?)
        } else {
            None
        };
        let fk: Vec<f64> = (0..k)
            .map(|_| bn.map_or(f, |d| d.sample(&mut rng).clamp(0.01, 0.99)))
            .collect();
        for i in 0..n {
            let pi: f64 = (0..k).map(|kk| q[(i, kk)] * fk[kk]).sum();
            background[(i, b)] =
                (rng.random::<f64>() < pi) as u8 as f64 + (rng.random::<f64>() < pi) as u8 as f64;
        }
    }

    let geno = GenotypeMatrix {
        genotypes: g.map(|x| x as f32),
        individual_ids: (0..n).map(|i| format!("id{}", i + 1).into()).collect(),
        snp_ids: (0..p).map(|j| format!("rs{}", j + 1).into()).collect(),
        chromosomes: vec![params.chromosome.clone(); p],
        positions: (0..p as u64)
            .map(|j| (j + 1) * params.snp_spacing)
            .collect(),
        allele1: vec!["A".into(); p],
        allele2: vec!["G".into(); p],
    };

    Ok(DosageSim {
        geno,
        y,
        covar,
        covar_names,
        causal,
        modes,
        beta,
        theta_cut,
        background,
        vqtl,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_and_dosage_range() {
        let s = simulate_dosage_confounded(&DosageSimParams {
            num_individuals: 300,
            num_snps: 30,
            num_noise_covar: 2,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(s.geno.genotypes.shape(), (300, 30));
        assert!(s
            .geno
            .genotypes
            .iter()
            .all(|&g| g == 0.0 || g == 1.0 || g == 2.0));
        assert_eq!(s.covar.ncols(), 2 + 2);
        assert_eq!(s.causal, vec![5, 15, 25]);
        assert_eq!(s.theta_cut.len(), 3);
    }

    #[test]
    fn ld_within_block_not_across() {
        let s = simulate_dosage_confounded(&DosageSimParams {
            num_individuals: 3000,
            num_snps: 20,
            num_causal: 2,
            fst: 0.0,
            ..Default::default()
        })
        .unwrap();
        let g = s.geno.genotypes.map(|x| x as f64);
        let corr = |a: usize, b: usize| {
            let (x, y) = (g.column(a), g.column(b));
            let (mx, my) = (x.mean(), y.mean());
            let cov = x
                .iter()
                .zip(y.iter())
                .map(|(u, v)| (u - mx) * (v - my))
                .sum::<f64>();
            let vx = x.iter().map(|u| (u - mx).powi(2)).sum::<f64>();
            let vy = y.iter().map(|v| (v - my).powi(2)).sum::<f64>();
            cov / (vx * vy).sqrt()
        };
        assert!(corr(3, 4) > 0.3, "within block {}", corr(3, 4));
        assert!(corr(9, 10).abs() < 0.1, "across blocks {}", corr(9, 10));
    }

    #[test]
    fn recessive_has_no_first_cut_effect_from_het() {
        // recessive: G>=1 vs 0 contrast is only via homozygotes, so cut 2
        // dominates cut 1 in size
        let s = simulate_dosage_confounded(&DosageSimParams {
            num_individuals: 500,
            num_snps: 30,
            modes: vec![EffectMode::Recessive],
            num_causal: 1,
            ..Default::default()
        })
        .unwrap();
        let [t1, t2] = s.theta_cut[0];
        assert!(t2.abs() > t1.abs());
    }
}
