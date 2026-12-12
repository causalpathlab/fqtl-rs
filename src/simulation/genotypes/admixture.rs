//! Admixed 0/1/2 dosages in independent LD blocks.
//!
//! - Ancestry: `K` populations; ancestral frequency `f_j ~ U(maf_min, maf_max)`
//!   (`U(0.3, 0.5)` for the variants asked to be common, so that recessive
//!   effects are visible); population frequencies `~ Balding–Nichols(f_j, fst)`;
//!   admixture `q_i ~ Dirichlet(admix_alpha)`; individual frequency
//!   `p_ij = q_i · f_.j`. `fst = 0` removes the ancestry → genotype path.
//! - LD: each haplotype draws an AR(1) Gaussian latent along each block of
//!   `block_snps` variants (correlation `ld_rho`), restarted at every block, so
//!   variants in different blocks are independent given ancestry. The allele is
//!   `1[Phi(u) < p_ij]` and `G` sums two haplotypes; given ancestry each allele
//!   is Bernoulli(`p_ij`), so Hardy–Weinberg holds given `q`.

use crate::io::genotype::GenotypeMatrix;
use crate::linalg::rand::mix_seed;
use anyhow::{ensure, Result};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Beta, Distribution, Gamma, StandardNormal};
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};

#[derive(Debug, Clone)]
pub struct AdmixtureParams {
    pub num_individuals: usize,
    pub num_snps: usize,
    pub block_snps: usize,
    pub ld_rho: f64,
    pub num_pops: usize,
    pub fst: f64,
    pub admix_alpha: f64,
    pub maf_min: f64,
    pub maf_max: f64,
    /// Unlinked variants from the same ancestry (for PCs; never causal).
    pub num_background_snps: usize,
    pub chromosome: Box<str>,
    pub snp_spacing: u64,
}

impl Default for AdmixtureParams {
    fn default() -> Self {
        Self {
            num_individuals: 2000,
            num_snps: 40,
            block_snps: 10,
            ld_rho: 0.7,
            num_pops: 3,
            fst: 0.15,
            admix_alpha: 0.5,
            maf_min: 0.1,
            maf_max: 0.5,
            num_background_snps: 0,
            chromosome: "1".into(),
            snp_spacing: 1000,
        }
    }
}

impl AdmixtureParams {
    /// Variant positions, known before any genotype is drawn.
    pub fn positions(&self) -> Vec<u64> {
        (1..=self.num_snps as u64)
            .map(|j| j * self.snp_spacing)
            .collect()
    }
}

/// Admixture proportions and population allele frequencies.
#[derive(Debug, Clone)]
pub struct Ancestry {
    /// `q`, individuals × populations; rows sum to 1.
    pub proportions: DMatrix<f64>,
    /// Population × variant allele frequencies.
    pub freq: DMatrix<f64>,
}

impl Ancestry {
    /// Each individual's allele frequency `p_ij = q_i · f_.j` at variant `j`.
    pub fn individual_freq(&self, j: usize) -> DVector<f64> {
        &self.proportions * self.freq.column(j)
    }
}

#[derive(Debug, Clone)]
pub struct Admixed {
    pub geno: GenotypeMatrix,
    pub ancestry: Ancestry,
    /// Background variants (`bg1..` on chromosome 2, 100 kb apart),
    /// independent of the variants in `geno` given ancestry; none without
    /// `num_background_snps`.
    pub background: Option<GenotypeMatrix>,
}

/// Balding–Nichols population frequencies around the ancestral frequency `f`.
fn population_freqs(f: f64, k: usize, fst: f64, rng: &mut StdRng) -> Result<Vec<f64>> {
    if fst <= 0.0 || k < 2 {
        return Ok(vec![f; k]);
    }
    let c = (1.0 - fst) / fst;
    let beta = Beta::new(f * c, (1.0 - f) * c)?;
    Ok((0..k).map(|_| beta.sample(rng).clamp(0.01, 0.99)).collect())
}

/// Simulate admixed genotypes; the variants in `common` get ancestral
/// frequency `U(0.3, 0.5)`.
pub fn simulate_admixture(
    params: &AdmixtureParams,
    common: &[usize],
    seed: u64,
) -> Result<Admixed> {
    let n = params.num_individuals;
    let p = params.num_snps;
    let bs = params.block_snps.max(1);
    let k = params.num_pops.max(1);
    ensure!(n > 0 && p > 0, "need individuals and variants");
    ensure!(
        0.0 < params.maf_min && params.maf_min < params.maf_max && params.maf_max < 1.0,
        "need 0 < maf-min < maf-max < 1"
    );
    ensure!((0.0..1.0).contains(&params.fst), "fst must be in [0, 1)");
    let mut rng = StdRng::seed_from_u64(seed);

    let mut freq = DMatrix::<f64>::zeros(k, p);
    for j in 0..p {
        let f = if common.contains(&j) {
            rng.random_range(0.3..0.5)
        } else {
            rng.random_range(params.maf_min..params.maf_max)
        };
        let fk = population_freqs(f, k, params.fst, &mut rng)?;
        freq.column_mut(j).copy_from_slice(&fk);
    }

    let gamma = Gamma::new(params.admix_alpha, 1.0)?;
    let mut q = DMatrix::<f64>::zeros(n, k);
    for i in 0..n {
        let draws: Vec<f64> = (0..k).map(|_| gamma.sample(&mut rng)).collect();
        let tot: f64 = draws.iter().sum::<f64>().max(1e-300);
        for (kk, d) in draws.iter().enumerate() {
            q[(i, kk)] = d / tot;
        }
    }

    // allele = 1[Phi(u) < p_ij] = 1[u < Phi^-1(p_ij)]; one stream per individual
    let phi = Normal::new(0.0, 1.0)?;
    let rho = params.ld_rho.clamp(0.0, 0.999);
    let innov = (1.0 - rho * rho).sqrt();
    let geno_seed: u64 = rng.random();
    let rows: Vec<Vec<f32>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut rng = StdRng::seed_from_u64(mix_seed(geno_seed, i as u64));
            let thresh: Vec<f64> = (0..p)
                .map(|j| phi.inverse_cdf(q.row(i).dot(&freq.column(j).transpose())))
                .collect();
            let mut g = vec![0f32; p];
            for _hap in 0..2 {
                let mut u = 0.0;
                for j in 0..p {
                    let z: f64 = StandardNormal.sample(&mut rng);
                    u = if j % bs == 0 { z } else { rho * u + innov * z };
                    if u < thresh[j] {
                        g[j] += 1.0;
                    }
                }
            }
            g
        })
        .collect();
    let genotypes = DMatrix::from_fn(n, p, |i, j| rows[i][j]);

    let m = params.num_background_snps;
    let mut background = DMatrix::<f32>::zeros(n, m);
    for b in 0..m {
        let f = rng.random_range(params.maf_min..params.maf_max);
        let fk = DVector::from_vec(population_freqs(f, k, params.fst, &mut rng)?);
        let pi = &q * fk;
        for i in 0..n {
            background[(i, b)] = (rng.random::<f64>() < pi[i]) as u8 as f32
                + (rng.random::<f64>() < pi[i]) as u8 as f32;
        }
    }

    let individual_ids: Vec<Box<str>> = (0..n).map(|i| format!("id{}", i + 1).into()).collect();
    let background = (m > 0).then(|| GenotypeMatrix {
        genotypes: background,
        individual_ids: individual_ids.clone(),
        snp_ids: (1..=m).map(|b| format!("bg{b}").into()).collect(),
        chromosomes: vec!["2".into(); m],
        positions: (1..=m as u64).map(|b| b * 100_000).collect(),
        allele1: vec!["A".into(); m],
        allele2: vec!["G".into(); m],
    });
    let geno = GenotypeMatrix {
        genotypes,
        individual_ids,
        snp_ids: (0..p).map(|j| format!("rs{}", j + 1).into()).collect(),
        chromosomes: vec![params.chromosome.clone(); p],
        positions: params.positions(),
        allele1: vec!["A".into(); p],
        allele2: vec!["G".into(); p],
    };
    Ok(Admixed {
        geno,
        ancestry: Ancestry {
            proportions: q,
            freq,
        },
        background,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corr(g: &DMatrix<f32>, a: usize, b: usize) -> f64 {
        let (x, y) = (g.column(a), g.column(b));
        let (mx, my) = (x.mean() as f64, y.mean() as f64);
        let (mut c, mut vx, mut vy) = (0.0, 0.0, 0.0);
        for (u, v) in x.iter().zip(y.iter()) {
            let (u, v) = (*u as f64 - mx, *v as f64 - my);
            c += u * v;
            vx += u * u;
            vy += v * v;
        }
        c / (vx * vy).sqrt()
    }

    #[test]
    fn dosages_and_shapes() {
        let s = simulate_admixture(
            &AdmixtureParams {
                num_individuals: 300,
                num_snps: 30,
                num_background_snps: 5,
                ..Default::default()
            },
            &[],
            1,
        )
        .unwrap();
        assert_eq!(s.geno.genotypes.shape(), (300, 30));
        assert!(s
            .geno
            .genotypes
            .iter()
            .all(|&g| g == 0.0 || g == 1.0 || g == 2.0));
        assert_eq!(s.background.unwrap().genotypes.shape(), (300, 5));
        assert_eq!(s.ancestry.proportions.shape(), (300, 3));
    }

    #[test]
    fn ld_within_blocks_not_across() {
        let s = simulate_admixture(
            &AdmixtureParams {
                num_individuals: 3000,
                num_snps: 20,
                fst: 0.0,
                ..Default::default()
            },
            &[],
            2,
        )
        .unwrap();
        let g = &s.geno.genotypes;
        assert!(corr(g, 3, 4) > 0.3, "within block {}", corr(g, 3, 4));
        assert!(
            corr(g, 9, 10).abs() < 0.1,
            "across blocks {}",
            corr(g, 9, 10)
        );
    }

    #[test]
    fn far_blocks_are_nearly_independent() {
        // the long-range LD that the Wright–Fisher genotypes carry
        let s = simulate_admixture(
            &AdmixtureParams {
                num_individuals: 2000,
                num_snps: 400,
                block_snps: 20,
                fst: 0.0,
                ..Default::default()
            },
            &[],
            3,
        )
        .unwrap();
        let g = &s.geno.genotypes;
        let mut worst: f64 = 0.0;
        let mut sum = 0.0;
        let pairs: Vec<(usize, usize)> = (0..100).map(|t| (t, 200 + 2 * t)).collect();
        for &(a, b) in &pairs {
            let r = corr(g, a, b).abs();
            worst = worst.max(r);
            sum += r;
        }
        let mean = sum / pairs.len() as f64;
        assert!(mean < 0.03 && worst < 0.1, "mean {mean}, max {worst}");
    }

    #[test]
    fn same_seed_same_genotypes() {
        let prm = AdmixtureParams {
            num_individuals: 50,
            ..Default::default()
        };
        let a = simulate_admixture(&prm, &[], 9).unwrap();
        let b = simulate_admixture(&prm, &[], 9).unwrap();
        assert_eq!(a.geno.genotypes, b.geno.genotypes);
    }
}
