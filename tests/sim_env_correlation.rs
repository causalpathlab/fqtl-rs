//! A shared environment in `fqtl sim`: with `env_correlation = ρ`, the noise
//! of every two traits has correlation ρ, through an unmeasured environment
//! shared by all traits of an individual and absent from the covariates.

use fqtl_rs::io::genotype::GenotypeMatrix;
use fqtl_rs::simulation::effects::CausalParams;
use fqtl_rs::simulation::genotypes::AdmixtureParams;
use fqtl_rs::simulation::{simulate, GenotypeSource, SimParams, Simulation};
use nalgebra::DMatrix;

/// `n` individuals at two variants that nothing acts on.
fn genotypes(n: usize) -> GenotypeMatrix {
    GenotypeMatrix {
        genotypes: DMatrix::from_fn(n, 2, |i, j| ((i + j) % 3) as f32),
        individual_ids: (0..n).map(|i| format!("IND{i}").into()).collect(),
        snp_ids: vec!["rs1".into(), "rs2".into()],
        chromosomes: vec!["1".into(); 2],
        positions: vec![1000, 2000],
        allele1: vec!["A".into(); 2],
        allele2: vec!["G".into(); 2],
    }
}

/// Noise alone (no causal, ancestry or confounder term) on `m` traits.
fn noise_only(n: usize, m: usize, rho: f64) -> anyhow::Result<Simulation> {
    simulate(
        GenotypeSource::Given {
            geno: genotypes(n),
            blocks: Vec::new(),
        },
        &SimParams {
            causal: CausalParams {
                num_traits: m,
                num_causal_blocks: 0,
                ..Default::default()
            },
            h2: 0.0,
            pve_ancestry: 0.0,
            env_correlation: rho,
            ..Default::default()
        },
    )
}

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += (x - ma) * (y - mb);
        aa += (x - ma).powi(2);
        bb += (y - mb).powi(2);
    }
    ab / (aa * bb).sqrt()
}

#[test]
fn every_two_traits_have_the_asked_noise_correlation() {
    // n = 20000: the sample correlation's sd is (1 − ρ²)/√n < 0.008
    for rho in [0.0, 0.3, 0.7] {
        let sim = noise_only(20_000, 4, rho).unwrap();
        for s in 0..4 {
            for t in s + 1..4 {
                let r = correlation(&sim.trait_values(s), &sim.trait_values(t));
                assert!((r - rho).abs() < 0.03, "ρ {rho}: traits {s}, {t} at {r}");
            }
        }
    }
}

#[test]
fn the_correlation_changes_only_the_noise() {
    let run = |num_traits, env_correlation| {
        simulate(
            GenotypeSource::Admixture(AdmixtureParams {
                num_individuals: 200,
                ..Default::default()
            }),
            &SimParams {
                causal: CausalParams {
                    num_traits,
                    ..Default::default()
                },
                num_confounders: 2,
                pve_confounders: 0.1,
                env_correlation,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let (a, b) = (run(3, 0.0), run(3, 0.5));
    assert_eq!(a.geno.genotypes, b.geno.genotypes);
    assert_eq!(a.covar, b.covar);
    assert_eq!(a.covar_names, b.covar_names);
    let effects = |s: &Simulation| -> Vec<(usize, usize, f64)> {
        (s.causal.iter())
            .map(|c| (c.trait_idx, c.snp, c.effect))
            .collect()
    };
    assert_eq!(effects(&a), effects(&b));
    assert_ne!(a.pheno, b.pheno);
    // one trait has no other to depend on
    assert_eq!(run(1, 0.0).pheno, run(1, 0.5).pheno);
}

#[test]
fn a_correlation_outside_zero_one_is_an_error() {
    assert!(noise_only(10, 2, -0.1).is_err());
    assert!(noise_only(10, 2, 1.1).is_err());
    assert!(noise_only(10, 2, 1.0).is_ok());
}
