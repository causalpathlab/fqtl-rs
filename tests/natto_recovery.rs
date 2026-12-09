//! Does NATTO recover causal 0/1/2 variants under confounding?
//!
//! Ancestry acts on both the genotypes (population structure) and the outcome
//! directly; variants come in LD blocks (proxies); the causal variants are
//! additive, dominant and recessive. The method is given the ancestry.
//!
//! Run: cargo test --release --test natto_recovery -- --nocapture

use fqtl_rs::natto::{fit_natto, fit_natto_traits, NattoParams};
use fqtl_rs::simulation::dosage_confounded::{simulate_dosage_confounded, DosageSimParams};

#[test]
fn natto_recovers_causal_dosage_variants() {
    let sim = simulate_dosage_confounded(&DosageSimParams {
        num_individuals: 3000,
        num_snps: 40,
        block_size: 10,
        num_causal: 3,
        h2: 0.25,
        pve_conf: 0.25,
        fst: 0.15,
        seed: 12,
        ..Default::default()
    })
    .unwrap();
    let g = sim.geno.genotypes.map(|x| x as f64);
    let res = fit_natto(&sim.y, &g, &sim.covar, &NattoParams::default()).unwrap();

    let first = res.first();
    let last = res.last();
    eprintln!(
        "rounds run: {}, cutoff {:.2}",
        res.history.len(),
        res.cutoff
    );
    eprintln!("credible sets: {:?}", res.credible_sets);
    for (c, &j) in sim.causal.iter().enumerate() {
        eprintln!(
            "causal rs{} {:>9}: beta {:+.3} cut-truth [{:+.3}, {:+.3}] | round1 z {:+.2} | final theta1 {:+.3} theta2 {:+.3} z {:+.2} | PIP {:.3}",
            j + 1,
            sim.modes[c].name(),
            sim.beta[c],
            sim.theta_cut[c][0],
            sim.theta_cut[c][1],
            first.z_wald[j],
            last.theta_cut[0][j],
            last.theta_cut[1][j],
            last.z_wald[j],
            res.pip[j]
        );
    }
    let null: Vec<usize> = (0..g.ncols()).filter(|j| !sim.causal.contains(j)).collect();
    let max_null_pip = null.iter().map(|&j| res.pip[j]).fold(0.0, f64::max);
    let n_null_r1 = null
        .iter()
        .filter(|&&j| first.z_wald[j].abs() > res.cutoff)
        .count();
    let max_null_final_z = null
        .iter()
        .map(|&j| last.z_wald[j].abs())
        .fold(0.0, f64::max);
    eprintln!(
        "null: round-1 |z| > cutoff: {} / {}; final max |z| {:.2}; max PIP {:.3}",
        n_null_r1,
        null.len(),
        max_null_final_z,
        max_null_pip
    );

    for &j in &sim.causal {
        assert!(res.pip[j] > 0.8, "causal rs{} PIP {}", j + 1, res.pip[j]);
    }
    assert!(max_null_pip < 0.5, "max null PIP {max_null_pip}");
    assert!(
        n_null_r1 > 0,
        "expected proxies to be significant in round 1 (the problem the rounds solve)"
    );
}

/// Backfitting under strong LD keeps the causal variants and no null one,
/// and its sweeps stop within the cap.
#[test]
fn natto_backfit_recovers_under_strong_ld() {
    let sim = simulate_dosage_confounded(&DosageSimParams {
        num_individuals: 3000,
        num_snps: 40,
        block_size: 10,
        num_causal: 3,
        h2: 0.25,
        pve_conf: 0.25,
        fst: 0.15,
        ld_rho: 0.9,
        seed: 12,
        ..Default::default()
    })
    .unwrap();
    let g = sim.geno.genotypes.map(|x| x as f64);
    let params = NattoParams {
        backfit_sweeps: 5,
        ..Default::default()
    };
    let res = fit_natto(&sim.y, &g, &sim.covar, &params).unwrap();
    eprintln!(
        "sweeps run {}, credible sets {:?}",
        res.backfit_sweeps_run, res.credible_sets
    );
    assert!((1..=5).contains(&res.backfit_sweeps_run));
    assert_eq!(res.alpha.len(), res.credible_sets.len());
    for &j in &sim.causal {
        assert!(res.pip[j] > 0.8, "causal rs{} PIP {}", j + 1, res.pip[j]);
    }
    let max_null_pip = (0..g.ncols())
        .filter(|j| !sim.causal.contains(j))
        .map(|j| res.pip[j])
        .fold(0.0, f64::max);
    assert!(max_null_pip < 0.5, "max null PIP {max_null_pip}");
}

/// Several traits on the same genotypes, one with 20% of its values missing at
/// random: fitted together, each still recovers its causal variants, and the
/// fully observed copy gives the same result as fitting it alone.
#[test]
fn natto_traits_recover_with_missing_values() {
    use nalgebra::DMatrix;
    let sim = simulate_dosage_confounded(&DosageSimParams {
        num_individuals: 3000,
        num_snps: 40,
        block_size: 10,
        num_causal: 3,
        h2: 0.25,
        pve_conf: 0.25,
        fst: 0.15,
        seed: 12,
        ..Default::default()
    })
    .unwrap();
    let g = sim.geno.genotypes.map(|x| x as f64);
    let n = sim.y.len();
    // trait 1: every 5th sample (shifted by a hash of the index) missing
    let y = DMatrix::from_fn(n, 2, |i, t| {
        if t == 1 && (i * 7919) % 5 == 0 {
            f64::NAN
        } else {
            sim.y[i]
        }
    });
    let prm = NattoParams::default();
    let res = fit_natto_traits(&y, &g, &sim.covar, &prm).unwrap();
    let alone = fit_natto(&sim.y, &g, &sim.covar, &prm).unwrap();
    let full = res[0].as_ref().unwrap();
    assert_eq!(full.pip, alone.pip);
    assert_eq!(full.credible_sets, alone.credible_sets);

    let masked = res[1].as_ref().unwrap();
    eprintln!("missing 20%: credible sets {:?}", masked.credible_sets);
    for &j in &sim.causal {
        assert!(
            masked.pip[j] > 0.8,
            "causal rs{} PIP {}",
            j + 1,
            masked.pip[j]
        );
    }
    let max_null_pip = (0..g.ncols())
        .filter(|j| !sim.causal.contains(j))
        .map(|j| masked.pip[j])
        .fold(0.0, f64::max);
    assert!(max_null_pip < 0.5, "max null PIP {max_null_pip}");
}
