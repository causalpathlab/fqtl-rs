//! Mediation in `fqtl sim`: SNP → expression → phenotype, with confounders,
//! collider genes and a discovery/replication split.
//!
//! 1. Genotypes written as PLINK, read back, and simulated on.
//! 2. Every output file written and read back.
//! 3. Null calibration, collider correlation, collider selection and
//!    winner's curse checked on the simulated data.
//!
//! Run: cargo test -p fqtl-rs --test sim_mediation_roundtrip -- --nocapture

use anyhow::Result;
use fqtl_rs::io::genotype::GenotypeMatrix;
use fqtl_rs::io::plink::{read_genotypes, write_plink, GenotypeInputParams};
use fqtl_rs::io::text::read_id_table;
use fqtl_rs::simulation::effects::CausalParams;
use fqtl_rs::simulation::mediation::{
    simulate_gene_annotations, split_discovery_replication, standardize_dvector, GeneRole,
};
use fqtl_rs::simulation::writer::{
    write_mediation, write_pheno, write_sumstats, ColliderSelection, SumstatOutputs,
};
use fqtl_rs::simulation::{simulate, GenotypeSource, MediationParams, SimParams, Simulation};
use fqtl_rs::summary_stats::{
    ld_block::compute_uniform_ld_blocks,
    marginal_ols::{compute_block_sumstats, compute_yty_diagonal},
};
use nalgebra::{DMatrix, DVector};

/// Synthetic 0/1/2 genotypes (n × m) on chr22, 5 kb apart.
fn make_test_genotypes(n: usize, m: usize, seed: u64) -> GenotypeMatrix {
    use rand::SeedableRng;
    use rand_distr::{Distribution, Uniform};

    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let unif = Uniform::new(0.0f32, 1.0).unwrap();
    let mut genotypes = DMatrix::zeros(n, m);
    for j in 0..m {
        let maf = 0.05 + unif.sample(&mut rng) * 0.4;
        for i in 0..n {
            let r = unif.sample(&mut rng);
            genotypes[(i, j)] = if r < (1.0 - maf).powi(2) {
                0.0
            } else if r < (1.0 - maf).powi(2) + 2.0 * maf * (1.0 - maf) {
                1.0
            } else {
                2.0
            };
        }
    }
    GenotypeMatrix {
        genotypes,
        individual_ids: (0..n).map(|i| format!("IND{i:04}").into()).collect(),
        snp_ids: (0..m).map(|j| format!("rs{j:06}").into()).collect(),
        chromosomes: vec!["22".into(); m],
        positions: (0..m).map(|j| 20_000_000 + (j as u64) * 5000).collect(),
        allele1: vec!["A".into(); m],
        allele2: vec!["G".into(); m],
    }
}

/// The settings of one mediation scenario.
struct Scenario {
    num_genes: usize,
    cis_window: u64,
    num_mediators: usize,
    num_observed: usize,
    num_colliders: usize,
    collider_rho: f32,
    h2_eqtl: f32,
    pve_conf_expression: f32,
    h2_mediated: f64,
    pve_confounders: f64,
    num_confounders: usize,
    num_hidden_factors: usize,
    seed: u64,
}

impl Default for Scenario {
    fn default() -> Self {
        Self {
            num_genes: 20,
            cis_window: 100_000,
            num_mediators: 5,
            num_observed: 5,
            num_colliders: 0,
            collider_rho: 0.8,
            h2_eqtl: 0.3,
            pve_conf_expression: 0.1,
            h2_mediated: 0.2,
            pve_confounders: 0.1,
            num_confounders: 5,
            num_hidden_factors: 3,
            seed: 42,
        }
    }
}

/// Simulate a mediated trait on `geno` (no causal variants of its own).
fn simulate_mediation(geno: GenotypeMatrix, s: &Scenario) -> Simulation {
    let m = geno.num_snps();
    let blocks = compute_uniform_ld_blocks(m, 50, &geno.positions, &geno.chromosomes);
    let lo = geno.positions[0];
    let genes = simulate_gene_annotations(
        s.num_genes,
        "22",
        lo,
        lo + m as u64 * 5000,
        s.cis_window,
        s.seed,
    );
    simulate(
        GenotypeSource::Given { geno, blocks },
        &SimParams {
            causal: CausalParams {
                num_causal_blocks: 0,
                ..Default::default()
            },
            h2: 0.0,
            pve_ancestry: 0.0,
            pve_confounders: s.pve_confounders,
            num_confounders: s.num_confounders,
            num_hidden_factors: s.num_hidden_factors,
            mediation: Some(MediationParams {
                genes: Some(genes),
                cis_window: s.cis_window,
                num_eqtl_per_gene: 3,
                num_mediator_genes: s.num_mediators,
                num_observed_mediators: Some(s.num_observed),
                num_collider_genes: s.num_colliders,
                collider_confounder_correlation: s.collider_rho,
                h2_eqtl: s.h2_eqtl,
                pve_confounders_expression: s.pve_conf_expression,
                h2_mediated: s.h2_mediated,
                ..Default::default()
            }),
            seed: s.seed,
            ..Default::default()
        },
    )
    .unwrap()
}

fn cor(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len() as f32;
    let (ma, mb) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut c, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        c += (x - ma) * (y - mb);
        va += (x - ma) * (x - ma);
        vb += (y - mb) * (y - mb);
    }
    if va < 1e-10 || vb < 1e-10 {
        0.0
    } else {
        c / (va.sqrt() * vb.sqrt())
    }
}

fn trait_f32(sim: &Simulation) -> Vec<f32> {
    sim.trait_values(0).iter().map(|&v| v as f32).collect()
}

#[test]
fn mediation_roundtrip() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let prefix = dir.path().join("geno");
    let prefix = prefix.to_str().unwrap();
    let (n, m) = (300, 200);
    write_plink(prefix, &make_test_genotypes(n, m, 42))?;
    let geno = read_genotypes(&GenotypeInputParams {
        bed_prefix: prefix.into(),
        chromosome: Some("22".into()),
        left_bound: None,
        right_bound: None,
        max_individuals: None,
        keep: None,
        remove: None,
        fill_missing_by_mean: true,
    })?;
    assert_eq!((geno.num_individuals(), geno.num_snps()), (n, m));

    let sim = simulate_mediation(
        geno,
        &Scenario {
            num_observed: 3,
            num_colliders: 2,
            ..Default::default()
        },
    );
    let med = sim.mediation.as_ref().unwrap();
    assert_eq!(med.effects.len(), 20);
    assert_eq!(med.effects.iter().filter(|e| e.is_mediator()).count(), 5);
    assert_eq!(med.effects.iter().filter(|e| e.is_collider()).count(), 2);
    let unobserved = med.effects.iter().filter(|e| !e.is_observed).count();
    assert_eq!(unobserved, 2);

    let out = dir.path().join("sim");
    let out = out.to_str().unwrap();
    write_pheno(&format!("{out}.pheno.tsv.gz"), &sim)?;
    write_mediation(out, &sim)?;
    let counts = write_sumstats(
        out,
        &sim,
        &SumstatOutputs {
            collider: Some(ColliderSelection {
                num_conditioned: 1,
                quantile: 0.5,
            }),
            num_discovery: Some(150),
            eqtl_pvalue_threshold: 0.05,
            seed: 7,
        },
    )?;
    assert!(counts.collider_selected.unwrap() >= n / 2);

    let pheno = read_id_table(&format!("{out}.pheno.tsv.gz"))?;
    assert_eq!((pheno.ids.len(), pheno.names.len()), (n, 1));
    let expr = read_id_table(&format!("{out}.expression.tsv.gz"))?;
    // the unobserved mediators' expression is not written
    assert_eq!((expr.ids.len(), expr.names.len()), (n, 20 - unobserved));
    let text = |name: &str| -> String {
        let path = format!("{out}.{name}");
        let mut text = String::new();
        std::io::Read::read_to_string(
            &mut flate2::read::MultiGzDecoder::new(std::fs::File::open(&path).unwrap()),
            &mut text,
        )
        .unwrap();
        text
    };
    let lines = |name: &str| text(name).lines().count();
    // traits named as in the phenotype table
    let sumstats = text("sumstats.bed.gz");
    let mut rows = sumstats.lines().map(|l| l.split('\t').nth(6).unwrap());
    assert_eq!(rows.next(), Some("trait"));
    assert!(rows.all(|t| t == &*pheno.names[0]));
    let num_eqtl: usize = med.effects.iter().map(|e| e.eqtl_snp_indices.len()).sum();
    assert_eq!(lines("mediation_truth.tsv.gz"), 1 + num_eqtl);
    assert_eq!(lines("genes.bed.gz"), 1 + 20);
    assert_eq!(lines("sumstats.bed.gz"), 1 + m);
    assert_eq!(lines("collider_biased.sumstats.bed.gz"), 1 + m);
    assert_eq!(
        lines("eqtl.discovery.sumstats.bed.gz"),
        lines("eqtl.replication.sumstats.bed.gz")
    );
    assert!(lines("eqtl.discovery.sumstats.bed.gz") > 1);
    Ok(())
}

#[test]
fn null_gwas_is_calibrated() {
    // no eQTL signal and nothing mediated: the trait is noise
    let sim = simulate_mediation(
        make_test_genotypes(500, 100, 99),
        &Scenario {
            num_genes: 10,
            cis_window: 50_000,
            num_mediators: 3,
            num_observed: 3,
            h2_eqtl: 0.0,
            pve_conf_expression: 0.0,
            h2_mediated: 0.0,
            pve_confounders: 0.0,
            num_confounders: 0,
            seed: 199,
            ..Default::default()
        },
    );
    let y = sim.pheno.map(|v| v as f32);
    let stats = compute_block_sumstats(
        sim.geno.genotypes.as_view(),
        &y,
        &compute_yty_diagonal(&y),
        0,
    );
    let z: Vec<f32> = stats.iter().map(|r| r.z).collect();
    let mean = z.iter().sum::<f32>() / z.len() as f32;
    let var = z.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / z.len() as f32;
    eprintln!("null: mean z {mean:.4}, var z {var:.4}");
    assert!(mean.abs() < 0.3, "mean z {mean}");
    assert!((var - 1.0).abs() < 0.5, "var z {var}");
}

#[test]
fn colliders_correlate_with_the_trait() {
    // shared confounders make collider expression track the trait, though
    // collider genes have no effect on it
    let sim = simulate_mediation(
        make_test_genotypes(500, 200, 77),
        &Scenario {
            num_genes: 15,
            num_mediators: 3,
            num_observed: 3,
            num_colliders: 5,
            collider_rho: 0.9,
            pve_conf_expression: 0.3,
            pve_confounders: 0.3,
            num_confounders: 10,
            num_hidden_factors: 5,
            seed: 177,
            ..Default::default()
        },
    );
    let med = sim.mediation.as_ref().unwrap();
    let y = trait_f32(&sim);
    let (mut collider, mut null) = (Vec::new(), Vec::new());
    for eff in &med.effects {
        let r = cor(med.expression[eff.gene_idx].as_slice(), &y).abs();
        match eff.role {
            GeneRole::Collider => collider.push(r),
            GeneRole::Null => null.push(r),
            GeneRole::Mediator => {}
        }
    }
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    eprintln!(
        "|cor(M, y)|: collider {:.3}, null {:.3}",
        mean(&collider),
        mean(&null)
    );
    assert_eq!(collider.len(), 5);
    assert!(mean(&collider) > mean(&null));
}

#[test]
fn discovery_overstates_selected_eqtls() {
    let n = 600;
    let sim = simulate_mediation(
        make_test_genotypes(n, 200, 55),
        &Scenario {
            num_genes: 10,
            h2_eqtl: 0.4,
            seed: 155,
            ..Default::default()
        },
    );
    let med = sim.mediation.as_ref().unwrap();
    let g = &sim.geno;
    let (disc, rep) = split_discovery_replication(n, 300, 500);
    assert_eq!((disc.len(), rep.len()), (300, 300));
    let stats = |cis: &[usize], gi: usize, rows: &[usize]| {
        let x = DMatrix::from_fn(rows.len(), cis.len(), |i, j| g.genotypes[(rows[i], cis[j])]);
        let e = DMatrix::from_fn(rows.len(), 1, |i, _| med.expression[gi][rows[i]]);
        compute_block_sumstats(x.as_view(), &e, &compute_yty_diagonal(&e), 0)
    };
    let (mut d_sel, mut r_sel) = (Vec::new(), Vec::new());
    for eff in med
        .effects
        .iter()
        .filter(|e| !e.eqtl_snp_indices.is_empty())
    {
        let cis = med
            .genes
            .cis_snp_indices(eff.gene_idx, &g.positions, &g.chromosomes);
        if cis.is_empty() {
            continue;
        }
        let (d, r) = (
            stats(&cis, eff.gene_idx, &disc),
            stats(&cis, eff.gene_idx, &rep),
        );
        for (dr, rr) in d.iter().zip(&r) {
            if dr.pvalue < 0.05 {
                d_sel.push(dr.z.abs());
                r_sel.push(rr.z.abs());
            }
        }
    }
    assert!(!d_sel.is_empty(), "no eQTL selected in discovery");
    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
    eprintln!(
        "winner's curse: discovery |z| {:.3}, replication |z| {:.3} ({} selected)",
        mean(&d_sel),
        mean(&r_sel),
        d_sel.len()
    );
    assert!(mean(&d_sel) >= mean(&r_sel));
}

#[test]
fn collider_selection_opens_a_path() {
    // genetically predicted collider expression is unrelated to the trait in
    // everyone, and related to it among those selected on that expression
    let n = 1000;
    let sim = simulate_mediation(
        make_test_genotypes(n, 200, 77),
        &Scenario {
            num_mediators: 3,
            num_observed: 3,
            num_colliders: 5,
            collider_rho: 0.9,
            pve_conf_expression: 0.3,
            pve_confounders: 0.3,
            num_confounders: 10,
            num_hidden_factors: 5,
            seed: 177,
            ..Default::default()
        },
    );
    let med = sim.mediation.as_ref().unwrap();
    let y = trait_f32(&sim);
    let gene = med.effects.iter().find(|e| e.is_collider()).unwrap();
    let liability = standardize_dvector(&med.expression[gene.gene_idx]);
    let mut sorted: Vec<f32> = liability.iter().copied().collect();
    sorted.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b));
    let selected: Vec<usize> = (0..n).filter(|&i| liability[i] >= sorted[n / 2]).collect();

    let mut xalpha = DVector::<f32>::zeros(n);
    for (&j, &a) in gene.eqtl_snp_indices.iter().zip(&gene.alpha) {
        xalpha += sim.geno.genotypes.column(j) * a;
    }
    let full = cor(xalpha.as_slice(), &y).abs();
    let pick = |v: &[f32]| selected.iter().map(|&i| v[i]).collect::<Vec<f32>>();
    let sel = cor(&pick(xalpha.as_slice()), &pick(&y)).abs();
    eprintln!("cor(Xα, y): everyone {full:.4}, selected {sel:.4}");
    assert!(sel > full);
}
