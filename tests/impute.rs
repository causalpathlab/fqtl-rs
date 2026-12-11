//! `fqtl impute` and the fits' `--impute-missing ld`: missing calls filled
//! from LD.

use fqtl_rs::io::genotype::{GenotypeMatrix, GenotypeReader};
use fqtl_rs::io::parquet::read_table;
use fqtl_rs::io::plink::{write_plink, BedReader};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::process::{Command, Output};

fn fqtl(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fqtl"))
        .args(args)
        .output()
        .expect("run fqtl")
}

fn ok(args: &[&str]) {
    let out = fqtl(args);
    assert!(
        out.status.success(),
        "fqtl {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Genotypes in strong LD (each haplotype copied from one of 6 founders),
/// and the same with about 5% of calls hidden.
fn genotypes(n: usize, p: usize) -> (DMatrix<f32>, DMatrix<f32>) {
    let mut rng = StdRng::seed_from_u64(11);
    let founders: Vec<Vec<f32>> = (0..6)
        .map(|_| (0..p).map(|_| f32::from(rng.random_bool(0.4))).collect())
        .collect();
    let mut truth = DMatrix::zeros(n, p);
    for i in 0..n {
        for _ in 0..2 {
            let f = &founders[rng.random_range(0..founders.len())];
            for j in 0..p {
                truth[(i, j)] += f[j];
            }
        }
    }
    let hidden = truth.map(|v| if rng.random_bool(0.05) { f32::NAN } else { v });
    (truth, hidden)
}

fn matrix(g: DMatrix<f32>) -> GenotypeMatrix {
    let (n, p) = g.shape();
    GenotypeMatrix {
        genotypes: g,
        individual_ids: (0..n).map(|i| format!("i{i}").into()).collect(),
        snp_ids: (0..p).map(|j| format!("rs{j}").into()).collect(),
        chromosomes: vec!["1".into(); p],
        positions: (1..=p as u64).map(|j| j * 1000).collect(),
        allele1: vec!["A".into(); p],
        allele2: vec!["G".into(); p],
    }
}

fn read_bed(prefix: &str) -> DMatrix<f32> {
    let mut reader = BedReader::new(prefix).unwrap();
    reader.fill_missing_by_mean(false);
    reader.read(None, None).unwrap().genotypes
}

#[test]
fn impute_fills_hidden_calls_from_ld_and_a_fit_imputes_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    let (n, m) = (300, 40);
    let (truth, hidden) = genotypes(n, m);
    let (hidden_bed, imputed_bed, blocks, pheno) =
        (p("hidden"), p("imputed"), p("blocks.bed"), p("pheno.tsv"));
    write_plink(&hidden_bed, &matrix(hidden.clone())).unwrap();
    std::fs::write(&blocks, "1\t0\t20500\n1\t20500\t50000\n").unwrap();
    let ld = ["--chromosome", "1", "--ld-blocks", &blocks];

    let mut args = vec!["impute", "--bed-prefix", &hidden_bed, "-o", &imputed_bed];
    args.extend_from_slice(&ld);
    ok(&args);
    let imputed = read_bed(&imputed_bed);
    let (mut filled, mut right, mut left) = (0, 0, 0);
    for (k, (&h, &v)) in hidden.iter().zip(imputed.iter()).enumerate() {
        if !h.is_nan() {
            assert_eq!(h, v, "an observed call changed");
        } else if v.is_nan() {
            left += 1;
        } else {
            filled += 1;
            right += usize::from(v == truth[k]);
        }
    }
    assert!(filled > 3 * left, "{filled} filled, {left} left");
    assert!(right as f64 > 0.95 * filled as f64, "{right} of {filled}");

    // a fit imputing from LD fits the imputed calls
    let y: String = (0..n)
        .map(|i| {
            let noise = ((i * 7919) % 101) as f32 / 101.0 - 0.5;
            format!("i{i}\t{}\n", truth[(i, 5)] + noise)
        })
        .collect();
    std::fs::write(&pheno, format!("iid\ty\n{y}")).unwrap();
    let fit = |command: &str, bed: &str, out: &str, extra: &[&str]| {
        let mut args = vec![command, "--bed-prefix", bed, "--pheno", &pheno, "-o", out];
        args.extend_from_slice(&ld);
        args.extend_from_slice(extra);
        ok(&args);
    };
    let table =
        |out: &str, table: &str| format!("{:?}", read_table(&format!("{out}.{table}")).unwrap());
    let ld_mode = ["--impute-missing", "ld"];
    fit("fit-susie", &hidden_bed, &p("susie_ld"), &ld_mode);
    fit("fit-susie", &imputed_bed, &p("susie_imputed"), &[]);
    for t in ["results.parquet", "credible_sets.parquet"] {
        assert_eq!(
            table(&p("susie_ld"), t),
            table(&p("susie_imputed"), t),
            "{t}"
        );
    }
    let hajek = ["--estimator", "hajek"];
    fit(
        "fit-natto",
        &hidden_bed,
        &p("natto_ld"),
        &[&hajek[..], &ld_mode].concat(),
    );
    fit("fit-natto", &imputed_bed, &p("natto_imputed"), &hajek);
    let results = "results.parquet";
    assert_eq!(
        table(&p("natto_ld"), results),
        table(&p("natto_imputed"), results)
    );
    // and the filled calls matter: left missing, the fit differs
    fit("fit-susie", &hidden_bed, &p("susie_none"), &[]);
    assert_ne!(
        table(&p("susie_none"), results),
        table(&p("susie_ld"), results)
    );
}
