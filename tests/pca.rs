//! `fqtl pca`: covariate tables of ancestry or expression PCs, read back by
//! the fits' `--covar`.

use fqtl_rs::io::genotype::GenotypeMatrix;
use fqtl_rs::io::parquet::read_table;
use fqtl_rs::io::plink::write_plink;
use fqtl_rs::io::text::open_buf_reader;
use nalgebra::DMatrix;
use std::io::Read;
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

/// A file's text, gunzipped if it ends in `.gz`.
fn text(path: &str) -> String {
    let mut s = String::new();
    open_buf_reader(path)
        .and_then(|mut r| Ok(r.read_to_string(&mut s)?))
        .unwrap_or_else(|e| panic!("{path}: {e}"));
    s
}

struct Dir(tempfile::TempDir);

impl Dir {
    fn new() -> Self {
        Dir(tempfile::tempdir().unwrap())
    }
    fn p(&self, f: &str) -> String {
        self.0.path().join(f).to_str().unwrap().to_owned()
    }
}

#[test]
fn ancestry_pcs_as_covariates_equal_fit_nattos_pc_bed() {
    let d = Dir::new();
    let p = |f: &str| d.p(f);
    ok(&[
        "sim",
        "-o",
        &p("sim"),
        "--num-individuals",
        "200",
        "--num-snps",
        "20",
        "--block-snps",
        "10",
        "--num-causal-blocks",
        "2",
        "--num-background-snps",
        "100",
        "--seed",
        "5",
    ]);
    ok(&[
        "pca",
        "--bed-prefix",
        &p("sim.bg"),
        "--num-pcs",
        "3",
        "-o",
        &p("anc"),
    ]);
    let header = text(&p("anc.pcs.tsv.gz"));
    assert!(header.starts_with("iid\tPC1\tPC2\tPC3\n"), "{header}");

    let (bed, pheno) = (p("sim"), p("sim.pheno.tsv.gz"));
    let fit = |out: &str, extra: &[&str]| {
        let mut args = vec![
            "fit-natto",
            "--bed-prefix",
            &bed,
            "--pheno",
            &pheno,
            "--estimator",
            "hajek",
            "-o",
            out,
        ];
        args.extend_from_slice(extra);
        ok(&args);
    };
    let covar = p("sim.covar.tsv.gz");
    fit(
        &p("bed"),
        &[
            "--covar",
            &covar,
            "--pc-bed",
            &p("sim.bg"),
            "--num-pcs",
            "3",
        ],
    );
    let both = format!("{covar},{}", p("anc.pcs.tsv.gz"));
    fit(&p("table"), &["--covar", &both]);
    fit(&p("none"), &["--covar", &covar]);
    let table =
        |out: &str, file: &str| format!("{:?}", read_table(&p(&format!("{out}.{file}"))).unwrap());
    for file in [
        "results.parquet",
        "credible_sets.parquet",
        "history.parquet",
    ] {
        assert_eq!(table("bed", file), table("table", file), "{file}");
    }
    // the PCs are in use
    assert_ne!(
        table("none", "history.parquet"),
        table("bed", "history.parquet")
    );
}

/// Random 0/1/2 genotypes of `n` individuals on `chromosomes`.
fn genotypes(n: usize, chromosomes: &[(&str, usize)], seed: u64) -> GenotypeMatrix {
    let m: usize = chromosomes.iter().map(|c| c.1).sum();
    let mut state = seed;
    let genotypes = DMatrix::from_fn(n, m, |_, _| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % 3) as f32
    });
    let chr: Vec<Box<str>> = chromosomes
        .iter()
        .flat_map(|&(c, k)| std::iter::repeat_n(Box::from(c), k))
        .collect();
    GenotypeMatrix {
        genotypes,
        individual_ids: (0..n).map(|i| format!("i{i}").into()).collect(),
        snp_ids: (0..m).map(|j| format!("s{j}").into()).collect(),
        chromosomes: chr,
        positions: (1..=m as u64).map(|j| j * 1000).collect(),
        allele1: vec!["A".into(); m],
        allele2: vec!["G".into(); m],
    }
}

#[test]
fn loco_pcs_leave_each_chromosome_out() {
    let d = Dir::new();
    let p = |f: &str| d.p(f);
    let both = genotypes(60, &[("1", 30), ("2", 40)], 1);
    write_plink(&p("both"), &both).unwrap();
    // chromosome 2 alone: the variants left when chromosome 1 is out
    let two = GenotypeMatrix {
        genotypes: both.genotypes.columns(30, 40).into_owned(),
        snp_ids: both.snp_ids[30..].to_vec(),
        chromosomes: both.chromosomes[30..].to_vec(),
        positions: both.positions[30..].to_vec(),
        allele1: both.allele1[30..].to_vec(),
        allele2: both.allele2[30..].to_vec(),
        ..both.clone()
    };
    write_plink(&p("two"), &two).unwrap();

    ok(&[
        "pca",
        "--bed-prefix",
        &p("both"),
        "--loco",
        "--num-pcs",
        "4",
        "-o",
        &p("loco"),
    ]);
    ok(&[
        "pca",
        "--bed-prefix",
        &p("two"),
        "--num-pcs",
        "4",
        "-o",
        &p("only2"),
    ]);
    assert_eq!(
        text(&p("loco.loco-1.pcs.tsv.gz")),
        text(&p("only2.pcs.tsv.gz"))
    );
    assert!(std::path::Path::new(&p("loco.loco-2.pcs.tsv.gz")).exists());

    let one = fqtl(&["pca", "--bed-prefix", &p("two"), "--loco", "-o", &p("x")]);
    assert!(!one.status.success(), "--loco on one chromosome");
}

#[test]
fn expression_pcs_have_one_row_per_individual_in_the_tables_order() {
    let d = Dir::new();
    let p = |f: &str| d.p(f);
    let mut table = String::from("id\tg1\tg2\tg3\tg4\n");
    for i in 0..20 {
        let v = |k: usize| ((i * (k + 3)) % 11) as f64 + 0.5 * k as f64;
        let g4 = if i == 7 {
            "NA".into()
        } else {
            v(4).to_string()
        };
        table.push_str(&format!("z{i}\t{}\t{}\t{}\t{g4}\n", v(1), v(2), v(3)));
    }
    std::fs::write(p("expr.tsv"), table).unwrap();
    ok(&[
        "pca",
        "--pheno",
        &p("expr.tsv"),
        "--num-pcs",
        "2",
        "-o",
        &p("e"),
    ]);
    let got = text(&p("e.pcs.tsv.gz"));
    let ids: Vec<&str> = got
        .lines()
        .skip(1)
        .map(|l| l.split('\t').next().unwrap())
        .collect();
    let want: Vec<String> = (0..20).map(|i| format!("z{i}")).collect();
    assert_eq!(ids, want);
    assert!(got.lines().skip(1).all(|l| l.split('\t').count() == 3));
}

/// Expression PCs with `--loco` are those of the table without the genes of
/// the chromosome left out, so no gene tested there enters them; a trait with
/// no gene record is in no set.
#[test]
fn loco_expression_pcs_leave_each_chromosomes_genes_out() {
    let d = Dir::new();
    let p = |f: &str| d.p(f);
    // genes 0..6 on chromosome 1, 6..14 on chromosome 2, and one unknown
    let names: Vec<String> = (0..14).map(|g| format!("GENE{g}")).collect();
    let value = |i: usize, g: usize| (((i + 1) * (2 * g + 3) * (i + g + 5)) % 17) as f64;
    let table = |genes: &[usize], unknown: bool| {
        let mut t = String::from("id");
        for &g in genes {
            t.push_str(&format!("\t{}", names[g]));
        }
        if unknown {
            t.push_str("\tUNKNOWN");
        }
        t.push('\n');
        for i in 0..30 {
            t.push_str(&format!("z{i}"));
            for &g in genes {
                t.push_str(&format!("\t{}", value(i, g)));
            }
            if unknown {
                t.push_str(&format!("\t{}", 100 * (i % 3)));
            }
            t.push('\n');
        }
        t
    };
    // the two chromosomes' genes interleaved in the table and the annotation
    let order = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11, 12, 13];
    std::fs::write(p("expr.tsv"), table(&order, true)).unwrap();
    let (one, two): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&g| g < 6);
    std::fs::write(p("one.tsv"), table(&one, false)).unwrap();
    std::fs::write(p("two.tsv"), table(&two, false)).unwrap();
    let bed: String = order
        .iter()
        .rev()
        .map(|&g| {
            let chr = if g < 6 { "chr1" } else { "chr2" };
            let at = 1000 * (g + 1);
            format!("{chr}\t{at}\t{}\t{}\t{}\t+\n", at + 50, names[g], names[g])
        })
        .collect();
    std::fs::write(p("genes.bed"), bed).unwrap();

    let pcs = |pheno: &str, out: &str, extra: &[&str]| {
        let (pheno, out) = (p(pheno), p(out));
        let mut args = vec!["pca", "--pheno", &pheno, "--num-pcs", "3", "-o", &out];
        args.extend_from_slice(extra);
        ok(&args);
    };
    pcs("expr.tsv", "loco", &["--loco", "--genes", &p("genes.bed")]);
    pcs("one.tsv", "one", &[]);
    pcs("two.tsv", "two", &[]);
    assert_eq!(
        text(&p("loco.loco-1.pcs.tsv.gz")),
        text(&p("two.pcs.tsv.gz"))
    );
    assert_eq!(
        text(&p("loco.loco-2.pcs.tsv.gz")),
        text(&p("one.pcs.tsv.gz"))
    );
    assert_ne!(text(&p("one.pcs.tsv.gz")), text(&p("two.pcs.tsv.gz")));

    let expr = p("expr.tsv");
    let bare = fqtl(&["pca", "--pheno", &expr, "--loco", "-o", &p("x")]);
    let err = String::from_utf8_lossy(&bare.stderr).into_owned();
    assert!(!bare.status.success() && err.contains("--genes"), "{err}");
}

/// PCs come from the variants that are not fitted: fitted ones are known by
/// where they are, whatever their names.
#[test]
fn pc_bed_leaves_out_the_fitted_variants_by_position() {
    // genotypes of `n` individuals at (chromosome, position, name)
    let geno = |variants: &[(&str, u64, &str)]| GenotypeMatrix {
        genotypes: DMatrix::from_fn(30, variants.len(), |i, j| {
            // the same genotypes at the same place, whatever the name
            let (chr, pos, _) = variants[j];
            let k = chr.parse::<usize>().unwrap() * 31 + pos as usize;
            ((i * k + i * i) % 7 % 3) as f32
        }),
        individual_ids: (0..30).map(|i| format!("id{i}").into()).collect(),
        snp_ids: variants.iter().map(|v| v.2.into()).collect(),
        chromosomes: variants.iter().map(|v| v.0.into()).collect(),
        positions: variants.iter().map(|v| v.1).collect(),
        allele1: vec!["A".into(); variants.len()],
        allele2: vec!["G".into(); variants.len()],
    };
    let fitted = geno(&[("1", 10, "rs1"), ("1", 20, "rs2"), ("1", 30, ".")]);
    let others = [
        ("1", 95, "."),
        ("2", 10, "rs1"),
        ("2", 20, "rs2"),
        ("2", 35, "."),
        ("3", 45, "."),
        ("3", 55, "x"),
    ];
    let want = fqtl_rs::natto::compute_ancestry_pcs(&geno(&others), &fitted, 2).unwrap();
    // the fitted ones too, under other names
    let mut all = vec![("1", 10, "1:10:A:G"), ("1", 20, "1:20:A:G"), ("1", 30, "x")];
    all.extend(others);
    let got = fqtl_rs::natto::compute_ancestry_pcs(&geno(&all), &fitted, 2).unwrap();
    assert_eq!(got, want);
    // and under their own names, at places of another assembly
    all[0] = ("1", 1010, "rs1");
    all[1] = ("1", 1020, "rs2");
    let got = fqtl_rs::natto::compute_ancestry_pcs(&geno(&all), &fitted, 2).unwrap();
    assert_eq!(got, want);
}
