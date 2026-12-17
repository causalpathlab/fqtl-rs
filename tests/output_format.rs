//! Every fine-mapping command writes the same results and credible-set
//! format: NATTO and SuSiE on one simulated dataset.

use fqtl_rs::io::parquet::ColumnData::{OptI32, Str, I32, I64};
use fqtl_rs::io::parquet::{read_table, ColumnData, Table};
use std::process::Command;

fn run(args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_fqtl"))
        .args(args)
        .output()
        .expect("run fqtl");
    assert!(
        out.status.success(),
        "fqtl {args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A parquet table's column names, joined by tabs.
fn header(table: &Table) -> String {
    let names: Vec<&str> = table.iter().map(|(n, _)| n.as_ref()).collect();
    names.join("\t")
}

/// The column `name` of `table`.
fn column<'a>(table: &'a Table, name: &str) -> &'a ColumnData {
    &table.iter().find(|(n, _)| n.as_ref() == name).unwrap().1
}

const SHARED: &str =
    "chr\tpos\tsnp_id\ttrait\tblock\tpip\tcs\tposterior_mean\tposterior_se\tz_marginal";

#[test]
fn natto_and_susie_share_the_output_format() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    run(&[
        "sim",
        "-o",
        &p("sim"),
        "--num-individuals",
        "600",
        "--seed",
        "3",
    ]);
    let (bed, pheno, covar) = (p("sim"), p("sim.pheno.tsv.gz"), p("sim.covar.tsv.gz"));
    let fit = |cmd: &[&str], out: &str| {
        let out = p(out);
        let mut args = cmd.to_vec();
        args.extend([
            "--bed-prefix",
            &bed,
            "--pheno",
            &pheno,
            "--covar",
            &covar,
            "-o",
            &out,
        ]);
        run(&args)
    };
    fit(&["fit-natto"], "natto");
    fit(&["fit-mtnatto"], "mtnatto");
    fit(&["fit-susie", "--chromosome", "1"], "susie");
    fit(&["fit-mtsusie", "--chromosome", "1"], "mtsusie");

    let natto = read_table(&p("natto.results.parquet")).unwrap();
    let mtnatto = read_table(&p("mtnatto.results.parquet")).unwrap();
    let susie = read_table(&p("susie.results.parquet")).unwrap();
    let mtsusie = read_table(&p("mtsusie.results.parquet")).unwrap();
    assert_eq!(header(&susie), SHARED);
    assert_eq!(header(&natto), format!("{SHARED}\ttheta\ttheta_se"));
    assert_eq!(
        header(&mtnatto),
        format!("{SHARED}\ttheta\ttheta_se\tpip_any")
    );
    assert_eq!(header(&mtsusie), format!("{SHARED}\tpip_any"));
    // every cs is null or an effect's number, and each variant in a set is
    // in the set file
    for (results, out) in [
        (&natto, "natto"),
        (&mtnatto, "mtnatto"),
        (&susie, "susie"),
        (&mtsusie, "mtsusie"),
    ] {
        let sets = read_table(&p(&format!("{out}.credible_sets.parquet"))).unwrap();
        assert_eq!(header(&sets), "trait\tblock\tcs\tsnp_id\talpha\tcum_alpha");
        let (I32(set_block), I32(set_cs), Str(set_snp)) = (
            column(&sets, "block"),
            column(&sets, "cs"),
            column(&sets, "snp_id"),
        ) else {
            panic!("{out}: credible-set column types");
        };
        let members: Vec<(i32, i32, &str)> = (0..set_snp.len())
            .map(|i| (set_block[i], set_cs[i], &*set_snp[i]))
            .collect();
        let (I32(block), OptI32(cs), Str(snp), Str(chr), I64(pos)) = (
            column(results, "block"),
            column(results, "cs"),
            column(results, "snp_id"),
            column(results, "chr"),
            column(results, "pos"),
        ) else {
            panic!("{out}: results column types");
        };
        assert!(chr.iter().all(|c| &**c == "1"), "{out}: chr");
        assert!(pos.iter().all(|&p| p > 0), "{out}: pos is 1-based");
        let mut in_sets = 0;
        for i in 0..snp.len() {
            if let Some(cs) = cs[i] {
                assert!(cs >= 1, "{out}: cs {cs}");
                in_sets += 1;
                assert!(
                    members.contains(&(block[i], cs, &*snp[i])),
                    "{out}: {} in set {cs} of block {} is not in the set file",
                    snp[i],
                    block[i]
                );
            }
        }
        assert!(in_sets > 0, "{out}: no credible set");
    }

    // every command writes {out}.parameters.json: command, version, and its
    // arguments keyed by flag name, defaults included
    for (out, command) in [
        ("sim", "sim"),
        ("natto", "fit-natto"),
        ("mtnatto", "fit-mtnatto"),
        ("susie", "fit-susie"),
        ("mtsusie", "fit-mtsusie"),
    ] {
        let text = std::fs::read_to_string(p(&format!("{out}.parameters.json"))).unwrap();
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(json["command"], command, "{out}");
        assert_eq!(json["version"], env!("CARGO_PKG_VERSION"), "{out}");
        assert_eq!(json["args"]["output"], p(out), "{out}");
        assert!(json["args"]["seed"].is_u64(), "{out}: {text}");
    }
    let susie = std::fs::read_to_string(p("susie.parameters.json")).unwrap();
    let susie: serde_json::Value = serde_json::from_str(&susie).unwrap();
    assert_eq!(susie["args"]["chromosome"], "1");
    assert_eq!(susie["args"]["bed-prefix"], bed);
    assert!(susie["args"]["num-components"].is_u64());
    assert!(
        susie["num_blocks"].is_u64(),
        "the run's own summary is kept"
    );
}

/// The LD imputation settings go by `impute-*` in a fit, on the command line
/// and in the parameters file, and by their own names in `impute`.
#[test]
fn a_fits_imputation_flags_have_a_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    run(&[
        "sim",
        "-o",
        &p("sim"),
        "--num-snps",
        "40",
        "--num-individuals",
        "100",
    ]);
    let (bed, pheno, out) = (p("sim"), p("sim.pheno.tsv.gz"), p("fit"));
    let fit = [
        "fit-susie",
        "--bed-prefix",
        &bed,
        "--pheno",
        &pheno,
        "--chromosome",
        "1",
    ];
    run(&[&fit[..], &["--impute-min-r2", "0.7", "-o", &out]].concat());
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(p("fit.parameters.json")).unwrap()).unwrap();
    assert_eq!(json["args"]["impute-min-r2"], 0.7);
    assert!(json["args"].get("min-r2").is_none() && json["args"]["impute-ridge"].is_number());
    run(&[
        "impute",
        "--bed-prefix",
        &bed,
        "--chromosome",
        "1",
        "--min-r2",
        "0.7",
        "-o",
        &p("i"),
    ]);
}
