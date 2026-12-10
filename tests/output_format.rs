//! Every fine-mapping command writes the same results and credible-set
//! format: NATTO and SuSiE on one simulated dataset.

use fqtl_rs::io::parquet::{read_table, ColumnData};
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

/// A parquet table as tab-separated lines: its column names, then its rows.
fn lines(path: &str) -> Vec<String> {
    let table = read_table(path).unwrap();
    let cell = |data: &ColumnData, i: usize| match data {
        ColumnData::Str(d) => d[i].to_string(),
        ColumnData::F32(d) => d[i].to_string(),
        ColumnData::I32(d) => d[i].to_string(),
        ColumnData::I64(d) => d[i].to_string(),
    };
    let rows = table.first().map_or(0, |(_, d)| d.as_column().len());
    let header = table.iter().map(|(n, _)| n.to_string()).collect::<Vec<_>>();
    std::iter::once(header.join("\t"))
        .chain((0..rows).map(|i| {
            let row: Vec<String> = table.iter().map(|(_, d)| cell(d, i)).collect();
            row.join("\t")
        }))
        .collect()
}

const SHARED: &str =
    "chr\tstart\tend\tsnp_id\ttrait\tblock\tpip\tcs\tposterior_mean\tposterior_se\tz_marginal";

#[test]
fn natto_and_susie_share_the_output_format() {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    run(&[
        "sim-natto",
        "-o",
        &p("sim"),
        "--num-individuals",
        "600",
        "--seed",
        "3",
    ]);
    let (bed, pheno, covar) = (p("sim"), p("sim.pheno.tsv"), p("sim.covar.tsv"));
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
    fit(&["fit-susie", "--chromosome", "1"], "susie");

    let natto = lines(&p("natto.results.parquet"));
    let susie = lines(&p("susie.results.parquet"));
    assert_eq!(susie[0], SHARED);
    assert_eq!(natto[0], format!("{SHARED}\ttheta\ttheta_se"));
    // every cs is `.` or `L<n>`, and each labelled variant is in the set file
    for (rows, out) in [(&natto, "natto"), (&susie, "susie")] {
        let sets = lines(&p(&format!("{out}.credible_sets.parquet")));
        assert_eq!(sets[0], "trait\tblock\tcs\tsnp_id\talpha\tcum_alpha");
        // (block, cs, snp_id) of every member
        let members: Vec<(String, String, String)> = sets[1..]
            .iter()
            .map(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                (f[1].to_owned(), f[2].to_owned(), f[3].to_owned())
            })
            .collect();
        let mut labelled = 0;
        for row in &rows[1..] {
            let f: Vec<&str> = row.split('\t').collect();
            let (block, cs) = (f[5], f[7]);
            assert!(
                cs == "." || (cs.starts_with('L') && cs[1..].parse::<usize>().is_ok()),
                "{out}: cs '{cs}'"
            );
            if cs != "." {
                labelled += 1;
                let key = (block.to_owned(), cs.to_owned(), f[3].to_owned());
                assert!(members.contains(&key), "{out}: {row}");
            }
        }
        assert!(labelled > 0, "{out}: no credible set");
    }

    // every command writes {out}.parameters.json: command, version, and its
    // arguments keyed by flag name, defaults included
    for (out, command) in [
        ("sim", "sim-natto"),
        ("natto", "fit-natto"),
        ("susie", "fit-susie"),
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
