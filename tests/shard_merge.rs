//! `--shard I/N` and `fqtl merge`: a run split into shards and merged gives
//! the outputs of the whole run, for every fine-mapping command.

use fqtl_rs::io::parquet::read_table;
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

/// The error of a run that must fail.
fn fails(args: &[&str]) -> String {
    let out = fqtl(args);
    assert!(!out.status.success(), "fqtl {args:?} should fail");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// The number of row groups (one per block) of a parquet table.
fn row_groups(path: &str) -> usize {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    SerializedFileReader::new(std::fs::File::open(path).unwrap())
        .unwrap()
        .num_row_groups()
}

fn json(path: &str) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Simulated genotypes (4 LD blocks of 20 variants), two phenotypes and
/// summary statistics of three traits.
struct Data {
    dir: tempfile::TempDir,
}

impl Data {
    fn new() -> Self {
        let data = Data {
            dir: tempfile::tempdir().unwrap(),
        };
        let p = |f: &str| data.p(f);
        ok(&[
            "sim-natto",
            "-o",
            &p("sim"),
            "--num-individuals",
            "600",
            "--num-snps",
            "80",
            "--block-size",
            "20",
            "--seed",
            "3",
        ]);
        // one LD block per 20 variants, as simulated
        let bim = std::fs::read_to_string(p("sim.bim")).unwrap();
        let pos: Vec<u64> = bim
            .lines()
            .map(|l| l.split_whitespace().nth(3).unwrap().parse().unwrap())
            .collect();
        let blocks: String = pos
            .chunks(20)
            .map(|c| format!("1\t{}\t{}\n", c[0] - 1, c[c.len() - 1]))
            .collect();
        std::fs::write(p("blocks.bed"), blocks).unwrap();
        // a second, null phenotype: the first, individuals reversed
        let pheno = std::fs::read_to_string(p("sim.pheno.tsv")).unwrap();
        let rows: Vec<&str> = pheno.lines().collect();
        let values: Vec<&str> = rows[1..]
            .iter()
            .map(|r| r.split('\t').nth(1).unwrap())
            .collect();
        let mut two = format!("{}\ty2\n", rows[0]);
        for (r, v) in rows[1..].iter().zip(values.iter().rev()) {
            two.push_str(&format!("{r}\t{v}\n"));
        }
        std::fs::write(p("pheno2.tsv"), two).unwrap();
        ok(&[
            "sim-sumstat",
            "--bed-prefix",
            &p("sim"),
            "--chromosome",
            "1",
            "--num-traits",
            "3",
            "--num-causal-blocks",
            "2",
            "--ld-block-file",
            &p("blocks.bed"),
            "--seed",
            "4",
            "-o",
            &p("ss"),
        ]);
        data
    }

    fn p(&self, f: &str) -> String {
        self.dir.path().join(f).to_str().unwrap().to_owned()
    }

    /// `command`'s arguments on this data, but for `-o`.
    fn args(&self, command: &[&str]) -> Vec<String> {
        let mut args: Vec<String> = command.iter().map(|&a| a.to_owned()).collect();
        let shared = [
            "--bed-prefix",
            &self.p("sim"),
            "--ld-blocks",
            &self.p("blocks.bed"),
        ];
        args.extend(shared.iter().map(|&a| a.to_owned()));
        args.extend(["--jobs".into(), "1".into()]);
        match command[0] {
            "fit-susie-rss" => {
                args.extend(["--chromosome", "1", "--sumstat"].map(String::from));
                args.push(self.p("ss.sumstats.bed.gz"));
            }
            _ => {
                if command[0] == "fit-susie" {
                    args.extend(["--chromosome".into(), "1".into()]);
                }
                args.extend(["--pheno".into(), self.p("pheno2.tsv")]);
                args.extend(["--covar".into(), self.p("sim.covar.tsv")]);
            }
        }
        args
    }

    fn run(&self, command: &[&str], extra: &[&str]) {
        let mut args = self.args(command);
        args.extend(extra.iter().map(|&a| a.to_owned()));
        ok(&args.iter().map(String::as_str).collect::<Vec<_>>());
    }
}

const NUM_SHARDS: usize = 3;

#[test]
fn every_fit_command_sharded_and_merged_equals_the_whole_run() {
    let data = Data::new();
    let p = |f: &str| data.p(f);
    let commands: [(&str, &[&str]); 5] = [
        ("natto", &["fit-natto"]),
        ("susie", &["fit-susie"]),
        ("ibss", &["fit-susie-rss"]),
        (
            "mcmc",
            &[
                "fit-susie-rss",
                "--algorithm",
                "mcmc",
                "--num-mcmc-samples",
                "50",
                "--warmup",
                "20",
            ],
        ),
        ("prs", &["fit-susie-rss", "--prs"]),
    ];
    for (name, command) in commands {
        let whole = p(&format!("{name}.whole"));
        data.run(command, &["-o", &whole]);
        let out = p(&format!("{name}.sharded"));
        let mut shards = Vec::new();
        for i in 1..=NUM_SHARDS {
            let shard = format!("{i}/{NUM_SHARDS}");
            data.run(command, &["-o", &out, "--shard", &shard]);
            shards.push(format!("{out}.shard-{i}-of-{NUM_SHARDS}"));
        }
        let merged = p(&format!("{name}.merged"));
        let mut merge = vec!["merge", "-o", &merged];
        merge.extend(shards.iter().rev().map(String::as_str));
        ok(&merge);

        let mut files = vec!["results.parquet", "credible_sets.parquet"];
        if name == "natto" {
            files.push("history.parquet");
        }
        for file in files {
            // as printed: the NATTO history holds NaNs, which equal nothing
            let (a, b) = (
                format!("{:?}", read_table(&format!("{whole}.{file}")).unwrap()),
                format!("{:?}", read_table(&format!("{merged}.{file}")).unwrap()),
            );
            let groups = row_groups(&format!("{whole}.{file}"));
            // results cover every block; credible sets may be in one
            let min = if file == "results.parquet" { 2 } else { 1 };
            assert!(groups >= min, "{name}: {file} has blocks");
            assert!(a == b, "{name}: merged {file} differs from the whole run's");
            assert_eq!(
                groups,
                row_groups(&format!("{merged}.{file}")),
                "{name}: {file}: one row group per block"
            );
        }
        let mut params = json(&format!("{merged}.parameters.json"));
        assert_eq!(params["shards"], NUM_SHARDS);
        params.as_object_mut().unwrap().remove("shards");
        let mut want = json(&format!("{whole}.parameters.json"));
        want["args"]["output"] = merged.as_str().into();
        assert_eq!(params, want, "{name}: parameters");
    }
}

#[test]
fn merge_takes_one_whole_run_and_no_run_overwrites_another() {
    let data = Data::new();
    let p = |f: &str| data.p(f);
    let out = p("fit");
    let shard = |i: usize| format!("{out}.shard-{i}-of-2");
    data.run(&["fit-susie"], &["-o", &out, "--shard", "1/2"]);
    let err = fails(&["merge", "-o", &p("m1"), &shard(1)]);
    assert!(err.contains("missing shard 2/2"), "{err}");
    // a failed merge gives its prefix back
    assert!(!std::path::Path::new(&p("m1.parameters.json")).exists());

    // shard 2 of another run (another seed) is not one of these
    let other = p("other");
    data.run(
        &["fit-susie"],
        &["-o", &other, "--shard", "2/2", "--seed", "7"],
    );
    let err = fails(&[
        "merge",
        "-o",
        &p("m2"),
        &shard(1),
        &format!("{other}.shard-2-of-2"),
    ]);
    assert!(err.contains("run_key differs"), "{err}");
    assert!(err.contains("seed"), "{err}");

    // the same shard again
    let mut args = data.args(&["fit-susie"]);
    args.extend(["-o", &out, "--shard", "1/2"].map(String::from));
    let err = fails(&args.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(err.contains("never overwritten"), "{err}");
}

#[test]
fn cached_ld_bases_give_the_fits_of_computed_ones_and_shard_like_a_fit() {
    let data = Data::new();
    let p = |f: &str| data.p(f);
    let reference = [
        "--bed-prefix",
        &p("sim"),
        "--chromosome",
        "1",
        "--ld-blocks",
        &p("blocks.bed"),
        "--jobs",
        "1",
    ];
    let ld_svd = |out: &str, extra: &[&str]| {
        let mut args = vec!["ld-svd", "-o", out];
        args.extend_from_slice(&reference);
        args.extend_from_slice(extra);
        ok(&args);
    };
    ld_svd(&p("ld"), &[]);
    // sharded unevenly (3 shards, 4 blocks) and merged: the same file
    let mut shards = Vec::new();
    for i in 1..=3 {
        ld_svd(&p("lds"), &["--shard", &format!("{i}/3")]);
        shards.push(p(&format!("lds.shard-{i}-of-3")));
    }
    ok(&["merge", "-o", &p("ldm"), &shards[2], &shards[0], &shards[1]]);
    let file = |out: &str| std::fs::read(p(&format!("{out}.ld_svd.safetensors"))).unwrap();
    assert_eq!(file("ld"), file("ldm"));

    let cache = p("ld.ld_svd.safetensors");
    for (name, extra) in [("ibss", vec![]), ("prs", vec!["--prs"])] {
        let fit = |out: &str, cached: bool| {
            let mut args = extra.clone();
            args.extend(["-o", out]);
            if cached {
                args.extend(["--ld-svd", &cache]);
            }
            data.run(&["fit-susie-rss"], &args);
        };
        let (computed, cached) = (p(&format!("{name}.computed")), p(&format!("{name}.cached")));
        fit(&computed, false);
        fit(&cached, true);
        for table in ["results.parquet", "credible_sets.parquet"] {
            let read = |out: &str| format!("{:?}", read_table(&format!("{out}.{table}")).unwrap());
            assert_eq!(read(&computed), read(&cached), "{name}: {table}");
        }
    }
    // another rank than the cache's: refused
    let rank_out = p("rank");
    let mut args = vec!["fit-susie-rss", "-o", &rank_out];
    let rank_args = data.args(&["fit-susie-rss"]);
    args.extend(rank_args.iter().skip(1).map(String::as_str));
    args.extend(["--ld-svd", &cache, "--max-rank", "7"]);
    let err = fails(&args);
    assert!(err.contains("--max-rank"), "{err}");
}
