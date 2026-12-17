//! What a run makes of its inputs: it reads every variant of an LD block, and
//! z-scores only from a column named so. And what it refuses: nothing to fit,
//! a trait or an individual twice, and files it would overwrite.

use fqtl_rs::io::parquet::read_table;
use fqtl_rs::summary_stats::ld_block::{compute_uniform_ld_blocks, read_ld_blocks, LdBlock};
use fqtl_rs::summary_stats::reader::read_sumstat_zscores_with_n;
use fqtl_rs::summary_stats::writer::write_ld_blocks;
use std::collections::BTreeMap;

#[path = "common/cli.rs"]
mod cli;
use cli::{fails, ok};

struct Dir(tempfile::TempDir);

impl Dir {
    fn new() -> Self {
        Dir(tempfile::tempdir().unwrap())
    }

    /// With simulated data under `sim`: 300 individuals, 60 variants in 3 LD
    /// blocks, 2 traits and summary statistics.
    fn with_data() -> Self {
        let d = Dir::new();
        ok(&d.words(
            "sim --preset=susie --num-individuals=300 --num-snps=60 --block-snps=20 \
             --num-traits=2 --num-causal-blocks=1 --write-sumstat -o=DIR/sim",
        ));
        d
    }

    /// The words of `text`, `DIR` being this directory.
    fn words(&self, text: &str) -> Vec<String> {
        text.split_whitespace()
            .map(|w| w.replace("DIR", self.0.path().to_str().unwrap()))
            .collect()
    }

    /// The arguments of a fine-mapping `command` on the simulated individuals,
    /// in the simulator's LD blocks, and `more`.
    fn fit(&self, command: &str, more: &str) -> Vec<String> {
        self.words(&format!(
            "{command} --chromosome=1 --bed-prefix=DIR/sim --pheno=DIR/sim.pheno.tsv.gz \
             --ld-blocks=DIR/sim.ld_blocks.bed.gz {more}"
        ))
    }

    fn p(&self, f: &str) -> String {
        self.0.path().join(f).to_str().unwrap().to_owned()
    }

    fn write(&self, f: &str, text: &str) -> String {
        std::fs::write(self.p(f), text).unwrap();
        self.p(f)
    }

    /// Every file but the simulated data, with its bytes.
    fn files(&self) -> BTreeMap<String, Vec<u8>> {
        std::fs::read_dir(self.0.path())
            .unwrap()
            .map(|e| e.unwrap())
            .map(|e| (e.file_name().into_string().unwrap(), e.path()))
            .filter(|(name, _)| !name.starts_with("sim."))
            .map(|(name, path)| (name, std::fs::read(path).unwrap()))
            .collect()
    }
}

// ── LD blocks ────────────────────────────────────────────────────────────────

fn ranges(blocks: &[LdBlock]) -> Vec<(usize, usize, u64, u64)> {
    blocks
        .iter()
        .map(|b| (b.snp_start, b.snp_end, b.bp_start, b.bp_end))
        .collect()
}

#[test]
fn an_ld_block_holds_the_variants_after_its_start_up_to_its_end() {
    let d = Dir::new();
    let chr: Vec<Box<str>> = vec!["1".into(); 5];
    // BED: from 0 and half-open, so (99, 200] in the .bim's positions from 1
    let file = d.write(
        "b.bed",
        "#chr\tstart\tend\nchr1\t99\t200\nchr1\t200\t300\nchr1\t400\t500\n",
    );
    let blocks = read_ld_blocks(&file, &[100, 200, 201, 300, 400], &chr).unwrap();
    assert_eq!(ranges(&blocks), [(0, 2, 100, 200), (2, 4, 201, 300)]);
}

#[test]
fn ld_blocks_written_and_read_again_are_the_same() {
    let d = Dir::new();
    let chr: Vec<Box<str>> = vec!["1".into(); 10];
    let positions: Vec<u64> = (1..=10).map(|i| i * 100).collect();
    let blocks = compute_uniform_ld_blocks(10, 4, &positions, &chr);
    write_ld_blocks(&d.p("b.bed.gz"), &blocks).unwrap();
    let read = read_ld_blocks(&d.p("b.bed.gz"), &positions, &chr).unwrap();
    assert_eq!(ranges(&read), ranges(&blocks));
}

#[test]
fn a_fit_reports_every_variant_of_the_simulators_ld_blocks() {
    let d = Dir::with_data();
    ok(&d.fit("fit-susie", "-o=DIR/fit"));
    let columns = read_table(&d.p("fit.results.parquet")).unwrap();
    assert_eq!(columns[0].1.len(), 60 * 2);
}

// ── Summary statistics ───────────────────────────────────────────────────────

/// The z-scores of two reference variants, `rs1` and `rs2`, in `text`.
fn z_of(text: &str) -> anyhow::Result<Vec<f32>> {
    let d = Dir::new();
    let file = d.write("s.tsv", text);
    let ids: Vec<Box<str>> = vec!["rs1".into(), "rs2".into()];
    Ok(
        read_sumstat_zscores_with_n(&file, &ids, &[], &[], &[], &[])?
            .zscores
            .iter()
            .copied()
            .collect(),
    )
}

#[test]
fn a_header_without_a_known_z_column_is_refused() {
    let header = |z: &str| format!("#chr\tstart\tend\tsnp_id\ta1\ta2\tn\tbeta\tse\t{z}\tpvalue");
    let rows = "1\t9\t10\trs1\tA\tC\t100\t0.2\t0.1\t2\t0.05\n\
                1\t19\t20\trs2\tA\tC\t100\t0.1\t0.1\t1\t0.3\n";
    assert_eq!(
        z_of(&format!("{}\n{rows}", header("z"))).unwrap(),
        [2.0, 1.0]
    );
    let e = z_of(&format!("{}\n{rows}", header("wald"))).unwrap_err();
    let e = format!("{e:#}");
    assert!(e.contains("z-score") && e.contains("wald"), "{e}");
}

/// `.` is no name: a record so named is of no variant of the reference but
/// the one at its place.
#[test]
fn an_unnamed_record_matches_by_its_place_only() {
    let d = Dir::new();
    let file = d.write("s.tsv", "#chr\tpos\tsnp_id\tz\n1\t10\t.\t2\n1\t99\t.\t5\n");
    let names: Vec<Box<str>> = vec![".".into(), ".".into()];
    let chr: Vec<Box<str>> = vec!["1".into(), "1".into()];
    let read = read_sumstat_zscores_with_n(&file, &names, &chr, &[10, 20], &[], &[]).unwrap();
    assert_eq!(read.zscores[0], 2.0);
    assert!(read.zscores[1].is_nan(), "{}", read.zscores[1]);
}

#[test]
fn comment_lines_are_not_headers() {
    let text = "## made by hand\n# a note\n#chr\tpos\tsnp_id\tz\n1\t10\trs1\t2\n1\t20\trs2\t1\n";
    assert_eq!(z_of(text).unwrap(), [2.0, 1.0]);
}

#[test]
fn rows_without_a_header_must_have_fqtls_own_columns() {
    let own = "1\t9\t10\trs1\tA\tC\t0\t100\t0.2\t0.1\t2\t0.05\n\
               1\t19\t20\trs2\tA\tC\t0\t100\t0.1\t0.1\t1\t0.3\n";
    assert_eq!(z_of(own).unwrap(), [2.0, 1.0]);
    // one column fewer, or more, than either of fqtl's layouts
    for cut in [
        own.replace("\t0\t100", "\t100"),
        own.replace("\trs", "\tx\trs"),
    ] {
        let e = format!("{:#}", z_of(&cut).unwrap_err());
        assert!(e.contains("header"), "{e}");
    }
}

// ── Nothing to fit ───────────────────────────────────────────────────────────

#[test]
fn a_run_with_nothing_to_fit_fails_and_leaves_no_file() {
    let d = Dir::with_data();
    let (bed, pheno) = (d.p("sim"), d.p("sim.pheno.tsv.gz"));
    let sumstat = d.p("sim.sumstats.bed.gz");
    let elsewhere = d.write("elsewhere.bed", "2\t0\t100000000\n");
    let na = {
        let ids: String = (1..=300).map(|i| format!("id{i}\t1\tNA\n")).collect();
        d.write("constant.tsv", &format!("iid\ta\tb\n{ids}"))
    };
    d.write(
        "unmatched.tsv",
        "#chr\tpos\tsnp_id\tz\n7\t1\tother1\t2\n7\t2\tother2\t1\n",
    );
    let before = d.files();
    let out = d.p("run");
    // no LD block holds a variant
    for args in [
        vec!["fit-susie", "--pheno", &pheno],
        vec!["fit-mtsusie", "--pheno", &pheno],
        vec!["fit-natto", "--pheno", &pheno],
        vec!["fit-mtnatto", "--pheno", &pheno],
        vec!["fit-susie-rss", "--sumstat", &sumstat],
        vec!["ld-svd"],
        vec!["impute"],
    ] {
        let mut args = args;
        args.extend([
            "--chromosome=1",
            "--bed-prefix",
            &bed,
            "--ld-blocks",
            &elsewhere,
            "-o",
            &out,
        ]);
        let e = fails(&args);
        assert!(e.contains("no LD block"), "{args:?}: {e}");
        assert_eq!(d.files(), before, "{args:?}");
    }
    // no trait can be fitted
    for command in ["fit-susie", "fit-mtsusie", "fit-natto", "fit-mtnatto"] {
        let bed = format!("--bed-prefix={bed}");
        let e = fails(&[command, "--chromosome=1", &bed, "--pheno", &na, "-o", &out]);
        assert!(e.contains("no trait"), "{command}: {e}");
        assert_eq!(d.files(), before, "{command}");
    }
    // no z-score is of a variant of the reference
    let e = fails(&d.words(
        "fit-susie-rss --chromosome=1 --bed-prefix=DIR/sim --sumstat=DIR/unmatched.tsv -o=DIR/run",
    ));
    assert!(e.contains("reference"), "{e}");
    assert_eq!(d.files(), before);
}

#[test]
fn a_shard_with_no_block_of_its_own_still_succeeds() {
    let d = Dir::with_data();
    // 3 blocks over 5 shards
    for i in 1..=5 {
        ok(&d.fit("fit-susie", &format!("--shard={i}/5 -o=DIR/fit")));
    }
}

// ── A trait or an individual twice ───────────────────────────────────────────

#[test]
fn a_trait_or_an_individual_given_twice_is_refused() {
    let d = Dir::with_data();
    let (bed, pheno) = (d.p("sim"), d.p("sim.pheno.tsv.gz"));
    let out = d.p("run");
    let fit = |pheno: &str, more: &[&str]| {
        let mut args = vec!["fit-susie", "--chromosome=1", "--bed-prefix", &bed];
        args.extend(["--pheno", pheno, "-o", &out]);
        args.extend(more);
        fails(&args)
    };
    let e = fit(&pheno, &["--pheno-cols", "trait1,trait2,trait1"]);
    assert!(e.contains("trait1") && e.contains("twice"), "{e}");
    let rows: String = (1..=300)
        .map(|i| format!("id{i}\t{}\t{i}\n", i % 7))
        .collect();
    let same_name = d.write("same.tsv", &format!("iid\ty\ty\n{rows}"));
    let e = fit(&same_name, &[]);
    assert!(e.contains("'y'") && e.contains("twice"), "{e}");
    // as with one of them asked for: which of the two would it be?
    let e = fit(&same_name, &["--pheno-cols", "y"]);
    assert!(e.contains("'y'") && e.contains("twice"), "{e}");

    // the second individual of the .fam gets the first one's id
    let fam = std::fs::read_to_string(d.p("sim.fam")).unwrap();
    let twice = d.write("twice.fam", &fam.replacen("id2", "id1", 2));
    assert!(std::fs::read_to_string(twice).unwrap() != fam);
    for ext in ["bed", "bim"] {
        std::fs::copy(d.p(&format!("sim.{ext}")), d.p(&format!("twice.{ext}"))).unwrap();
    }
    let twice = d.words(
        "fit-susie --chromosome=1 --bed-prefix=DIR/twice --pheno=DIR/sim.pheno.tsv.gz -o=DIR/run",
    );
    let e = fails(&twice);
    assert!(e.contains("id1") && e.contains("twice"), "{e}");
}

// ── Files a run would overwrite ──────────────────────────────────────────────

/// Every command, but `merge` (after its shards): its name, and its arguments
/// on the data of [`Dir::with_data`].
fn commands(d: &Dir) -> Vec<Vec<String>> {
    let words = |text: &str| d.words(text);
    let fit = |command: &str| d.fit(command, "");
    let genes: String = (0..4)
        .map(|i| format!("{}\t{}\t{}\tg{i}\n", 1 + i % 2, 1000 * i, 1000 * i + 9))
        .collect();
    d.write("genes.bed", &genes);
    let rows: String = (1..=40)
        .map(|i| {
            let x = |k: i32| f64::from((i * k) % 41).sin();
            format!("id{i}\t{}\t{}\t{}\t{}\n", x(3), x(7), x(11), x(13))
        })
        .collect();
    d.write("expr.tsv", &format!("iid\tg0\tg1\tg2\tg3\n{rows}"));
    let numbers: String = (1..=40)
        .map(|i| format!("{}\t{}\n", f64::from(i).sin(), f64::from(i).cos()))
        .collect();
    d.write("x.tsv", &numbers);
    let counts: String = (1..=40).map(|i| format!("{}\n", (i * i) % 11)).collect();
    d.write("counts.tsv", &counts);
    vec![
        fit("fit-susie"),
        fit("fit-mtsusie"),
        fit("fit-natto"),
        fit("fit-mtnatto"),
        words(
            "fit-susie-rss --chromosome=1 --bed-prefix=DIR/sim --sumstat=DIR/sim.sumstats.bed.gz",
        ),
        words("ld-svd --chromosome=1 --bed-prefix=DIR/sim"),
        words("impute --bed-prefix=DIR/sim --chromosome=1"),
        words("pca --bed-prefix=DIR/sim --num-pcs=2"),
        words("pca --pheno=DIR/expr.tsv --genes=DIR/genes.bed --loco --num-pcs=1"),
        words("fit-regression -x=DIR/x.tsv -y=DIR/x.tsv --x-var=DIR/x.tsv --num-iterations=2"),
        words(
            "fit-regression -x=DIR/x.tsv -y=DIR/counts.tsv --x-var=DIR/x.tsv \
             --likelihood=negbin --num-iterations=2",
        ),
        words("sim --num-individuals=100 --num-snps=40 --num-background-snps=20 --write-sumstat"),
        words(
            "sim --preset=mediation --num-individuals=300 --num-snps=400 --write-sumstat \
             --num-discovery=100 --num-collider-genes=2 --induce-collider-bias",
        ),
        words("sim --preset=mediation --num-individuals=300 --num-snps=400 --write-sumstat"),
    ]
}

/// A run refuses, before it starts, any file it would write; it keeps the
/// file, and leaves nothing of its own.
#[test]
fn no_command_overwrites_a_file() {
    let d = Dir::with_data();
    let mut runs = commands(&d);
    for i in 1..=2 {
        ok(&d.fit("fit-natto", &format!("--shard={i}/2 -o=DIR/whole")));
    }
    runs.push(d.words("merge DIR/whole.shard-1-of-2 DIR/whole.shard-2-of-2"));
    for (k, run) in runs.iter().enumerate() {
        let out = d.p(&format!("run{k}"));
        let args: Vec<&str> = run.iter().map(String::as_str).chain(["-o", &out]).collect();
        ok(&args);
        let written: Vec<String> = d
            .files()
            .into_keys()
            .filter_map(|f| f.strip_prefix(&format!("run{k}.")).map(str::to_owned))
            .filter(|f| f != "parameters.json")
            .collect();
        assert!(!written.is_empty(), "{args:?}");
        for file in &written {
            let out = d.p("held");
            let path = d.write(&format!("held.{file}"), "mine");
            let before = d.files();
            let mut args = args.clone();
            *args.last_mut().unwrap() = &out;
            let e = fails(&args);
            assert!(e.contains(&format!("held.{file}")), "{args:?}: {e}");
            assert_eq!(d.files(), before, "{args:?}");
            std::fs::remove_file(path).unwrap();
        }
    }
}

#[test]
fn a_file_a_run_does_not_write_is_no_hindrance() {
    let d = Dir::with_data();
    let log = d.write("run.log", "mine");
    d.write("run.notes.txt", "mine");
    ok(&d.fit("fit-susie", "-o=DIR/run"));
    assert_eq!(std::fs::read_to_string(log).unwrap(), "mine");
    assert_eq!(
        std::fs::read_to_string(d.p("run.notes.txt")).unwrap(),
        "mine"
    );
}

/// A run on a longer prefix keeps its files whatever becomes of one on the
/// shorter: here, a stopped one that is run again.
#[test]
fn a_run_keeps_off_the_files_of_a_longer_prefix() {
    let d = Dir::new();
    let sim = |out: &str| {
        ok(&d.words(&format!(
            "sim --num-individuals=50 --num-snps=40 --block-snps=40 --num-causal-blocks=1 \
             --write-sumstat -o=DIR/{out}"
        )));
    };
    sim("run.b");
    let others = d.files();
    d.write("run.parameters.json", "");
    sim("run");
    let files = d.files();
    assert!(files.contains_key("run.sumstats.bed.gz"));
    for (file, bytes) in &others {
        assert_eq!(files.get(file), Some(bytes), "{file}");
    }
}

/// Nor does it start beside a file that would pass for one of its own, though
/// this run has no such file to write; a stopped run's are removed.
#[test]
fn no_file_of_another_run_passes_for_this_ones() {
    let d = Dir::with_data();
    let runs = commands(&d);
    let find = |command: &str, flag: &str| -> Vec<String> {
        let is = |r: &&Vec<String>| r[0] == command && r.iter().any(|a| a.starts_with(flag));
        runs.iter().find(is).unwrap().clone()
    };
    for (k, (run, stale)) in [
        (find("fit-susie", ""), "effects.parquet"),
        (find("fit-susie-rss", ""), "history.parquet"),
        (find("pca", "--bed-prefix"), "loco-1.pcs.tsv.gz"),
        (find("pca", "--loco"), "pcs.tsv.gz"),
    ]
    .into_iter()
    .enumerate()
    {
        let out = d.p(&format!("run{k}"));
        let args: Vec<&str> = run.iter().map(String::as_str).chain(["-o", &out]).collect();
        let stale = format!("run{k}.{stale}");
        d.write(&stale, "old");
        let e = fails(&args);
        assert!(e.contains(&stale), "{args:?}: {e}");
        d.write(&format!("run{k}.parameters.json"), "");
        ok(&args);
        assert!(!d.files().contains_key(&stale), "{args:?}");
    }
}

#[test]
fn an_output_prefix_names_files_not_a_folder() {
    let d = Dir::with_data();
    std::fs::create_dir(d.p("run")).unwrap();
    d.write("run/.results.parquet", "mine");
    for mut run in commands(&d) {
        run.push(format!("-o={}/", d.p("run")));
        let e = fails(&run);
        assert!(e.contains("--output"), "{run:?}: {e}");
    }
    let left: Vec<_> = std::fs::read_dir(d.p("run")).unwrap().collect();
    assert_eq!(left.len(), 1, "{left:?}");
}

/// The next run on a stopped run's prefix takes its place: the files the
/// stopped one left do not mix with the new ones.
#[test]
fn a_stopped_runs_files_make_way_for_the_next() {
    let d = Dir::with_data();
    // as a killed run leaves them: its claim, empty, and part of its outputs
    d.write("run.parameters.json", "");
    d.write("run.results.parquet", "half");
    ok(&d.fit("fit-susie", "-o=DIR/run"));
    assert!(read_table(&d.p("run.results.parquet")).is_ok());

    // genotypes too, which a prefix names like an input's
    let genotypes = ["bed", "bim", "fam"];
    for (k, command) in [
        "impute --chromosome=1 --bed-prefix=DIR/sim",
        "sim --num-individuals=50 --num-snps=90",
    ]
    .into_iter()
    .enumerate()
    {
        d.write(&format!("geno{k}.parameters.json"), "");
        d.write(&format!("geno{k}.bed"), "half");
        ok(&d.words(&format!("{command} -o=DIR/geno{k}")));
        for ext in genotypes {
            let file = std::fs::read(d.p(&format!("geno{k}.{ext}"))).unwrap();
            assert_ne!(file, b"half", "{command}");
        }
    }

    // but never its own input
    for ext in genotypes {
        std::fs::copy(d.p(&format!("sim.{ext}")), d.p(&format!("run.{ext}"))).unwrap();
    }
    d.write("run.parameters.json", "");
    let before = d.files();
    let e = fails(&d.words("impute --chromosome=1 --bed-prefix=DIR/run -o=DIR/run"));
    assert!(e.contains("input"), "{e}");
    assert_eq!(d.files(), before);
}
