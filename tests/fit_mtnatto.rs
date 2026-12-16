//! fit-mtnatto: with one trait it writes what fit-natto writes; with several,
//! an effect has one number on the traits it acts on, and the effects table
//! gives its mode and the effects of one and two copies on each.

use fqtl_rs::io::genotype::GenotypeReader;
use fqtl_rs::io::parquet::ColumnData::{Str, F32, I32};
use fqtl_rs::io::parquet::{read_table, ColumnData, Table};
use fqtl_rs::io::plink::BedReader;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use std::process::{Command, Output};

const N: usize = 700;
/// The variants that act: one on traits 0 and 1 with one copy only, one on
/// trait 2 per copy.
const ONE_COPY_ONLY: usize = 7;
const PER_COPY: usize = 31;

struct Data {
    dir: tempfile::TempDir,
    ids: Vec<Box<str>>,
}

impl Data {
    fn p(&self, f: &str) -> String {
        self.dir.path().join(f).to_str().unwrap().to_owned()
    }

    fn run(&self, command: &str, cols: &str, out: &str) -> Output {
        self.run_with(command, cols, out, &[])
    }

    fn run_with(&self, command: &str, cols: &str, out: &str, flags: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_fqtl"))
            .args([command, "--bed-prefix", &self.p("sim")])
            .args(["--ld-blocks", &self.p("blocks.bed")])
            .args(["--pheno", &self.p("traits.tsv"), "--pheno-cols", cols])
            .args(["--covar", &self.p("sim.covar.tsv.gz")])
            .args(["-o", &self.p(out)])
            .args(flags)
            .output()
            .expect("run fqtl")
    }

    fn ok(&self, command: &str, cols: &str, out: &str) {
        self.ok_with(command, cols, out, &[])
    }

    fn ok_with(&self, command: &str, cols: &str, out: &str, flags: &[&str]) {
        let run = self.run_with(command, cols, out, flags);
        assert!(
            run.status.success(),
            "{command}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }

    fn table(&self, f: &str) -> Table {
        read_table(&self.p(f)).unwrap()
    }

    fn parameters(&self, out: &str) -> serde_json::Value {
        let file = self.p(&format!("{out}.parameters.json"));
        serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap()
    }
}

/// Simulated genotypes in two LD blocks, and five traits: `t0` and `t1` (the
/// effect of one copy only), `t2` (the effect per copy), `t3` (none) and
/// `flat` (constant).
fn data() -> Data {
    let dir = tempfile::tempdir().unwrap();
    let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
    let sim = Command::new(env!("CARGO_BIN_EXE_fqtl"))
        .args(["sim", "-o", &p("sim"), "--num-individuals", &N.to_string()])
        .args(["--num-snps", "48", "--block-snps", "24", "--maf-min", "0.3"])
        .args(["--num-causal-blocks", "2"])
        .args(["--seed", "5"])
        .output()
        .unwrap();
    assert!(
        sim.status.success(),
        "{}",
        String::from_utf8_lossy(&sim.stderr)
    );
    let geno = BedReader::new(&p("sim")).unwrap().read(None, None).unwrap();
    let pos = &geno.positions;
    let blocks: String = [(0, 23), (24, 47)]
        .iter()
        .map(|&(a, b)| format!("1\t{}\t{}\n", pos[a] - 1, pos[b]))
        .collect();
    std::fs::write(p("blocks.bed"), blocks).unwrap();
    let mut rng = StdRng::seed_from_u64(9);
    let mut e = || -> f64 { StandardNormal.sample(&mut rng) };
    let mut traits = String::from("iid\tt0\tt1\tt2\tt3\tflat\n");
    for i in 0..N {
        let (xor, add) = (
            geno.genotypes[(i, ONE_COPY_ONLY)],
            f64::from(geno.genotypes[(i, PER_COPY)]),
        );
        let one_copy = if xor == 1.0 { 0.8 } else { 0.0 };
        traits.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t1\n",
            geno.individual_ids[i],
            one_copy + e(),
            one_copy + e(),
            0.6 * add + e(),
            e()
        ));
    }
    std::fs::write(p("traits.tsv"), traits).unwrap();
    Data {
        ids: geno.snp_ids,
        dir,
    }
}

fn column<'a>(table: &'a Table, name: &str) -> &'a ColumnData {
    &table.iter().find(|(n, _)| n.as_ref() == name).unwrap().1
}

fn strings<'a>(table: &'a Table, name: &str) -> &'a [Box<str>] {
    match column(table, name) {
        Str(v) => v,
        _ => panic!("{name}: not text"),
    }
}

fn numbers<'a>(table: &'a Table, name: &str) -> &'a [f32] {
    match column(table, name) {
        F32(v) => v,
        _ => panic!("{name}: not f32"),
    }
}

/// With one trait, every table of fit-natto's, value for value; `pip_any` is
/// then the PIP.
#[test]
fn one_trait_gives_fit_nattos_tables() {
    let data = data();
    for (trait_name, pip) in [
        ("t0", "asymptotic-normality"),
        ("t2", "asymptotic-normality"),
        ("t3", "asymptotic-normality"),
        ("t0", "nested"),
        ("t2", "nested"),
    ] {
        let of = |command: &str| format!("{trait_name}.{pip}.{command}");
        let (one, joint) = (of("one"), of("joint"));
        data.ok_with("fit-natto", trait_name, &one, &["--pip", pip]);
        data.ok_with("fit-mtnatto", trait_name, &joint, &["--pip", pip]);
        for file in ["credible_sets", "history", "effects"] {
            let read = |out: &str| format!("{:?}", data.table(&format!("{out}.{file}.parquet")));
            assert!(read(&one) == read(&joint), "{trait_name}: {file}");
        }
        let natto = data.table(&format!("{one}.results.parquet"));
        let mut mtnatto = data.table(&format!("{joint}.results.parquet"));
        let (name, any) = mtnatto.pop().unwrap();
        assert_eq!(&*name, "pip_any");
        assert_eq!(format!("{natto:?}"), format!("{mtnatto:?}"), "{trait_name}");
        let F32(any) = any else { panic!("pip_any") };
        assert_eq!(any, numbers(&natto, "pip"));
    }
}

/// The history table has one z per row, the test of that row's effect: a cut's
/// own, and on the aggregate's (cut 0) the one of both cuts that selects, which
/// is the cut's where only one is usable.
#[test]
fn the_history_has_the_z_that_tests() {
    let data = data();
    data.ok("fit-natto", "t2", "fit");
    let history = data.table("fit.history.parquet");
    let names: Vec<&str> = history.iter().map(|(n, _)| n.as_ref()).collect();
    assert_eq!(
        names.join(" "),
        "trait block round snp_id cut theta se z w_abf alpha selectable"
    );
    let I32(cut) = column(&history, "cut") else {
        panic!("types");
    };
    let of = |name: &str, row: usize| numbers(&history, name)[row];
    let mut alone = 0;
    for row in (0..cut.len()).step_by(3) {
        assert_eq!(cut[row..row + 3], [0, 1, 2]);
        let dropped = |c: usize| of("theta", row + c).is_nan();
        for c in (1..3).filter(|&c| !dropped(c)) {
            // the t's normal z: the same sign, and no larger
            let ratio = of("theta", row + c) / of("se", row + c);
            let z = of("z", row + c);
            assert!(
                z * ratio >= 0.0 && z.abs() <= ratio.abs() * 1.001,
                "{z} {ratio}"
            );
        }
        for (c, other) in [(1, 2), (2, 1)] {
            if !dropped(c) && dropped(other) {
                for name in ["theta", "se", "z"] {
                    assert_eq!(of(name, row), of(name, row + c), "{name}");
                }
                alone += 1;
            }
        }
    }
    assert!(alone > 0, "no variant with one usable cut");
}

/// Several traits: each effect is one number on the traits it acts on, with
/// its mode; a trait that cannot be fitted is left out and named.
#[test]
fn each_effect_is_reported_on_every_trait() {
    let data = data();
    data.ok("fit-mtnatto", "t0,t1,t2,t3,flat", "fit");
    let effects = data.table("fit.effects.parquet");
    let names: Vec<&str> = effects.iter().map(|(n, _)| n.as_ref()).collect();
    assert_eq!(
        names.join(" "),
        "trait block cs snp_id trait_prob mode w_0_12 w_01_2 w_1_02 w_additive \
         effect_1 effect_1_se effect_2v1 effect_2v1_se effect_2 effect_2_se"
    );
    let (traits, snps) = (strings(&effects, "trait"), strings(&effects, "snp_id"));
    let (I32(block), I32(cs)) = (column(&effects, "block"), column(&effects, "cs")) else {
        panic!("types");
    };
    let mode = strings(&effects, "mode");
    let of = |name: &str, row: usize| numbers(&effects, name)[row];
    // two effects, one per block, each on all four traits
    assert_eq!(traits.len(), 8, "{traits:?} {snps:?}");
    for (j, acts, want) in [
        (ONE_COPY_ONLY, &["t0", "t1"][..], [0.8, 0.0]),
        (PER_COPY, &["t2"], [0.6, 1.2]),
    ] {
        let rows: Vec<usize> = (0..8).filter(|&r| snps[r] == data.ids[j]).collect();
        assert_eq!(rows.len(), 4, "variant {j}");
        for &r in &rows {
            let on = acts.contains(&&*traits[r]);
            assert_eq!((block[r], cs[r]), ((j / 24) as i32, 1));
            assert_eq!(of("trait_prob", r) > 0.95, on, "variant {j}: {}", traits[r]);
            let total: f32 = ["w_0_12", "w_01_2", "w_1_02"]
                .map(|w| of(w, r))
                .iter()
                .sum();
            assert!((total - 1.0).abs() < 1e-5 && of("w_additive", r).is_nan());
            assert_eq!(&*mode[r] == "1|02", j == ONE_COPY_ONLY, "{}", mode[r]);
            for (copies, want) in [
                ("effect_1", want[0]),
                ("effect_2v1", want[1] - want[0]),
                ("effect_2", want[1]),
            ] {
                let (b, se) = (of(copies, r), of(&format!("{copies}_se"), r));
                let want = if on { want } else { 0.0 };
                assert!(
                    se > 0.0 && (b - want).abs() < 4.0 * se,
                    "{b} ({se}) vs {want}"
                );
            }
        }
    }
    // the sets: under the effect's number, on the traits it acts on
    let sets = data.table("fit.credible_sets.parquet");
    let mut found: Vec<(&str, &str)> = strings(&sets, "trait")
        .iter()
        .zip(strings(&sets, "snp_id"))
        .filter(|(_, s)| [&data.ids[ONE_COPY_ONLY], &data.ids[PER_COPY]].contains(s))
        .map(|(t, s)| (&**t, &**s))
        .collect();
    found.sort_unstable();
    let (a, b) = (&*data.ids[ONE_COPY_ONLY], &*data.ids[PER_COPY]);
    assert_eq!(found, [("t0", a), ("t1", a), ("t2", b)]);
    // the variant acts on some trait at least as surely as on any one
    let results = data.table("fit.results.parquet");
    for (any, pip) in numbers(&results, "pip_any")
        .iter()
        .zip(numbers(&results, "pip"))
    {
        assert!(any >= &(pip - 1e-6));
    }

    let summary = data.parameters("fit");
    assert_eq!(summary["command"], "fit-mtnatto");
    assert_eq!(
        summary["traits"],
        serde_json::json!(["t0", "t1", "t2", "t3", "flat"])
    );
    assert_eq!(summary["skipped_traits"][0]["trait"], "flat");
    let effects_per_block: Vec<u64> = (summary["blocks"].as_array().unwrap().iter())
        .map(|b| b["num_effects"].as_u64().unwrap())
        .collect();
    assert_eq!(effects_per_block, [1, 1]);
    assert!(summary["trait_correlation"].as_f64().unwrap() < 0.2);
}

/// `--pip nested` also weighs an additive mode, and names the one that acts;
/// the variants it selects pass the same test as without it.
#[test]
fn the_nested_pip_names_the_mode_of_action() {
    let data = data();
    data.ok_with("fit-mtnatto", "t0,t1,t2,t3", "nested", &["--pip", "nested"]);
    assert_eq!(data.parameters("nested")["args"]["pip"], "nested");
    let effects = data.table("nested.effects.parquet");
    let (mode, snps) = (strings(&effects, "mode"), strings(&effects, "snp_id"));
    assert_eq!(snps.len(), 8, "{snps:?}");
    for (j, want, weight) in [
        (ONE_COPY_ONLY, "1|02", "w_1_02"),
        (PER_COPY, "additive", "w_additive"),
    ] {
        let rows: Vec<usize> = (0..8).filter(|&r| snps[r] == data.ids[j]).collect();
        assert_eq!(rows.len(), 4, "variant {j}");
        for r in rows {
            let of = |name: &str| numbers(&effects, name)[r];
            let total: f32 = ["w_0_12", "w_01_2", "w_1_02", "w_additive"]
                .map(of)
                .iter()
                .sum();
            assert!((total - 1.0).abs() < 1e-5);
            assert_eq!(&*mode[r], want);
            assert!(of(weight) > 0.9, "{want}: {}", of(weight));
        }
    }
    // the contrasts' numbers do not depend on it
    data.ok("fit-mtnatto", "t0,t1,t2,t3", "asymptotic-normality");
    let z = |out: &str| {
        format!(
            "{:?}",
            column(&data.table(&format!("{out}.results.parquet")), "z_marginal")
        )
    };
    assert_eq!(z("nested"), z("asymptotic-normality"));
}

#[test]
fn no_trait_to_fit_is_an_error() {
    let data = data();
    let run = data.run("fit-mtnatto", "flat", "none");
    assert!(!run.status.success());
    let err = String::from_utf8_lossy(&run.stderr).into_owned();
    assert!(err.contains("no trait can be fitted"), "{err}");
}
