//! `fqtl switch`: each trait's single-trait or multi-trait result, against
//! the two fits' own tables.

use fqtl_rs::io::parquet::ColumnData::{Str, F32, I32};
use fqtl_rs::io::parquet::{read_table, ColumnData, Table};
use fqtl_rs::io::text::read_lines;
use std::collections::{BTreeMap, BTreeSet};

#[path = "common/cli.rs"]
mod cli;
use cli::{fails, ok};

/// Files with a common prefix in a temporary folder.
struct Files(tempfile::TempDir);

impl Files {
    fn path(&self, name: &str) -> String {
        self.0.path().join(name).to_str().unwrap().to_owned()
    }

    fn table(&self, name: &str) -> Table {
        read_table(&self.path(&format!("{name}.parquet"))).unwrap()
    }

    /// Four traits on three LD blocks, with `sharing` the flags that say how
    /// many causal variants they share.
    fn simulated(sharing: &[&str]) -> Self {
        let files = Files(tempfile::tempdir().unwrap());
        let out = files.path("sim");
        let mut args = vec![
            "sim",
            "--preset",
            "susie",
            "-o",
            &out,
            "--seed",
            "5",
            "--num-individuals",
            "500",
            "--num-snps",
            "240",
            "--block-snps",
            "80",
            "--num-traits",
            "4",
            "--num-causal-blocks",
            "2",
        ];
        args.extend(sharing);
        ok(&args);
        files
    }

    fn fit(&self, command: &str, more: &[&str]) {
        self.fit_pheno(command, &self.path("sim.pheno.tsv.gz"), command, more);
    }

    /// `command` on the phenotypes at `pheno`, written to `out`.
    fn fit_pheno(&self, command: &str, pheno: &str, out: &str, more: &[&str]) {
        let (bed, out) = (self.path("sim"), self.path(out));
        let blocks = self.path("sim.ld_blocks.bed.gz");
        let mut args = vec![
            command,
            "--bed-prefix",
            &bed,
            "--chromosome",
            "1",
            "--pheno",
            pheno,
            "--ld-blocks",
            &blocks,
            "-o",
            &out,
        ];
        args.extend(more);
        ok(&args);
    }

    fn switch(&self, single: &str, multi: &str, out: &str) {
        ok(&self.switch_args(single, multi, out));
    }

    fn switch_args(&self, single: &str, multi: &str, out: &str) -> Vec<String> {
        let flag = |name: &str, value: &str| [name.to_owned(), self.path(value)];
        std::iter::once("switch".to_owned())
            .chain(flag("--single-trait", single))
            .chain(flag("--multi-trait", multi))
            .chain(flag("-o", out))
            .collect()
    }
}

fn column<'a>(table: &'a Table, name: &str) -> &'a ColumnData {
    &table
        .iter()
        .find(|(n, _)| &**n == name)
        .unwrap_or_else(|| panic!("no {name}"))
        .1
}

fn text<'a>(table: &'a Table, name: &str) -> &'a [Box<str>] {
    let Str(v) = column(table, name) else {
        panic!("{name}")
    };
    v
}

fn ints<'a>(table: &'a Table, name: &str) -> &'a [i32] {
    let I32(v) = column(table, name) else {
        panic!("{name}")
    };
    v
}

fn floats<'a>(table: &'a Table, name: &str) -> &'a [f32] {
    let F32(v) = column(table, name) else {
        panic!("{name}")
    };
    v
}

type Key = (i32, String);

/// A single-trait run's credible sets: the weights, by (block, trait), set
/// and variant.
fn sets(t: &Table) -> BTreeMap<Key, BTreeMap<i32, BTreeMap<String, f64>>> {
    let mut sets: BTreeMap<Key, BTreeMap<i32, BTreeMap<String, f64>>> = BTreeMap::new();
    for i in 0..text(t, "trait").len() {
        let key = (ints(t, "block")[i], text(t, "trait")[i].to_string());
        (sets
            .entry(key)
            .or_default()
            .entry(ints(t, "cs")[i])
            .or_default())
        .insert(
            text(t, "snp_id")[i].to_string(),
            f64::from(floats(t, "alpha")[i]),
        );
    }
    sets
}

/// The rule written out directly, set by set and variant by variant: the
/// (block, trait)s that take the multi-trait result.
fn multi_trait_by_the_rule(results: &Table, credible: &Table) -> BTreeSet<Key> {
    let sets = sets(credible);
    // those tested for each trait
    let mut variants: BTreeMap<Key, BTreeSet<&str>> = BTreeMap::new();
    let mut traits: BTreeSet<Key> = BTreeSet::new();
    for (i, &block) in ints(results, "block").iter().enumerate() {
        let key = (block, text(results, "trait")[i].to_string());
        if !floats(results, "z_marginal")[i].is_nan() {
            (variants.entry(key.clone()).or_default()).insert(&text(results, "snp_id")[i]);
        }
        traits.insert(key);
    }
    let shares = |x: &Key, y: &Key| {
        // the ways to have one shared causal variant, and two distinct ones
        let ways = || {
            let (of_x, of_y) = (&variants[x], &variants[y]);
            let one = of_x.intersection(of_y).count();
            (one as f64, (of_x.len() * of_y.len() - one) as f64)
        };
        x.0 == y.0
            && x.1 != y.1
            && sets.get(x).is_some_and(|a| {
                sets.get(y).is_some_and(|b| {
                    a.values().any(|a| {
                        b.values().any(|b| {
                            let s: f64 = a.iter().map(|(v, w)| w * b.get(v).unwrap_or(&0.0)).sum();
                            let (one, two) = ways();
                            s > 0.0 && (two == 0.0 || two / one * s > 1.0 - s)
                        })
                    })
                })
            })
    };
    let sharing: BTreeSet<Key> = (traits.iter())
        .filter(|x| traits.iter().any(|y| shares(x, y)))
        .cloned()
        .collect();
    (traits.into_iter())
        .filter(|x| {
            sharing.contains(x) || !sets.contains_key(x) && sharing.iter().any(|y| y.0 == x.0)
        })
        .collect()
}

/// The table `switched` holds, for each (block, trait), exactly the rows of
/// the fit the rule chooses; returns how many took the multi-trait result.
fn check(files: &Files, single: &str, multi: &str, switched: &str) -> (usize, usize) {
    let results = |run: &str| files.table(&format!("{run}.results"));
    let credible = |run: &str| files.table(&format!("{run}.credible_sets"));
    let chosen = multi_trait_by_the_rule(&results(single), &credible(single));
    let mut traits: BTreeSet<Key> = BTreeSet::new();
    for (s, m, got) in [
        (results(single), results(multi), results(switched)),
        (credible(single), credible(multi), credible(switched)),
    ] {
        // every column but `fit` is the single-trait table's
        let names: Vec<&str> = got.iter().map(|(n, _)| &**n).collect();
        let want: Vec<&str> = s.iter().map(|(n, _)| &**n).chain(["fit"]).collect();
        assert_eq!(names, want);
        // each (block, trait)'s rows, in order
        let rows = |t: &Table, fit: Option<&str>| {
            let mut rows: BTreeMap<Key, Vec<String>> = BTreeMap::new();
            for i in 0..text(t, "trait").len() {
                let key = (ints(t, "block")[i], text(t, "trait")[i].to_string());
                let row: Vec<String> = (names[..names.len() - 1].iter())
                    .map(|n| format!("{:?}", column(t, n).as_column().slice(i..i + 1)))
                    .collect();
                if let Some(fit) = fit {
                    let want = if chosen.contains(&key) {
                        "multi"
                    } else {
                        "single"
                    };
                    assert_eq!((fit, &*text(t, "fit")[i]), (fit, want), "{key:?}");
                }
                rows.entry(key).or_default().push(row.join(" "));
            }
            rows
        };
        let (s, m, got) = (rows(&s, None), rows(&m, None), rows(&got, Some("fit")));
        let keys: BTreeSet<Key> = s.keys().chain(m.keys()).cloned().collect();
        for key in &keys {
            let want = if chosen.contains(key) { &m } else { &s };
            assert_eq!(got.get(key), want.get(key), "{key:?}");
        }
        traits.extend(keys);
    }
    (chosen.len(), traits.len())
}

const SHARED: [&str; 8] = [
    "--num-shared-causal",
    "1",
    "--share-prob",
    "1",
    "--num-independent-causal",
    "0",
    "--h2",
    "0.2",
];
const OWN: [&str; 6] = [
    "--num-shared-causal",
    "0",
    "--num-independent-causal",
    "1",
    "--h2",
    "0.2",
];

#[test]
fn susie_traits_that_share_take_the_multi_trait_result() {
    let files = Files::simulated(&SHARED);
    files.fit("fit-susie", &[]);
    files.fit("fit-mtsusie", &[]);
    files.switch("fit-susie", "fit-mtsusie", "switched");
    let (multi, all) = check(&files, "fit-susie", "fit-mtsusie", "switched");
    assert!(0 < multi && multi < all, "{multi} of {all}");

    // the pairs behind it, each with a variant in common
    let pairs = files.table("switched.shared_sets");
    let names: Vec<&str> = pairs.iter().map(|(n, _)| &**n).collect();
    assert_eq!(
        names,
        ["block", "trait_1", "cs_1", "trait_2", "cs_2", "log_bf"]
    );
    assert!(floats(&pairs, "log_bf").iter().any(|&l| l > 0.0));
    for (a, b) in text(&pairs, "trait_1").iter().zip(text(&pairs, "trait_2")) {
        assert_ne!(a, b);
    }

    let parameters = std::fs::read_to_string(files.path("switched.parameters.json")).unwrap();
    let parameters: serde_json::Value = serde_json::from_str(&parameters).unwrap();
    assert_eq!(parameters["num_multi_trait"], multi);
    assert_eq!(parameters["num_single_trait"], all - multi);
    assert_eq!(parameters["differing_args"], serde_json::json!([]));
}

#[test]
fn natto_traits_with_their_own_variants_keep_their_single_trait_result() {
    let files = Files::simulated(&OWN);
    files.fit("fit-natto", &[]);
    files.fit("fit-mtnatto", &[]);
    files.switch("fit-natto", "fit-mtnatto", "switched");
    let (multi, all) = check(&files, "fit-natto", "fit-mtnatto", "switched");
    assert!(multi < all, "{multi} of {all}");
    assert_eq!(all, 12);
}

#[test]
fn untested_variants_have_no_z_and_are_not_counted() {
    let files = Files::simulated(&SHARED);
    // the same genotype for everyone at 2 of each 3 variants (0b11, 4 per
    // byte, after the 3 bytes that start the file)
    let path = files.path("sim.bed");
    let mut bed = std::fs::read(&path).unwrap();
    for (j, calls) in bed[3..].chunks_mut(500usize.div_ceil(4)).enumerate() {
        if j % 3 > 0 {
            calls.fill(0xff);
        }
    }
    std::fs::write(&path, bed).unwrap();
    for (single, multi) in [("fit-susie", "fit-mtsusie"), ("fit-natto", "fit-mtnatto")] {
        files.fit(single, &[]);
        files.fit(multi, &[]);
        for command in [single, multi] {
            let results = files.table(&format!("{command}.results"));
            let z = floats(&results, "z_marginal");
            assert_eq!(z.len(), 240 * 4);
            for (i, z) in z.iter().enumerate() {
                assert_eq!(z.is_nan(), (i / 4) % 3 > 0, "{command}, row {i}: {z}");
            }
        }
        let out = format!("{single}.switched");
        files.switch(single, multi, &out);
        check(&files, single, multi, &out);
    }
}

/// Two traits observed in few individuals are tested at fewer of a block's
/// variants than the others.
#[test]
fn traits_are_compared_over_the_variants_tested_for_each() {
    let files = Files::simulated(&SHARED);
    let pheno = read_lines(&files.path("sim.pheno.tsv.gz")).unwrap();
    let few = |i: usize, line: &str| {
        let mut fields: Vec<&str> = line.split('\t').collect();
        if i > 100 {
            fields[1..3].fill("NA");
        }
        fields.join("\t") + "\n"
    };
    let path = files.path("few.tsv");
    std::fs::write(
        &path,
        pheno
            .iter()
            .enumerate()
            .map(|(i, line)| few(i, line))
            .collect::<String>(),
    )
    .unwrap();
    for command in ["fit-natto", "fit-mtnatto"] {
        files.fit_pheno(command, &path, command, &[]);
    }
    let results = files.table("fit-natto.results");
    let untested = |name: &str| {
        let z = floats(&results, "z_marginal").iter();
        (z.zip(text(&results, "trait")))
            .filter(|(z, t)| z.is_nan() && &***t == name)
            .count()
    };
    assert!(untested("trait1") > untested("trait3"));
    files.switch("fit-natto", "fit-mtnatto", "switched");
    check(&files, "fit-natto", "fit-mtnatto", "switched");
}

#[test]
fn variants_named_alike_are_in_common_with_none() {
    let files = Files::simulated(&SHARED);
    let path = files.path("sim.bim");
    let bim = std::fs::read_to_string(&path).unwrap();
    let unnamed = |line: &str| {
        let mut fields: Vec<&str> = line.split('\t').collect();
        fields[1] = ".";
        fields.join("\t") + "\n"
    };
    std::fs::write(&path, bim.lines().map(unnamed).collect::<String>()).unwrap();
    files.fit("fit-susie", &[]);
    files.fit("fit-mtsusie", &[]);
    files.switch("fit-susie", "fit-mtsusie", "switched");
    assert!(!text(&files.table("fit-susie.credible_sets"), "snp_id").is_empty());
    let fits = files.table("switched.results");
    assert!(text(&fits, "fit").iter().all(|fit| &**fit == "single"));
    assert!(text(&files.table("switched.shared_sets"), "trait_1").is_empty());
}

#[test]
fn only_two_fits_of_one_method_on_the_same_data_are_switched() {
    let files = Files::simulated(&SHARED);
    files.fit("fit-susie", &[]);
    files.fit("fit-mtsusie", &["--pheno-cols", "trait1,trait2"]);
    files.fit("fit-natto", &[]);
    let error = |single: &str, multi: &str| {
        let message = fails(&files.switch_args(single, multi, "bad"));
        // a failed run leaves nothing
        assert!(!std::path::Path::new(&files.path("bad.results.parquet")).exists());
        message
    };
    let message = error("fit-natto", "fit-mtsusie");
    assert!(message.contains("one method"), "{message}");
    let message = error("fit-mtsusie", "fit-susie");
    assert!(message.contains("one method"), "{message}");
    let message = error("fit-susie", "fit-mtsusie");
    assert!(
        message.contains("the same variants and traits"),
        "{message}"
    );
    // the first 400 of the 500 individuals, in a file of its own
    let pheno = read_lines(&files.path("sim.pheno.tsv.gz")).unwrap();
    let path = files.path("fewer.tsv");
    std::fs::write(&path, pheno[..401].join("\n") + "\n").unwrap();
    files.fit_pheno("fit-mtsusie", &path, "fewer", &[]);
    let message = error("fit-susie", "fewer");
    assert!(message.contains("500 and 400 individuals"), "{message}");
    let message = error("fit-susie", "none");
    assert!(message.contains("none.parameters.json"), "{message}");
}
