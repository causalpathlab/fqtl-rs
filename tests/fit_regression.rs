//! `fqtl fit-regression`: each likelihood × coefficient family writes the
//! mean's posterior and the intercepts, the scale's where the likelihood has
//! one, and the scale's posterior when it has a design.

use fqtl_rs::io::parquet::read_table;
use std::process::Command;

#[test]
fn every_likelihood_and_family_writes_its_posteriors() {
    let dir = tempfile::tempdir().unwrap();
    let p = |name: &str| dir.path().join(name).to_str().unwrap().to_string();
    // 60 samples, 3 features; counts driven by the first feature
    let x: Vec<[f32; 3]> = (0..60)
        .map(|i| {
            let t = i as f32 / 60.0;
            [t, (7.0 * t).sin(), (i % 3) as f32]
        })
        .collect();
    let rows = |f: &dyn Fn(&[f32; 3]) -> String| x.iter().map(f).collect::<Vec<_>>().join("\n");
    std::fs::write(
        p("x.tsv"),
        rows(&|r| format!("{}\t{}\t{}", r[0], r[1], r[2])),
    )
    .unwrap();
    std::fs::write(p("y.tsv"), rows(&|r| format!("{}", (3.0 * r[0]).round()))).unwrap();

    for likelihood in ["gaussian", "poisson", "negbin"] {
        for model in ["gaussian", "susie"] {
            let out = p(&format!("{likelihood}-{model}"));
            let run = Command::new(env!("CARGO_BIN_EXE_fqtl"))
                .args(["fit-regression", "-x", &p("x.tsv"), "-y", &p("y.tsv")])
                .args(["--likelihood", likelihood, "--model", model, "-L", "2"])
                .args(["--num-iterations", "20", "--num-mc-samples", "4"])
                .args(["-o", &out])
                .output()
                .unwrap();
            assert!(
                run.status.success(),
                "{likelihood} {model}: {}",
                String::from_utf8_lossy(&run.stderr)
            );
            let mean = read_table(&format!("{out}.mean.parquet")).unwrap();
            assert!(!mean.is_empty(), "{likelihood} {model}");
            let scale = match likelihood {
                "gaussian" => Some("var"),
                "negbin" => Some("disp"),
                _ => None,
            };
            let intercepts = read_table(&format!("{out}.intercept.parquet")).unwrap();
            let mut want = vec!["column".to_string(), "intercept".to_string()];
            want.extend(scale.map(|s| format!("{s}_intercept")));
            let names: Vec<&str> = intercepts.iter().map(|(n, _)| &**n).collect();
            assert_eq!(names, want, "{likelihood} {model}");
            // no scale design: the scale is its intercept alone
            for name in ["var", "disp"] {
                let written = std::path::Path::new(&format!("{out}.{name}.parquet")).exists();
                assert!(!written, "{likelihood} {model} {name}");
            }
        }
    }

    // with a scale design, its posterior, one row per feature and output
    let out = p("with-x-var");
    let run = Command::new(env!("CARGO_BIN_EXE_fqtl"))
        .args(["fit-regression", "-x", &p("x.tsv"), "-y", &p("y.tsv")])
        .args(["--x-var", &p("x.tsv"), "--num-iterations", "20"])
        .args(["-o", &out])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let var = read_table(&format!("{out}.var.parquet")).unwrap();
    assert_eq!(var[0].1.len(), 3);

    // Poisson has no scale model to take a design for
    let run = Command::new(env!("CARGO_BIN_EXE_fqtl"))
        .args(["fit-regression", "-x", &p("x.tsv"), "-y", &p("y.tsv")])
        .args(["--likelihood", "poisson", "--x-var", &p("x.tsv")])
        .args(["-o", &p("refused")])
        .output()
        .unwrap();
    assert!(!run.status.success());
}
