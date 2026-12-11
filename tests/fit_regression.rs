//! `fqtl fit-regression`: each likelihood × coefficient family writes the
//! mean's posterior, and the scale's where the likelihood has one.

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
            for name in ["var", "disp"] {
                let written = std::path::Path::new(&format!("{out}.{name}.parquet")).exists();
                assert_eq!(written, scale == Some(name), "{likelihood} {model} {name}");
            }
        }
    }

    // Poisson has no scale model to take a design for
    let run = Command::new(env!("CARGO_BIN_EXE_fqtl"))
        .args(["fit-regression", "-x", &p("x.tsv"), "-y", &p("y.tsv")])
        .args(["--likelihood", "poisson", "--x-var", &p("x.tsv")])
        .args(["-o", &p("refused")])
        .output()
        .unwrap();
    assert!(!run.status.success());
}
