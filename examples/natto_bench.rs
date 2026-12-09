//! Benchmark: NATTO vs CAVI SuSiE under confounding. Writes a long TSV of
//! per-variant PIPs. Usage: cargo run --release --example natto_bench -- OUT.tsv [REPS]

use fqtl_rs::candle_util::candle_core::{Device, Tensor};
use fqtl_rs::candle_util::sgvb::cavi_susie::{cavi_susie, CaviSusieParams};
use fqtl_rs::causal::{genotype_pcs, natto, NattoParams};
use fqtl_rs::simulation::dosage_confounded::{
    simulate_dosage_confounded, DosageSimParams, NoiseModel,
};
use nalgebra::{DMatrix, DVector};
use std::io::Write;

fn standardize_cols(x: &DMatrix<f64>) -> DMatrix<f64> {
    let mut x = x.clone();
    for mut c in x.column_iter_mut() {
        let m = c.mean();
        let s = (c.iter().map(|v| (v - m).powi(2)).sum::<f64>() / c.len() as f64).sqrt();
        c.apply(|v| *v = if s > 0.0 { (*v - m) / s } else { 0.0 });
    }
    x
}

/// y with W (and an intercept) regressed out by least squares.
fn residualize(y: &[f64], w: &DMatrix<f64>) -> Vec<f64> {
    let n = y.len();
    let mut x = DMatrix::from_element(n, w.ncols() + 1, 1.0);
    x.view_mut((0, 1), (n, w.ncols())).copy_from(w);
    let yv = DVector::from_column_slice(y);
    let beta = (x.tr_mul(&x)).lu().solve(&x.tr_mul(&yv)).expect("solvable");
    (yv - x * beta).iter().copied().collect()
}

fn susie_pip(g: &DMatrix<f64>, y: &[f64]) -> Vec<f64> {
    let (n, p) = g.shape();
    let xs = standardize_cols(g);
    let ym = y.iter().sum::<f64>() / n as f64;
    let ysd = (y.iter().map(|v| (v - ym).powi(2)).sum::<f64>() / n as f64).sqrt();
    let yv: Vec<f32> = y.iter().map(|v| ((v - ym) / ysd) as f32).collect();
    // row-major f32 for candle
    let xv: Vec<f32> = (0..n)
        .flat_map(|i| (0..p).map(move |j| (i, j)))
        .map(|(i, j)| xs[(i, j)] as f32)
        .collect();
    let dev = Device::Cpu;
    let xt = Tensor::from_vec(xv, (n, p), &dev).unwrap();
    let yt = Tensor::from_vec(yv, (n,), &dev).unwrap();
    cavi_susie(&xt, &yt, &CaviSusieParams::default())
        .unwrap()
        .pip
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).expect("output tsv");
    let reps: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    // "w" (default): source of W; "noise": non-Gaussian outcome noise
    let suite = args.get(3).map_or("w", String::as_str);
    let mut f = std::fs::File::create(out).unwrap();
    writeln!(f, "scenario\trep\tmethod\tvariant\tcausal\tmode\tpip").unwrap();

    // (label, fst, pve_conf, ld_rho, noise)
    let scenarios: Vec<(String, f64, f64, f64, NoiseModel)> = match suite {
        "noise" => [
            NoiseModel::Gaussian,
            NoiseModel::StudentT,
            NoiseModel::Skewed,
            NoiseModel::VarianceQtl,
        ]
        .into_iter()
        .flat_map(|nm| {
            [
                (format!("{} | no confounding", nm.name()), 0.0, 0.0, 0.7, nm),
                (
                    format!("{} | ancestry -> G and Y", nm.name()),
                    0.15,
                    0.25,
                    0.7,
                    nm,
                ),
            ]
        })
        .collect(),
        _ => vec![
            ("no confounding".into(), 0.0, 0.0, 0.7, NoiseModel::Gaussian),
            (
                "no confounding, strong LD".into(),
                0.0,
                0.0,
                0.9,
                NoiseModel::Gaussian,
            ),
            ("ancestry -> G".into(), 0.15, 0.0, 0.7, NoiseModel::Gaussian),
            (
                "ancestry -> G and Y".into(),
                0.15,
                0.25,
                0.7,
                NoiseModel::Gaussian,
            ),
        ],
    };
    for (label, fst, conf, ld_rho, noise) in scenarios {
        for r in 0..reps {
            let sim = simulate_dosage_confounded(&DosageSimParams {
                num_individuals: 3000,
                num_snps: 100,
                block_size: 10,
                num_causal: 3,
                h2: 0.15,
                pve_conf: conf,
                fst,
                ld_rho,
                noise,
                num_background_snps: 2000,
                seed: 1000 + r,
                ..Default::default()
            })
            .unwrap();
            let g = sim.geno.genotypes.map(|x| x as f64);
            let p = g.ncols();
            let empty = DMatrix::zeros(g.nrows(), 0);
            let np = NattoParams::default();
            let pcs = genotype_pcs(&sim.background, 5).unwrap();
            let bf = NattoParams {
                backfit_sweeps: 5,
                ..np.clone()
            };
            let run = |w: &DMatrix<f64>, prm: &NattoParams| natto(&sim.y, &g, w, prm).unwrap().pip;
            let methods: Vec<(&str, Vec<f64>)> = vec![
                ("NATTO | true W", run(&sim.covar, &np)),
                ("NATTO | true W | backfit", run(&sim.covar, &bf)),
                ("NATTO | 5 PCs", run(&pcs, &np)),
                ("NATTO | 5 PCs | backfit", run(&pcs, &bf)),
                ("NATTO | empty W", run(&empty, &np)),
                ("NATTO | empty W | backfit", run(&empty, &bf)),
                ("SuSiE | empty W", susie_pip(&g, &sim.y)),
                (
                    "SuSiE | true W",
                    susie_pip(&g, &residualize(&sim.y, &sim.covar)),
                ),
                ("SuSiE | 5 PCs", susie_pip(&g, &residualize(&sim.y, &pcs))),
            ];
            for (m, pip) in methods {
                for (j, v) in pip.iter().enumerate().take(p) {
                    let c = sim.causal.iter().position(|&k| k == j);
                    writeln!(
                        f,
                        "{label}\t{r}\t{m}\t{}\t{}\t{}\t{v:.6}",
                        j + 1,
                        c.is_some() as u8,
                        c.map_or(
                            if sim.vqtl.contains(&j) {
                                "vqtl"
                            } else {
                                "null"
                            },
                            |c| sim.modes[c].name()
                        )
                    )
                    .unwrap();
                }
            }
            eprintln!("{label} rep {r} done");
        }
    }
}
