//! Benchmark: NATTO vs IBSS SuSiE under confounding. Writes a long TSV of
//! per-variant PIPs, with NATTO's round-1 z (NaN for SuSiE).
//! Usage: cargo run --release --example natto_bench -- OUT.tsv [REPS] [w|noise|estimator]
//!
//! Suite `estimator` compares NATTO's AIPW and Hájek contrasts.

use candle_core::{Device, Tensor};
use fqtl_rs::linalg::traits::MatOps;
use fqtl_rs::natto::{compute_genotype_pcs, fit_natto, Estimator, NattoParams};
use fqtl_rs::simulation::genotypes::AdmixtureParams;
use fqtl_rs::simulation::noise::NoiseModel;
use fqtl_rs::simulation::{simulate, GenotypeSource, SimParams};
use fqtl_rs::susie::ibss::{fit_susie_ibss, IbssParams};
use nalgebra::{DMatrix, DVector};
use std::io::Write;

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
    let xs = g.scale_columns();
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
    fit_susie_ibss(&xt, &yt, &IbssParams::default())
        .unwrap()
        .pip
}

/// Per variant: PIP, round-1 z, z adjusted for the effects other than its own,
/// and the effect whose credible set holds it (largest alpha) of one method.
struct Fit {
    pip: Vec<f64>,
    z1: Vec<f64>,
    zlast: Vec<f64>,
    effect: Vec<Option<usize>>,
}

/// Per variant, its largest squared correlation with a causal variant.
fn r2_causal(g: &DMatrix<f64>, causal: &[usize]) -> Vec<f64> {
    let z = g.scale_columns();
    let r = z.tr_mul(&z.select_columns(causal)) / g.nrows() as f64;
    r.row_iter()
        .map(|row| row.iter().map(|v| v * v).fold(0.0, f64::max))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args.get(1).expect("output tsv");
    let reps: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(20);
    // "w" (default): source of W; "noise": non-Gaussian outcome noise;
    // "estimator": AIPW vs Hájek; "ld": AIPW vs Hájek at dense LD
    let suite = args.get(3).map_or("w", String::as_str);
    let mut f = std::fs::File::create(out).unwrap();
    writeln!(
        f,
        "scenario\trep\tmethod\tvariant\tcausal\tmode\tpip\tz1\tzlast\teffect\tr2_causal"
    )
    .unwrap();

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
        "ld" => [0.9, 0.95]
            .into_iter()
            .flat_map(|rho| {
                [
                    (
                        format!("LD {rho}, no confounding"),
                        0.0,
                        0.0,
                        rho,
                        NoiseModel::Gaussian,
                    ),
                    (
                        format!("LD {rho}, ancestry -> G and Y"),
                        0.15,
                        0.25,
                        rho,
                        NoiseModel::Gaussian,
                    ),
                ]
            })
            .collect(),
        "estimator" => vec![
            ("no confounding".into(), 0.0, 0.0, 0.7, NoiseModel::Gaussian),
            (
                "ancestry -> G and Y".into(),
                0.15,
                0.25,
                0.7,
                NoiseModel::Gaussian,
            ),
            (
                "ancestry -> G and Y, strong".into(),
                0.15,
                0.5,
                0.7,
                NoiseModel::Gaussian,
            ),
        ],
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
            let sim = simulate(
                GenotypeSource::Admixture(AdmixtureParams {
                    num_individuals: 3000,
                    num_snps: 100,
                    block_snps: 10,
                    fst,
                    ld_rho,
                    num_background_snps: 2000,
                    ..Default::default()
                }),
                &SimParams {
                    h2: 0.15,
                    pve_ancestry: conf,
                    noise,
                    seed: 1000 + r,
                    ..Default::default()
                },
            )
            .unwrap();
            let (y, causal) = (sim.trait_values(0), sim.causal_snps(0));
            let g = sim.geno.genotypes.map(|x| x as f64);
            let p = g.ncols();
            let empty = DMatrix::zeros(g.nrows(), 0);
            let np = NattoParams::default();
            let bg = sim.background.as_ref().unwrap().genotypes.map(f64::from);
            let pcs = compute_genotype_pcs(&bg, 5).unwrap();
            let bf = NattoParams {
                backfit_sweeps: 5,
                ..np.clone()
            };
            let run = |w: &DMatrix<f64>, prm: &NattoParams| -> Fit {
                let res = fit_natto(&y, &g, w, prm).unwrap();
                let effect: Vec<Option<usize>> = (0..p)
                    .map(|j| {
                        (0..res.alpha.len())
                            .filter(|&l| res.credible_sets[l].contains(&j))
                            .max_by(|&a, &b| res.alpha[a][j].total_cmp(&res.alpha[b][j]))
                    })
                    .collect();
                // of a variant in an effect's set, the round that selected it: the
                // last is adjusted for the effect itself
                let zlast = (effect.iter().enumerate())
                    .map(|(j, l)| l.map_or(res.last(), |l| &res.history[l + 1]).z_wald[j])
                    .collect();
                Fit {
                    z1: res.first().z_wald.clone(),
                    zlast,
                    pip: res.pip,
                    effect,
                }
            };
            let susie = |pip: Vec<f64>| Fit {
                pip,
                z1: vec![f64::NAN; p],
                zlast: vec![f64::NAN; p],
                effect: vec![None; p],
            };
            let r2 = r2_causal(&g, &causal);
            let hajek = NattoParams {
                estimator: Estimator::Hajek,
                ..np.clone()
            };
            let methods: Vec<(&str, Fit)> = if suite == "estimator" || suite == "ld" {
                vec![
                    ("NATTO AIPW | true W", run(&sim.covar, &np)),
                    ("NATTO Hajek | true W", run(&sim.covar, &hajek)),
                    ("NATTO AIPW | 5 PCs", run(&pcs, &np)),
                    ("NATTO Hajek | 5 PCs", run(&pcs, &hajek)),
                ]
            } else {
                vec![
                    ("NATTO | true W", run(&sim.covar, &np)),
                    ("NATTO | true W | backfit", run(&sim.covar, &bf)),
                    ("NATTO | 5 PCs", run(&pcs, &np)),
                    ("NATTO | 5 PCs | backfit", run(&pcs, &bf)),
                    ("NATTO | empty W", run(&empty, &np)),
                    ("NATTO | empty W | backfit", run(&empty, &bf)),
                    ("SuSiE | empty W", susie(susie_pip(&g, &y))),
                    (
                        "SuSiE | true W",
                        susie(susie_pip(&g, &residualize(&y, &sim.covar))),
                    ),
                    (
                        "SuSiE | 5 PCs",
                        susie(susie_pip(&g, &residualize(&y, &pcs))),
                    ),
                ]
            };
            for (
                m,
                Fit {
                    pip,
                    z1,
                    zlast,
                    effect,
                },
            ) in methods
            {
                for (j, v) in pip.iter().enumerate().take(p) {
                    let c = sim.causal.iter().find(|c| c.snp == j);
                    writeln!(
                        f,
                        "{label}\t{r}\t{m}\t{}\t{}\t{}\t{v:.6}\t{:.6}\t{:.6}\t{}\t{:.4}",
                        j + 1,
                        c.is_some() as u8,
                        c.map_or(
                            if sim.vqtl.contains(&j) {
                                "vqtl"
                            } else {
                                "null"
                            },
                            |c| c.mode.name()
                        ),
                        z1[j],
                        zlast[j],
                        effect[j].map_or("NA".to_string(), |l| (l + 1).to_string()),
                        r2[j]
                    )
                    .unwrap();
                }
            }
            eprintln!("{label} rep {r} done");
        }
    }
}
