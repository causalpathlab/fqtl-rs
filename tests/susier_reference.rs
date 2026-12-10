//! fit-susie against susieR 0.14.2: the finemapping vignette's covariate
//! recipe (`remove.covariate.effects`) and `susie()` at its defaults, on the
//! fixture written by `tests/data/susier/make_reference.R`.

use candle_core::{Device, Tensor};
use fqtl_rs::linalg::traits::ConvertMatOps;
use fqtl_rs::susie::cavi::{fit_susie_cavi_traits, CaviSusieParams};
use fqtl_rs::susie::individual::{fit_block_susie, remove_covariate_effects, residual_traits};
use nalgebra::DMatrix;
use serde_json::Value;

struct Reference {
    x: DMatrix<f64>,
    z: DMatrix<f64>,
    y: DMatrix<f64>,
    fits: Vec<Value>,
}

fn reference() -> Reference {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/susier/reference.json"
    );
    let v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let matrix = |key: &str| {
        let rows = v[key].as_array().unwrap();
        let ncol = rows[0].as_array().unwrap().len();
        DMatrix::from_fn(rows.len(), ncol, |i, j| {
            rows[i][j].as_f64().unwrap_or(f64::NAN)
        })
    };
    Reference {
        x: matrix("X"),
        z: matrix("Z"),
        y: matrix("Y"),
        fits: v["fits"].as_array().unwrap().clone(),
    }
}

fn vector(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn rows(v: &Value) -> Vec<Vec<f64>> {
    v.as_array().unwrap().iter().map(vector).collect()
}

fn assert_close(got: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), expected.len(), "{what}: length");
    for (j, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tol * e.abs().max(1.0),
            "{what}[{j}]: {g} vs susieR {e}"
        );
    }
}

fn params() -> CaviSusieParams {
    CaviSusieParams {
        num_components: 10,
        ..CaviSusieParams::default()
    }
}

/// The IBSS fit itself, on each trait's residualized and standardized data:
/// every effect's α and prior variance, σ², the ELBO trace and the number of
/// iterations, as susieR's.
#[test]
fn ibss_matches_susie() {
    let r = reference();
    for (t, fit) in r.fits.iter().enumerate() {
        let obs: Vec<usize> = (0..r.y.nrows())
            .filter(|&i| !r.y[(i, t)].is_nan())
            .collect();
        let x = remove_covariate_effects(&r.x.select_rows(&obs), &r.z.select_rows(&obs)).unwrap();
        let y = remove_covariate_effects(
            &r.y.select_rows(&obs).columns(t, 1).into(),
            &r.z.select_rows(&obs),
        )
        .unwrap();
        // standardized by each column's sd, as susie(standardize = TRUE)
        let mut xs = x.clone();
        for mut col in xs.column_iter_mut() {
            let n = col.len() as f64;
            let mean = col.sum() / n;
            let sd = (col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
            col.apply(|v| *v = (*v - mean) / sd);
        }
        let xt: Tensor = xs.to_tensor(&Device::Cpu).unwrap();
        let res = fit_susie_cavi_traits(&xt, &y, &params())
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
        let name = fit["trait"].as_str().unwrap();
        let niter = fit["niter"].as_u64().unwrap() as usize;
        assert_eq!(res.elbo_trace.len(), niter, "{name}: iterations");
        assert_close(
            &res.elbo_trace,
            &vector(&fit["elbo"]),
            1e-8,
            &format!("{name} elbo"),
        );
        assert_close(
            &[res.sigma2],
            &[fit["sigma2"].as_f64().unwrap()],
            1e-8,
            &format!("{name} sigma2"),
        );
        assert_close(
            &res.prior_variance,
            &vector(&fit["V"]),
            1e-6,
            &format!("{name} V"),
        );
        for (l, a) in rows(&fit["alpha"]).iter().enumerate() {
            assert_close(&res.alpha[l], a, 1e-6, &format!("{name} alpha[{l}]"));
        }
        assert_close(&res.pip, &vector(&fit["pip"]), 1e-6, &format!("{name} pip"));
    }
}

/// fit-susie's block fit, from dosages and covariates: PIPs, per-allele
/// posterior means and sds (susieR's `coef` and `susie_get_posterior_sd`),
/// and credible sets.
#[test]
fn block_fit_matches_susie() {
    let r = reference();
    let (y, skipped) = residual_traits(&r.y, &r.z);
    assert!(skipped.is_empty(), "{skipped:?}");
    let x = r.x.map(|v| v as f32);
    let (fit, z) = fit_block_susie(&x, &y, &r.z, &params()).unwrap();
    assert_eq!(z.shape(), (r.x.ncols(), r.y.ncols()));
    for (t, f) in r.fits.iter().enumerate() {
        let name = f["trait"].as_str().unwrap();
        let col = |m: &DMatrix<f32>| {
            m.column(t)
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>()
        };
        assert_close(
            &col(&fit.pip),
            &vector(&f["pip"]),
            1e-5,
            &format!("{name} pip"),
        );
        assert_close(
            &col(&fit.posterior_mean),
            &vector(&f["coef"]),
            1e-4,
            &format!("{name} mean"),
        );
        assert_close(
            &col(&fit.posterior_se),
            &vector(&f["posterior_sd"]),
            1e-4,
            &format!("{name} sd"),
        );
        let sets: Vec<(usize, Vec<usize>)> = fit.credible_sets[t]
            .iter()
            .map(|cs| {
                let mut m: Vec<usize> = cs.members.iter().map(|&(j, _)| j + 1).collect();
                m.sort_unstable();
                (cs.effect + 1, m)
            })
            .collect();
        let expected: Vec<(usize, Vec<usize>)> = f["cs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|cs| {
                let m = cs["members"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|j| j.as_u64().unwrap() as usize);
                (cs["effect"].as_u64().unwrap() as usize, m.collect())
            })
            .collect();
        assert_eq!(sets, expected, "{name} credible sets");
    }
}
