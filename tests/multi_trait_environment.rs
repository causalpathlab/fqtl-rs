//! A shared environment across traits: its correlation estimated as the mean
//! correlation between traits, and removed by whitening each sample's traits
//! with that one number.

use fqtl_rs::stats::multi_trait::{mean_trait_correlation, Whitening};
use fqtl_rs::susie::multi_trait::{fit_mt_susie, MtSusieParams, SharedEnvironment};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

const SCALES: [f64; 6] = [1.0, 2.0, 0.5, 3.0, 1.0, 1.5];

/// n samples of six traits with sds `SCALES`, every two correlated at `rho`
/// through a shared draw; each entry missing with probability `missing`.
fn exchangeable(n: usize, rho: f64, missing: f64, seed: u64) -> DMatrix<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut y = DMatrix::zeros(n, SCALES.len());
    for i in 0..n {
        let u: f64 = StandardNormal.sample(&mut rng);
        for (t, s) in SCALES.iter().enumerate() {
            let e: f64 = StandardNormal.sample(&mut rng);
            y[(i, t)] = if rng.random::<f64>() < missing {
                f64::NAN
            } else {
                s * (rho.sqrt() * u + (1.0 - rho).sqrt() * e)
            };
        }
    }
    y
}

/// Correlation of two columns and the sd of the first, over the rows where
/// both are observed.
fn pair(y: &DMatrix<f64>, s: usize, t: usize) -> (f64, f64) {
    let rows: Vec<(f64, f64)> = (0..y.nrows())
        .map(|i| (y[(i, s)], y[(i, t)]))
        .filter(|(a, b)| !a.is_nan() && !b.is_nan())
        .collect();
    let k = rows.len() as f64;
    let (ma, mb) = rows
        .iter()
        .fold((0.0, 0.0), |(x, z), (a, b)| (x + a / k, z + b / k));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (a, b) in &rows {
        ab += (a - ma) * (b - mb);
        aa += (a - ma).powi(2);
        bb += (b - mb).powi(2);
    }
    (ab / (aa * bb).sqrt(), (aa / (k - 1.0)).sqrt())
}

#[test]
fn the_mean_correlation_recovers_rho() {
    for rho in [0.0, 0.3, 0.7] {
        let y = exchangeable(20_000, rho, 0.3, 1);
        let r = mean_trait_correlation(&y);
        assert!((r - rho).abs() < 0.02, "ρ {rho}: estimated {r}");
    }
}

#[test]
fn whitening_removes_an_exchangeable_correlation() {
    // half of all entries missing: samples have from zero to six traits
    for rho in [0.3, 0.7] {
        let y = exchangeable(40_000, rho, 0.5, 2);
        let w = Whitening::new(&y, rho);
        let yw = w.apply(&y);
        for (s, scale) in SCALES.iter().enumerate() {
            for t in s + 1..SCALES.len() {
                let (r, sd) = pair(&yw, s, t);
                assert!(r.abs() < 0.03, "ρ {rho}: traits {s}, {t} still at {r}");
                // every sample's noise ends with variance (1 − ρ) s_t²
                let want = scale * (1.0 - rho).sqrt();
                assert!(
                    (sd / want - 1.0).abs() < 0.03,
                    "ρ {rho}: trait {s} sd {sd}, want {want}"
                );
            }
        }
    }
}

#[test]
fn invert_undoes_apply() {
    let y = exchangeable(500, 0.4, 0.3, 3);
    let w = Whitening::new(&y, 0.4);
    let back = w.invert(&w.apply(&y));
    for (a, b) in y.iter().zip(back.iter()) {
        assert!(a.is_nan() == b.is_nan());
        assert!(a.is_nan() || (a - b).abs() < 1e-10, "{a} vs {b}");
    }
}

#[test]
fn zero_correlation_changes_nothing() {
    let y = exchangeable(200, 0.0, 0.2, 4);
    let yw = Whitening::new(&y, 0.0).apply(&y);
    for (a, b) in y.iter().zip(yw.iter()) {
        assert!(a.is_nan() == b.is_nan());
        assert!(a.is_nan() || (a - b).abs() < 1e-12);
    }
}

/// A design of `p` standardized columns, and `m` traits: variable 0 acts on
/// every trait with variance share 0.3, plus noise correlated at `rho`.
fn pleiotropic(n: usize, p: usize, m: usize, rho: f64, seed: u64) -> (DMatrix<f64>, DMatrix<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = DMatrix::<f64>::from_fn(n, p, |_, _| StandardNormal.sample(&mut rng));
    for mut c in x.column_iter_mut() {
        let mean = c.mean();
        c.add_scalar_mut(-mean);
        let sd = (c.norm_squared() / (n - 1) as f64).sqrt();
        c /= sd;
    }
    let mut y = DMatrix::zeros(n, m);
    for i in 0..n {
        let u: f64 = StandardNormal.sample(&mut rng);
        for t in 0..m {
            let e: f64 = StandardNormal.sample(&mut rng);
            let noise = rho.sqrt() * u + (1.0 - rho).sqrt() * e;
            y[(i, t)] = 0.3f64.sqrt() * x[(i, 0)] + 0.7f64.sqrt() * noise;
        }
    }
    (x, y)
}

#[test]
fn a_known_zero_correlation_is_the_plain_fit() {
    let (x, y) = pleiotropic(300, 20, 4, 0.4, 5);
    let fit = |shared_environment| {
        let params = MtSusieParams {
            shared_environment,
            ..Default::default()
        };
        fit_mt_susie(&x, &y, &params).unwrap()
    };
    let (a, b) = (
        fit(SharedEnvironment::Ignore),
        fit(SharedEnvironment::Known(0.0)),
    );
    assert_eq!(b.env_correlation, 0.0);
    for (u, v) in a.pip.iter().zip(&b.pip) {
        assert!((u - v).abs() < 1e-12);
    }
    assert!((a.beta_mean() - b.beta_mean()).amax() < 1e-12);
}

#[test]
fn the_environment_is_estimated_apart_from_a_pleiotropic_effect() {
    // the pleiotropic variant alone correlates the traits at 0.3; the
    // estimate must count only the noise's correlation
    for rho in [0.0, 0.4] {
        let (x, y) = pleiotropic(2000, 20, 5, rho, 6);
        let params = MtSusieParams {
            shared_environment: SharedEnvironment::Estimate,
            ..Default::default()
        };
        let fit = fit_mt_susie(&x, &y, &params).unwrap();
        assert!(
            (fit.env_correlation - rho).abs() < 0.04,
            "ρ {rho}: estimated {}",
            fit.env_correlation
        );
        assert!(fit.pip[0] > 0.99);
    }
}

#[test]
fn whitening_standardizes_by_the_noise_sd() {
    // trait 0 also carries a signal with nine times its noise variance: on
    // its own sd its noise is far smaller than the others', and only the
    // noise's sd keeps the whitening exact
    let rho = 0.5;
    let noise = exchangeable(40_000, rho, 0.0, 7);
    let mut rng = StdRng::seed_from_u64(8);
    let mut y = noise.clone();
    for i in 0..y.nrows() {
        let g: f64 = StandardNormal.sample(&mut rng);
        y[(i, 0)] += 3.0 * SCALES[0] * g;
    }
    let w = Whitening::new(&y, rho).with_sd_of(&noise);
    let ew = w.apply(&noise);
    for t in 1..SCALES.len() {
        let (r, _) = pair(&ew, 0, t);
        assert!(r.abs() < 0.03, "trait 0 and {t} at {r}");
    }
}
