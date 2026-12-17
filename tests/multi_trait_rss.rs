//! Multi-trait SuSiE on summary statistics: the z-scores projected into the
//! eigen-space of the LD reference ([`RssSvd`]) are a regression on the
//! projected design with unit residual variance. With one trait it is
//! fqtl's SuSiE-RSS.

use candle_core::{Device, Tensor};
use fqtl_rs::summary_stats::rss::RssSvd;
use fqtl_rs::susie::ibss::{fit_susie_ibss, IbssParams, IbssResponse};
use fqtl_rs::susie::multi_trait::{fit_mt_susie, MtSusieParams};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

/// Genotype-like design (n × p, AR(1) LD at 0.6, columns standardized) and
/// m traits `y = x b + noise`; `b` as (variable, trait, size).
fn data(
    n: usize,
    p: usize,
    m: usize,
    b: &[(usize, usize, f64)],
    seed: u64,
) -> (DMatrix<f64>, DMatrix<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = DMatrix::zeros(n, p);
    for i in 0..n {
        let mut prev: f64 = StandardNormal.sample(&mut rng);
        for j in 0..p {
            let e: f64 = StandardNormal.sample(&mut rng);
            prev = 0.6 * prev + 0.8 * e;
            x[(i, j)] = prev;
        }
    }
    standardize(&mut x);
    let mut y = DMatrix::<f64>::from_fn(n, m, |_, _| StandardNormal.sample(&mut rng));
    for &(j, t, size) in b {
        for i in 0..n {
            y[(i, t)] += size * x[(i, j)];
        }
    }
    standardize(&mut y);
    (x, y)
}

fn standardize(x: &mut DMatrix<f64>) {
    let n = x.nrows() as f64;
    for mut c in x.column_iter_mut() {
        let mean = c.mean();
        let sd = (c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        c.apply(|v| *v = (*v - mean) / sd);
    }
}

/// z-scores `x'y / sqrt(n - 1)` (p × m), and their projection: the design
/// `X̃` (K × p) and response `ỹ` (K × m).
fn projected(x: &DMatrix<f64>, y: &DMatrix<f64>) -> (DMatrix<f64>, DMatrix<f64>) {
    let n = x.nrows() as f64;
    let z = (x.tr_mul(y) / (n - 1.0).sqrt()).map(|v| v as f32);
    let svd = RssSvd::from_genotypes(&x.map(|v| v as f32), x.ncols(), 1e-3).unwrap();
    (
        svd.x_design().map(f64::from),
        svd.project_rotated(&svd.rotate(&z), None).map(f64::from),
    )
}

fn rss_params() -> MtSusieParams {
    MtSusieParams {
        response: IbssResponse::Rss,
        prior_variance: 25.0,
        ..MtSusieParams::default()
    }
}

/// One trait, no prior weight on no effect, a fixed prior variance: the fit
/// is fqtl's SuSiE-RSS, sweep for sweep: not centred, residual variance 1,
/// the prior variance absolute.
#[test]
fn one_trait_is_susie_rss() {
    let (x, y) = data(1000, 40, 1, &[(8, 0, 0.25), (30, 0, -0.2)], 3);
    let (xt, yt) = projected(&x, &y);
    let susie = IbssParams {
        response: IbssResponse::Rss,
        prior_variance: 25.0,
        estimate_prior_variance: false,
        ..IbssParams::default()
    };
    let rows: Vec<f64> = xt.transpose().iter().copied().collect();
    let design = Tensor::from_vec(rows, xt.shape(), &Device::Cpu).unwrap();
    let resp = Tensor::from_slice(yt.as_slice(), (yt.nrows(),), &Device::Cpu).unwrap();
    let want = fit_susie_ibss(&design, &resp, &susie).unwrap();
    let got = fit_mt_susie(
        &xt,
        &yt,
        &MtSusieParams {
            null_prior: 0.0,
            ..rss_params()
        },
    )
    .unwrap();
    let close = |a: f64, b: f64, what: &str| {
        assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{what}: {a} vs {b}");
    };
    assert_eq!(got.elbo_trace.len(), want.elbo_trace.len(), "sweeps");
    for (a, b) in got.pip.iter().zip(&want.pip) {
        close(*a, *b, "pip");
    }
    let beta = got.beta_mean();
    for (j, b) in want.beta_mean().iter().enumerate() {
        close(beta[(j, 0)], *b, "beta");
    }
    assert_eq!((got.sigma2[0], got.intercept[0]), (1.0, 0.0));
    let steps = |e: &[f64]| e.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>();
    for (a, b) in steps(&got.elbo_trace).iter().zip(steps(&want.elbo_trace)) {
        close(*a, b, "ELBO step");
    }
    assert!(want.pip[8] > 0.9 && want.pip[30] > 0.9, "{:?}", want.pip);
}

/// Five traits' z-scores, variable 20 acting on the first three and variable
/// 45 on the last: each is found, on the traits it acts on, with the residual
/// variance left at 1.
#[test]
fn effects_are_found_on_their_traits_from_z_scores() {
    let b = [(20, 0, 0.25), (20, 1, 0.25), (20, 2, 0.25), (45, 4, 0.3)];
    let (x, y) = data(1000, 60, 5, &b, 7);
    let (xt, yt) = projected(&x, &y);
    let fit = fit_mt_susie(&xt, &yt, &rss_params()).unwrap();
    let pip = fit.trait_pip();
    for t in 0..5 {
        for (j, traits) in [(20, 0..3), (45, 4..5)] {
            let p = pip[(j, t)];
            assert_eq!(p > 0.9, traits.contains(&t), "variable {j}, trait {t}: {p}");
        }
    }
    assert_eq!(fit.sigma2, vec![1.0; 5]);
}
