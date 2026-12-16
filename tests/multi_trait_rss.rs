//! Multi-trait SuSiE on summary statistics: the z-scores projected into the
//! eigen-space of the LD reference ([`RssSvd`]) are a regression on the
//! projected design with unit residual variance. With one trait it is
//! fqtl's SuSiE-RSS; a shared environment's correlation between the traits'
//! z-scores is estimated from them and whitened away.

use candle_core::{Device, Tensor};
use fqtl_rs::summary_stats::rss::RssSvd;
use fqtl_rs::susie::ibss::{fit_susie_ibss, IbssParams, IbssResponse};
use fqtl_rs::susie::multi_trait::{fit_mt_susie, MtSusieParams, SharedEnvironment};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

/// Genotype-like design (n × p, AR(1) LD at 0.6, columns standardized) and
/// m traits `y = x b + noise`, every two traits' noise correlated at `rho`
/// through a shared draw; `b` as (variable, trait, size).
fn data(
    n: usize,
    p: usize,
    m: usize,
    b: &[(usize, usize, f64)],
    rho: f64,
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
    let mut y = DMatrix::zeros(n, m);
    for i in 0..n {
        let u: f64 = StandardNormal.sample(&mut rng);
        for t in 0..m {
            let e: f64 = StandardNormal.sample(&mut rng);
            y[(i, t)] = rho.sqrt() * u + (1.0 - rho).sqrt() * e;
        }
    }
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
        svd.project_zscores(&z).map(f64::from),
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
    let (x, y) = data(500, 40, 1, &[(8, 0, 0.25), (30, 0, -0.2)], 0.0, 3);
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
    // variable 8 shares its signal with its neighbour (LD 0.6)
    assert!(want.pip[30] > 0.8 && want.pip[8] + want.pip[9] > 0.9);
}

/// Five traits' z-scores correlated through a shared environment (and one
/// variable acting on all of them): the correlation is estimated from the
/// projected z-scores alone, apart from the effect.
#[test]
fn the_environment_is_estimated_from_z_scores() {
    for rho in [0.0, 0.4] {
        let b: Vec<(usize, usize, f64)> = (0..5).map(|t| (20, t, 0.25)).collect();
        let (x, y) = data(2000, 300, 5, &b, rho, 7);
        let (xt, yt) = projected(&x, &y);
        let fit = fit_mt_susie(
            &xt,
            &yt,
            &MtSusieParams {
                shared_environment: SharedEnvironment::Estimate,
                ..rss_params()
            },
        )
        .unwrap();
        assert!(
            (fit.env_correlation - rho).abs() < 0.05,
            "ρ {rho}: estimated {}",
            fit.env_correlation
        );
        assert!(fit.pip[20] > 0.99, "pip {}", fit.pip[20]);
        assert_eq!(fit.sigma2, vec![1.0; 5]);
    }
}

/// A known correlation of 0 is the plain fit, exactly.
#[test]
fn a_known_zero_correlation_is_the_plain_rss_fit() {
    let b: Vec<(usize, usize, f64)> = (0..4).map(|t| (11, t, 0.2)).collect();
    let (x, y) = data(500, 40, 4, &b, 0.3, 9);
    let (xt, yt) = projected(&x, &y);
    let fit = |shared_environment| {
        let params = MtSusieParams {
            shared_environment,
            ..rss_params()
        };
        fit_mt_susie(&xt, &yt, &params).unwrap()
    };
    let (a, b) = (
        fit(SharedEnvironment::Ignore),
        fit(SharedEnvironment::Known(0.0)),
    );
    assert_eq!(a.pip, b.pip);
    assert_eq!(a.beta_mean(), b.beta_mean());
}

/// With the shared environment whitened, a null region's z-scores (every
/// two traits correlated at 0.5) give no credible effect; ignoring it, the
/// shared noise looks like a pleiotropic effect more often.
#[test]
fn whitening_keeps_a_null_region_null() {
    let (mut ignored, mut whitened) = (0.0f64, 0.0f64);
    for seed in 0..20 {
        let (x, y) = data(500, 60, 8, &[], 0.5, 100 + seed);
        let (xt, yt) = projected(&x, &y);
        let max_pip = |shared_environment| {
            let params = MtSusieParams {
                shared_environment,
                ..rss_params()
            };
            let fit = fit_mt_susie(&xt, &yt, &params).unwrap();
            fit.pip.iter().copied().fold(0.0, f64::max)
        };
        ignored = ignored.max(max_pip(SharedEnvironment::Ignore));
        whitened = whitened.max(max_pip(SharedEnvironment::Estimate));
    }
    assert!(whitened < 0.5, "whitened: max PIP {whitened}");
    assert!(ignored > whitened, "ignored {ignored}, whitened {whitened}");
}

/// A known correlation whitens the projected z-scores themselves, on their
/// own scale (mean 0, sd 1, whatever signal they carry): each becomes
/// `z_t − c z̄` with `c = 1 − √((1 − ρ) / (1 + (m − 1) ρ))`.
#[test]
fn a_known_correlation_whitens_the_z_scores_as_they_are() {
    let (m, rho) = (4, 0.3);
    let mut b: Vec<(usize, usize, f64)> = (0..m).map(|t| (11, t, 0.2)).collect();
    b.push((25, 1, 0.6));
    let (x, y) = data(500, 40, m, &b, rho, 9);
    let (xt, yt) = projected(&x, &y);
    let c = 1.0 - ((1.0 - rho) / (1.0 + (m - 1) as f64 * rho)).sqrt();
    let mut white = yt.clone();
    for i in 0..yt.nrows() {
        let mean = yt.row(i).mean();
        for t in 0..m {
            white[(i, t)] -= c * mean;
        }
    }
    let known = fit_mt_susie(
        &xt,
        &yt,
        &MtSusieParams {
            shared_environment: SharedEnvironment::Known(rho),
            ..rss_params()
        },
    )
    .unwrap();
    let direct = fit_mt_susie(&xt, &white, &rss_params()).unwrap();
    assert_eq!(known.env_correlation, rho);
    for (a, b) in known.pip.iter().zip(&direct.pip) {
        assert!((a - b).abs() < 1e-10, "{a} vs {b}");
    }
    assert!((known.beta_mean() - direct.beta_mean()).amax() < 1e-10);
}
