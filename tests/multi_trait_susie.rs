//! Multi-trait SuSiE (`fqtl_rs::susie::multi_trait`): with one trait it is
//! fqtl's SuSiE; its single-effect step is the exact posterior of the model;
//! it tells a shared effect from a trait-specific one.

use candle_core::{Device, Tensor};
use fqtl_rs::susie::ibss::{fit_susie_ibss, IbssParams, IbssResult};
use fqtl_rs::susie::multi_trait::{fit_mt_susie, MtSusieParams, MtSusieResult};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

/// Columns centred and scaled to unit sd (n - 1).
fn standardize(x: &mut DMatrix<f64>) {
    let n = x.nrows() as f64;
    for mut c in x.column_iter_mut() {
        let mean = c.mean();
        let sd = (c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        c.apply(|v| *v = (*v - mean) / sd);
    }
}

/// A standardized design (n × p) and traits `y = x b + noise`, with `b`
/// given as (variable, trait, size).
fn data(
    n: usize,
    p: usize,
    m: usize,
    b: &[(usize, usize, f64)],
    seed: u64,
) -> (DMatrix<f64>, DMatrix<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = DMatrix::from_fn(n, p, |_, _| StandardNormal.sample(&mut rng));
    standardize(&mut x);
    let mut y = DMatrix::from_fn(n, m, |_, _| StandardNormal.sample(&mut rng));
    for &(j, t, size) in b {
        for i in 0..n {
            y[(i, t)] += size * x[(i, j)];
        }
    }
    (x, y)
}

fn ibss(x: &DMatrix<f64>, y: &[f64], params: &IbssParams) -> IbssResult {
    let rows: Vec<f64> = x.transpose().iter().copied().collect();
    let xt = Tensor::from_vec(rows, x.shape(), &Device::Cpu).unwrap();
    let yt = Tensor::from_slice(y, (y.len(),), &Device::Cpu).unwrap();
    fit_susie_ibss(&xt, &yt, params).unwrap()
}

/// One trait, no prior weight on no effect, a fixed prior variance: the fit
/// is fqtl's SuSiE (susieR's `susie()` with `estimate_prior_variance =
/// FALSE`), sweep for sweep, for any `q`; also with missing values. The
/// ELBOs differ by a constant (susieR adds sqrt(eps) to every prior weight),
/// so their steps are compared.
#[test]
fn one_trait_is_susie_with_a_fixed_prior_variance() {
    let (x, y) = data(300, 30, 1, &[(5, 0, 0.6), (17, 0, -0.4)], 3);
    let mut y_missing = y.clone();
    for i in (0..300).step_by(3) {
        y_missing[(i, 0)] = f64::NAN;
    }
    let susie = IbssParams {
        estimate_prior_variance: false,
        ..IbssParams::default()
    };
    for yy in [&y, &y_missing] {
        let want = ibss(&x, yy.as_slice(), &susie);
        for q in [0.3, 1.0] {
            let params = MtSusieParams {
                null_prior: 0.0,
                trait_prior: q,
                ..MtSusieParams::default()
            };
            let got = fit_mt_susie(&x, yy, &params).unwrap();
            let close = |a: f64, b: f64, what: &str| {
                assert!(
                    (a - b).abs() < 1e-9 * (1.0 + b.abs()),
                    "q {q} {what}: {a} vs {b}"
                );
            };
            assert_eq!(got.elbo_trace.len(), want.elbo_trace.len(), "sweeps");
            for (a, b) in got.pip.iter().zip(&want.pip) {
                close(*a, *b, "pip");
            }
            let beta = got.beta_mean();
            for (j, b) in want.beta_mean().iter().enumerate() {
                close(beta[(j, 0)], *b, "beta");
            }
            close(got.sigma2[0], want.sigma2, "sigma2");
            close(got.intercept[0], want.intercept, "intercept");
            let steps = |e: &[f64]| e.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>();
            for (a, b) in steps(&got.elbo_trace).iter().zip(steps(&want.elbo_trace)) {
                close(*a, b, "ELBO step");
            }
        }
        assert!(want.pip[5] > 0.99 && want.pip[17] > 0.9);
    }
}

/// The posterior of one effect, by enumeration of every variable and trait
/// set with the n-dimensional normal densities: set `T` on variable `j`
/// has likelihood ratio `Π_{t ∈ T} N(y_t; 0, σ²_t I + ω²_t x_j x_j') /
/// N(y_t; 0, σ²_t I)`. Returns α (p), γ and the posterior mean of the
/// effect (p × m each), and each trait's expected residual sum of squares
/// `E||y_t - x b_t||²`.
fn exact_posterior(
    x: &DMatrix<f64>,
    y: &DMatrix<f64>,
    sigma2: &[f64],
    omega2: &[f64],
    q: f64,
    pi0: f64,
) -> (Vec<f64>, DMatrix<f64>, DMatrix<f64>, Vec<f64>) {
    let (n, p) = x.shape();
    let m = y.ncols();
    let log_normal = |yt: &DVector<f64>, cov: DMatrix<f64>| {
        let chol = cov.cholesky().unwrap();
        let logdet = 2.0 * chol.l().diagonal().iter().map(|v| v.ln()).sum::<f64>();
        -0.5 * (logdet + yt.dot(&chol.solve(yt)))
    };
    // per variable and trait: log likelihood ratio and E[b_t | j, t affected]
    let mut lr = DMatrix::zeros(p, m);
    let mut cond_mean = DMatrix::zeros(p, m);
    // E||y_t - x_j b_t||² given variable j and trait t affected
    let mut cond_rss = DMatrix::zeros(p, m);
    for j in 0..p {
        let xj = x.column(j).into_owned();
        for t in 0..m {
            let yt = y.column(t).into_owned();
            let null = DMatrix::identity(n, n) * sigma2[t];
            let cov = &null + &xj * xj.transpose() * omega2[t];
            lr[(j, t)] = log_normal(&yt, cov.clone()) - log_normal(&yt, null);
            let chol = cov.cholesky().unwrap();
            let mean = omega2[t] * xj.dot(&chol.solve(&yt));
            let var = omega2[t] - omega2[t] * omega2[t] * xj.dot(&chol.solve(&xj));
            cond_mean[(j, t)] = mean;
            cond_rss[(j, t)] = (&yt - &xj * mean).norm_squared() + xj.norm_squared() * var;
        }
    }
    let norm = 1.0 - (1.0 - q).powi(m as i32);
    let mut weight = DMatrix::zeros(p, 1 << m);
    let mut total = pi0;
    for j in 0..p {
        for mask in 1usize..(1 << m) {
            let mut w = (1.0 - pi0) / p as f64 / norm;
            for t in 0..m {
                w *= if mask >> t & 1 == 1 {
                    q * lr[(j, t)].exp()
                } else {
                    1.0 - q
                };
            }
            weight[(j, mask)] = w;
            total += w;
        }
    }
    let alpha: Vec<f64> = (0..p).map(|j| weight.row(j).sum() / total).collect();
    let mut gamma = DMatrix::zeros(p, m);
    let mut mean = DMatrix::zeros(p, m);
    // no effect on trait t leaves ||y_t||²
    let mut rss: Vec<f64> = (0..m).map(|t| y.column(t).norm_squared()).collect();
    for j in 0..p {
        for t in 0..m {
            let with: f64 = (1usize..(1 << m))
                .filter(|mask| mask >> t & 1 == 1)
                .map(|mask| weight[(j, mask)])
                .sum();
            gamma[(j, t)] = with / weight.row(j).sum();
            mean[(j, t)] = with / total * cond_mean[(j, t)];
            rss[t] += with / total * (cond_rss[(j, t)] - y.column(t).norm_squared());
        }
    }
    (alpha, gamma, mean, rss)
}

/// One effect, one sweep: α, γ and the posterior mean of the effect equal
/// the exact posterior of the model at the starting residual variances
/// (each trait's variance), and the residual variances it leaves are the
/// exact expected residual sums of squares over n.
#[test]
fn the_single_effect_step_is_the_exact_posterior() {
    let (n, p, m) = (25, 4, 3);
    let (x, y) = data(n, p, m, &[(1, 0, 0.8), (1, 2, 0.5), (3, 1, -0.6)], 11);
    let params = MtSusieParams {
        num_components: 1,
        max_iter: 1,
        prior_variance: 0.5,
        trait_prior: 0.4,
        null_prior: 0.3,
        ..MtSusieParams::default()
    };
    let fit: MtSusieResult = fit_mt_susie(&x, &y, &params).unwrap();
    let mut yc = y.clone();
    let mut var = vec![0.0; m];
    for (t, mut c) in yc.column_iter_mut().enumerate() {
        let mean = c.mean();
        c.apply(|v| *v -= mean);
        var[t] = c.norm_squared() / (n - 1) as f64;
    }
    let omega2: Vec<f64> = var.iter().map(|v| 0.5 * v).collect();
    let (alpha, gamma, mean, rss) = exact_posterior(&x, &yc, &var, &omega2, 0.4, 0.3);
    for t in 0..m {
        let want = rss[t] / n as f64;
        assert!((fit.sigma2[t] - want).abs() < 1e-10 * want, "sigma2 {t}");
    }
    let beta = fit.beta_mean();
    for j in 0..p {
        assert!((fit.alpha[0][j] - alpha[j]).abs() < 1e-10, "alpha {j}");
        for t in 0..m {
            assert!(
                (fit.gamma[0][(j, t)] - gamma[(j, t)]).abs() < 1e-10,
                "gamma {j} {t}"
            );
            assert!((beta[(j, t)] - mean[(j, t)]).abs() < 1e-10, "mean {j} {t}");
            let d = x.column(j).norm_squared();
            let z = x.column(j).dot(&yc.column(t)) / (d * var[t]).sqrt();
            assert!((fit.z[0][(j, t)] - z).abs() < 1e-10, "z {j} {t}");
        }
    }
}

/// Variable 5 acts on all four traits, variable 20 on trait 2 only: one
/// effect each, with every trait affected by the first and only trait 2 by
/// the second. The third effect is mostly absent; what it keeps goes to
/// chance associations (one null variable here has |z| = 3.2 on a trait),
/// which stay below a PIP of 0.1.
#[test]
fn shared_and_trait_specific_effects_are_found() {
    let m = 4;
    let mut b: Vec<(usize, usize, f64)> = (0..m).map(|t| (5, t, 0.5)).collect();
    b.push((20, 2, 0.5));
    let (x, y) = data(500, 40, m, &b, 21);
    let params = MtSusieParams {
        num_components: 3,
        ..MtSusieParams::default()
    };
    let fit = fit_mt_susie(&x, &y, &params).unwrap();
    assert!(fit.converged);
    let effect_on = |j: usize| (0..3).find(|&l| fit.alpha[l][j] > 0.95);
    let shared = effect_on(5).expect("an effect on variable 5");
    let specific = effect_on(20).expect("an effect on variable 20");
    assert_ne!(shared, specific);
    for t in 0..m {
        assert!(fit.gamma[shared][(5, t)] > 0.99, "shared, trait {t}");
        let g = fit.gamma[specific][(20, t)];
        if t == 2 {
            assert!(g > 0.99, "specific, trait 2: {g}");
        } else {
            assert!(g < 0.3, "specific, trait {t}: {g}");
        }
    }
    let tp = fit.trait_pip();
    assert!(tp[(20, 2)] > 0.95 && (0..m).filter(|&t| t != 2).all(|t| tp[(20, t)] < 0.3));
    for j in (0..40).filter(|&j| j != 5 && j != 20) {
        assert!(fit.pip[j] < 0.1, "variable {j}: {}", fit.pip[j]);
    }
}
