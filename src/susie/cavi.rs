//! Coordinate Ascent Variational Inference (CAVI) for SuSiE.
//!
//! Implements the Iterative Bayesian Stepwise Selection (IBSS) algorithm
//! with closed-form Bayes factor updates: each single effect's optimal
//! variational parameters come from conjugate updates, giving reliable
//! feature selection even when p is large. The response is an
//! individual-level outcome or, for summary statistics, z-scores projected
//! into the LD eigen-space ([`CaviResponse`]).
//!
//! Reference: Wang, Sarber, Blei, Carbonetto, Stephens (2020).
//! "Variational inference for the Sum of Single Effects model"

use anyhow::{ensure, Result};
use candle_core::{DType, Tensor};
use log::{log, Level};
use nalgebra::DMatrix;

use crate::linalg::masked::{Masked, MaskedMatOps};
use crate::linalg::traits::ConvertMatOps;

/// Parameters for CAVI SuSiE.
#[derive(Debug, Clone)]
pub struct CaviSusieParams {
    /// Number of single-effect components L
    pub num_components: usize,
    /// Maximum IBSS iterations
    pub max_iter: usize,
    /// ELBO convergence tolerance
    pub tol: f64,
    /// Prior effect size variance σ²_0
    pub prior_variance: f64,
    /// What the response is: an individual-level outcome, or projected
    /// z-scores (RSS).
    pub response: CaviResponse,
    /// Prior inclusion weights π_j (length p). If None, uniform 1/p.
    /// Will be normalized to sum to 1.
    pub prior_weights: Option<Vec<f64>>,
}

impl Default for CaviSusieParams {
    fn default() -> Self {
        Self {
            num_components: 5,
            max_iter: 100,
            tol: 1e-3,
            prior_variance: 0.2,
            response: CaviResponse::Individual,
            prior_weights: None,
        }
    }
}

/// The kind of response CAVI fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaviResponse {
    /// An individual-level outcome: centred on its observed samples, with a
    /// residual variance that starts at their variance and is estimated.
    Individual,
    /// Summary statistics: z-scores projected into the LD eigen-space
    /// against its design ([`crate::summary_stats::rss::RssSvd`]), as in
    /// susieR's `susie_rss`: not centred, residual variance fixed at 1.
    Rss,
}

/// Results from CAVI SuSiE fit.
#[derive(Debug)]
pub struct CaviSusieResult {
    /// Selection probabilities, shape (L, p)
    pub alpha: Vec<Vec<f64>>,
    /// Posterior means, shape (L, p)
    pub mu: Vec<Vec<f64>>,
    /// Posterior variances, shape (L, p)
    pub s2: Vec<Vec<f64>>,
    /// Posterior inclusion probabilities, shape (p,)
    pub pip: Vec<f64>,
    /// Estimated residual variance
    pub sigma2: f64,
    /// Estimated intercept
    pub intercept: f64,
    /// ELBO trace per iteration
    pub elbo_trace: Vec<f64>,
}

impl CaviSusieResult {
    /// Compute posterior mean of beta: E[β] = Σ_l (α_l ⊙ μ_l), shape (p,).
    pub fn beta_mean(&self) -> Vec<f64> {
        let p = self.pip.len();
        let mut beta = vec![0.0; p];
        for l in 0..self.alpha.len() {
            for (j, b) in beta.iter_mut().enumerate() {
                *b += self.alpha[l][j] * self.mu[l][j];
            }
        }
        beta
    }
}

/// Run CAVI SuSiE on one response: the one-column case of
/// [`fit_susie_cavi_traits`].
///
/// * `x` - design matrix, shape (n, p)
/// * `y` - response, shape (n,) or (n, 1); NaN = missing
pub fn fit_susie_cavi(x: &Tensor, y: &Tensor, params: &CaviSusieParams) -> Result<CaviSusieResult> {
    let y: Vec<f64> = y.flatten_all()?.to_dtype(DType::F64)?.to_vec1()?;
    let y = DMatrix::from_column_slice(y.len(), 1, &y);
    fit_susie_cavi_traits(x, &y, params)?
        .pop()
        .expect("one result per response")
}

/// One response's variational state.
struct TraitFit {
    alpha: Vec<Vec<f64>>,
    mu: Vec<Vec<f64>>,
    s2: Vec<Vec<f64>>,
    /// `sum_l alpha_l mu_l`, shape (p,).
    fitted: Vec<f64>,
    sigma2: f64,
    /// `d_j = sum_i x_ij^2` over the observed samples.
    d: Vec<f64>,
    num_obs: usize,
    intercept: f64,
    elbo_trace: Vec<f64>,
    done: bool,
}

/// Run CAVI SuSiE on every column of `y` (n × m; NaN = missing) with the same
/// design `x` (n × p), as [`fit_susie_cavi`] would one column at a time.
///
/// `X'` and `d` are computed once, and each component update is one matrix
/// product over every response still iterating; each response keeps its own
/// residual variance and converges on its own. A response's missing samples
/// are left out of its residuals and of its `d`, so it gets the fit of its
/// observed rows. A response with fewer than 2 observed values, or a constant
/// one, gets its own error; the others are unaffected.
pub fn fit_susie_cavi_traits(
    x: &Tensor,
    y: &DMatrix<f64>,
    params: &CaviSusieParams,
) -> Result<Vec<Result<CaviSusieResult>>> {
    let dev = x.device();
    let x = x.to_dtype(DType::F64)?;
    let (n, p) = x.dims2()?;
    let m = y.ncols();
    ensure!(y.nrows() == n, "y has {} samples, x {}", y.nrows(), n);
    let l = params.num_components;

    let log_prior: Vec<f64> = match &params.prior_weights {
        Some(w) => {
            let sum: f64 = w.iter().sum();
            w.iter().map(|&v| (v / sum).max(1e-30).ln()).collect()
        }
        None => vec![-(p as f64).ln(); p],
    };
    let x_t = x.t()?;
    let x_sq = x.sqr()?;
    let d_all: Vec<f64> = x_sq.sum(0)?.to_vec1()?;

    // responses centred on their observed rows; 0 where missing
    let ym = Masked::<Tensor>::from_nan(&y.to_tensor(dev)?)?;
    let counts: Vec<f64> = ym.column_counts()?.to_vec1()?;
    let means: Vec<f64> = ym.column_means()?.to_vec1()?;
    let sds: Vec<f64> = ym.column_sds()?.to_vec1()?;
    let constant = ym.constant_columns()?;
    let is_rss = params.response == CaviResponse::Rss;
    let Masked { values: yc, mask } = if is_rss { ym } else { ym.center_columns()? };
    let mut fits: Vec<Result<TraitFit>> = (0..m)
        .map(|t| {
            ensure!(
                !y.column(t).iter().any(|v| v.is_infinite()),
                "outcome has infinite values"
            );
            ensure!(counts[t] >= 2.0, "only {} observed values", counts[t]);
            ensure!(!constant[t], "outcome is constant");
            Ok(TraitFit {
                alpha: vec![vec![1.0 / p as f64; p]; l],
                mu: vec![vec![0.0; p]; l],
                s2: vec![vec![0.0; p]; l],
                fitted: vec![0.0; p],
                sigma2: if is_rss { 1.0 } else { sds[t] * sds[t] },
                d: d_all.clone(),
                num_obs: counts[t] as usize,
                intercept: if is_rss { 0.0 } else { means[t] },
                elbo_trace: Vec::with_capacity(params.max_iter),
                done: false,
            })
        })
        .collect();
    let any_missing = fits.iter().any(|f| f.as_ref().is_ok_and(|f| f.num_obs < n));
    if any_missing {
        // d over each response's observed rows: (X∘X)' M
        let d_obs = x_sq.t()?.matmul(&mask)?.to_vec2::<f64>()?;
        for (t, f) in fits.iter_mut().enumerate() {
            if let Ok(f) = f {
                if f.num_obs < n {
                    f.d = d_obs.iter().map(|row| row[t]).collect();
                }
            }
        }
    }

    let level = if m == 1 { Level::Info } else { Level::Debug };
    // responses still iterating, with their columns of y and the mask
    let mut active: Vec<usize> = Vec::new();
    let (mut y_a, mut mask_a) = (yc.clone(), mask.clone());
    for iter in 0..params.max_iter {
        let (now, mut act): (Vec<usize>, Vec<&mut TraitFit>) = fits
            .iter_mut()
            .enumerate()
            .filter_map(|(t, f)| f.as_mut().ok().filter(|f| !f.done).map(|f| (t, f)))
            .unzip();
        if now.is_empty() {
            break;
        }
        let k = now.len();
        if now != active {
            active = now;
            if k < m {
                let idx = Tensor::from_vec(
                    active.iter().map(|&t| t as u32).collect::<Vec<u32>>(),
                    (k,),
                    dev,
                )?;
                y_a = yc.index_select(&idx, 1)?;
                if any_missing {
                    mask_a = mask.index_select(&idx, 1)?;
                }
            }
        }
        // residual (n, k) of y - X b, with missing samples zeroed
        let residual = |b: &[f64]| -> Result<Tensor> {
            let r = (&y_a - x.matmul(&Tensor::from_slice(b, (p, k), dev)?)?)?;
            Ok(if any_missing { (r * &mask_a)? } else { r })
        };

        for ll in 0..l {
            // b = fitted without component ll, row-major (p, k)
            let mut net = vec![0.0f64; p * k];
            for (a, f) in act.iter().enumerate() {
                for j in 0..p {
                    net[j * k + a] = f.fitted[j] - f.alpha[ll][j] * f.mu[ll][j];
                }
            }
            // row-major (p, k)
            let xtr: Vec<f64> = x_t.matmul(&residual(&net)?)?.flatten_all()?.to_vec1()?;
            let sigma2_0 = params.prior_variance;
            for (a, f) in act.iter_mut().enumerate() {
                let old: Vec<f64> = (0..p).map(|j| f.alpha[ll][j] * f.mu[ll][j]).collect();
                // SER update (scalar: log/exp/branching, not worth tensorizing)
                let mut log_bf = vec![0.0f64; p];
                for j in 0..p {
                    let dj = f.d[j];
                    f.s2[ll][j] = 1.0 / (dj / f.sigma2 + 1.0 / sigma2_0);
                    f.mu[ll][j] = f.s2[ll][j] * xtr[j * k + a] / f.sigma2;
                    log_bf[j] = 0.5
                        * (-(1.0 + dj * sigma2_0 / f.sigma2).ln()
                            + f.mu[ll][j] * f.mu[ll][j] / f.s2[ll][j])
                        + log_prior[j];
                }
                f.alpha[ll] = crate::stats::normalize_log_weights(&log_bf)
                    .unwrap_or_else(|| vec![f64::NAN; p]);
                for j in 0..p {
                    f.fitted[j] += f.alpha[ll][j] * f.mu[ll][j] - old[j];
                }
            }
        }

        let mut fitted = vec![0.0f64; p * k];
        for (a, f) in act.iter().enumerate() {
            for j in 0..p {
                fitted[j * k + a] = f.fitted[j];
            }
        }
        let rss: Vec<f64> = residual(&fitted)?.sqr()?.sum(0)?.to_vec1()?;
        for ((a, f), &t) in act.iter_mut().enumerate().zip(&active) {
            if !is_rss {
                let var_correction: f64 = (0..l)
                    .map(|ll| {
                        (0..p)
                            .map(|j| f.alpha[ll][j] * f.s2[ll][j] * f.d[j])
                            .sum::<f64>()
                    })
                    .sum();
                f.sigma2 = (rss[a] + var_correction) / f.num_obs as f64;
            }
            let elbo = elbo(f, rss[a], params.prior_variance, &log_prior);
            f.elbo_trace.push(elbo);

            if iter % 10 == 0 || iter == params.max_iter - 1 {
                let pip = crate::stats::pip(&f.alpha, p);
                let mut top: Vec<(usize, f64)> = pip.iter().copied().enumerate().collect();
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top_str: Vec<String> = top
                    .iter()
                    .take(5)
                    .map(|(j, v)| format!("{}:{:.3}", j, v))
                    .collect();
                log!(
                    level,
                    "CAVI response {t} iter {:4}: ELBO = {:12.4}, σ² = {:.6}, top PIPs: {}",
                    iter,
                    elbo,
                    f.sigma2,
                    top_str.join(" ")
                );
            }
            if let [.., prev, last] = f.elbo_trace[..] {
                if (last - prev).abs() < params.tol {
                    log!(
                        level,
                        "CAVI response {t} converged at iteration {} (ΔELBO = {:.2e})",
                        iter,
                        (last - prev).abs()
                    );
                    f.done = true;
                }
            }
        }
    }

    Ok(fits
        .into_iter()
        .map(|f| {
            f.map(|f| CaviSusieResult {
                pip: crate::stats::pip(&f.alpha, p),
                alpha: f.alpha,
                mu: f.mu,
                s2: f.s2,
                sigma2: f.sigma2,
                intercept: f.intercept,
                elbo_trace: f.elbo_trace,
            })
        })
        .collect())
}

/// ELBO of one response, given `rss = ||y - X fitted||^2` on its observed rows.
fn elbo(f: &TraitFit, rss: f64, sigma2_0: f64, log_prior: &[f64]) -> f64 {
    let ln_2pi = (2.0 * std::f64::consts::PI).ln();
    let (alpha, mu, s2) = (&f.alpha, &f.mu, &f.s2);

    // E[||y - Xβ||²] correction terms (scalar — small per-component work)
    let mut expected_rss = rss;
    for ll in 0..alpha.len() {
        for (j, &dj) in f.d.iter().enumerate() {
            expected_rss += alpha[ll][j] * (s2[ll][j] + mu[ll][j] * mu[ll][j]) * dj;
            expected_rss -= (alpha[ll][j] * mu[ll][j]).powi(2) * dj;
        }
    }
    let ell = -0.5 * f.num_obs as f64 * (ln_2pi + f.sigma2.ln()) - 0.5 / f.sigma2 * expected_rss;

    // KL divergence (scalar — involves log/branching per element)
    let mut kl = 0.0f64;
    for ll in 0..alpha.len() {
        let mut kl_gauss = 0.0f64;
        for j in 0..f.d.len() {
            let ratio = s2[ll][j] / sigma2_0;
            kl_gauss +=
                alpha[ll][j] * 0.5 * (ratio + mu[ll][j] * mu[ll][j] / sigma2_0 - 1.0 - ratio.ln());
        }
        let mut kl_cat = 0.0f64;
        for (j, &lp) in log_prior.iter().enumerate() {
            if alpha[ll][j] > 1e-15 {
                kl_cat += alpha[ll][j] * (alpha[ll][j].ln() - lp);
            }
        }
        kl += kl_gauss + kl_cat;
    }
    ell - kl
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};

    #[test]
    fn rss_response_is_neither_centred_nor_rescaled() {
        let (x, y) = data(150, 30);
        // an offset an individual-level fit would absorb in its intercept
        let y = y.columns(0, 1).map(|v| v + 3.0);
        let x = tensor(&x);
        let fit = |response| {
            let params = CaviSusieParams {
                response,
                ..CaviSusieParams::default()
            };
            fit_susie_cavi_traits(&x, &y, &params)
                .unwrap()
                .pop()
                .unwrap()
                .unwrap()
        };
        let rss = fit(CaviResponse::Rss);
        assert_eq!((rss.sigma2, rss.intercept), (1.0, 0.0));
        let ind = fit(CaviResponse::Individual);
        assert!((ind.intercept - 3.0).abs() < 0.5 && ind.sigma2 != 1.0);
    }

    /// X (n × p) and three responses: `y0` from variant 5, `y1` from variants
    /// 20 and 3, `y2` = `y0` with every 3rd sample missing.
    fn data(n: usize, p: usize) -> (DMatrix<f64>, DMatrix<f64>) {
        let mut rng = StdRng::seed_from_u64(3);
        let x = DMatrix::from_fn(n, p, |_, _| StandardNormal.sample(&mut rng));
        let y = DMatrix::from_fn(n, 3, |i, t| {
            let e: f64 = StandardNormal.sample(&mut rng);
            match t {
                0 => x[(i, 5)] + e,
                1 => -0.8 * x[(i, 20)] + 0.6 * x[(i, 3)] + e,
                _ if i % 3 == 0 => f64::NAN,
                _ => x[(i, 5)] + e,
            }
        });
        (x, y)
    }

    fn tensor(m: &DMatrix<f64>) -> Tensor {
        let rows: Vec<f64> = m.transpose().iter().copied().collect();
        Tensor::from_vec(rows, m.shape(), &Device::Cpu).unwrap()
    }

    fn column_fit(x: &DMatrix<f64>, y: &[f64]) -> CaviSusieResult {
        let yt = Tensor::from_slice(y, (y.len(),), &Device::Cpu).unwrap();
        fit_susie_cavi(&tensor(x), &yt, &CaviSusieParams::default()).unwrap()
    }

    fn assert_close(a: &CaviSusieResult, b: &CaviSusieResult) {
        let close = |u: &[f64], v: &[f64], what: &str| {
            for (s, t) in u.iter().zip(v) {
                assert!((s - t).abs() < 1e-9, "{what}: {s} vs {t}");
            }
        };
        assert_eq!(a.elbo_trace.len(), b.elbo_trace.len(), "iterations");
        close(&a.pip, &b.pip, "pip");
        close(&a.beta_mean(), &b.beta_mean(), "beta");
        close(&a.elbo_trace, &b.elbo_trace, "elbo");
        close(
            &[a.sigma2, a.intercept],
            &[b.sigma2, b.intercept],
            "sigma2, intercept",
        );
    }

    #[test]
    fn traits_fitted_together_equal_each_alone() {
        let (x, y) = data(300, 30);
        let res = fit_susie_cavi_traits(&tensor(&x), &y, &CaviSusieParams::default()).unwrap();
        for (t, r) in res.iter().take(2).enumerate() {
            let y_t: Vec<f64> = y.column(t).iter().copied().collect();
            assert_close(r.as_ref().unwrap(), &column_fit(&x, &y_t));
        }
        assert!(res[0].as_ref().unwrap().pip[5] > 0.9);
    }

    #[test]
    fn missing_values_equal_a_fit_on_the_observed_rows() {
        let (x, y) = data(300, 30);
        let res = fit_susie_cavi_traits(&tensor(&x), &y, &CaviSusieParams::default()).unwrap();
        let obs: Vec<usize> = (0..300).filter(|i| i % 3 != 0).collect();
        let x_obs = x.select_rows(&obs);
        let y_obs: Vec<f64> = obs.iter().map(|&i| y[(i, 2)]).collect();
        assert_close(res[2].as_ref().unwrap(), &column_fit(&x_obs, &y_obs));
    }

    #[test]
    fn unusable_responses_are_skipped_without_stopping_the_others() {
        let (x, mut y) = data(300, 30);
        y.column_mut(1).fill(1.5);
        y.column_mut(2).fill(f64::NAN);
        y[(0, 2)] = 1.0;
        let mut y = y.insert_column(3, 0.0);
        y.set_column(3, &y.column(0).clone_owned());
        y[(5, 3)] = f64::INFINITY;
        let res = fit_susie_cavi_traits(&tensor(&x), &y, &CaviSusieParams::default()).unwrap();
        let y0: Vec<f64> = y.column(0).iter().copied().collect();
        assert_close(res[0].as_ref().unwrap(), &column_fit(&x, &y0));
        let e1 = res[1].as_ref().unwrap_err().to_string();
        assert!(e1.contains("constant"), "{e1}");
        let e2 = res[2].as_ref().unwrap_err().to_string();
        assert!(e2.contains("observed"), "{e2}");
        let e3 = res[3].as_ref().unwrap_err().to_string();
        assert!(e3.contains("infinite"), "{e3}");
    }
}
