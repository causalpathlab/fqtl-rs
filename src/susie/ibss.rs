//! SuSiE by Iterative Bayesian Stepwise Selection (IBSS), the
//! coordinate-ascent variational fit of susieR 0.14.2's `susie()`, step for
//! step: each sweep updates every single effect in turn
//! (`update_each_effect`), with its prior variance re-estimated by Brent's
//! method on log V over `[-30, 15]` and set to 0 when no variance beats no
//! effect (`optimize_prior_variance`, `check_null_threshold = 0`); then the
//! ELBO is computed (`get_objective`), the fit stops once it rises by less
//! than `tol`, and otherwise the residual variance is re-estimated from the
//! expected residual sum of squares (`estimate_residual_variance`), floored
//! at var(y)/1e4. The response is an individual-level outcome or, for
//! summary statistics, z-scores projected into the LD eigen-space
//! ([`IbssResponse`]).
//!
//! The design is used as given: susieR standardizes it (`standardize =
//! TRUE`), so callers pass columns centred and scaled to unit sd.
//!
//! Reference: Wang, Sarber, Blei, Carbonetto, Stephens (2020).
//! "Variational inference for the Sum of Single Effects model"

use anyhow::{ensure, Result};
use candle_core::{DType, Tensor};
use log::{log, warn, Level};
use nalgebra::DMatrix;

use crate::finemap::result::BlockFitResult;
use crate::linalg::dmatrix::to_tensor;
use crate::stats::{
    brent_fmin, log_sum_exp_extended, mean_sd_sample, mixture_mean_se, ser_log_bf, ser_posterior,
};
use crate::susie::{susie_credible_sets, SUSIE_PRIOR_TOL};

/// Parameters for IBSS SuSiE.
#[derive(Debug, Clone)]
pub struct IbssParams {
    /// Number of single-effect components L (at most p are used)
    pub num_components: usize,
    /// Maximum IBSS iterations
    pub max_iter: usize,
    /// ELBO convergence tolerance
    pub tol: f64,
    /// Prior effect size variance σ²_0: each effect's starting value when
    /// estimated, else its fixed value. For an individual-level response, a
    /// fraction of the response's variance (susieR's
    /// `scaled_prior_variance`); an RSS response's variance is 1.
    pub prior_variance: f64,
    /// Estimate each effect's prior variance by maximizing its evidence at
    /// every update (susieR's default); an effect whose best variance is 0
    /// is inactive.
    pub estimate_prior_variance: bool,
    /// What the response is: an individual-level outcome, or projected
    /// z-scores (RSS).
    pub response: IbssResponse,
    /// Prior inclusion weights π_j (length p). If None, uniform 1/p.
    /// Will be normalized to sum to 1.
    pub prior_weights: Option<Vec<f64>>,
}

impl Default for IbssParams {
    fn default() -> Self {
        Self {
            num_components: 5,
            max_iter: 100,
            tol: 1e-3,
            prior_variance: 0.2,
            estimate_prior_variance: true,
            response: IbssResponse::Individual,
            prior_weights: None,
        }
    }
}

/// The kind of response IBSS fits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IbssResponse {
    /// An individual-level outcome: centred on its observed samples, with a
    /// residual variance that starts at their variance and is estimated.
    Individual,
    /// Summary statistics: z-scores projected into the LD eigen-space
    /// against its design ([`crate::summary_stats::rss::RssSvd`]), as in
    /// susieR's `susie_rss`: not centred, residual variance fixed at 1.
    Rss,
}

/// Results from IBSS SuSiE fit, with all L effects (susieR's `alpha`, `mu`,
/// `V`, ...). Effects whose prior variance is at most
/// [`SUSIE_PRIOR_TOL`] are inactive: they count in no PIP and no credible
/// set.
#[derive(Debug)]
pub struct IbssResult {
    /// Selection probabilities, shape (L, p)
    pub alpha: Vec<Vec<f64>>,
    /// Posterior means, shape (L, p)
    pub mu: Vec<Vec<f64>>,
    /// Posterior variances, shape (L, p)
    pub s2: Vec<Vec<f64>>,
    /// Posterior inclusion probabilities over the active effects, shape (p,)
    pub pip: Vec<f64>,
    /// Each effect's prior variance
    pub prior_variance: Vec<f64>,
    /// Estimated residual variance
    pub sigma2: f64,
    /// Estimated intercept
    pub intercept: f64,
    /// ELBO after each iteration (its length is the number of iterations)
    pub elbo_trace: Vec<f64>,
    /// Whether the ELBO converged within the iterations allowed
    pub converged: bool,
}

impl IbssResult {
    /// Whether each effect is active: prior variance above
    /// [`SUSIE_PRIOR_TOL`].
    pub fn active(&self) -> Vec<bool> {
        self.prior_variance
            .iter()
            .map(|&v| v > SUSIE_PRIOR_TOL)
            .collect()
    }

    /// Posterior mean and sd of beta over the single effects, susieR's
    /// `susie_get_posterior_mean` / `susie_get_posterior_sd`
    /// ([`mixture_mean_se`]), each of shape (p,).
    fn posterior_moments(&self) -> (Vec<f64>, Vec<f64>) {
        let sd: Vec<Vec<f64>> = (self.s2.iter())
            .map(|s2| s2.iter().map(|v| v.sqrt()).collect())
            .collect();
        mixture_mean_se(self.pip.len(), &self.alpha, &self.mu, &sd)
    }

    /// Posterior mean of beta: E\[β\] = Σ_l (α_l ⊙ μ_l), shape (p,).
    pub fn beta_mean(&self) -> Vec<f64> {
        self.posterior_moments().0
    }

    /// Posterior sd of beta, susieR's `susie_get_posterior_sd`, the effects
    /// being independent a posteriori, shape (p,).
    pub fn beta_sd(&self) -> Vec<f64> {
        self.posterior_moments().1
    }
}

/// Run IBSS SuSiE on one response: the one-column case of
/// [`fit_susie_ibss_traits`].
///
/// * `x` - design matrix, shape (n, p)
/// * `y` - response, shape (n,) or (n, 1); NaN = missing
pub fn fit_susie_ibss(x: &Tensor, y: &Tensor, params: &IbssParams) -> Result<IbssResult> {
    let y: Vec<f64> = y.flatten_all()?.to_dtype(DType::F64)?.to_vec1()?;
    let y = DMatrix::from_column_slice(y.len(), 1, &y);
    fit_susie_ibss_traits(x, &y, params)?
        .pop()
        .expect("one result per response")
}

/// One response's variational state.
struct TraitFit {
    alpha: Vec<Vec<f64>>,
    mu: Vec<Vec<f64>>,
    s2: Vec<Vec<f64>>,
    /// Each effect's prior variance.
    v: Vec<f64>,
    /// Each effect's KL divergence from its prior (susieR's `KL`).
    kl: Vec<f64>,
    /// `||X α_l μ_l||²` of each effect over the observed samples.
    xb_norm2: Vec<f64>,
    sigma2: f64,
    /// The floor of the residual variance: var(y)/1e4.
    sigma2_min: f64,
    /// `d_j = sum_i x_ij^2` over the observed samples.
    d: Vec<f64>,
    num_obs: usize,
    intercept: f64,
    elbo_trace: Vec<f64>,
    done: bool,
}

impl TraitFit {
    /// The starting state of a response with observed values `obs`: no
    /// effect, prior variance and residual variance from var(y) (n - 1) as
    /// susieR's `init_setup`, or an error if it cannot be fitted.
    fn new(obs: &[f64], d: &[f64], l: usize, params: &IbssParams) -> Result<Self> {
        let num_obs = obs.len();
        ensure!(
            !obs.iter().any(|v| v.is_infinite()),
            "outcome has infinite values"
        );
        ensure!(num_obs >= 2, "only {num_obs} observed values");
        ensure!(obs.iter().any(|&v| v != obs[0]), "outcome is constant");
        let (mean, sd) = mean_sd_sample(obs);
        let var_y = sd * sd;
        let is_rss = params.response == IbssResponse::Rss;
        let v0 = if is_rss {
            params.prior_variance
        } else {
            params.prior_variance * var_y
        };
        let p = d.len();
        Ok(TraitFit {
            alpha: vec![vec![1.0 / p as f64; p]; l],
            mu: vec![vec![0.0; p]; l],
            s2: vec![vec![0.0; p]; l],
            v: vec![v0; l],
            kl: vec![0.0; l],
            xb_norm2: vec![0.0; l],
            sigma2: if is_rss { 1.0 } else { var_y },
            sigma2_min: var_y / 1e4,
            d: d.to_vec(),
            num_obs,
            intercept: if is_rss { 0.0 } else { mean },
            elbo_trace: Vec::with_capacity(params.max_iter),
            done: false,
        })
    }

    /// The result, with every effect.
    fn into_result(self, p: usize) -> IbssResult {
        IbssResult {
            pip: self.pip(p),
            alpha: self.alpha,
            mu: self.mu,
            s2: self.s2,
            prior_variance: self.v,
            sigma2: self.sigma2,
            intercept: self.intercept,
            elbo_trace: self.elbo_trace,
            converged: self.done,
        }
    }

    /// PIPs over the active effects (susieR's `susie_get_pip`, `prior_tol`).
    fn pip(&self, p: usize) -> Vec<f64> {
        let active: Vec<&Vec<f64>> = (self.alpha.iter().zip(&self.v))
            .filter(|(_, &v)| v > SUSIE_PRIOR_TOL)
            .map(|(a, _)| a)
            .collect();
        crate::stats::pip(&active, p)
    }

    /// The expected residual sum of squares `E||y - Xβ||²` given
    /// `rss = ||y - X Σ_l α_l μ_l||²` (susieR's `get_ER2`).
    fn expected_rss(&self, rss: f64) -> f64 {
        let mut second = 0.0;
        for ((a, m), s2) in self.alpha.iter().zip(&self.mu).zip(&self.s2) {
            for (j, &dj) in self.d.iter().enumerate() {
                second += dj * a[j] * (s2[j] + m[j] * m[j]);
            }
        }
        rss - self.xb_norm2.iter().sum::<f64>() + second
    }
}

/// Run IBSS SuSiE on every column of `y` (n × m; NaN = missing) with the same
/// design `x` (n × p), as [`fit_susie_ibss`] would one column at a time.
///
/// `X'` and `d` are computed once, and each component update is one matrix
/// product over every response still iterating; each response keeps its own
/// residual variance and converges on its own. A response's missing samples
/// are left out of its residuals and of its `d`, so it gets the fit of its
/// observed rows. A response with fewer than 2 observed values, or a constant
/// one, gets its own error; the others are unaffected.
pub fn fit_susie_ibss_traits(
    x: &Tensor,
    y: &DMatrix<f64>,
    params: &IbssParams,
) -> Result<Vec<Result<IbssResult>>> {
    let dev = x.device();
    let x = x.to_dtype(DType::F64)?;
    let (n, p) = x.dims2()?;
    let m = y.ncols();
    ensure!(y.nrows() == n, "y has {} samples, x {}", y.nrows(), n);
    let l = params.num_components.min(p);
    let is_rss = params.response == IbssResponse::Rss;

    // susieR adds sqrt(eps) to every prior weight
    let log_prior: Vec<f64> = {
        let w = match &params.prior_weights {
            Some(w) => {
                let sum: f64 = w.iter().sum();
                w.iter().map(|&v| v / sum).collect()
            }
            None => vec![1.0 / p as f64; p],
        };
        w.iter().map(|v| (v + f64::EPSILON.sqrt()).ln()).collect()
    };
    // an effect's log evidence with no effect (V = 0): every Bayes factor 1
    let null_evidence = log_sum_exp_extended(&log_prior);
    // per-variable log Bayes factors of one effect (scratch)
    let mut scratch = vec![0.0f64; p];
    let d_all: Vec<f64> = x.sqr()?.sum(0)?.to_vec1()?;

    // responses centred on their observed rows (unless RSS); 0 where missing
    let mut yc = y.clone();
    let mut mask = DMatrix::<f64>::from_element(n, m, 1.0);
    let mut fits: Vec<Result<TraitFit>> = Vec::with_capacity(m);
    for t in 0..m {
        let obs: Vec<f64> = y
            .column(t)
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .collect();
        let mean = obs.iter().sum::<f64>() / obs.len().max(1) as f64;
        for i in 0..n {
            if y[(i, t)].is_nan() {
                yc[(i, t)] = 0.0;
                mask[(i, t)] = 0.0;
            } else if !is_rss {
                yc[(i, t)] -= mean;
            }
        }
        fits.push(TraitFit::new(&obs, &d_all, l, params));
    }
    let any_missing = fits.iter().any(|f| f.as_ref().is_ok_and(|f| f.num_obs < n));
    let yc = to_tensor(&yc, dev)?.contiguous()?;
    let mask = to_tensor(&mask, dev)?.contiguous()?;
    if any_missing {
        // d over each response's observed rows: (X∘X)' M
        let d_obs = x.sqr()?.t()?.matmul(&mask)?.to_vec2::<f64>()?;
        for (t, f) in fits.iter_mut().enumerate() {
            if let Ok(f) = f {
                if f.num_obs < n {
                    f.d = d_obs.iter().map(|row| row[t]).collect();
                }
            }
        }
    }

    let level = if m == 1 { Level::Info } else { Level::Debug };
    // the responses still iterating, and their columns of y, the mask, the
    // fitted values X Σ_l b_l and each effect's X b_l (n × k each)
    let mut cols: Vec<usize> = (0..m).collect();
    let (mut y_a, mut mask_a) = (yc, mask);
    let mut xr = Tensor::zeros((n, m), DType::F64, dev)?;
    let mut xb: Vec<Tensor> = vec![xr.clone(); l];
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
        if now != cols {
            // keep the columns of the responses still iterating
            let pos: Vec<u32> = now
                .iter()
                .map(|t| cols.iter().position(|c| c == t).expect("a subset") as u32)
                .collect();
            let idx = Tensor::from_vec(pos, (k,), dev)?;
            y_a = y_a.index_select(&idx, 1)?;
            mask_a = mask_a.index_select(&idx, 1)?;
            xr = xr.index_select(&idx, 1)?;
            for b in &mut xb {
                *b = b.index_select(&idx, 1)?;
            }
            cols = now;
        }
        let masked =
            |r: Tensor| -> Result<Tensor> { Ok(if any_missing { (r * &mask_a)? } else { r }) };

        for ll in 0..l {
            // residual without effect ll, missing samples zeroed
            xr = (&xr - &xb[ll])?;
            let r = masked((&y_a - &xr)?)?;
            // (k, p): response a's X'r in row a
            let xtr: Vec<f64> = r.t()?.matmul(&x)?.flatten_all()?.to_vec1()?;
            let mut b_new = vec![0.0f64; p * k];
            for ((a, f), xtr_a) in act.iter_mut().enumerate().zip(xtr.chunks(p)) {
                update_effect(
                    f,
                    ll,
                    xtr_a,
                    &log_prior,
                    null_evidence,
                    params,
                    &mut scratch,
                );
                for j in 0..p {
                    b_new[j * k + a] = f.alpha[ll][j] * f.mu[ll][j];
                }
            }
            xb[ll] = x.matmul(&Tensor::from_vec(b_new, (p, k), dev)?)?;
            xr = (&xr + &xb[ll])?;
            let norm2: Vec<f64> = masked(xb[ll].clone())?.sqr()?.sum(0)?.to_vec1()?;
            for (f, nb) in act.iter_mut().zip(norm2) {
                f.xb_norm2[ll] = nb;
            }
        }

        let rss: Vec<f64> = masked((&y_a - &xr)?)?.sqr()?.sum(0)?.to_vec1()?;
        for ((a, f), &t) in act.iter_mut().enumerate().zip(&cols) {
            let er2 = f.expected_rss(rss[a]);
            let ln_2pi_s2 = (2.0 * std::f64::consts::PI * f.sigma2).ln();
            let elbo = -0.5 * f.num_obs as f64 * ln_2pi_s2
                - er2 / (2.0 * f.sigma2)
                - f.kl.iter().sum::<f64>();
            let prev = f.elbo_trace.last().copied().unwrap_or(f64::NEG_INFINITY);
            f.elbo_trace.push(elbo);

            let report = iter % 10 == 0 || iter == params.max_iter - 1;
            if report && log::log_enabled!(level) {
                let pip = f.pip(p);
                let mut top: Vec<(usize, f64)> = pip.iter().copied().enumerate().collect();
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                let top_str: Vec<String> = top
                    .iter()
                    .take(5)
                    .map(|(j, v)| format!("{}:{:.3}", j, v))
                    .collect();
                log!(
                    level,
                    "IBSS response {t} iter {:4}: ELBO = {:12.4}, σ² = {:.6}, top PIPs: {}",
                    iter,
                    elbo,
                    f.sigma2,
                    top_str.join(" ")
                );
            }
            // as susieR: a rise below tol (or a fall) stops the fit
            if elbo - prev < params.tol {
                log!(
                    level,
                    "IBSS response {t} converged at iteration {} (ΔELBO = {:.2e})",
                    iter,
                    elbo - prev
                );
                f.done = true;
            } else if !is_rss {
                f.sigma2 = (er2 / f.num_obs as f64).max(f.sigma2_min);
            }
        }
    }

    Ok(fits
        .into_iter()
        .map(|f| f.map(|f| f.into_result(p)))
        .collect())
}

/// susieR's `single_effect_regression` for effect `ll` of one response,
/// given `xtr = X'r` with `r` the residual without that effect: its prior
/// variance (re-estimated if asked), α, μ, s² and KL divergence.
fn update_effect(
    f: &mut TraitFit,
    ll: usize,
    xtr: &[f64],
    log_prior: &[f64],
    null_evidence: f64,
    params: &IbssParams,
    scratch: &mut [f64],
) {
    let ser = Ser {
        z: xtr.iter().map(|v| v / f.sigma2).collect(),
        d: f.d.iter().map(|d| d / f.sigma2).collect(),
        log_prior,
    };
    if params.estimate_prior_variance {
        f.v[ll] = ser.best_prior_variance(f.v[ll], null_evidence, scratch);
    }
    let v = f.v[ll];
    let lbf_model = ser.log_evidence(v, scratch);
    for (a, lpo) in f.alpha[ll].iter_mut().zip(scratch.iter()) {
        *a = (lpo - lbf_model).exp();
    }
    for j in 0..xtr.len() {
        (f.mu[ll][j], f.s2[ll][j]) = ser_posterior(ser.z[j], ser.d[j], v);
    }
    // KL = -loglik + E_q[log p(r | b)] (susieR's update_each_effect)
    let (mut fit, mut second) = (0.0, 0.0);
    for j in 0..xtr.len() {
        let (a, mu, s2) = (f.alpha[ll][j], f.mu[ll][j], f.s2[ll][j]);
        fit += a * mu * xtr[j];
        second += f.d[j] * a * (s2 + mu * mu);
    }
    f.kl[ll] = -lbf_model + (fit - 0.5 * second) / f.sigma2;
}

/// One single-effect regression's statistics: `z_j = x_j'r / σ²`,
/// `d_j = x_j'x_j / σ²` and the log prior weights.
struct Ser<'a> {
    z: Vec<f64>,
    d: Vec<f64>,
    log_prior: &'a [f64],
}

impl Ser<'_> {
    /// Each variable's log Bayes factor at prior variance `v` plus its log
    /// prior weight, into `out`. A variable with no variance (`z = d = 0`)
    /// has Bayes factor 1, so it keeps its prior weight (susieR sets its log
    /// odds to 0 instead, handing it about p times the weight of the others).
    fn log_posterior_odds(&self, v: f64, out: &mut [f64]) {
        for (j, o) in out.iter_mut().enumerate() {
            *o = ser_log_bf(self.z[j], self.d[j], v) + self.log_prior[j];
        }
    }

    /// The effect's log evidence at prior variance `v` (susieR's `loglik`).
    fn log_evidence(&self, v: f64, scratch: &mut [f64]) -> f64 {
        self.log_posterior_odds(v, scratch);
        log_sum_exp_extended(scratch)
    }

    /// susieR's `optimize_prior_variance` (`"optim"`): Brent's method on
    /// log V over `[-30, 15]`, keeping `current` if it is better, then 0 if
    /// no effect (log evidence `null_evidence`) is at least as good
    /// (`check_null_threshold = 0`).
    fn best_prior_variance(&self, current: f64, null_evidence: f64, scratch: &mut [f64]) -> f64 {
        let mut neg = |lv: f64| -self.log_evidence(lv.exp(), scratch);
        let (mut lv, mut neg_best) = brent_fmin(-30.0, 15.0, f64::EPSILON.sqrt(), &mut neg);
        let neg_current = neg(current.ln());
        if neg_best > neg_current {
            (lv, neg_best) = (current.ln(), neg_current);
        }
        if null_evidence >= -neg_best {
            0.0
        } else {
            lv.exp()
        }
    }
}

/// Per-trait IBSS fits (a failed trait gets zero results, with a warning) as
/// one block result, with credible sets pure in `x` (the genotypes of the
/// fitted variants), and the number of traits fitted. The ELBO is the mean
/// over the fitted traits. Posterior means and sds are susieR's
/// (`coef`, `susie_get_posterior_sd`) per unit of the design's columns.
/// `traits` names each fit's trait (its column in the caller's block) in
/// warnings.
pub(crate) fn ibss_block_result(
    fits: Vec<Result<IbssResult>>,
    x: &DMatrix<f32>,
    traits: &[usize],
) -> (BlockFitResult, usize) {
    let (p, t) = (x.ncols(), fits.len());
    let mut out = BlockFitResult::zeros(p, t, 0.0);
    let mut num_fitted = 0;
    for (tt, result) in fits.into_iter().enumerate() {
        let result = match result {
            Ok(r) => r,
            Err(e) => {
                warn!("IBSS: trait {} skipped: {e}", traits[tt]);
                continue;
            }
        };
        let (mean, sd) = (result.beta_mean(), result.beta_sd());
        for j in 0..p {
            out.pip[(j, tt)] = result.pip[j] as f32;
            out.posterior_mean[(j, tt)] = mean[j] as f32;
            out.posterior_se[(j, tt)] = sd[j] as f32;
        }
        let alpha: Vec<Vec<f32>> = result
            .alpha
            .iter()
            .map(|a| a.iter().map(|&w| w as f32).collect())
            .collect();
        out.credible_sets[tt] = susie_credible_sets(&alpha, Some(&result.active()), x);
        if let Some(&last_elbo) = result.elbo_trace.last() {
            out.avg_elbo += last_elbo as f32;
            num_fitted += 1;
        }
    }
    out.avg_elbo /= num_fitted.max(1) as f32;
    (out, num_fitted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};

    #[test]
    fn unused_effects_get_zero_prior_variance() {
        // y0 has one causal variant; L = 4
        let (x, y) = data(300, 40);
        let params = IbssParams {
            num_components: 4,
            ..IbssParams::default()
        };
        let fit = fit_susie_ibss_traits(&tensor(&x), &y.columns(0, 1).into_owned(), &params)
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
        // all L effects are kept; one is active
        assert_eq!(fit.prior_variance.len(), 4);
        assert_eq!(
            fit.active(),
            [true, false, false, false],
            "{:?}",
            fit.prior_variance
        );
        assert!(fit.alpha[0][5] > 0.99);
        assert!(fit.pip[5] > 0.99);
        let others = (0..40).filter(|&j| j != 5).map(|j| fit.pip[j]);
        assert!(others.fold(0.0, f64::max) < 0.05);
    }

    #[test]
    fn fixed_prior_variance_is_kept_as_a_fraction_of_var_y() {
        let (x, y) = data(300, 40);
        let y0: Vec<f64> = y.column(0).iter().copied().collect();
        let mean = y0.iter().sum::<f64>() / 300.0;
        let var_y = y0.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 299.0;
        let params = IbssParams {
            num_components: 4,
            estimate_prior_variance: false,
            ..IbssParams::default()
        };
        let fit = fit_susie_ibss_traits(&tensor(&x), &y.columns(0, 1).into_owned(), &params)
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
        for v in fit.prior_variance {
            assert!((v - params.prior_variance * var_y).abs() < 1e-12, "{v}");
        }
    }

    #[test]
    fn rss_response_is_neither_centred_nor_rescaled() {
        let (x, y) = data(150, 30);
        // an offset an individual-level fit would absorb in its intercept
        let y = y.columns(0, 1).map(|v| v + 3.0);
        let x = tensor(&x);
        let fit = |response| {
            let params = IbssParams {
                response,
                ..IbssParams::default()
            };
            fit_susie_ibss_traits(&x, &y, &params)
                .unwrap()
                .pop()
                .unwrap()
                .unwrap()
        };
        let rss = fit(IbssResponse::Rss);
        assert_eq!((rss.sigma2, rss.intercept), (1.0, 0.0));
        let ind = fit(IbssResponse::Individual);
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

    fn column_fit(x: &DMatrix<f64>, y: &[f64]) -> IbssResult {
        let yt = Tensor::from_slice(y, (y.len(),), &Device::Cpu).unwrap();
        fit_susie_ibss(&tensor(x), &yt, &IbssParams::default()).unwrap()
    }

    fn assert_close(a: &IbssResult, b: &IbssResult) {
        let close = |u: &[f64], v: &[f64], what: &str| {
            for (s, t) in u.iter().zip(v) {
                // each effect's prior variance is a numerical maximum, so
                // rounding differences of the joint products move it slightly
                assert!((s - t).abs() < 1e-7, "{what}: {s} vs {t}");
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
        let res = fit_susie_ibss_traits(&tensor(&x), &y, &IbssParams::default()).unwrap();
        for (t, r) in res.iter().take(2).enumerate() {
            let y_t: Vec<f64> = y.column(t).iter().copied().collect();
            assert_close(r.as_ref().unwrap(), &column_fit(&x, &y_t));
        }
        assert!(res[0].as_ref().unwrap().pip[5] > 0.9);
    }

    #[test]
    fn missing_values_equal_a_fit_on_the_observed_rows() {
        let (x, y) = data(300, 30);
        let res = fit_susie_ibss_traits(&tensor(&x), &y, &IbssParams::default()).unwrap();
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
        let res = fit_susie_ibss_traits(&tensor(&x), &y, &IbssParams::default()).unwrap();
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
