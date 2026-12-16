//! Multi-trait SuSiE: a sum of single effects, each on one variable and
//! acting on a subset of the traits ([`crate::stats::multi_trait`]), fitted
//! by iterative Bayesian stepwise selection on every trait's partial
//! residuals.
//!
//! Each effect `l` is fitted to the residuals of the others: per trait, the
//! least-squares statistics of every variable give its log Bayes factor
//! against no effect (prior `N(0, ω²_t)`, `ω²_t` a fixed fraction of the
//! trait's variance) and the posterior of an included effect; the
//! multi-trait step turns them into `α_lj`, `γ_ljt`, and the effect's
//! posterior mean on trait `t` is `Σ_j α_lj γ_ljt μ_ljt x_j`. After each
//! sweep the ELBO is computed, the fit stops once it rises by less than
//! `tol`, and otherwise each trait's residual variance is re-estimated from
//! its expected residual sum of squares (floored at var(y)/1e4).
//!
//! The traits must be independent given the covariates, which are regressed
//! out of the traits and the design beforehand; the design's columns are
//! centred and scaled to unit sd. An environment every trait of a sample
//! shares breaks that: with [`SharedEnvironment`] the traits are first
//! whitened by its correlation ([`Whitening`]), given or estimated as the
//! mean correlation between traits. The fit is then of the whitened traits:
//! each is mostly its trait, minus a share of the sample's mean over
//! traits. With one trait, and no prior weight on no effect, the fit is
//! fqtl's SuSiE with a fixed prior variance ([`crate::susie::ibss`]).
//!
//! On summary statistics ([`IbssResponse::Rss`]) the traits are z-scores
//! projected into the eigen-space of the LD reference
//! ([`crate::summary_stats::rss::RssSvd`]) against its design: they are not
//! centred, their residual variance is 1, and the prior variance is
//! absolute. Their whitening is on that scale, and the correlation is
//! estimated from them as from samples.

use anyhow::{ensure, Result};
use nalgebra::DMatrix;

use crate::stats::multi_trait::{mean_trait_correlation, single_effect, trait_weights, Whitening};
use crate::stats::{mean_sd_sample, ser_log_bf, ser_posterior};
use crate::summary_stats::rss::{observed_groups, ObservedGroup};
use crate::susie::ibss::IbssResponse;

/// Parameters of multi-trait SuSiE.
#[derive(Debug, Clone)]
pub struct MtSusieParams {
    /// Number of single effects `L` (at most p are used).
    pub num_components: usize,
    /// Maximum sweeps.
    pub max_iter: usize,
    /// ELBO convergence tolerance.
    pub tol: f64,
    /// The prior variance of an effect on trait `t`, `ω²_t`, as a fraction
    /// of the trait's variance; absolute on summary statistics.
    pub prior_variance: f64,
    /// `q`, the prior probability that an effect acts on a given trait, in
    /// (0, 1]; at 1 every effect acts on every trait.
    pub trait_prior: f64,
    /// `π_0`, the prior probability that an effect is absent, in [0, 1).
    pub null_prior: f64,
    pub shared_environment: SharedEnvironment,
    /// What the traits are: individual-level outcomes, or projected
    /// z-scores (RSS).
    pub response: IbssResponse,
}

/// How a correlation between traits from an environment they share is
/// handled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SharedEnvironment {
    /// The traits are taken as independent given the covariates.
    Ignore,
    /// Whiten the traits with this correlation.
    Known(f64),
    /// Whiten with the mean correlation between traits: first of the traits,
    /// then of the residuals of a fit with it (so that a pleiotropic effect
    /// the fit found is not taken for environment), and fit again.
    Estimate,
}

impl Default for MtSusieParams {
    fn default() -> Self {
        Self {
            num_components: 5,
            max_iter: 100,
            tol: 1e-3,
            prior_variance: 0.2,
            trait_prior: 0.5,
            null_prior: 0.5,
            shared_environment: SharedEnvironment::Ignore,
            response: IbssResponse::Individual,
        }
    }
}

/// A multi-trait SuSiE fit, with all `L` effects.
#[derive(Debug)]
pub struct MtSusieResult {
    /// `α_lj = P(effect l on variable j)`, L × p; each row sums to
    /// `1 - P(effect l absent)`.
    pub alpha: Vec<Vec<f64>>,
    /// `γ_ljt = P(effect l acts on trait t | it is on variable j)`, one
    /// p × m matrix per effect.
    pub gamma: Vec<DMatrix<f64>>,
    /// Posterior mean of effect `l` on trait `t` given variable `j` and
    /// trait `t` affected, one p × m matrix per effect.
    pub mu: Vec<DMatrix<f64>>,
    /// Its posterior variance, as `mu`.
    pub s2: Vec<DMatrix<f64>>,
    /// The z-scores `x_j'r_t / sqrt(x_j'x_j σ²_t)` each effect was last
    /// fitted to, on the partial residuals `r` of the others, as `mu`.
    pub z: Vec<DMatrix<f64>>,
    /// `1 - Π_l (1 - α_lj)`, per variable.
    pub pip: Vec<f64>,
    /// Residual variance per trait.
    pub sigma2: Vec<f64>,
    /// Intercept (the observed mean) per trait.
    pub intercept: Vec<f64>,
    /// ELBO after each sweep.
    pub elbo_trace: Vec<f64>,
    /// Whether the ELBO converged within the sweeps allowed.
    pub converged: bool,
    /// The correlation the traits were whitened by (0: not whitened).
    pub env_correlation: f64,
}

impl MtSusieResult {
    /// `α_lj γ_ljt`, the probability that effect `l` is on variable `j` and
    /// acts on trait `t`, per effect.
    pub fn trait_weights(&self, t: usize) -> Vec<Vec<f64>> {
        trait_weights(&self.alpha, &self.gamma, t)
    }

    /// `1 - Π_l (1 - α_lj γ_ljt)`: the probability that variable `j` acts
    /// on trait `t` through some effect, p × m.
    pub fn trait_pip(&self) -> DMatrix<f64> {
        let (p, m) = self.gamma.first().map_or((0, 0), |g| g.shape());
        let columns: Vec<f64> = (0..m)
            .flat_map(|t| crate::stats::pip(&self.trait_weights(t), p))
            .collect();
        DMatrix::from_vec(p, m, columns)
    }

    /// Posterior mean of every variable's effect on every trait,
    /// `Σ_l α_lj γ_ljt μ_ljt`, p × m.
    pub fn beta_mean(&self) -> DMatrix<f64> {
        let (p, m) = self.gamma.first().map_or((0, 0), |g| g.shape());
        let mut out = DMatrix::zeros(p, m);
        for ((a, g), mu) in self.alpha.iter().zip(&self.gamma).zip(&self.mu) {
            for t in 0..m {
                for j in 0..p {
                    out[(j, t)] += a[j] * g[(j, t)] * mu[(j, t)];
                }
            }
        }
        out
    }
}

/// One trait's constants.
struct TraitScale {
    /// `ω²_t`.
    prior_var: f64,
    /// The floor of the residual variance: var(y)/1e4.
    sigma2_min: f64,
    num_obs: usize,
    mean: f64,
    var: f64,
}

impl TraitScale {
    /// From the trait's observed values, or an error if it cannot be fitted.
    /// Projected z-scores (`rss`) are taken as they are: mean 0, variance 1.
    fn new(t: usize, obs: &[f64], prior_variance: f64, rss: bool) -> Result<Self> {
        let num_obs = obs.len();
        ensure!(
            !obs.iter().any(|v| v.is_infinite()),
            "trait {t} has infinite values"
        );
        ensure!(num_obs >= 2, "trait {t} has only {num_obs} observed values");
        ensure!(obs.iter().any(|&v| v != obs[0]), "trait {t} is constant");
        let (mean, var) = if rss {
            (0.0, 1.0)
        } else {
            let (mean, sd) = mean_sd_sample(obs);
            (mean, sd * sd)
        };
        Ok(Self {
            prior_var: prior_variance * var,
            sigma2_min: var / 1e4,
            num_obs,
            mean,
            var,
        })
    }
}

/// Fit multi-trait SuSiE to the traits `y` (n × m; NaN = missing) on the
/// design `x` (n × p, columns centred and scaled). A trait's missing samples
/// are left out of its residuals and its `x_j'x_j`.
pub fn fit_mt_susie(
    x: &DMatrix<f64>,
    y: &DMatrix<f64>,
    params: &MtSusieParams,
) -> Result<MtSusieResult> {
    let rss = params.response == IbssResponse::Rss;
    let whitened = |w: Whitening| -> Result<MtSusieResult> {
        let mut out = fit(x, &w.apply(y), None, params)?;
        out.env_correlation = w.rho;
        Ok(out)
    };
    // projected z-scores are on the standardized scale already
    let whitening = |rho: f64| {
        if rss {
            Whitening::standard(y.ncols(), rho)
        } else {
            Whitening::new(y, rho)
        }
    };
    match params.shared_environment {
        SharedEnvironment::Ignore => fit(x, y, None, params),
        SharedEnvironment::Known(rho) => whitened(whitening(rho)),
        SharedEnvironment::Estimate => {
            let w = whitening(mean_trait_correlation(y));
            let first = whitened(w.clone())?;
            // the first fit's residuals, back on the traits' scale
            let resid = w.invert(&(w.apply(y) - x * first.beta_mean()));
            let w = whitening(mean_trait_correlation(&resid));
            whitened(if rss { w } else { w.with_sd_of(&resid) })
        }
    }
}

/// [`fit_mt_susie`] with the covariates `w` (n × c, all observed) and an
/// intercept regressed out of each trait and the design over the samples the
/// trait is observed in, whichever those are: trait `t`'s design is
/// `M_t x`, with `M_t` the projection off the covariates on its samples.
/// The traits are taken as independent given the covariates
/// ([`SharedEnvironment::Ignore`]).
pub fn fit_mt_susie_given_covariates(
    x: &DMatrix<f64>,
    y: &DMatrix<f64>,
    w: &DMatrix<f64>,
    params: &MtSusieParams,
) -> Result<MtSusieResult> {
    ensure!(
        params.shared_environment == SharedEnvironment::Ignore
            && params.response == IbssResponse::Individual,
        "covariates go with individual-level traits, not whitened"
    );
    ensure!(
        w.nrows() == y.nrows(),
        "covariates have {} rows, y {}",
        w.nrows(),
        y.nrows()
    );
    let covariates = CovariateProjection::new(y, w);
    fit(x, &covariates.residuals(y), Some(&covariates), params)
}

/// For each group of traits observed in the same samples, an orthonormal
/// basis of the intercept and the covariates there.
pub(crate) struct CovariateProjection(Vec<(ObservedGroup, DMatrix<f64>)>);

impl CovariateProjection {
    pub(crate) fn new(y: &DMatrix<f64>, w: &DMatrix<f64>) -> Self {
        let z = w.clone().insert_column(0, 1.0);
        Self(
            observed_groups(y)
                .into_iter()
                .filter(|group| !group.rows.is_empty())
                .map(|group| {
                    let basis = orthonormal_basis(&z.select_rows(&group.rows));
                    (group, basis)
                })
                .collect(),
        )
    }

    /// `M_t m_t` for each trait's column `m_t` of `m`, NaN where it is not
    /// observed.
    pub(crate) fn residuals(&self, m: &DMatrix<f64>) -> DMatrix<f64> {
        let mut out = DMatrix::from_element(m.nrows(), m.ncols(), f64::NAN);
        for (group, basis) in &self.0 {
            let mut r = m.select_columns(&group.cols).select_rows(&group.rows);
            r -= basis * (basis.transpose() * &r);
            for (c, &t) in group.cols.iter().enumerate() {
                for (k, &i) in group.rows.iter().enumerate() {
                    out[(i, t)] = r[(k, c)];
                }
            }
        }
        out
    }

    /// `||M_t x_j||²`, p × m.
    fn sums_of_squares(&self, x: &DMatrix<f64>, m: usize) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(x.ncols(), m);
        for (group, basis) in &self.0 {
            let mut r = x.select_rows(&group.rows);
            r -= basis * (basis.transpose() * &r);
            for (j, col) in r.column_iter().enumerate() {
                let norm2 = col.norm_squared();
                for &t in &group.cols {
                    out[(j, t)] = norm2;
                }
            }
        }
        out
    }
}

/// An orthonormal basis of the columns of `z`, the directions its columns
/// repeat left out.
fn orthonormal_basis(z: &DMatrix<f64>) -> DMatrix<f64> {
    let mut z = z.clone();
    for mut c in z.column_iter_mut() {
        let norm = c.norm();
        if norm > 0.0 {
            c /= norm;
        }
    }
    let svd = z.svd(true, false);
    let kept: Vec<usize> = (0..svd.singular_values.len())
        .filter(|&k| svd.singular_values[k] > 1e-7 * svd.singular_values.max())
        .collect();
    svd.u.expect("u was asked for").select_columns(&kept)
}

/// The fit itself. `covariates`: regressed out of `y` already, and to be of
/// the design over each trait's samples.
fn fit(
    x: &DMatrix<f64>,
    y: &DMatrix<f64>,
    covariates: Option<&CovariateProjection>,
    params: &MtSusieParams,
) -> Result<MtSusieResult> {
    let (n, p) = x.shape();
    let m = y.ncols();
    ensure!(y.nrows() == n, "y has {} samples, x {n}", y.nrows());
    ensure!(p > 0 && m > 0, "no variables or no traits");
    let q = params.trait_prior;
    ensure!(q > 0.0 && q <= 1.0, "trait prior {q} not in (0, 1]");
    let rss = params.response == IbssResponse::Rss;
    let pi0 = params.null_prior;
    ensure!((0.0..1.0).contains(&pi0), "null prior {pi0} not in [0, 1)");
    let l_max = params.num_components.min(p);

    // traits centred on their observed samples, 0 where missing
    let mut mask = DMatrix::from_element(n, m, 1.0);
    let mut yc = y.clone();
    let mut scale = Vec::with_capacity(m);
    for t in 0..m {
        let obs: Vec<f64> = y
            .column(t)
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .collect();
        let s = TraitScale::new(t, &obs, params.prior_variance, rss)?;
        for i in 0..n {
            if y[(i, t)].is_nan() {
                yc[(i, t)] = 0.0;
                mask[(i, t)] = 0.0;
            } else {
                yc[(i, t)] -= s.mean;
            }
        }
        scale.push(s);
    }
    let any_missing = scale.iter().any(|s| s.num_obs < n);
    // d_jt = Σ_i x_ij² over trait t's observed samples, of its own design
    let d: DMatrix<f64> = match covariates {
        Some(c) => c.sums_of_squares(x, m),
        None => x.map(|v| v * v).tr_mul(&mask),
    };
    let log_pi = vec![((1.0 - pi0) / p as f64).ln(); p];

    let mut sigma2: Vec<f64> = scale.iter().map(|s| s.var).collect();
    let zeros = || DMatrix::<f64>::zeros(p, m);
    let mut alpha = vec![vec![0.0; p]; l_max];
    let mut gamma = vec![zeros(); l_max];
    let mut mu = vec![zeros(); l_max];
    let mut s2 = vec![zeros(); l_max];
    let mut z = vec![zeros(); l_max];
    let mut kl = vec![0.0; l_max];
    // X b_l per effect, of each trait's own design, and their sum
    let mut xb = vec![DMatrix::<f64>::zeros(n, m); l_max];
    let mut fitted = DMatrix::<f64>::zeros(n, m);
    // E||X b_lt||² - ||X E[b_lt]||² over trait t's observed samples
    let mut xb_var = vec![vec![0.0; m]; l_max];
    // X b on each trait's own samples, 0 elsewhere, and off the covariates
    // there; with yc the same, so is every residual r, and x'r is of the
    // trait's own design
    let masked = |r: DMatrix<f64>| match covariates {
        Some(c) => c.residuals(&r).map(|v| if v.is_nan() { 0.0 } else { v }),
        None if any_missing => r.component_mul(&mask),
        None => r,
    };

    let xt = x.transpose();
    let mut elbo_trace = Vec::with_capacity(params.max_iter);
    let mut converged = false;
    let mut lbf = zeros();
    for _ in 0..params.max_iter {
        for l in 0..l_max {
            fitted -= &xb[l];
            let xtr = &xt * (&yc - &fitted);
            for t in 0..m {
                let (s2t, v) = (sigma2[t], scale[t].prior_var);
                for j in 0..p {
                    let (zz, dd) = (xtr[(j, t)] / s2t, d[(j, t)] / s2t);
                    lbf[(j, t)] = ser_log_bf(zz, dd, v);
                    (mu[l][(j, t)], s2[l][(j, t)]) = ser_posterior(zz, dd, v);
                    z[l][(j, t)] = xtr[(j, t)] / (d[(j, t)] * s2t).sqrt();
                }
            }
            let ser = single_effect(&lbf, q, pi0, &log_pi);
            let mut b = zeros();
            let mut kl_l = -ser.log_marginal;
            for t in 0..m {
                let (mut fit, mut second) = (0.0, 0.0);
                for j in 0..p {
                    let w = ser.alpha[j] * ser.gamma[(j, t)];
                    let (mean, var) = (mu[l][(j, t)], s2[l][(j, t)]);
                    b[(j, t)] = w * mean;
                    fit += w * mean * xtr[(j, t)];
                    second += d[(j, t)] * w * (var + mean * mean);
                }
                kl_l += (fit - 0.5 * second) / sigma2[t];
                xb_var[l][t] = second;
            }
            kl[l] = kl_l;
            alpha[l] = ser.alpha;
            gamma[l] = ser.gamma;
            xb[l] = masked(x * &b);
            fitted += &xb[l];
            for (v, fit) in xb_var[l].iter_mut().zip(xb[l].column_iter()) {
                *v -= fit.norm_squared();
            }
        }

        let resid = &yc - &fitted;
        let mut elbo = -kl.iter().sum::<f64>();
        let mut er2 = vec![0.0; m];
        for t in 0..m {
            // E||y - Xβ||² = ||y - X β̄||² + Σ_l (E||X b_l||² - ||X b̄_l||²)
            er2[t] = resid.column(t).norm_squared() + xb_var.iter().map(|v| v[t]).sum::<f64>();
            let n_t = scale[t].num_obs as f64;
            elbo += -0.5 * n_t * (2.0 * std::f64::consts::PI * sigma2[t]).ln()
                - er2[t] / (2.0 * sigma2[t]);
        }
        let prev = elbo_trace.last().copied().unwrap_or(f64::NEG_INFINITY);
        elbo_trace.push(elbo);
        if elbo - prev < params.tol {
            converged = true;
            break;
        }
        if !rss {
            for t in 0..m {
                sigma2[t] = (er2[t] / scale[t].num_obs as f64).max(scale[t].sigma2_min);
            }
        }
    }

    let pip = crate::stats::pip(&alpha.iter().collect::<Vec<_>>(), p);
    Ok(MtSusieResult {
        alpha,
        gamma,
        mu,
        s2,
        z,
        pip,
        sigma2,
        intercept: scale.iter().map(|s| s.mean).collect(),
        elbo_trace,
        converged,
        env_correlation: 0.0,
    })
}
