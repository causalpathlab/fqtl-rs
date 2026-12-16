//! The single-effect step of multi-trait SuSiE
//! ([`crate::susie::multi_trait`]) and NATTO ([`crate::natto`]), and the
//! correlation the covariates leave between traits.
//!
//! An effect is on variable `j` with prior `π_j`, or absent with prior `π_0`.
//! Given variable `j`, it acts on each trait with probability `q`,
//! independently, conditioned on acting on at least one: the affected set `T`
//! has prior `q^|T| (1 - q)^(m - |T|) / (1 - (1 - q)^m)`, `T` non-empty. With
//! the traits independent given the covariates, set `T`'s likelihood ratio
//! against no effect is the product of its traits' single-trait Bayes factors
//! `ABF_jt`, and averaging over the sets gives, with `ℓ_jt = log ABF_jt`,
//! `x_jt = ℓ_jt + logit q` and `d_j = Σ_t softplus(x_jt)`:
//!
//! - `log BF_j = c_q + d_j + log(1 - e^(-d_j))`,
//!   `c_q = m log(1 - q) - log(1 - (1 - q)^m)`;
//! - `γ_jt = P(trait t affected | j) = σ(x_jt) / (1 - e^(-d_j))`;
//! - `α_j = π_j BF_j / (π_0 + Σ_k π_k BF_k)`.
//!
//! Everything is in logarithms, with no enumeration of the `2^m - 1` sets.
//! At `q = 1` every effect acts on every trait: `BF_j = Π_t ABF_jt` and
//! `γ_jt = 1`. With one trait, `q` drops out and `BF_j = ABF_j1`: the
//! single-trait step.

use crate::linalg::masked::{Masked, MaskedMatOps};
use crate::stats::log_sum_exp;
use anyhow::Result;
use nalgebra::DMatrix;

/// Below this `d_j`, `log(1 - e^(-d_j))` is computed from `log d_j`, which
/// stays finite where `d_j` itself underflows (no evidence on any trait).
const SMALL_D: f64 = 1e-4;

/// `log(1 + e^x)`, without overflow or loss of the tail.
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `log softplus(x)`, finite where `softplus(x)` underflows: there
/// `softplus(x) = e^x (1 - e^x / 2 + ...)`, and below -30 the correction is
/// under 1e-13.
fn log_softplus(x: f64) -> f64 {
    if x < -30.0 {
        x
    } else {
        softplus(x).ln()
    }
}

/// `log(1 - e^(-d))` for `d > 0`.
fn log1mexp(d: f64) -> f64 {
    if d > std::f64::consts::LN_2 {
        (-(-d).exp()).ln_1p()
    } else {
        (-(-d).exp_m1()).ln()
    }
}

/// `c_q = m log(1 - q) - log(1 - (1 - q)^m)`: the log Bayes factor's constant.
fn log_bf_const(q: f64, m: usize) -> f64 {
    let a = m as f64 * (-q).ln_1p();
    a - (-a.exp_m1()).ln()
}

/// One effect's posterior over variables and traits.
#[derive(Debug, Clone)]
pub struct SingleEffect {
    /// `log BF_j`, the multi-trait log Bayes factor of each variable.
    pub log_bf: Vec<f64>,
    /// `α_j = P(effect on variable j | data)`; sums to `1 - P(no effect)`.
    pub alpha: Vec<f64>,
    /// `γ_jt = P(trait t affected | effect on variable j, data)`, p × m.
    pub gamma: DMatrix<f64>,
    /// `log(π_0 + Σ_j π_j BF_j)`: the effect's log evidence against none.
    pub log_marginal: f64,
}

/// The single-effect step from the per-trait log Bayes factors `lbf`
/// (variables × traits), the trait prior `q` (in (0, 1]), the prior of no
/// effect `pi0` (in [0, 1)) and each variable's log prior `log_pi`
/// (`ln π_j`; `-inf` for a variable that cannot be selected).
pub fn single_effect(lbf: &DMatrix<f64>, q: f64, pi0: f64, log_pi: &[f64]) -> SingleEffect {
    let (log_bf, gamma) = over_trait_sets(lbf, q);
    let (alpha, log_marginal) = select(&log_bf, pi0, log_pi);
    SingleEffect {
        log_bf,
        alpha,
        gamma,
        log_marginal,
    }
}

/// The average over the sets of traits an effect may act on: `log BF_j` and
/// `γ_jt` from the per-trait log Bayes factors `lbf` (variables × traits) and
/// the trait prior `q`.
pub(crate) fn over_trait_sets(lbf: &DMatrix<f64>, q: f64) -> (Vec<f64>, DMatrix<f64>) {
    let (p, m) = lbf.shape();
    assert!(q > 0.0 && q <= 1.0, "trait prior {q} not in (0, 1]");
    let mut log_bf = vec![0.0; p];
    let mut gamma = DMatrix::zeros(p, m);
    if q == 1.0 || m == 1 {
        // only the set of all traits
        for (j, b) in log_bf.iter_mut().enumerate() {
            *b = lbf.row(j).sum();
        }
        gamma.fill(1.0);
        return (log_bf, gamma);
    }
    let c_q = log_bf_const(q, m);
    let logit_q = q.ln() - (-q).ln_1p();
    let mut x = vec![0.0; m];
    for j in 0..p {
        for (t, xt) in x.iter_mut().enumerate() {
            *xt = lbf[(j, t)] + logit_q;
        }
        let d: f64 = x.iter().map(|&v| softplus(v)).sum();
        // d + log(1 - e^-d), and log(1 - e^-d)
        let (log_sum, log_norm) = if d >= SMALL_D {
            let ln = log1mexp(d);
            (d + ln, ln)
        } else {
            // log d from the logs of the terms; (1 - e^-d)/d = 1 - d/2 + d²/6
            let ld = log_sum_exp(&x.iter().map(|&v| log_softplus(v)).collect::<Vec<_>>());
            let ln = ld - d / 2.0 + d * d / 24.0;
            (d + ln, ln)
        };
        log_bf[j] = c_q + log_sum;
        for (t, &xt) in x.iter().enumerate() {
            // log σ(x) = -softplus(-x)
            gamma[(j, t)] = (-softplus(-xt) - log_norm).exp().min(1.0);
        }
    }
    (log_bf, gamma)
}

/// The selection `α_j = π_j BF_j / (π_0 + Σ_k π_k BF_k)` from the Bayes
/// factors, and the log of that sum.
pub(crate) fn select(log_bf: &[f64], pi0: f64, log_pi: &[f64]) -> (Vec<f64>, f64) {
    assert!((0.0..1.0).contains(&pi0), "null prior {pi0} not in [0, 1)");
    assert_eq!(log_pi.len(), log_bf.len(), "one prior per variable");
    let mut terms: Vec<f64> = log_pi.iter().zip(log_bf).map(|(a, b)| a + b).collect();
    terms.push(pi0.ln());
    let log_marginal = log_sum_exp(&terms);
    let alpha = terms[..log_bf.len()]
        .iter()
        .map(|v| (v - log_marginal).exp())
        .collect();
    (alpha, log_marginal)
}

/// Per effect, `α_lj γ_ljt`: the probability that it is on variable `j` and
/// acts on trait `t`.
pub(crate) fn trait_weights(alpha: &[Vec<f64>], gamma: &[DMatrix<f64>], t: usize) -> Vec<Vec<f64>> {
    (alpha.iter().zip(gamma))
        .map(|(a, g)| a.iter().zip(&g.column(t)).map(|(a, g)| a * g).collect())
        .collect()
}

/// The correlation left between traits, in absolute value.
pub struct TraitCorrelation {
    /// Its typical size: the root mean square over the pairs of traits.
    pub typical: f64,
    /// The pair with the largest one, and its size; none when no pair has
    /// enough samples in common.
    pub closest: Option<(usize, usize, f64)>,
}

/// The correlation between the traits' residuals `resid` (samples × traits;
/// NaN = missing) over the samples each pair has in common, `num_regressed`
/// covariates and an intercept regressed out. Its square is less what chance
/// gives (as the adjusted R²), and the mean over pairs is weighted by their
/// degrees of freedom. A joint fit takes the traits as independent given the
/// covariates; a shared environment they miss raises this, and so do shared
/// genetic effects.
pub fn trait_correlation(resid: &DMatrix<f64>, num_regressed: usize) -> Result<TraitCorrelation> {
    let resid = Masked::<DMatrix<f64>>::from_nan(resid)?.center_columns()?;
    // over the samples two traits share: their products, the count, and the
    // first's sum of squares
    let (cross, count) = resid.tr_mul(&resid)?;
    let square = resid.sq_tr_mul_mask(&resid.mask)?;
    let (mut sum, mut weight) = (0.0, 0.0);
    let mut closest: Option<(usize, usize, f64)> = None;
    for t in 0..resid.values.ncols() {
        for s in 0..t {
            let df = count[(s, t)] - num_regressed as f64 - 1.0;
            let scale = square[(s, t)] * square[(t, s)];
            if df > 1.0 && scale > 0.0 {
                let r2 = cross[(s, t)] * cross[(s, t)] / scale;
                let adjusted = 1.0 - (1.0 - r2) * df / (df - 1.0);
                sum += df * adjusted;
                weight += df;
                let size = adjusted.clamp(0.0, 1.0).sqrt();
                if closest.is_none_or(|c| size > c.2) {
                    closest = Some((s, t, size));
                }
            }
        }
    }
    let typical = if weight > 0.0 {
        (sum / weight).clamp(0.0, 1.0).sqrt()
    } else {
        0.0
    };
    Ok(TraitCorrelation { typical, closest })
}
