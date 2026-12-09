//! NATTO: Nuisance-Adjusted Treatment-To-Outcome selection.
//!
//! Algorithm 1 of the chickpea paper for 0/1/2 dosages. Each variant is two
//! binary exposures (cuts `G >= 1` and `G >= 2`); each cut's effect is a Hájek
//! contrast of potential-outcome means with its own cross-fitted logistic
//! propensity; the two cuts are merged by ABF weights into one z; a
//! single-effect softmax selects one variant per round; and the selection
//! re-enters only the *propensity* models of the other variants, as the
//! confounder `eta_j = sum_{k != j} alpha_k theta_k G_k`. The outcome is never
//! residualized.

use super::abf::{aggregate, normalize_log_weights, Aggregate};
use super::ipw::{hajek, z_score, Contrast};
use super::logistic::{crossfit_propensities, Folds};
use crate::candle_util::sgvb::cavi_susie::compute_pip;
use anyhow::{ensure, Result};
use log::info;
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};

/// Number of cut points of a 0/1/2 dosage.
pub const NUM_CUTS: usize = 2;

#[derive(Debug, Clone)]
pub struct NattoParams {
    /// Maximum number of selections `L` (rounds run: at most `L + 1`).
    pub max_effects: usize,
    pub num_folds: usize,
    /// Credible-set level `rho`.
    pub coverage: f64,
    /// Propensities are clipped to `[clip, 1 - clip]`.
    pub clip: f64,
    /// Stopping cutoff on `|z|`; `None` = `qnorm(1 - 0.05 / (2p))`.
    pub cutoff: Option<f64>,
    /// ABF prior sd of an effect, as a fraction of `sd(Y)`.
    pub prior_sd_ratio: f64,
    /// A cut is dropped if either arm has fewer samples in some training fold.
    pub min_arm: usize,
    /// `eta` enters as a factor of at most this many levels (else quantile bins).
    pub max_eta_levels: usize,
    pub ridge: f64,
    pub seed: u64,
    /// Backfitting sweeps after the forward rounds (0 = off, Algorithm 1).
    pub backfit_sweeps: usize,
}

impl Default for NattoParams {
    fn default() -> Self {
        Self {
            max_effects: 5,
            num_folds: 5,
            coverage: 0.95,
            clip: 0.01,
            cutoff: None,
            prior_sd_ratio: 0.2,
            min_arm: 10,
            max_eta_levels: 8,
            ridge: 1e-4,
            seed: 42,
            backfit_sweeps: 0,
        }
    }
}

/// Estimates of one round, per variant.
#[derive(Debug, Clone)]
pub struct RoundStats {
    pub theta: Vec<f64>,
    pub se: Vec<f64>,
    pub z: Vec<f64>,
    /// `[cut][variant]`; NaN where the cut was dropped.
    pub theta_cut: [Vec<f64>; NUM_CUTS],
    pub se_cut: [Vec<f64>; NUM_CUTS],
    /// Per-cut z (0 where the variance is degenerate, as for the aggregate).
    pub z_cut: [Vec<f64>; NUM_CUTS],
    pub w_cut: [Vec<f64>; NUM_CUTS],
    /// Prior still positive at the start of the round.
    pub selectable: Vec<bool>,
}

#[derive(Debug, Clone)]
pub struct NattoResult {
    /// One entry per round run; the last is the one reported.
    pub history: Vec<RoundStats>,
    /// `alpha[l][j]`, one row per selected effect (after backfitting).
    pub alpha: Vec<Vec<f64>>,
    /// Credible set of each effect (variant indices, by decreasing alpha).
    pub credible_sets: Vec<Vec<usize>>,
    pub pip: Vec<f64>,
    pub cutoff: f64,
    pub backfit_sweeps_run: usize,
}

impl NattoResult {
    pub fn last(&self) -> &RoundStats {
        self.history.last().expect("at least one round")
    }
    pub fn first(&self) -> &RoundStats {
        &self.history[0]
    }
}

/// One selected effect, as it enters later propensity models.
struct Prediction {
    /// `alpha_k theta_k` per variant.
    coef: Vec<f64>,
    /// `sum_k coef_k G_k` per sample.
    total: Vec<f64>,
}

impl Prediction {
    /// `eta_j`: the prediction without variant `j`'s own term (Lemma 1).
    fn without(&self, j: usize, g_j: &[f64]) -> Vec<f64> {
        self.total
            .iter()
            .zip(g_j)
            .map(|(t, g)| t - self.coef[j] * g)
            .collect()
    }
}

impl Prediction {
    /// `coef = alpha * theta`, `total = g coef`.
    fn new(g: &DMatrix<f64>, alpha: &[f64], theta: &[f64]) -> Self {
        let coef: Vec<f64> = alpha.iter().zip(theta).map(|(a, t)| a * t).collect();
        let total = (g * DVector::from_column_slice(&coef)).data.into();
        Self { coef, total }
    }
}

/// One selected single effect.
struct Effect {
    alpha: Vec<f64>,
    cs: Vec<usize>,
    pred: Prediction,
}

struct VariantFit {
    agg: Aggregate,
    cuts: [Option<Contrast>; NUM_CUTS],
}

/// Exposure of cut `c` (0-based): `G >= c + 1`.
#[inline]
pub fn exposed(g: f64, cut: usize) -> bool {
    g >= cut as f64 + 0.5
}

/// Inputs shared by every variant's fit in a round.
struct Ctx<'a> {
    y: &'a [f64],
    g: &'a DMatrix<f64>,
    w: &'a DMatrix<f64>,
    folds: &'a Folds,
    cut_ok: &'a [[bool; NUM_CUTS]],
    /// ABF prior variance.
    w0: f64,
    params: &'a NattoParams,
}

impl Ctx<'_> {
    fn col(&self, j: usize) -> &[f64] {
        let n = self.g.nrows();
        &self.g.as_slice()[j * n..(j + 1) * n]
    }

    /// Estimate every variant with the given effects' predictions (own term
    /// left out) as extra propensity confounders.
    fn round(&self, preds: &[&Prediction], prior: &[f64]) -> RoundStats {
        let p = self.g.ncols();
        let fits: Vec<VariantFit> = (0..p)
            .into_par_iter()
            .map(|j| {
                let g_j = self.col(j);
                let etas: Vec<Vec<f64>> = preds.iter().map(|pr| pr.without(j, g_j)).collect();
                self.fit_variant(j, &etas)
            })
            .collect();
        round_stats(&fits, prior)
    }

    /// Single-effect selection from a round's z-scores.
    fn select(&self, stats: &RoundStats, prior: &[f64]) -> Effect {
        let alpha = softmax_alpha(&stats.z, prior);
        let cs = credible_set(&alpha, self.params.coverage);
        let pred = Prediction::new(self.g, &alpha, &stats.theta);
        Effect { alpha, cs, pred }
    }

    fn fit_variant(&self, j: usize, etas: &[Vec<f64>]) -> VariantFit {
        let g_j = self.col(j);
        let cut_ok = self.cut_ok[j];
        let arms: [Option<Vec<bool>>; NUM_CUTS] = std::array::from_fn(|c| {
            cut_ok[c].then(|| g_j.iter().map(|&g| exposed(g, c)).collect())
        });
        let props = crossfit_propensities(
            arms.each_ref().map(|a| a.as_deref()),
            self.w,
            etas,
            self.folds,
            self.params.max_eta_levels,
            self.params.ridge,
        );
        let clip = self.params.clip;
        let cuts: [Option<Contrast>; NUM_CUTS] = std::array::from_fn(|c| {
            let (a, e) = (arms[c].as_ref()?, props[c].as_ref()?);
            let e: Vec<f64> = e.iter().map(|v| v.clamp(clip, 1.0 - clip)).collect();
            Some(hajek(self.y, a, &e))
        });
        let agg = aggregate(&cuts.each_ref().map(Option::as_ref), self.w0);
        VariantFit { agg, cuts }
    }
}

/// Which cuts have at least `min_arm` samples in both arms of every training fold.
fn usable_cuts(g_j: &[f64], folds: &Folds, min_arm: usize) -> [bool; NUM_CUTS] {
    std::array::from_fn(|c| {
        folds.train.iter().all(|tr| {
            let e = tr.iter().filter(|&&i| exposed(g_j[i], c)).count();
            e >= min_arm && tr.len() - e >= min_arm
        })
    })
}

fn softmax_alpha(z: &[f64], prior: &[f64]) -> Vec<f64> {
    let lw: Vec<f64> = z
        .iter()
        .zip(prior)
        .map(|(&z, &p)| {
            if p > 0.0 {
                p.ln() + 0.5 * z * z
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    normalize_log_weights(&lw).unwrap_or_else(|| vec![0.0; z.len()])
}

/// Smallest set of variants whose alpha sums to at least `coverage`. Variants
/// with zero alpha (excluded by an earlier round) never enter.
pub fn credible_set(alpha: &[f64], coverage: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..alpha.len()).filter(|&j| alpha[j] > 0.0).collect();
    order.sort_by(|&a, &b| alpha[b].total_cmp(&alpha[a]));
    let mut cum = 0.0;
    let mut cs = Vec::new();
    for j in order {
        cs.push(j);
        cum += alpha[j];
        if cum >= coverage {
            break;
        }
    }
    cs
}

/// Run NATTO on one outcome `y` (n), dosages `g` (n × p, values 0/1/2) and
/// measured confounders `w` (n × q; q may be 0).
///
/// Forward rounds select one effect each, as in Algorithm 1. With
/// `backfit_sweeps > 0`, each selected effect is then revisited in turn: its
/// selection is redone with the *other* effects' predictions in every
/// variant's propensity covariates, so an early selection that only stood in
/// for causal variants found later can be replaced (or dropped, if nothing
/// clears the cutoff). Sweeps stop when no credible set changes. A final round
/// with all effects gives the reported estimates.
pub fn natto(
    y: &[f64],
    g: &DMatrix<f64>,
    w: &DMatrix<f64>,
    params: &NattoParams,
) -> Result<NattoResult> {
    let (n, p) = g.shape();
    validate(y, g, w, params)?;

    let cutoff = params.cutoff.unwrap_or_else(|| {
        Normal::new(0.0, 1.0)
            .expect("standard normal")
            .inverse_cdf(1.0 - 0.05 / (2.0 * p as f64))
    });
    let ybar = y.iter().sum::<f64>() / n as f64;
    let ysd = (y.iter().map(|v| (v - ybar) * (v - ybar)).sum::<f64>() / n as f64).sqrt();
    ensure!(ysd > 0.0, "outcome is constant");
    let w0 = (params.prior_sd_ratio * ysd).powi(2);

    let mut label: Vec<usize> = (0..n).map(|i| i % params.num_folds).collect();
    label.shuffle(&mut StdRng::seed_from_u64(params.seed));
    let folds = Folds::new(&label, params.num_folds);

    // column-major: variant j's dosages are one contiguous slice
    let col = |j: usize| &g.as_slice()[j * n..(j + 1) * n];
    let cut_ok: Vec<[bool; NUM_CUTS]> = (0..p)
        .map(|j| usable_cuts(col(j), &folds, params.min_arm))
        .collect();
    info!(
        "natto: n={}, p={}, cutoff |z|={:.3}, cut1 usable {}, cut2 usable {}",
        n,
        p,
        cutoff,
        cut_ok.iter().filter(|c| c[0]).count(),
        cut_ok.iter().filter(|c| c[1]).count()
    );

    let ctx = Ctx {
        y,
        g,
        w,
        folds: &folds,
        cut_ok: &cut_ok,
        w0,
        params,
    };
    let mut history = Vec::new();
    let mut effects: Vec<Effect> = Vec::new();

    // ── forward rounds ──────────────────────────────────────────────────
    for round in 1..=params.max_effects + 1 {
        let prior = prior_excluding(p, effects.iter());
        let preds: Vec<&Prediction> = effects.iter().map(|e| &e.pred).collect();
        let stats = ctx.round(&preds, &prior);
        let max_z = max_selectable_z(&stats);
        info!("round {}: max selectable |z| = {:.3}", round, max_z);
        history.push(stats);
        if round == params.max_effects + 1 || max_z < cutoff {
            break;
        }
        let stats = history.last().expect("pushed");
        let eff = ctx.select(stats, &prior);
        info!("round {}: credible set {:?}", round, eff.cs);
        effects.push(eff);
    }

    // ── backfitting sweeps ──────────────────────────────────────────────
    let mut sweeps_run = 0;
    if params.backfit_sweeps > 0 && !effects.is_empty() {
        for sweep in 1..=params.backfit_sweeps {
            sweeps_run = sweep;
            let mut changed = false;
            let mut r = 0;
            while r < effects.len() {
                let others = effects
                    .iter()
                    .enumerate()
                    .filter(|&(l, _)| l != r)
                    .map(|(_, e)| e);
                let prior = prior_excluding(p, others.clone());
                let preds: Vec<&Prediction> = others.map(|e| &e.pred).collect();
                let stats = ctx.round(&preds, &prior);
                let max_z = max_selectable_z(&stats);
                if max_z < cutoff {
                    info!("backfit {sweep}: effect {r} dropped (max |z| {max_z:.3})");
                    effects.remove(r);
                    history.push(stats);
                    changed = true;
                    continue;
                }
                let eff = ctx.select(&stats, &prior);
                if sorted(&eff.cs) != sorted(&effects[r].cs) {
                    info!(
                        "backfit {sweep}: effect {r} {:?} -> {:?}",
                        effects[r].cs, eff.cs
                    );
                    changed = true;
                }
                effects[r] = eff;
                history.push(stats);
                r += 1;
            }
            if !changed {
                break;
            }
        }
        // final round: every variant adjusted for all effects
        let prior = prior_excluding(p, effects.iter());
        let preds: Vec<&Prediction> = effects.iter().map(|e| &e.pred).collect();
        history.push(ctx.round(&preds, &prior));
    }

    let alpha: Vec<Vec<f64>> = effects.iter().map(|e| e.alpha.clone()).collect();
    Ok(NattoResult {
        history,
        pip: compute_pip(&alpha, p),
        alpha,
        credible_sets: effects.into_iter().map(|e| e.cs).collect(),
        cutoff,
        backfit_sweeps_run: sweeps_run,
    })
}

fn sorted(v: &[usize]) -> Vec<usize> {
    let mut s = v.to_vec();
    s.sort_unstable();
    s
}

/// Uniform prior, zero on every variant in the given effects' credible sets.
fn prior_excluding<'a>(p: usize, effects: impl Iterator<Item = &'a Effect>) -> Vec<f64> {
    let mut prior = vec![1.0 / p as f64; p];
    for e in effects {
        for &j in &e.cs {
            prior[j] = 0.0;
        }
    }
    prior
}

/// Largest |z| among selectable variants (0 if none, below any cutoff).
fn max_selectable_z(stats: &RoundStats) -> f64 {
    stats
        .z
        .iter()
        .zip(&stats.selectable)
        .filter(|(_, &s)| s)
        .map(|(z, _)| z.abs())
        .fold(0.0, f64::max)
}

fn validate(y: &[f64], g: &DMatrix<f64>, w: &DMatrix<f64>, params: &NattoParams) -> Result<()> {
    let (n, p) = g.shape();
    ensure!(y.len() == n, "y has {} samples, genotypes {}", y.len(), n);
    ensure!(
        w.nrows() == n,
        "covariates have {} rows, expected {}",
        w.nrows(),
        n
    );
    ensure!(p > 0, "no variants");
    ensure!(params.num_folds >= 2, "need at least 2 folds");
    ensure!(
        n >= 2 * params.num_folds,
        "need at least {} samples, got {}",
        2 * params.num_folds,
        n
    );
    ensure!(
        y.iter().all(|v| v.is_finite()),
        "outcome has non-finite values"
    );
    ensure!(
        w.iter().all(|v| v.is_finite()),
        "covariates have non-finite values"
    );
    ensure!(
        g.iter().all(|&v| v == 0.0 || v == 1.0 || v == 2.0),
        "dosages must be 0, 1 or 2"
    );
    ensure!(
        (0.0..0.5).contains(&params.clip),
        "clip must be in [0, 0.5), got {}",
        params.clip
    );
    ensure!(
        params.coverage > 0.0 && params.coverage < 1.0,
        "coverage must be in (0, 1), got {}",
        params.coverage
    );
    ensure!(
        params.cutoff.is_none_or(|c| c > 0.0),
        "cutoff must be positive"
    );
    ensure!(
        params.prior_sd_ratio > 0.0,
        "prior_sd_ratio must be positive"
    );
    ensure!(
        params.max_eta_levels >= 2,
        "max_eta_levels must be at least 2"
    );
    Ok(())
}

fn round_stats(fits: &[VariantFit], prior: &[f64]) -> RoundStats {
    let per_cut = |c: usize, f: &dyn Fn(&Contrast) -> f64| -> Vec<f64> {
        fits.iter()
            .map(|v| v.cuts[c].as_ref().map_or(f64::NAN, f))
            .collect()
    };
    RoundStats {
        theta: fits.iter().map(|f| f.agg.theta).collect(),
        se: fits.iter().map(|f| f.agg.var.sqrt()).collect(),
        z: fits.iter().map(|f| f.agg.z).collect(),
        theta_cut: std::array::from_fn(|c| per_cut(c, &|ct| ct.theta)),
        se_cut: std::array::from_fn(|c| per_cut(c, &|ct| ct.ij_var().sqrt())),
        z_cut: std::array::from_fn(|c| per_cut(c, &|ct| z_score(ct.theta, ct.ij_var()))),
        w_cut: std::array::from_fn(|c| fits.iter().map(|f| f.agg.weights[c]).collect()),
        selectable: prior.iter().map(|&x| x > 0.0).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eta_leaves_out_own_term() {
        let pr = Prediction {
            coef: vec![0.5, 2.0],
            total: vec![0.5 * 1.0 + 2.0 * 2.0, 0.0],
        };
        let e0 = pr.without(0, &[1.0, 0.0]);
        assert_eq!(e0, vec![4.0, 0.0]);
    }

    #[test]
    fn credible_set_smallest() {
        let cs = credible_set(&[0.1, 0.7, 0.2], 0.85);
        assert_eq!(cs, vec![1, 2]);
        // never pads the set with zero-probability (excluded) variants
        let cs = credible_set(&[0.0, 0.6, 0.4 - 1e-12], 0.999_999_999_999_9);
        assert_eq!(cs, vec![1, 2]);
    }

    #[test]
    fn excluded_prior_gets_zero_alpha() {
        let a = softmax_alpha(&[10.0, 1.0, 0.5], &[0.0, 0.5, 0.5]);
        assert_eq!(a[0], 0.0);
        assert!((a.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rare_homozygote_cut_dropped() {
        let mut g = vec![0.0; 100];
        for v in g.iter_mut().take(40) {
            *v = 1.0;
        }
        g[0] = 2.0;
        let fold: Vec<usize> = (0..100).map(|i| i % 5).collect();
        assert_eq!(usable_cuts(&g, &Folds::new(&fold, 5), 10), [true, false]);
    }
}
