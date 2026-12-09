//! NATTO: Nuisance-Adjusted Treatment-To-Outcome selection.
//!
//! Algorithm 1 of the chickpea paper for 0/1/2 dosages. Each variant is two
//! binary exposures (cuts `G >= 1` and `G >= 2`); each cut's effect is a Hájek
//! contrast (AIPW with constant arm regressions) of potential-outcome means with
//! its own cross-fitted logistic propensity; the two cuts are merged into one
//! effect by ABF weights and tested jointly by a Wald z; a single-effect
//! softmax selects one variant per round;
//! and the selection re-enters only the *propensity* models of the other
//! variants, as the confounder `eta_j = sum_{k != j} alpha_k theta_k G_k`. The
//! outcome is never residualized.

use super::abf::{aggregate, Aggregate};
use super::ipw::{estimate_aipw, z_score, Contrast};
use super::logistic::{crossfit_propensities, round6, CrossFit, FoldDesigns, Folds, LogitParams};
use crate::linalg::masked::{fill_missing_with_means, Masked, MaskedMatOps};
use crate::stats::{credible_set, mean_sd, mixture_mean_se, normalize_log_weights, pip};
use anyhow::{ensure, Result};
use log::{debug, info};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};
use std::borrow::Cow;
use std::sync::Arc;

/// Number of cut points of a 0/1/2 dosage.
pub const NUM_CUTS: usize = 2;

#[derive(Debug, Clone)]
pub struct NattoParams {
    /// Maximum number of selections `L` (rounds run: at most `L + 1`).
    pub num_components: usize,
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
    /// Ridge on the propensity coefficients (all but the intercept).
    pub ridge: f64,
    /// Newton iterations a propensity fit takes at most.
    pub propensity_max_iter: usize,
    /// A propensity fit stops once a Newton step changes the penalized
    /// log-likelihood by at most this times `1 + |log-likelihood|`. Later
    /// rounds' designs have near-flat directions (sparse eta levels), where
    /// 1e-8 stopped up to 0.1 in z short of the optimum; 1e-10 is within
    /// about 1e-3 with the f32 Hessian.
    pub propensity_tol: f64,
    pub seed: u64,
    /// Backfitting sweeps after the forward rounds (0 = off, Algorithm 1).
    pub backfit_sweeps: usize,
}

impl Default for NattoParams {
    fn default() -> Self {
        let logit = LogitParams::default();
        Self {
            num_components: 10,
            num_folds: 5,
            coverage: 0.95,
            clip: 0.01,
            cutoff: None,
            prior_sd_ratio: 0.2,
            min_arm: 10,
            max_eta_levels: 8,
            ridge: logit.ridge,
            propensity_max_iter: logit.max_iter,
            propensity_tol: logit.tol,
            seed: 42,
            backfit_sweeps: 0,
        }
    }
}

/// Estimates of one round, per variant.
#[derive(Debug, Clone)]
pub struct RoundStats {
    /// ABF-weighted effect of the cuts and its IJ se.
    pub theta: Vec<f64>,
    pub se: Vec<f64>,
    /// `theta / se` (0 where the variance is degenerate); anti-conservative
    /// under the null, as the weights favour the cut with the larger |z|.
    pub z: Vec<f64>,
    /// Joint Wald z of the cuts, with the sign of `theta`: the selection z.
    pub z_wald: Vec<f64>,
    /// `[cut][variant]`; NaN where the cut was dropped.
    pub theta_cut: [Vec<f64>; NUM_CUTS],
    pub se_cut: [Vec<f64>; NUM_CUTS],
    /// Per-cut z (0 where the variance is degenerate; the joint z leaves such a
    /// cut out, and is 0 when no cut is left).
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
    /// `theta[l][j]` and its IJ se from the round that selected effect `l`.
    pub effect_theta: Vec<Vec<f64>>,
    pub effect_se: Vec<Vec<f64>>,
    pub pip: Vec<f64>,
    /// Mean and sd of the effect over the alpha mixture of the selected
    /// effects (see [`mixture_mean_se`]); 0 without a selection.
    pub posterior_mean: Vec<f64>,
    pub posterior_se: Vec<f64>,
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
    /// `sum_k coef_k G_k` per sample, a missing call at its variant's mean.
    total: Vec<f64>,
    /// Samples (ascending) whose missing calls could put `total` in another
    /// level of some fold's coding: their eta is unknown, so later rounds
    /// leave them out as if they missed every variant's call.
    undetermined: Vec<usize>,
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

    /// Whether leaving variant `j`'s own term out changes no value at the
    /// precision the factor coding of `eta` uses (1e-6), so that `eta_j`
    /// codes, and its propensity designs are, as the full prediction's.
    fn own_term_vanishes(&self, j: usize, g_j: &[f64]) -> bool {
        self.total
            .iter()
            .zip(g_j)
            .all(|(&t, g)| round6(t - self.coef[j] * g) == round6(t))
    }
}

impl Prediction {
    /// `coef = alpha * theta`, `total = g coef`.
    fn new(shared: &Shared, alpha: &[f64], theta: &[f64]) -> Self {
        let coef: Vec<f64> = alpha.iter().zip(theta).map(|(a, t)| a * t).collect();
        let total: Vec<f64> = (shared.g.as_ref() * DVector::from_column_slice(&coef))
            .data
            .into();
        let undetermined = undetermined(shared, &coef, &total);
        Self {
            coef,
            total,
            undetermined,
        }
    }
}

/// The samples whose prediction `total = g coef` could fall in another level
/// of a fold's eta coding ([`Folds::codings`], as the designs use) had
/// their missing calls been any genotype in `0..=2` rather than the mean
/// fill. The level is monotone in `total`, so the lowest and highest values
/// the calls allow decide. Leaving out a variant's own term (eta_j) shifts the
/// codings slightly; they are not relearned per variant.
fn undetermined(shared: &Shared, coef: &[f64], total: &[f64]) -> Vec<usize> {
    // per sample with a missing call at a weighted variant: (low, high) shift
    let mut range: Vec<Option<(f64, f64)>> = vec![None; total.len()];
    for (j, (&c, rows)) in coef.iter().zip(&shared.missing).enumerate() {
        if c == 0.0 {
            continue;
        }
        let g_j = shared.col(j);
        for &i in rows {
            let (a, b) = (c * (0.0 - g_j[i]), c * (2.0 - g_j[i]));
            let r = range[i].get_or_insert((0.0, 0.0));
            r.0 += a.min(b);
            r.1 += a.max(b);
        }
    }
    if range.iter().all(Option::is_none) {
        return Vec::new();
    }
    let codings = shared
        .base
        .folds()
        .codings(total, shared.params.max_eta_levels);
    (0..total.len())
        .filter(|&i| {
            range[i].is_some_and(|(lo, hi)| {
                codings
                    .iter()
                    .any(|c| c.level(total[i] + lo) != c.level(total[i] + hi))
            })
        })
        .collect()
}

/// One selected single effect.
struct Effect {
    alpha: Vec<f64>,
    cs: Vec<usize>,
    pred: Prediction,
    /// The selecting round's estimates.
    theta: Vec<f64>,
    se: Vec<f64>,
}

struct VariantFit {
    agg: Aggregate,
    /// `(theta, IJ variance)` per cut; the influence functions are not kept.
    cuts: [Option<(f64, f64)>; NUM_CUTS],
}

/// Exposure of cut `c` (0-based): `G >= c + 1`.
#[inline]
pub fn exposed(g: f64, cut: usize) -> bool {
    g >= cut as f64 + 0.5
}

/// One variant's propensity coefficients: per cut, per fold.
type Starts = [Option<Vec<DVector<f64>>>; NUM_CUTS];

/// The outcome-free part of a fit on one set of samples: dosages, confounders,
/// folds, usable cuts and propensities. Shared by every trait fitted together.
struct Shared<'a> {
    /// Dosages, a missing call filled with its variant's observed mean: the
    /// value eta's predictions use.
    g: Cow<'a, DMatrix<f64>>,
    /// Per variant, its samples with a missing call (ascending): left out of
    /// its own propensity fits and contrasts, and of every variant's once an
    /// effect's prediction depends on that call.
    missing: Vec<Vec<usize>>,
    /// The folds' `[1, W]` designs, whose dense blocks every later design shares.
    base: FoldDesigns,
    cut_ok: Vec<[bool; NUM_CUTS]>,
    cutoff: f64,
    params: &'a NattoParams,
    logit: LogitParams,
}

impl<'a> Shared<'a> {
    /// `g` NaN where a call is missing.
    fn new(g: &'a DMatrix<f64>, w: &DMatrix<f64>, params: &'a NattoParams) -> Self {
        let (n, p) = g.shape();
        let cutoff = params.cutoff.unwrap_or_else(|| bonferroni_cutoff(p));
        let mut label: Vec<usize> = (0..n).map(|i| i % params.num_folds).collect();
        label.shuffle(&mut StdRng::seed_from_u64(params.seed));
        let folds = Folds::new(&label, params.num_folds);
        let cut_ok = (0..p)
            .map(|j| usable_cuts(dosages(g, j), &folds, params.min_arm))
            .collect();
        let missing: Vec<Vec<usize>> = (0..p)
            .map(|j| {
                let g_j = dosages(g, j);
                (0..n).filter(|&i| g_j[i].is_nan()).collect()
            })
            .collect();
        let g = if missing.iter().all(Vec::is_empty) {
            Cow::Borrowed(g)
        } else {
            let mut filled = g.clone();
            fill_missing_with_means(&mut filled);
            Cow::Owned(filled)
        };
        Self {
            g,
            missing,
            base: FoldDesigns::new(w, Arc::new(folds)),
            cut_ok,
            cutoff,
            params,
            logit: LogitParams {
                ridge: params.ridge,
                max_iter: params.propensity_max_iter,
                tol: params.propensity_tol,
            },
        }
    }

    fn col(&self, j: usize) -> &[f64] {
        dosages(&self.g, j)
    }

    /// Exposure of each usable cut of variant `j`; with `left_out` samples
    /// beyond its missing calls, a cut must still have `min_arm` samples in
    /// both arms of every training fold without them.
    fn arms(&self, j: usize, left_out: &[usize]) -> [Option<Vec<bool>>; NUM_CUTS] {
        let g_j = self.col(j);
        let ok = if left_out.len() > self.missing[j].len() {
            let mut g = g_j.to_vec();
            for &i in left_out {
                g[i] = f64::NAN;
            }
            usable_cuts(&g, self.base.folds(), self.params.min_arm)
        } else {
            [true; NUM_CUTS]
        };
        std::array::from_fn(|c| {
            (self.cut_ok[j][c] && ok[c]).then(|| g_j.iter().map(|&g| exposed(g, c)).collect())
        })
    }

    /// The fold designs on `W` and the `etas`.
    fn designs(&self, etas: &[Vec<f64>]) -> FoldDesigns {
        self.base.with_etas(etas, self.params.max_eta_levels)
    }

    /// The samples left out of variant `j`'s fits (ascending): its missing
    /// calls, and `undetermined` (ascending; those whose eta is unknown).
    fn left_out(&self, j: usize, undetermined: &[usize]) -> Cow<'_, [usize]> {
        if undetermined.is_empty() {
            return Cow::Borrowed(&self.missing[j]);
        }
        let mut rows: Vec<usize> = self.missing[j]
            .iter()
            .chain(undetermined)
            .copied()
            .collect();
        rows.sort_unstable();
        rows.dedup();
        Cow::Owned(rows)
    }

    /// Cross-fitted propensity of each cut with exposures `arms` on `designs`,
    /// clipped, with each cut's fold coefficients; the `left_out` samples are
    /// weighted 0. Fits start from `starts` (per cut, per fold).
    fn propensities(
        &self,
        arms: &[Option<Vec<bool>>; NUM_CUTS],
        starts: Option<&Starts>,
        designs: &FoldDesigns,
        left_out: &[usize],
    ) -> [Option<CrossFit>; NUM_CUTS] {
        let clip = self.params.clip;
        let weights = (!left_out.is_empty()).then(|| {
            let mut w = vec![1.0; self.g.nrows()];
            for &i in left_out {
                w[i] = 0.0;
            }
            w
        });
        crossfit_propensities(
            arms.each_ref().map(|a| a.as_deref()),
            weights.as_deref(),
            std::array::from_fn(|c| starts.and_then(|s| s[c].as_deref())),
            designs,
            &self.logit,
        )
        .map(|fit| {
            fit.map(|mut fit| {
                fit.e
                    .iter_mut()
                    .for_each(|v| *v = v.clamp(clip, 1.0 - clip));
                fit
            })
        })
    }
}

/// The default stopping cutoff on |z|: Bonferroni at level 0.05 over
/// `num_tests` variants, `qnorm(1 - 0.05 / (2 num_tests))`.
pub fn bonferroni_cutoff(num_tests: usize) -> f64 {
    Normal::new(0.0, 1.0)
        .expect("standard normal")
        .inverse_cdf(1.0 - 0.05 / (2.0 * num_tests as f64))
}

/// Variant `j`'s dosages (column-major: one contiguous slice).
fn dosages(g: &DMatrix<f64>, j: usize) -> &[f64] {
    let n = g.nrows();
    &g.as_slice()[j * n..(j + 1) * n]
}

/// One trait's outcome on its observed samples.
struct Outcome {
    /// Observed values, in sample order.
    y: Vec<f64>,
    /// Indices of the observed samples; `None` when every sample is observed.
    obs: Option<Vec<usize>>,
    /// ABF prior variance.
    w0: f64,
    /// Fewest observed samples in each arm of a cut that is estimated.
    min_arm: usize,
}

impl Outcome {
    /// Column `t` of the outcomes `y`.
    fn new(y: &Masked<DMatrix<f64>>, t: usize, params: &NattoParams) -> Result<Self> {
        let n = y.values.nrows();
        let obs: Vec<usize> = (0..n).filter(|&i| y.mask[(i, t)] > 0.0).collect();
        let min = 2 * params.num_folds;
        ensure!(
            obs.len() >= min,
            "only {} observed values, need at least {min}",
            obs.len()
        );
        let y_obs: Vec<f64> = obs.iter().map(|&i| y.values[(i, t)]).collect();
        ensure!(y_obs.iter().any(|&v| v != y_obs[0]), "outcome is constant");
        let (_, ysd) = mean_sd(&y_obs);
        Ok(Self {
            y: y_obs,
            obs: (obs.len() < n).then_some(obs),
            w0: (params.prior_sd_ratio * ysd).powi(2),
            min_arm: params.min_arm,
        })
    }

    /// Both cut contrasts of one variant on the observed samples, and their
    /// aggregate. A cut usable on all samples is left out when either arm has
    /// fewer than `min_arm` observed samples.
    /// `left_out`: samples (ascending) also left out, such as the variant's
    /// missing calls.
    fn fit(
        &self,
        arms: &[Option<Vec<bool>>; NUM_CUTS],
        props: &[Option<Vec<f64>>; NUM_CUTS],
        left_out: &[usize],
    ) -> VariantFit {
        // the trait's observed samples without the left-out ones
        let subset: Option<(Vec<usize>, Vec<f64>)> = (!left_out.is_empty()).then(|| {
            // both ascending: one merge pass
            let mut skip = left_out.iter().peekable();
            let mut kept = |i: usize| {
                while skip.next_if(|&&s| s < i).is_some() {}
                skip.peek() != Some(&&i)
            };
            match &self.obs {
                Some(obs) => obs
                    .iter()
                    .zip(&self.y)
                    .filter(|(&i, _)| kept(i))
                    .map(|(&i, &v)| (i, v))
                    .unzip(),
                None => self
                    .y
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| kept(i))
                    .map(|(i, &v)| (i, v))
                    .unzip(),
            }
        });
        let (obs, y) = match &subset {
            Some((obs, y)) => (Some(obs), y),
            None => (self.obs.as_ref(), &self.y),
        };
        let cuts: [Option<Contrast>; NUM_CUTS] = std::array::from_fn(|c| {
            let (a, e) = (arms[c].as_ref()?, props[c].as_ref()?);
            // No arm regressions: the Hájek contrast. A cross-fitted linear ridge
            // mu_a(W) was benchmarked and rejected (with a nonlinear W -> Y and an
            // imperfect propensity it inflated null z and doubled false
            // selections); the slot is kept for a non-parametric learner.
            Some(match obs {
                None => estimate_aipw(y, a, e, None),
                Some(obs) => {
                    let a: Vec<bool> = obs.iter().map(|&i| a[i]).collect();
                    let exposed = a.iter().filter(|&&x| x).count();
                    if exposed.min(a.len() - exposed) < self.min_arm {
                        return None;
                    }
                    let e: Vec<f64> = obs.iter().map(|&i| e[i]).collect();
                    estimate_aipw(y, &a, &e, None)
                }
            })
        });
        let agg = aggregate(&cuts.each_ref().map(Option::as_ref), self.w0);
        VariantFit {
            agg,
            cuts: cuts.map(|c| c.map(|c| (c.theta, c.ij_var()))),
        }
    }
}

/// One trait's rounds.
struct Ctx<'a> {
    shared: &'a Shared<'a>,
    /// Each variant's round-1 propensity coefficients (on `[1, W]`): later
    /// rounds' fits start there, their eta columns at 0.
    starts: &'a [Starts],
    out: &'a Outcome,
    /// Trait index when several traits are fitted together: their round logs
    /// are labelled and go to Debug; a lone trait's go to Info.
    trait_idx: Option<usize>,
}

impl Ctx<'_> {
    fn log(&self, msg: std::fmt::Arguments) {
        match self.trait_idx {
            None => info!("{msg}"),
            Some(t) => debug!("trait {t}: {msg}"),
        }
    }

    /// Estimate every variant with the given effects' predictions (own term
    /// left out) as extra propensity confounders. The variants whose own term
    /// vanishes at the coding's precision share the designs of the full
    /// predictions, built once.
    fn round(&self, preds: &[&Prediction], prior: &[f64]) -> RoundStats {
        let sh = self.shared;
        let p = sh.g.ncols();
        let vanishes: Vec<bool> = (0..p)
            .into_par_iter()
            .map(|j| preds.iter().all(|pr| pr.own_term_vanishes(j, sh.col(j))))
            .collect();
        // samples whose eta is unknown, left out of every variant's fits
        let mut undetermined: Vec<usize> = preds
            .iter()
            .flat_map(|pr| &pr.undetermined)
            .copied()
            .collect();
        undetermined.sort_unstable();
        undetermined.dedup();
        let full = vanishes.iter().any(|&v| v).then(|| {
            let totals: Vec<Vec<f64>> = preds.iter().map(|pr| pr.total.clone()).collect();
            sh.designs(&totals)
        });
        let fits: Vec<VariantFit> = (0..p)
            .into_par_iter()
            .map(|j| {
                let own;
                let designs = match &full {
                    Some(full) if vanishes[j] => full,
                    _ => {
                        let g_j = sh.col(j);
                        let etas: Vec<Vec<f64>> =
                            preds.iter().map(|pr| pr.without(j, g_j)).collect();
                        own = sh.designs(&etas);
                        &own
                    }
                };
                let left_out = sh.left_out(j, &undetermined);
                let arms = sh.arms(j, &left_out);
                let props = sh
                    .propensities(&arms, self.starts.get(j), designs, &left_out)
                    .map(|fit| fit.map(|fit| fit.e));
                self.out.fit(&arms, &props, &left_out)
            })
            .collect();
        round_stats(&fits, prior)
    }

    /// Single-effect selection from a round's Wald z-scores.
    fn select(&self, stats: &RoundStats, prior: &[f64]) -> Effect {
        let alpha = softmax_alpha(&stats.z_wald, prior);
        let cs = credible_set(&alpha, self.shared.params.coverage);
        let pred = Prediction::new(self.shared, &alpha, &stats.theta);
        Effect {
            alpha,
            cs,
            pred,
            theta: stats.theta.clone(),
            se: stats.se.clone(),
        }
    }
}

/// Round 1 of every trait: no selections yet, so each variant's propensities
/// depend on `W` only and are fitted once for all traits. Also each variant's
/// propensity coefficients, which start its later rounds' fits.
fn first_rounds(shared: &Shared, outs: &[&Outcome]) -> (Vec<RoundStats>, Vec<Starts>) {
    let p = shared.g.ncols();
    let (per_variant, starts): (Vec<Vec<VariantFit>>, Vec<Starts>) = (0..p)
        .into_par_iter()
        .map(|j| {
            let arms = shared.arms(j, &shared.missing[j]);
            let mut coefs: Starts = Default::default();
            let mut props: [Option<Vec<f64>>; NUM_CUTS] = Default::default();
            let fits = shared.propensities(&arms, None, &shared.base, &shared.missing[j]);
            for (c, fit) in fits.into_iter().enumerate() {
                if let Some(CrossFit { e, coef }) = fit {
                    props[c] = Some(e);
                    coefs[c] = Some(coef);
                }
            }
            (
                outs.iter()
                    .map(|o| o.fit(&arms, &props, &shared.missing[j]))
                    .collect(),
                coefs,
            )
        })
        .unzip();
    let mut by_trait: Vec<Vec<VariantFit>> = outs.iter().map(|_| Vec::with_capacity(p)).collect();
    for fits in per_variant {
        for (t, f) in fits.into_iter().enumerate() {
            by_trait[t].push(f);
        }
    }
    let prior = prior_excluding(p, std::iter::empty());
    let stats = by_trait.iter().map(|f| round_stats(f, &prior)).collect();
    (stats, starts)
}

/// Which cuts have at least `min_arm` samples in both arms of every training
/// fold, counting observed calls only (`g_j` NaN where missing).
fn usable_cuts(g_j: &[f64], folds: &Folds, min_arm: usize) -> [bool; NUM_CUTS] {
    std::array::from_fn(|c| {
        folds.train.iter().all(|tr| {
            let observed = tr.iter().filter(|&&i| !g_j[i].is_nan()).count();
            let e = tr.iter().filter(|&&i| exposed(g_j[i], c)).count();
            e >= min_arm && observed - e >= min_arm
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

/// Run NATTO on one outcome `y` (n; NaN = missing), dosages `g` (n × p, values
/// 0/1/2; NaN = a missing call) and measured confounders `w` (n × q; q may be
/// 0). The one-trait case of [`fit_natto_traits`].
///
/// Forward rounds select one effect each, as in Algorithm 1. With
/// `backfit_sweeps > 0`, each selected effect is then revisited in turn: its
/// selection is redone with the *other* effects' predictions in every
/// variant's propensity covariates, so an early selection that only stood in
/// for causal variants found later can be replaced (or dropped, if nothing
/// clears the cutoff). Sweeps stop when no credible set changes. A final round
/// with all effects gives the reported estimates.
pub fn fit_natto(
    y: &[f64],
    g: &DMatrix<f64>,
    w: &DMatrix<f64>,
    params: &NattoParams,
) -> Result<NattoResult> {
    let y = DMatrix::from_column_slice(y.len(), 1, y);
    fit_natto_traits(&y, g, w, params)?
        .pop()
        .expect("one result per trait")
}

/// Run NATTO on every column of `y` (n × m; NaN = missing) with the same
/// dosages and confounders, as [`fit_natto`] would one column at a time.
///
/// Everything that does not depend on the outcome is computed once: folds,
/// usable cuts and the round-1 propensities (which depend on `W` only). A
/// trait's missing samples are left out of its contrasts but not of the
/// propensity fits, which assumes the outcome is missing at random given
/// `(W, G)`. A sample with a missing call is left out of that variant's own
/// propensity fits and contrasts (which assumes calls are missing at random
/// given `W`), and, when that call could change the level of a selected
/// effect's eta, of every variant's fits in the later rounds. A trait that
/// cannot be fitted (constant, too few observed values) gets its own error;
/// the others are unaffected.
pub fn fit_natto_traits(
    y: &DMatrix<f64>,
    g: &DMatrix<f64>,
    w: &DMatrix<f64>,
    params: &NattoParams,
) -> Result<Vec<Result<NattoResult>>> {
    let (n, p) = g.shape();
    ensure!(
        y.nrows() == n,
        "y has {} samples, genotypes {}",
        y.nrows(),
        n
    );
    validate(g, w, params)?;
    let shared = Shared::new(g, w, params);
    info!(
        "natto: n={}, p={}, traits={}, cutoff |z|={:.3}, cut1 usable {}, cut2 usable {}",
        n,
        p,
        y.ncols(),
        shared.cutoff,
        shared.cut_ok.iter().filter(|c| c[0]).count(),
        shared.cut_ok.iter().filter(|c| c[1]).count()
    );

    let ym = Masked::<DMatrix<f64>>::from_nan(y)?;
    let outs: Vec<Result<Outcome>> = (0..y.ncols())
        .map(|t| {
            ensure!(
                y.column(t).iter().all(|v| !v.is_infinite()),
                "outcome has infinite values"
            );
            Outcome::new(&ym, t, params)
        })
        .collect();
    let ok: Vec<&Outcome> = outs.iter().filter_map(|o| o.as_ref().ok()).collect();
    let (firsts, starts) = if ok.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        first_rounds(&shared, &ok)
    };
    let mut firsts = firsts.into_iter();
    let jobs: Vec<Result<(Outcome, RoundStats)>> = outs
        .into_iter()
        .map(|o| o.map(|o| (o, firsts.next().expect("one round per fitted trait"))))
        .collect();
    let several = y.ncols() > 1;
    Ok(jobs
        .into_par_iter()
        .enumerate()
        .map(|(trait_idx, job)| {
            let (out, first) = job?;
            let ctx = Ctx {
                shared: &shared,
                starts: &starts,
                out: &out,
                trait_idx: several.then_some(trait_idx),
            };
            Ok(run(&ctx, first))
        })
        .collect())
}

/// The rounds of one trait, starting from its round-1 statistics.
fn run(ctx: &Ctx, first: RoundStats) -> NattoResult {
    let p = ctx.shared.g.ncols();
    let params = ctx.shared.params;
    let mut first = Some(first);
    let mut history = Vec::new();
    let mut effects: Vec<Effect> = Vec::new();

    // ── forward rounds ──────────────────────────────────────────────────
    for round in 1..=params.num_components + 1 {
        let prior = prior_excluding(p, effects.iter());
        let preds: Vec<&Prediction> = effects.iter().map(|e| &e.pred).collect();
        let stats = match first.take() {
            Some(stats) => stats,
            None => ctx.round(&preds, &prior),
        };
        let max_z = max_selectable_z(&stats);
        ctx.log(format_args!(
            "round {}: max selectable |z| = {:.3}",
            round, max_z
        ));
        history.push(stats);
        if round == params.num_components + 1 || max_z < ctx.shared.cutoff {
            break;
        }
        let stats = history.last().expect("pushed");
        let eff = ctx.select(stats, &prior);
        ctx.log(format_args!("round {}: credible set {:?}", round, eff.cs));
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
                if max_z < ctx.shared.cutoff {
                    ctx.log(format_args!(
                        "backfit {sweep}: effect {r} dropped (max |z| {max_z:.3})"
                    ));
                    effects.remove(r);
                    history.push(stats);
                    changed = true;
                    continue;
                }
                let eff = ctx.select(&stats, &prior);
                if sorted(&eff.cs) != sorted(&effects[r].cs) {
                    ctx.log(format_args!(
                        "backfit {sweep}: effect {r} {:?} -> {:?}",
                        effects[r].cs, eff.cs
                    ));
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
    let effect_theta: Vec<Vec<f64>> = effects.iter().map(|e| e.theta.clone()).collect();
    let effect_se: Vec<Vec<f64>> = effects.iter().map(|e| e.se.clone()).collect();
    let (posterior_mean, posterior_se) = if alpha.is_empty() {
        (vec![0.0; p], vec![0.0; p])
    } else {
        mixture_mean_se(&alpha, &effect_theta, &effect_se)
    };
    NattoResult {
        history,
        pip: pip(&alpha, p),
        alpha,
        effect_theta,
        effect_se,
        posterior_mean,
        posterior_se,
        credible_sets: effects.into_iter().map(|e| e.cs).collect(),
        cutoff: ctx.shared.cutoff,
        backfit_sweeps_run: sweeps_run,
    }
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
        .z_wald
        .iter()
        .zip(&stats.selectable)
        .filter(|(_, &s)| s)
        .map(|(z, _)| z.abs())
        .fold(0.0, f64::max)
}

fn validate(g: &DMatrix<f64>, w: &DMatrix<f64>, params: &NattoParams) -> Result<()> {
    let (n, p) = g.shape();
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
        w.iter().all(|v| v.is_finite()),
        "covariates have non-finite values"
    );
    ensure!(
        g.iter()
            .all(|&v| v == 0.0 || v == 1.0 || v == 2.0 || v.is_nan()),
        "dosages must be 0, 1 or 2 (NaN where missing)"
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
    ensure!(
        params.propensity_max_iter >= 1,
        "propensity_max_iter must be at least 1"
    );
    ensure!(
        params.propensity_tol.is_finite() && params.propensity_tol > 0.0,
        "propensity_tol must be positive and finite"
    );
    Ok(())
}

fn round_stats(fits: &[VariantFit], prior: &[f64]) -> RoundStats {
    let per_cut = |c: usize, f: &dyn Fn(&(f64, f64)) -> f64| -> Vec<f64> {
        fits.iter()
            .map(|v| v.cuts[c].as_ref().map_or(f64::NAN, f))
            .collect()
    };
    RoundStats {
        theta: fits.iter().map(|f| f.agg.theta).collect(),
        se: fits.iter().map(|f| f.agg.var.sqrt()).collect(),
        z: fits
            .iter()
            .map(|f| z_score(f.agg.theta, f.agg.var))
            .collect(),
        z_wald: fits.iter().map(|f| f.agg.z_wald).collect(),
        theta_cut: std::array::from_fn(|c| per_cut(c, &|&(t, _)| t)),
        se_cut: std::array::from_fn(|c| per_cut(c, &|&(_, v)| v.sqrt())),
        z_cut: std::array::from_fn(|c| per_cut(c, &|&(t, v)| z_score(t, v))),
        w_cut: std::array::from_fn(|c| fits.iter().map(|f| f.agg.weights[c]).collect()),
        selectable: prior.iter().map(|&x| x > 0.0).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::natto::logistic::FactorCoding;

    #[test]
    fn eta_leaves_out_own_term() {
        let pr = Prediction {
            coef: vec![0.5, 2.0],
            total: vec![0.5 * 1.0 + 2.0 * 2.0, 0.0],
            undetermined: vec![],
        };
        let e0 = pr.without(0, &[1.0, 0.0]);
        assert_eq!(e0, vec![4.0, 0.0]);
    }

    #[test]
    fn a_vanishing_own_term_codes_as_the_full_prediction() {
        let w = DMatrix::from_fn(40, 1, |i, _| (i % 7) as f64);
        let g_j: Vec<f64> = (0..40).map(|i| (i % 3) as f64).collect();
        let total: Vec<f64> = (0..40).map(|i| (i % 5) as f64 * 0.3).collect();
        let folds = Folds::new(&(0..40).map(|i| i % 2).collect::<Vec<_>>(), 2);
        let base = FoldDesigns::new(&w, Arc::new(folds));
        let designs = |eta: Vec<f64>| base.with_etas(&[eta], 8);
        let full = designs(total.clone());
        for (coef, vanishes) in [(1e-9, true), (0.3, false)] {
            let pr = Prediction {
                coef: vec![coef],
                total: total.clone(),
                undetermined: vec![],
            };
            assert_eq!(pr.own_term_vanishes(0, &g_j), vanishes);
            assert_eq!(designs(pr.without(0, &g_j)) == full, vanishes);
        }
    }

    #[test]
    fn excluded_prior_gets_zero_alpha() {
        let a = softmax_alpha(&[10.0, 1.0, 0.5], &[0.0, 0.5, 0.5]);
        assert_eq!(a[0], 0.0);
        assert!((a.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    /// Dosages (n × p, values 0/1/2) and three traits: `y0` driven by variant
    /// 3, `y1` by variant 12, `y2` = `y0` with every 4th sample missing.
    fn three_traits(n: usize, p: usize) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
        use rand_distr::{Distribution, StandardNormal};
        let mut rng = StdRng::seed_from_u64(7);
        let w = DMatrix::from_fn(n, 2, |_, _| StandardNormal.sample(&mut rng));
        let g = DMatrix::from_fn(n, p, |i, _| {
            let maf = 0.25 + 0.1 * (w[(i, 0)] > 0.0) as u8 as f64;
            (rand::RngExt::random::<f64>(&mut rng) < maf) as u8 as f64
                + (rand::RngExt::random::<f64>(&mut rng) < maf) as u8 as f64
        });
        let mut y = DMatrix::zeros(n, 3);
        for i in 0..n {
            let e0: f64 = StandardNormal.sample(&mut rng);
            let e1: f64 = StandardNormal.sample(&mut rng);
            y[(i, 0)] = 0.5 * g[(i, 3)] + 0.5 * w[(i, 0)] + e0;
            y[(i, 1)] = -0.5 * g[(i, 12)] + 0.5 * w[(i, 1)] + e1;
            y[(i, 2)] = if i % 4 == 0 { f64::NAN } else { y[(i, 0)] };
        }
        (y, g, w)
    }

    fn params() -> NattoParams {
        NattoParams {
            num_components: 3,
            backfit_sweeps: 1,
            ..Default::default()
        }
    }

    fn assert_same(a: &NattoResult, b: &NattoResult) {
        assert_eq!(a.credible_sets, b.credible_sets);
        assert_eq!(a.pip, b.pip);
        assert_eq!(a.history.len(), b.history.len());
        for (x, y) in a.history.iter().zip(&b.history) {
            assert_eq!(x.z_wald, y.z_wald);
            assert_eq!(x.theta, y.theta);
            assert_eq!(x.se, y.se);
        }
    }

    #[test]
    fn posterior_moments_mix_each_effects_selecting_round() {
        let (y, g, w) = three_traits(600, 20);
        let prm = NattoParams {
            backfit_sweeps: 0,
            ..params()
        };
        let y0: Vec<f64> = y.column(0).iter().copied().collect();
        let res = fit_natto(&y0, &g, &w, &prm).unwrap();
        assert!(!res.alpha.is_empty());
        // without backfitting, effect l is selected in round l + 1
        for l in 0..res.alpha.len() {
            assert_eq!(res.effect_theta[l], res.history[l].theta);
            assert_eq!(res.effect_se[l], res.history[l].se);
        }
        let (m, se) = mixture_mean_se(&res.alpha, &res.effect_theta, &res.effect_se);
        assert_eq!(res.posterior_mean, m);
        assert_eq!(res.posterior_se, se);
    }

    #[test]
    fn traits_fitted_together_equal_each_alone() {
        let (y, g, w) = three_traits(600, 20);
        let together = fit_natto_traits(&y, &g, &w, &params()).unwrap();
        for (t, res) in together.iter().enumerate() {
            let alone = fit_natto_traits(&y.columns(t, 1).into_owned(), &g, &w, &params())
                .unwrap()
                .remove(0);
            assert_same(res.as_ref().unwrap(), alone.as_ref().unwrap());
        }
        // the one-trait entry point is the same computation
        let single = fit_natto(
            &y.column(0).iter().copied().collect::<Vec<f64>>(),
            &g,
            &w,
            &params(),
        )
        .unwrap();
        assert_same(together[0].as_ref().unwrap(), &single);
    }

    #[test]
    fn missing_outcome_uses_observed_rows_with_shared_propensities() {
        let (y, g, w) = three_traits(600, 20);
        let res = fit_natto_traits(&y, &g, &w, &params()).unwrap();
        let first = res[2].as_ref().unwrap().first();
        let prm = params();
        let shared = Shared::new(&g, &w, &prm);
        let obs: Vec<usize> = (0..600).filter(|i| i % 4 != 0).collect();
        let y_obs: Vec<f64> = obs.iter().map(|&i| y[(i, 2)]).collect();
        for j in 0..20 {
            let arms = shared.arms(j, &[]);
            let props = shared
                .propensities(&arms, None, &shared.base, &[])
                .map(|fit| fit.map(|fit| fit.e));
            for c in 0..NUM_CUTS {
                let (Some(a), Some(e)) = (&arms[c], &props[c]) else {
                    assert!(first.theta_cut[c][j].is_nan());
                    continue;
                };
                let a_obs: Vec<bool> = obs.iter().map(|&i| a[i]).collect();
                let e_obs: Vec<f64> = obs.iter().map(|&i| e[i]).collect();
                let want = estimate_aipw(&y_obs, &a_obs, &e_obs, None);
                assert_eq!(first.theta_cut[c][j], want.theta, "variant {j} cut {c}");
                assert_eq!(first.se_cut[c][j], want.ij_var().sqrt());
            }
        }
    }

    #[test]
    fn a_missing_call_leaves_its_sample_out_of_that_variant_only() {
        // trait 2 also misses every 4th outcome, sample 300 among them
        let (y, g, w) = three_traits(600, 20);
        let missing = [5, 77, 300, 301];
        let mut gm = g.clone();
        for &i in &missing {
            gm[(i, 4)] = f64::NAN;
        }
        let prm = params();
        let full = fit_natto_traits(&y, &g, &w, &prm).unwrap();
        let masked = fit_natto_traits(&y, &gm, &w, &prm).unwrap();
        let (fa, fm) = (
            full[2].as_ref().unwrap().first(),
            masked[2].as_ref().unwrap().first(),
        );
        // round 1 of the other variants is unchanged
        for j in (0..20).filter(|&j| j != 4) {
            for c in 0..NUM_CUTS {
                assert_eq!(fa.theta_cut[c][j].to_bits(), fm.theta_cut[c][j].to_bits());
            }
        }
        // variant 4: propensities fitted without those samples, its contrast
        // on the samples observed in both the call and the outcome
        let shared = Shared::new(&gm, &w, &prm);
        let arms = shared.arms(4, &missing);
        let kept: Vec<usize> = (0..600)
            .filter(|&i| i % 4 != 0 && !missing.contains(&i))
            .collect();
        let y_k: Vec<f64> = kept.iter().map(|&i| y[(i, 2)]).collect();
        let props = shared
            .propensities(&arms, None, &shared.base, &missing)
            .map(|fit| fit.map(|fit| fit.e));
        let mut estimated = 0;
        for c in 0..NUM_CUTS {
            let (Some(a), Some(e)) = (&arms[c], &props[c]) else {
                continue;
            };
            let a_k: Vec<bool> = kept.iter().map(|&i| a[i]).collect();
            let e_k: Vec<f64> = kept.iter().map(|&i| e[i]).collect();
            let want = estimate_aipw(&y_k, &a_k, &e_k, None);
            assert_eq!(fm.theta_cut[c][4], want.theta, "cut {c}");
            assert_ne!(fm.theta_cut[c][4], fa.theta_cut[c][4], "cut {c}");
            estimated += 1;
        }
        assert!(estimated > 0);
        // weighted 0 is left out: the propensities equal a fit whose weights
        // drop those samples
        let weights: Vec<f64> = (0..600).map(|i| f64::from(!missing.contains(&i))).collect();
        let direct = crossfit_propensities(
            arms.each_ref().map(|a| a.as_deref()),
            Some(&weights),
            [None, None],
            &shared.base,
            &shared.logit,
        );
        for c in 0..NUM_CUTS {
            if let (Some(d), Some(e)) = (&direct[c], &props[c]) {
                let clipped: Vec<f64> =
                    d.e.iter()
                        .map(|v| v.clamp(prm.clip, 1.0 - prm.clip))
                        .collect();
                assert_eq!(&clipped, e);
            }
        }
    }

    #[test]
    fn a_sample_whose_eta_misses_a_call_is_left_out_of_later_rounds() {
        let (y, g, w) = three_traits(600, 20);
        let s = [10, 11, 250, 599];
        let mut gm = g.clone();
        for &i in &s {
            gm[(i, 3)] = f64::NAN;
        }
        let prm = params();
        let shared = Shared::new(&gm, &w, &prm);
        let ym = Masked::<DMatrix<f64>>::from_nan(&y).unwrap();
        let out = Outcome::new(&ym, 0, &prm).unwrap();
        let ctx = Ctx {
            shared: &shared,
            starts: &[],
            out: &out,
            trait_idx: None,
        };
        // an effect at variant 3: eta is unknown where its call is missing
        let mut alpha = vec![0.0; 20];
        alpha[3] = 1.0;
        let pred = Prediction::new(&shared, &alpha, &[0.5; 20]);
        assert_eq!(pred.undetermined, s);
        let stats = ctx.round(&[&pred], &[0.05; 20]);
        // variant 0 is fitted as if those samples missed its own call
        let j = 0;
        let designs = shared.designs(&[pred.without(j, shared.col(j))]);
        let arms = shared.arms(j, &[]);
        let props = |left_out: &[usize]| {
            shared
                .propensities(&arms, None, &designs, left_out)
                .map(|fit| fit.map(|fit| fit.e))
        };
        let (want, kept_all) = (
            out.fit(&arms, &props(&s), &s),
            out.fit(&arms, &props(&[]), &[]),
        );
        let mut estimated = 0;
        for c in 0..NUM_CUTS {
            let Some((theta, _)) = want.cuts[c] else {
                continue;
            };
            assert_eq!(stats.theta_cut[c][j].to_bits(), theta.to_bits(), "cut {c}");
            assert_ne!(theta, kept_all.cuts[c].unwrap().0, "cut {c}");
            estimated += 1;
        }
        assert!(estimated > 0);
    }

    #[test]
    fn only_a_missing_call_that_can_change_its_eta_level_leaves_a_sample_out() {
        let (_, g, w) = three_traits(600, 20);
        let s: Vec<usize> = (0..600).step_by(7).collect();
        let mut gm = g.clone();
        for &i in &s {
            gm[(i, 3)] = f64::NAN;
        }
        let prm = params();
        let shared = Shared::new(&gm, &w, &prm);
        // a diffuse effect over variants 0..10: eta has many values, coded in
        // quantile bins
        let alpha: Vec<f64> = (0..20).map(|j| if j < 10 { 0.1 } else { 0.0 }).collect();
        let theta = vec![0.5; 20];
        let pred = Prediction::new(&shared, &alpha, &theta);
        // brute force: some genotype at the missing call moves the sample to
        // another level in some fold's coding of the prediction
        let coef = 0.05;
        let fill = shared.col(3)[s[0]];
        let codings: Vec<FactorCoding> = shared
            .base
            .folds()
            .train
            .iter()
            .map(|tr| FactorCoding::learn(tr.iter().map(|&i| pred.total[i]), prm.max_eta_levels))
            .collect();
        let want: Vec<usize> = s
            .iter()
            .copied()
            .filter(|&i| {
                let t = pred.total[i];
                codings.iter().any(|c| {
                    [0.0, 1.0, 2.0]
                        .iter()
                        .any(|&g| c.level(t + coef * (g - fill)) != c.level(t))
                })
            })
            .collect();
        assert_eq!(pred.undetermined, want);
        assert!(
            !want.is_empty() && want.len() < s.len(),
            "{} of {}",
            want.len(),
            s.len()
        );
    }

    #[test]
    fn a_cut_thinned_by_left_out_samples_is_not_fitted() {
        let (_, g, w) = three_traits(600, 20);
        let prm = params();
        let shared = Shared::new(&g, &w, &prm);
        let (j, c) = (0..20)
            .flat_map(|j| (0..NUM_CUTS).map(move |c| (j, c)))
            .find(|&(j, c)| shared.cut_ok[j][c])
            .unwrap();
        // leave out all but min_arm - 1 of the exposed samples
        let exposed: Vec<usize> = (0..600).filter(|&i| exposed(g[(i, j)], c)).collect();
        let left_out = &exposed[prm.min_arm - 1..];
        assert!(shared.arms(j, &[])[c].is_some());
        assert!(shared.arms(j, left_out)[c].is_none());
    }

    #[test]
    fn a_cut_with_a_thin_observed_arm_is_left_out() {
        let (mut y, g, w) = three_traits(600, 20);
        // variant 0's usable cut with the fewest exposed samples
        let prm = params();
        let shared = Shared::new(&g, &w, &prm);
        let c = (0..NUM_CUTS).rev().find(|&c| shared.cut_ok[0][c]).unwrap();
        // trait 2 is missing at every exposed sample of that cut
        for i in 0..600 {
            if exposed(g[(i, 0)], c) {
                y[(i, 2)] = f64::NAN;
            }
        }
        let res = fit_natto_traits(&y, &g, &w, &prm).unwrap();
        let res = res[2].as_ref().unwrap();
        for st in &res.history {
            assert!(st.theta_cut[c][0].is_nan(), "cut {c} kept");
            assert!(st.theta.iter().all(|v| v.is_finite()));
            assert!(st.z_wald.iter().all(|v| v.is_finite()));
        }
        assert!(res.pip.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn unusable_traits_are_skipped_without_stopping_the_others() {
        let (mut y, g, w) = three_traits(600, 20);
        y.column_mut(1).fill(2.5); // constant
        for i in 0..600 {
            if i >= 5 {
                y[(i, 2)] = f64::NAN; // 5 observed
            }
        }
        let res = fit_natto_traits(&y, &g, &w, &params()).unwrap();
        assert!(res[0].is_ok());
        let e1 = res[1].as_ref().unwrap_err().to_string();
        assert!(e1.contains("constant"), "{e1}");
        let e2 = res[2].as_ref().unwrap_err().to_string();
        assert!(e2.contains("observed"), "{e2}");
        let alone = fit_natto(
            &y.column(0).iter().copied().collect::<Vec<f64>>(),
            &g,
            &w,
            &params(),
        )
        .unwrap();
        assert_same(res[0].as_ref().unwrap(), &alone);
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
