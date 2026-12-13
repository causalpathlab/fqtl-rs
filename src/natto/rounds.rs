//! NATTO (Nuisance effect Accumulator to Test Treatment Outcome): selection rounds.
//!
//! Algorithm 1 of the chickpea paper for 0/1/2 dosages. Each variant is two
//! binary exposures (cuts `G >= 1` and `G >= 2`); each cut's effect is an AIPW
//! contrast of potential-outcome means with its own cross-fitted logistic
//! propensity and a cross-fitted expected outcome on the same covariates
//! (`W` and the selected effects' `eta`); the two cuts are merged into one
//! effect by ABF weights and tested jointly by a Wald z of their
//! overlap-weighted contrasts (below); a single-effect softmax selects one
//! variant per round;
//! and the selection re-enters only the *propensity* models of the other
//! variants, as the confounder `eta_j = sum_{k != j} alpha_k theta_k G_k`. The
//! outcome is never residualized.
//!
//! Both arms use one expected outcome `m = E[Y | W, eta]` (`mu_1 = mu_0 = m`),
//! for the selection z and the reported effect alike. Under the null it is
//! the right one, so the null z is calibrated if either the propensity or the
//! expected outcome is right (the test is doubly robust under the null). The
//! reported effect is consistent only if the propensity is right; a wrong
//! propensity biases it. The expected outcome is kernel ridge on a fixed set
//! of random features, an approximation that need not converge to the true
//! `m`. The contrast is normalized AIPW (each arm's weights sum to one),
//! asymptotically equal to the plain form `mean((A - e)(Y - m) / (e (1 - e)))`.
//! With [`Estimator::Hajek`] the expected outcome is a constant: the Hájek
//! contrast.
//!
//! Reported and tested contrasts differ in their weights. The reported effect
//! is the IPW-weighted contrast above (the average effect, on the samples
//! whose propensity is inside `[trim, 1 - trim]`). The Wald z that selects and
//! stops is of the overlap-weighted contrasts, weights `A (1 - e)` and
//! `(1 - A) e`, on every sample: their target is zero exactly when the IPW
//! one is, and bounded weights keep the IJ variance from resting on the few
//! samples with `1/e` near `1/trim`, which made the null z heavy-tailed at
//! QTL sample sizes. A cut whose smaller arm has an effective size under
//! overlap weights below [`NattoParams::min_arm_ess`] is neither reported
//! nor tested.
//!
//! The joint Wald test uses the cut covariance estimated from the influence
//! functions. Where the `G >= 2` arm is small (about 25 homozygotes), that
//! estimate is noisy and the test runs a little large: on 2000 null
//! simulations (n = 2000, 40 variants) the rate of false credible sets was
//! 6.1% at the 5% Bonferroni cutoff, 4.75% with [`Estimator::Hajek`].
//! A larger `min_arm_ess` lowers it at a large cost in recessive power, and
//! a pooled residual variance, though calibrated there, is not robust to a
//! variance that differs by genotype or ancestry, so neither is the default.

use super::abf::{aggregate, Aggregate};
use super::expected::{Features, KernelRidge};
use super::ipw::{estimate_aipw, estimate_overlap, overlap_ess, z_score, Contrast};
use super::logistic::{crossfit_propensities, round6, CrossFit, FoldDesigns, Folds, LogitParams};
use crate::genomics::alleles::exposed;
use crate::linalg::masked::{fill_missing_with_means, Masked, MaskedMatOps};
use crate::linalg::rand::mix_seed;
use crate::linalg::traits::MatOps;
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

/// A variant's own term in `eta` is left in the shared expected outcome's
/// inputs when its largest value, `2 |alpha_j theta_j|`, is at most this
/// fraction of `sd(eta)`; otherwise the variant gets its own fit. This is an
/// approximation: the expected outcome must not depend on the variant's own
/// term, which would absorb part of its effect; at this size the shrinkage is
/// negligible.
const OWN_TERM_TOL: f64 = 1e-3;

/// Salt of the expected outcome's random features' seed (apart from the
/// folds').
const RFF_SALT: u64 = 0x0052_4646;

/// How each cut's contrast adjusts for the outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Estimator {
    /// AIPW with cross-fitted kernel-ridge expected outcomes.
    #[default]
    Aipw,
    /// A constant expected outcome: the Hájek contrast.
    Hajek,
}

#[derive(Debug, Clone)]
pub struct NattoParams {
    /// Maximum number of selections `L` (rounds run: at most `L + 1`).
    pub num_components: usize,
    pub num_folds: usize,
    /// Credible-set level `rho`.
    pub coverage: f64,
    /// A cut's samples with a propensity outside `[trim, 1 - trim]` are
    /// dropped from its contrast (not clipped: a clipped propensity is wrong),
    /// so the cut estimates the effect in its overlap population, which can
    /// differ between cuts, variants and rounds.
    pub trim: f64,
    /// In a later round, a cut is set aside when more than this fraction of
    /// its samples are dropped that round 1 (propensity on `W` alone) kept.
    /// Those come from the selected effects' eta, as for a
    /// proxy in LD with one, whose overlap is then too small to stand for the
    /// samples; trimming that `W` alone causes, such as an allele absent from
    /// one ancestry, never sets a cut aside.
    pub max_trimmed: f64,
    /// Stopping cutoff on `|z|`; `None` = `qnorm(1 - 0.05 / (2p))`.
    pub cutoff: Option<f64>,
    /// ABF prior sd of an effect, as a fraction of `sd(Y)`.
    pub prior_sd_ratio: f64,
    /// A cut is dropped if either arm has fewer samples in some training fold.
    pub min_arm: usize,
    /// A cut is dropped if its smaller arm's effective size under overlap
    /// weights, `(sum w)^2 / sum w^2` with `w = 1 - e` exposed and `e`
    /// unexposed, is below this; it uses no outcome.
    pub min_arm_ess: f64,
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
    /// Backfitting sweeps after the forward rounds (default 5, stopping early
    /// once no credible set changes; 0 = off, Algorithm 1's forward rounds
    /// only).
    pub backfit_sweeps: usize,
    pub estimator: Estimator,
}

impl Default for NattoParams {
    fn default() -> Self {
        let logit = LogitParams::default();
        Self {
            num_components: 10,
            num_folds: 5,
            coverage: 0.95,
            trim: 0.01,
            max_trimmed: 0.05,
            cutoff: None,
            prior_sd_ratio: 0.2,
            min_arm: 10,
            min_arm_ess: 20.0,
            max_eta_levels: 8,
            ridge: logit.ridge,
            propensity_max_iter: logit.max_iter,
            propensity_tol: logit.tol,
            seed: 42,
            backfit_sweeps: 5,
            estimator: Estimator::default(),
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
    /// Joint Wald z of the cuts' overlap-weighted contrasts, with the sign of
    /// `theta`: the selection z.
    pub z_wald: Vec<f64>,
    /// `[cut][variant]`; NaN where the cut was dropped.
    pub theta_cut: [Vec<f64>; NUM_CUTS],
    pub se_cut: [Vec<f64>; NUM_CUTS],
    /// Per-cut z (0 where the variance is degenerate; the joint z leaves such a
    /// cut out, and is 0 when no cut is left).
    pub z_cut: [Vec<f64>; NUM_CUTS],
    pub w_cut: [Vec<f64>; NUM_CUTS],
    /// Prior still positive at the start of the round, and a usable cut
    /// (finite se).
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
    /// Mean and sd of the effect over the alpha mixture of the selected
    /// effects, each with the theta and IJ se of the round that selected it
    /// (see [`mixture_mean_se`]); 0 without a selection.
    pub posterior_mean: Vec<f64>,
    pub posterior_se: Vec<f64>,
    pub cutoff: f64,
    pub backfit_sweeps_run: usize,
}

/// One trait's fit in one block.
pub struct TraitFit {
    pub block: usize,
    pub trait_idx: usize,
    pub res: NattoResult,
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
    /// Cuts set aside for too many extreme propensities.
    set_aside: usize,
    agg: Aggregate,
    /// `(theta, IJ variance)` per cut; the influence functions are not kept.
    cuts: [Option<(f64, f64)>; NUM_CUTS],
}

/// `v` at `rows` (all of it for `None`).
fn gather<'a, T: Clone>(v: &'a [T], rows: Option<&[usize]>) -> Cow<'a, [T]> {
    match rows {
        None => Cow::Borrowed(v),
        Some(rows) => Cow::Owned(rows.iter().map(|&i| v[i].clone()).collect()),
    }
}

/// Whether a propensity is inside `[trim, 1 - trim]` (and `(0, 1)`): its
/// sample stays in the cut's contrast.
fn inside(e: f64, trim: f64) -> bool {
    e > 0.0 && e < 1.0 && e >= trim && e <= 1.0 - trim
}

/// One cut's cross-fitted propensity per sample, with the samples (ascending)
/// whose propensity is outside `[trim, 1 - trim]`: those its contrast drops.
struct Propensity {
    e: Vec<f64>,
    trimmed: Vec<usize>,
}

impl Propensity {
    fn new(e: Vec<f64>, trim: f64) -> Self {
        let trimmed = (0..e.len()).filter(|&i| !inside(e[i], trim)).collect();
        Self { e, trimmed }
    }
}

/// Per cut, its propensity (`None`: not estimated).
type Propensities = [Option<Propensity>; NUM_CUTS];

/// Per cut, its round-1 trimmed samples (`None`: no baseline, never set aside).
type Baseline = [Option<Vec<usize>>; NUM_CUTS];

/// No baseline: round 1, or a variant without a round 1.
const NO_BASELINE: Baseline = [None, None];

/// One variant's propensity coefficients: per cut, per fold.
type Starts = [Option<Vec<DVector<f64>>>; NUM_CUTS];

/// What later rounds take from a variant's round 1 (propensities on `W`).
#[derive(Default)]
struct RoundOne {
    /// Propensity coefficients (on `[1, W]`): later rounds' fits start there,
    /// their eta columns at 0.
    starts: Starts,
    /// Per cut, its trimmed samples (ascending), the baseline of
    /// [`NattoParams::max_trimmed`]; `None` when the cut was not fitted.
    trimmed: Baseline,
}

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
    /// Measured confounders, standardized: the expected outcome's inputs with
    /// the etas.
    w_std: DMatrix<f64>,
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
            w_std: w.scale_columns(),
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

    /// The expected outcome's features on the standardized `W` and the
    /// `etas`, each centered and divided by `scale` (its full prediction's
    /// sd), so that an eta that is a small part of its prediction stays small.
    fn features(&self, etas: &[Vec<f64>], scale: &[f64]) -> Features {
        let (n, q) = self.w_std.shape();
        let mut z = self.w_std.clone().resize_horizontally(q + etas.len(), 0.0);
        for (k, (eta, &sd)) in etas.iter().zip(scale).enumerate() {
            let (mean, _) = mean_sd(eta);
            let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
            for i in 0..n {
                z[(i, q + k)] = (eta[i] - mean) * inv;
            }
        }
        Features::new(z, mix_seed(self.params.seed, RFF_SALT))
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
    /// with each cut's fold coefficients; the `left_out` samples are
    /// weighted 0. Fits start from `starts` (per cut, per fold).
    fn propensities(
        &self,
        arms: &[Option<Vec<bool>>; NUM_CUTS],
        starts: Option<&Starts>,
        designs: &FoldDesigns,
        left_out: &[usize],
    ) -> [Option<CrossFit>; NUM_CUTS] {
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
    /// Indices of the observed samples; `None` when every sample is observed.
    obs: Option<Vec<usize>>,
    /// Every sample's value, NaN where missing.
    y_all: Vec<f64>,
    /// ABF prior variance.
    w0: f64,
    /// Fewest observed samples in each arm of a cut that is estimated.
    min_arm: usize,
    /// See [`NattoParams::min_arm_ess`].
    min_arm_ess: f64,
    /// A cut's samples with a propensity outside `[trim, 1 - trim]` are dropped.
    trim: f64,
    /// See [`NattoParams::max_trimmed`].
    max_trimmed: f64,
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
            y_all: (0..n)
                .map(|i| {
                    if y.mask[(i, t)] > 0.0 {
                        y.values[(i, t)]
                    } else {
                        f64::NAN
                    }
                })
                .collect(),
            obs: (obs.len() < n).then_some(obs),
            w0: (params.prior_sd_ratio * ysd).powi(2),
            min_arm: params.min_arm,
            min_arm_ess: params.min_arm_ess,
            trim: params.trim,
            max_trimmed: params.max_trimmed,
        })
    }

    /// The observed samples (ascending) without `skip` (ascending).
    fn rows_without(&self, skip: &[usize]) -> Vec<usize> {
        let mut skip = skip.iter().peekable();
        let mut kept = |i: usize| {
            while skip.next_if(|&&s| s < i).is_some() {}
            skip.peek() != Some(&&i)
        };
        match &self.obs {
            Some(obs) => obs.iter().copied().filter(|&i| kept(i)).collect(),
            None => (0..self.y_all.len()).filter(|&i| kept(i)).collect(),
        }
    }

    /// Both cut contrasts of one variant on the observed samples, and their
    /// aggregate. Each cut drops its samples with a propensity outside
    /// `[trim, 1 - trim]`, and is set aside when more than `max_trimmed` of
    /// its samples are dropped that its `base_trimmed` (round 1's trimmed
    /// samples; `None`: never set aside) does not hold, or, on a subset, when
    /// either arm has fewer than `min_arm` samples. A cut is also dropped when
    /// its smaller arm's effective size under overlap weights is below
    /// `min_arm_ess` ([`overlap_ess`]). Each kept cut is reported by its
    /// trimmed IPW contrast and tested by its overlap contrast on all `n`
    /// samples ([`estimate_overlap`]), which needs no trimming.
    /// `left_out`: samples (ascending) also left out, such as the variant's
    /// missing calls. `mu`: the expected outcomes, per sample.
    fn fit(
        &self,
        arms: &[Option<Vec<bool>>; NUM_CUTS],
        props: &Propensities,
        left_out: &[usize],
        mu: Option<&[f64]>,
        base_trimmed: &Baseline,
    ) -> VariantFit {
        // the trait's observed samples without the left-out ones; `None`:
        // every sample
        let obs = (self.obs.is_some() || !left_out.is_empty()).then(|| self.rows_without(left_out));
        let n = obs.as_ref().map_or(self.y_all.len(), Vec::len);
        let sample = |k: usize| obs.as_ref().map_or(k, |o| o[k]);
        let mut set_aside = 0;
        // the outcome and expected outcome on the n samples, for every cut
        let y_n = gather(&self.y_all, obs.as_deref());
        let m_n = mu.map(|m| gather(m, obs.as_deref()));
        // per cut, its reported (IPW) and tested (overlap) contrasts
        let cuts: [Option<(Contrast, Contrast)>; NUM_CUTS] = std::array::from_fn(|c| {
            let (a, p) = (arms[c].as_ref()?, props[c].as_ref()?);
            let e = &p.e;
            // the cut's trimmed samples among its n
            let dropped: Cow<[usize]> = match &obs {
                None => Cow::Borrowed(&p.trimmed),
                Some(o) => Cow::Owned(
                    p.trimmed
                        .iter()
                        .copied()
                        .filter(|i| o.binary_search(i).is_ok())
                        .collect(),
                ),
            };
            if let Some(base) = &base_trimmed[c] {
                // trimmed now but not in round 1
                let newly = dropped
                    .iter()
                    .filter(|i| base.binary_search(i).is_err())
                    .count();
                if newly as f64 > self.max_trimmed * n as f64 {
                    set_aside += 1;
                    return None;
                }
            }
            let (a_n, e_n) = (gather(a, obs.as_deref()), gather(e, obs.as_deref()));
            if overlap_ess(&a_n, &e_n) < self.min_arm_ess {
                return None;
            }
            let test = || estimate_overlap(&y_n, &a_n, &e_n, m_n.as_deref());
            if obs.is_none() && dropped.is_empty() {
                let effect = estimate_aipw(&self.y_all, a, e, mu.map(|m| (m, m)));
                return Some((effect, test()));
            }
            // positions among the n samples of the ones kept
            let mut skip = dropped.iter().peekable();
            let kept: Vec<usize> = (0..n)
                .filter(|&k| {
                    let i = sample(k);
                    while skip.next_if(|&&d| d < i).is_some() {}
                    skip.peek() != Some(&&i)
                })
                .collect();
            let rows: Vec<usize> = kept.iter().map(|&k| sample(k)).collect();
            let a: Vec<bool> = rows.iter().map(|&i| a[i]).collect();
            let exposed = a.iter().filter(|&&x| x).count();
            if exposed.min(a.len() - exposed) < self.min_arm.max(1) {
                return None;
            }
            let at = |v: &[f64]| -> Vec<f64> { rows.iter().map(|&i| v[i]).collect() };
            let m = mu.map(at);
            let contrast =
                estimate_aipw(&at(&self.y_all), &a, &at(e), m.as_deref().map(|m| (m, m)));
            Some((contrast.spread(&kept, n), test()))
        });
        let agg = aggregate(
            &cuts.each_ref().map(|c| c.as_ref().map(|(e, t)| (e, t))),
            self.w0,
        );
        VariantFit {
            set_aside,
            agg,
            cuts: cuts.map(|c| c.map(|(c, _)| (c.theta, c.ij_var()))),
        }
    }
}

/// One trait's rounds.
struct Ctx<'a> {
    shared: &'a Shared<'a>,
    /// Each variant's round 1.
    round_one: &'a [RoundOne],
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
    /// left out) as extra covariates of its propensity and expected outcome.
    /// The variants whose own term vanishes at the coding's precision share
    /// the propensity designs of the full predictions, built once; those whose
    /// own term is negligible ([`OWN_TERM_TOL`]) share one expected outcome.
    fn round(&self, inp: &RoundInputs, prior: &[f64]) -> RoundStats {
        let p = self.shared.g.ncols();
        // AIPW: the observed samples whose eta is known, and their shared
        // expected outcome
        let shared_mu = (self.shared.params.estimator == Estimator::Aipw).then(|| {
            let rows = self.out.rows_without(&inp.undetermined);
            let m = self.shared_expected(inp, &rows, None);
            if m.is_none() {
                self.log(format_args!(
                    "a fold has no observed sample to train the expected outcome: Hájek contrasts"
                ));
            }
            let own = (0..p).filter(|&j| !inp.own_term_negligible(j)).count();
            debug!("{own} of {p} variants fit their own expected outcome");
            (rows, m)
        });
        let fits: Vec<VariantFit> = (0..p)
            .into_par_iter()
            .map(|j| {
                let ex = self.exposures(inp, j);
                let own;
                let m: Option<&[f64]> = match &shared_mu {
                    None => None,
                    Some((_, m)) if inp.own_term_negligible(j) => m.as_deref(),
                    Some((rows, _)) => {
                        own = self.shared_expected(inp, rows, Some(j));
                        own.as_deref()
                    }
                };
                let base = self.round_one.get(j).map_or(&NO_BASELINE, |r| &r.trimmed);
                self.out.fit(&ex.arms, &ex.props, &ex.left_out, m, base)
            })
            .collect();
        let set_aside: usize = fits.iter().map(|f| f.set_aside).sum();
        if set_aside > 0 {
            self.log(format_args!(
                "{set_aside} cuts set aside: propensities newly outside [{}, {}] (not on W \
                 alone) for over {}% of their samples",
                self.out.trim,
                1.0 - self.out.trim,
                100.0 * self.out.max_trimmed
            ));
        }
        round_stats(&fits, prior)
    }

    /// Variant `j`'s exposures, propensities and left-out samples in
    /// the round of `inp`.
    fn exposures(&self, inp: &RoundInputs, j: usize) -> Exposures {
        let sh = self.shared;
        let own;
        let (designs, starts) = if inp.first {
            // as in `first_rounds`
            (&sh.base, None)
        } else {
            let designs = match &inp.full {
                Some(full) if inp.vanishes[j] => full,
                _ => {
                    own = sh.designs(&inp.etas(Some(j), sh.col(j)));
                    &own
                }
            };
            (designs, self.round_one.get(j).map(|r| &r.starts))
        };
        let left_out = sh.left_out(j, &inp.undetermined).into_owned();
        let arms = sh.arms(j, &left_out);
        let props = sh
            .propensities(&arms, starts, designs, &left_out)
            .map(|fit| fit.map(|fit| Propensity::new(fit.e, sh.params.trim)));
        Exposures {
            arms,
            props,
            left_out,
        }
    }

    /// The expected outcome shared by both arms, on `W` and the etas (without
    /// variant `j`'s own term, if given), fitted to the samples `rows`; `None`
    /// (the Hájek contrast) when some fold has none of them to train on.
    fn shared_expected(
        &self,
        inp: &RoundInputs,
        rows: &[usize],
        j: Option<usize>,
    ) -> Option<Vec<f64>> {
        let sh = self.shared;
        let features = inp.features(sh, j);
        KernelRidge::fit_predict(&features, rows, sh.base.folds(), &self.out.y_all)
    }

    /// Single-effect selection from the Wald z-scores of a round, over its
    /// selectable variants only.
    fn select(&self, stats: &RoundStats, prior: &[f64]) -> Effect {
        let sh = self.shared;
        let prior: Vec<f64> = (prior.iter().zip(&stats.selectable))
            .map(|(&p, &ok)| if ok { p } else { 0.0 })
            .collect();
        let alpha = softmax_alpha(&stats.z_wald, &prior);
        let cs = credible_set(&alpha, sh.params.coverage);
        let (theta, se) = (stats.theta.clone(), stats.se.clone());
        let pred = Prediction::new(sh, &alpha, &theta);
        Effect {
            alpha,
            cs,
            pred,
            theta,
            se,
        }
    }
}

/// One variant's exposure per cut, its propensities and the samples
/// left out of its fits.
struct Exposures {
    arms: [Option<Vec<bool>>; NUM_CUTS],
    props: Propensities,
    left_out: Vec<usize>,
}

/// What every variant of one round shares: the selected effects'
/// predictions, the samples whose eta is unknown, and the propensity designs
/// of the full predictions.
struct RoundInputs<'a> {
    preds: &'a [&'a Prediction],
    /// Round 1: the propensities are `first_rounds`' (on `W`, not warm-started).
    first: bool,
    /// Samples whose eta is unknown, left out of every variant's fits.
    undetermined: Vec<usize>,
    /// Per variant, whether its own term vanishes from every prediction at
    /// the factor coding's precision.
    vanishes: Vec<bool>,
    full: Option<FoldDesigns>,
    /// Per prediction, `sd(total)`.
    total_sd: Vec<f64>,
}

impl<'a> RoundInputs<'a> {
    fn new(sh: &Shared, preds: &'a [&'a Prediction], first: bool) -> Self {
        let p = sh.g.ncols();
        let vanishes: Vec<bool> = (0..p)
            .into_par_iter()
            .map(|j| preds.iter().all(|pr| pr.own_term_vanishes(j, sh.col(j))))
            .collect();
        let mut undetermined: Vec<usize> = preds
            .iter()
            .flat_map(|pr| &pr.undetermined)
            .copied()
            .collect();
        undetermined.sort_unstable();
        undetermined.dedup();
        let full = (!first && vanishes.iter().any(|&v| v)).then(|| {
            let totals: Vec<Vec<f64>> = preds.iter().map(|pr| pr.total.clone()).collect();
            sh.designs(&totals)
        });
        let total_sd = preds.iter().map(|pr| mean_sd(&pr.total).1).collect();
        Self {
            preds,
            first,
            undetermined,
            vanishes,
            full,
            total_sd,
        }
    }

    /// The etas of variant `j` (dosages `g_j`), or the full predictions.
    fn etas(&self, j: Option<usize>, g_j: &[f64]) -> Vec<Vec<f64>> {
        self.preds
            .iter()
            .map(|pr| match j {
                Some(j) => pr.without(j, g_j),
                None => pr.total.clone(),
            })
            .collect()
    }

    /// Whether variant `j`'s own term, at most `2 |alpha_j theta_j|`, may stay
    /// in the shared expected outcome's inputs.
    fn own_term_negligible(&self, j: usize) -> bool {
        self.preds
            .iter()
            .zip(&self.total_sd)
            .all(|(pr, &sd)| 2.0 * pr.coef[j].abs() <= OWN_TERM_TOL * sd)
    }

    /// The expected outcome's features on `W` and the etas of variant `j` (or
    /// the full predictions).
    fn features(&self, sh: &Shared, j: Option<usize>) -> Features {
        let g_j = j.map_or(&[][..], |j| sh.col(j));
        sh.features(&self.etas(j, g_j), &self.total_sd)
    }
}

/// Round 1 of every trait: no selections yet, so each variant's propensities
/// depend on `W` only and are fitted once for all traits. Also each variant's
/// propensity coefficients, which start its later rounds' fits. With AIPW,
/// each trait's expected outcome on `W`; its features, and its fit for every
/// fully observed trait, are shared.
fn first_rounds(shared: &Shared, outs: &[&Outcome]) -> (Vec<RoundStats>, Vec<RoundOne>) {
    let p = shared.g.ncols();
    let mus: Vec<Option<Vec<f64>>> = if shared.params.estimator == Estimator::Aipw {
        let features = shared.features(&[], &[]);
        let folds = shared.base.folds();
        // one fit for every fully observed trait
        let complete = outs.iter().any(|o| o.obs.is_none()).then(|| {
            let all: Vec<usize> = (0..shared.g.nrows()).collect();
            KernelRidge::new(&features, &all, folds)
        });
        outs.par_iter()
            .map(|o| match &o.obs {
                None => complete.as_ref().expect("fitted").predict(&o.y_all),
                Some(obs) => KernelRidge::fit_predict(&features, obs, folds, &o.y_all),
            })
            .collect()
    } else {
        vec![None; outs.len()]
    };
    let (per_variant, round_one): (Vec<Vec<VariantFit>>, Vec<RoundOne>) = (0..p)
        .into_par_iter()
        .map(|j| {
            let missing = &shared.missing[j];
            let arms = shared.arms(j, missing);
            let mut one = RoundOne::default();
            let mut props: Propensities = Default::default();
            let fits = shared.propensities(&arms, None, &shared.base, missing);
            for (c, fit) in fits.into_iter().enumerate() {
                if let Some(CrossFit { e, coef }) = fit {
                    props[c] = Some(Propensity::new(e, shared.params.trim));
                    one.starts[c] = Some(coef);
                }
            }
            let fits = outs
                .iter()
                .zip(&mus)
                .map(|(o, m)| o.fit(&arms, &props, missing, m.as_deref(), &NO_BASELINE))
                .collect();
            one.trimmed = props.map(|p| p.map(|p| p.trimmed));
            (fits, one)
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
    (stats, round_one)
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
/// propensity fits; its expected outcome is fitted on its observed samples.
/// Null calibration then needs the outcome missing at random given the
/// exposure and covariates (and the expected outcome or the propensity
/// right); the reported effect also needs missingness independent of the
/// exposure given the covariates, as the propensity is fitted on all
/// samples. A sample with a missing call is left out of that variant's own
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
    let (firsts, round_one) = if ok.is_empty() {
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
                round_one: &round_one,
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
        let inp = RoundInputs::new(ctx.shared, &preds, first.is_some());
        let stats = match first.take() {
            Some(stats) => stats,
            None => ctx.round(&inp, &prior),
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
                let inp = RoundInputs::new(ctx.shared, &preds, false);
                let stats = ctx.round(&inp, &prior);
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
        history.push(ctx.round(&RoundInputs::new(ctx.shared, &preds, false), &prior));
    }

    let alpha: Vec<Vec<f64>> = effects.iter().map(|e| e.alpha.clone()).collect();
    let theta: Vec<&[f64]> = effects.iter().map(|e| e.theta.as_slice()).collect();
    let se: Vec<&[f64]> = effects.iter().map(|e| e.se.as_slice()).collect();
    let (posterior_mean, posterior_se) = mixture_mean_se(p, &alpha, &theta, &se);
    NattoResult {
        history,
        pip: pip(&alpha, p),
        alpha,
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
        (0.0..0.5).contains(&params.trim),
        "trim must be in [0, 0.5), got {}",
        params.trim
    );
    ensure!(
        (0.0..=1.0).contains(&params.max_trimmed),
        "max_trimmed must be in [0, 1], got {}",
        params.max_trimmed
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
        params.min_arm_ess.is_finite() && params.min_arm_ess >= 0.0,
        "min_arm_ess must be finite and not negative"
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
        // a variant without a usable cut has no estimate to select
        selectable: (prior.iter().zip(fits))
            .map(|(&x, f)| x > 0.0 && f.agg.var.is_finite())
            .collect(),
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

    /// [`params`] with the Hájek contrast, for tests that write it out.
    fn hajek() -> NattoParams {
        NattoParams {
            estimator: Estimator::Hajek,
            ..params()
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
            ..hajek()
        };
        let y0: Vec<f64> = y.column(0).iter().copied().collect();
        let res = fit_natto(&y0, &g, &w, &prm).unwrap();
        assert!(!res.alpha.is_empty());
        // without backfitting, effect l is selected in round l + 1
        let rounds = &res.history[..res.alpha.len()];
        let theta: Vec<&[f64]> = rounds.iter().map(|r| r.theta.as_slice()).collect();
        let se: Vec<&[f64]> = rounds.iter().map(|r| r.se.as_slice()).collect();
        let (m, se) = mixture_mean_se(g.ncols(), &res.alpha, &theta, &se);
        assert_eq!(res.posterior_mean, m);
        assert_eq!(res.posterior_se, se);
    }

    #[test]
    fn aipw_round_one_uses_one_expected_outcome_on_w() {
        let (y, g, w) = three_traits(600, 20);
        let y0: Vec<f64> = y.column(0).iter().copied().collect();
        let res = fit_natto(&y0, &g, &w, &params()).unwrap();
        let prm = params();
        let shared = Shared::new(&g, &w, &prm);
        let all: Vec<usize> = (0..y0.len()).collect();
        let m = KernelRidge::new(&rff_on_w(&w), &all, shared.base.folds())
            .predict(&y0)
            .unwrap();
        for j in [0, 3, 7] {
            let arms = shared.arms(j, &[]);
            let props = shared.propensities(&arms, None, &shared.base, &[]);
            for c in 0..NUM_CUTS {
                let (Some(a), Some(p)) = (&arms[c], &props[c]) else {
                    continue;
                };
                let want = estimate_aipw(&y0, a, &p.e, Some((&m, &m)));
                assert_eq!(
                    res.first().theta_cut[c][j],
                    want.theta,
                    "variant {j} cut {c}"
                );
            }
        }
    }

    #[test]
    fn aipw_reports_the_selecting_rounds_shared_expected_outcome_effect() {
        let (y, g, w) = three_traits(600, 20);
        let y0: Vec<f64> = y.column(0).iter().copied().collect();
        let prm = NattoParams {
            num_components: 1,
            backfit_sweeps: 0,
            ..params()
        };
        let res = fit_natto(&y0, &g, &w, &prm).unwrap();
        let (alpha, cs) = (&res.alpha[0], &res.credible_sets[0]);
        assert!(cs.contains(&3), "the causal variant is selected: {cs:?}");
        for j in 0..g.ncols() {
            assert_eq!(
                res.posterior_mean[j],
                alpha[j] * res.first().theta[j],
                "variant {j}"
            );
        }
    }

    #[test]
    fn aipw_fits_a_missing_outcomes_expected_outcome_on_its_observed_rows() {
        let (y, g, w) = three_traits(600, 20);
        let res = fit_natto_traits(&y, &g, &w, &params()).unwrap();
        let first = res[2].as_ref().unwrap().first();
        let prm = params();
        let shared = Shared::new(&g, &w, &prm);
        let y_all: Vec<f64> = y.column(2).iter().copied().collect();
        let obs: Vec<usize> = (0..y_all.len()).filter(|&i| !y_all[i].is_nan()).collect();
        let m = KernelRidge::fit_predict(&rff_on_w(&w), &obs, shared.base.folds(), &y_all).unwrap();
        let at = |v: &[f64]| -> Vec<f64> { obs.iter().map(|&i| v[i]).collect() };
        let (y_obs, m_obs) = (at(&y_all), at(&m));
        for j in [0, 3] {
            let arms = shared.arms(j, &[]);
            let props = shared.propensities(&arms, None, &shared.base, &[]);
            for c in 0..NUM_CUTS {
                let (Some(a), Some(p)) = (&arms[c], &props[c]) else {
                    continue;
                };
                let a_obs: Vec<bool> = obs.iter().map(|&i| a[i]).collect();
                let want = estimate_aipw(&y_obs, &a_obs, &at(&p.e), Some((&m_obs, &m_obs)));
                assert_eq!(first.theta_cut[c][j], want.theta, "variant {j} cut {c}");
            }
        }
    }

    #[test]
    fn aipw_falls_back_to_hajek_when_a_fold_has_no_observed_training_sample() {
        let (mut y, g, w) = three_traits(600, 20);
        let prm = params();
        let test0 = Shared::new(&g, &w, &prm).base.folds().test[0].clone();
        // trait 0 observed only in fold 0's held-out samples
        for i in 0..g.nrows() {
            if !test0.contains(&i) {
                y[(i, 0)] = f64::NAN;
            }
        }
        let aipw = fit_natto_traits(&y, &g, &w, &prm).unwrap();
        let hajek = fit_natto_traits(&y, &g, &w, &hajek()).unwrap();
        let (a, h) = (aipw[0].as_ref().unwrap(), hajek[0].as_ref().unwrap());
        assert!(a.first().theta.iter().all(|t| t.is_finite()));
        assert_eq!(a.first().theta, h.first().theta);
        assert_eq!(a.first().se, h.first().se);
    }

    /// The expected outcome's features on `W` alone, written out.
    fn rff_on_w(w: &DMatrix<f64>) -> Features {
        Features::new(w.scale_columns(), mix_seed(params().seed, RFF_SALT))
    }

    #[test]
    fn an_eta_enters_the_expected_outcome_on_its_full_predictions_scale() {
        let (_, g, w) = three_traits(200, 20);
        let prm = params();
        let shared = Shared::new(&g, &w, &prm);
        // a selected effect mostly on variant 0, a little on variant 1
        let mut coef = vec![0.0; 20];
        coef[0] = 0.5;
        coef[1] = 1e-4;
        let total: Vec<f64> = (0..g.nrows())
            .map(|i| 0.5 * g[(i, 0)] + 1e-4 * g[(i, 1)])
            .collect();
        let pred = Prediction {
            total: total.clone(),
            coef,
            undetermined: vec![],
        };
        let preds = [&pred];
        let inp = RoundInputs::new(&shared, &preds, false);
        let q = w.ncols();
        let eta_col = |j: Option<usize>| -> Vec<f64> {
            let f = inp.features(&shared, j);
            f.inputs().column(q).iter().copied().collect()
        };
        // variant 0's own eta is 1e-4 G_1: it stays that small, not a
        // unit-variance proxy of variant 1
        let (_, sd0) = mean_sd(&eta_col(Some(0)));
        assert!(sd0 < 1e-3, "sd {sd0}");
        // the full prediction is standardized
        let (_, sd) = mean_sd(&eta_col(None));
        assert!((sd - 1.0).abs() < 1e-12, "sd {sd}");
        // and W is standardized
        let f = inp.features(&shared, None);
        let (_, sd_w) = mean_sd(&f.inputs().column(0).iter().copied().collect::<Vec<_>>());
        assert!((sd_w - 1.0).abs() < 1e-12);
    }

    #[test]
    fn aipw_narrows_the_se_when_w_explains_y() {
        use rand_distr::{Distribution, StandardNormal};
        let (_, g, w) = three_traits(600, 20);
        let mut rng = StdRng::seed_from_u64(11);
        let y: Vec<f64> = (0..g.nrows())
            .map(|i| {
                let e: f64 = StandardNormal.sample(&mut rng);
                0.5 * g[(i, 3)] + 2.0 * (2.0 * w[(i, 0)]).sin() + w[(i, 1)].powi(2) + e
            })
            .collect();
        let se = |prm: &NattoParams| fit_natto(&y, &g, &w, prm).unwrap().first().se[3];
        let (aipw, hajek) = (se(&params()), se(&hajek()));
        assert!(aipw < 0.7 * hajek, "AIPW se {aipw}, Hájek se {hajek}");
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
        let res = fit_natto_traits(&y, &g, &w, &hajek()).unwrap();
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
                match trimmed(&y_obs, &a_obs, &e_obs, &prm) {
                    None => assert!(first.theta_cut[c][j].is_nan(), "variant {j} cut {c}"),
                    Some((theta, var)) => {
                        assert_eq!(first.theta_cut[c][j], theta, "variant {j} cut {c}");
                        let se = first.se_cut[c][j];
                        assert!((se - var.sqrt()).abs() <= 1e-12 * se, "variant {j} cut {c}");
                    }
                }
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
        let prm = hajek();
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
                assert_eq!(&d.e, e);
            }
        }
    }

    /// The round-1 Hájek contrast `(theta, IJ variance)` on the samples whose
    /// propensity is inside `[trim, 1 - trim]`, written out; `None` when an
    /// arm is thinner than `min_arm`.
    fn trimmed(y: &[f64], a: &[bool], e: &[f64], prm: &NattoParams) -> Option<(f64, f64)> {
        let kept: Vec<usize> = (0..y.len()).filter(|&i| inside(e[i], prm.trim)).collect();
        let a: Vec<bool> = kept.iter().map(|&i| a[i]).collect();
        let exposed = a.iter().filter(|&&x| x).count();
        if exposed.min(a.len() - exposed) < prm.min_arm.max(1) {
            return None;
        }
        let at = |v: &[f64]| -> Vec<f64> { kept.iter().map(|&i| v[i]).collect() };
        let c = estimate_aipw(&at(y), &a, &at(e), None);
        Some((c.theta, c.ij_var()))
    }

    /// `props`' cut `c` with its propensities changed by `f`.
    fn set_e(props: &mut Propensities, c: usize, f: impl FnOnce(&mut [f64])) {
        let mut e = props[c].take().expect("estimated cut").e;
        f(&mut e);
        props[c] = Some(Propensity::new(e, hajek().trim));
    }

    /// Variant 3's arms and round-1 propensities, and trait 0's outcome.
    fn trim_case() -> (Vec<f64>, Outcome, Exposures) {
        let (y, g, w) = three_traits(600, 20);
        let prm = hajek();
        let shared = Shared::new(&g, &w, &prm);
        let arms = shared.arms(3, &[]);
        let props = shared
            .propensities(&arms, None, &shared.base, &[])
            .map(|fit| fit.map(|fit| Propensity::new(fit.e, prm.trim)));
        let ym = Masked::<DMatrix<f64>>::from_nan(&y).unwrap();
        let y0: Vec<f64> = y.column(0).iter().copied().collect();
        let ex = Exposures {
            arms,
            props,
            left_out: vec![],
        };
        (y0, Outcome::new(&ym, 0, &prm).unwrap(), ex)
    }

    #[test]
    fn a_cut_drops_its_samples_with_extreme_propensities() {
        let (
            y,
            out,
            Exposures {
                arms, mut props, ..
            },
        ) = trim_case();
        let n = y.len();
        let m: Vec<f64> = y.iter().map(|v| 0.3 * v).collect();
        // three samples outside [trim, 1 - trim] in cut 0: 0.5% of 600
        let extreme = [5, 77, 400];
        set_e(&mut props, 0, |e| {
            for (k, &i) in extreme.iter().enumerate() {
                e[i] = if k % 2 == 0 { 0.001 } else { 0.9995 };
            }
        });
        let fit = out.fit(&arms, &props, &[], Some(&m), &NO_BASELINE);
        let kept: Vec<usize> = (0..n).filter(|i| !extreme.contains(i)).collect();
        let at = |v: &[f64]| -> Vec<f64> { kept.iter().map(|&i| v[i]).collect() };
        let a: Vec<bool> = kept.iter().map(|&i| arms[0].as_ref().unwrap()[i]).collect();
        let mk = at(&m);
        let want = estimate_aipw(
            &at(&y),
            &a,
            &at(&props[0].as_ref().unwrap().e),
            Some((&mk, &mk)),
        );
        let (theta, var) = fit.cuts[0].expect("cut 0 kept");
        assert_eq!(theta, want.theta);
        assert!(
            (var - want.ij_var()).abs() <= 1e-12 * var,
            "{var} vs {}",
            want.ij_var()
        );
        // cut 1 has no extreme propensity: all samples
        if let (Some(a1), Some(p1)) = (&arms[1], &props[1]) {
            let full = estimate_aipw(&y, a1, &p1.e, Some((&m, &m)));
            assert_eq!(fit.cuts[1].unwrap().0, full.theta);
        }
    }

    #[test]
    fn a_cut_is_tested_by_its_overlap_contrast_on_every_sample() {
        let (
            y,
            out,
            Exposures {
                arms, mut props, ..
            },
        ) = trim_case();
        let m: Vec<f64> = y.iter().map(|v| 0.3 * v).collect();
        // extreme propensities: trimmed from the reported contrast, kept by
        // the overlap test, whose weights stay bounded
        set_e(&mut props, 0, |e| {
            e[5] = 0.001;
            e[77] = 0.9995;
        });
        let fit = out.fit(&arms, &props, &[], Some(&m), &NO_BASELINE);
        let tests: Vec<Option<Contrast>> = (0..NUM_CUTS)
            .map(|c| {
                let (a, p) = (arms[c].as_ref()?, props[c].as_ref()?);
                Some(estimate_overlap(&y, a, &p.e, Some(&m)))
            })
            .collect();
        let tests: Vec<_> = (tests.iter()).map(|t| t.as_ref().map(|t| (t, t))).collect();
        let want = aggregate(&tests, 1.0).z_wald.abs();
        let got = fit.agg.z_wald.abs();
        assert!(
            (got - want).abs() <= 1e-9 * want.max(1.0),
            "{got} vs {want}"
        );
        // the reported effect is still the trimmed IPW contrast
        let ipw = estimate_aipw(
            &y,
            arms[0].as_ref().unwrap(),
            &props[0].as_ref().unwrap().e,
            Some((&m, &m)),
        );
        assert_ne!(
            fit.cuts[0].unwrap().0,
            ipw.theta,
            "IPW drops samples 5 and 77"
        );
    }

    #[test]
    fn a_cut_with_a_thin_effective_arm_is_dropped() {
        let (y, out, ex) = trim_case();
        let ess: Vec<f64> = (0..NUM_CUTS)
            .map(|c| match (&ex.arms[c], &ex.props[c]) {
                (Some(a), Some(p)) => overlap_ess(a, &p.e),
                _ => 0.0,
            })
            .collect();
        assert!(
            ess[1] > 0.0 && ess[1] < ess[0],
            "G>=2 is the thinner: {ess:?}"
        );
        let gated = Outcome {
            min_arm_ess: (ess[0] + ess[1]) / 2.0,
            ..out
        };
        let fit = gated.fit(&ex.arms, &ex.props, &[], None, &NO_BASELINE);
        assert!(fit.cuts[1].is_none(), "below the effective size");
        assert!(fit.cuts[0].is_some());
        assert_eq!(fit.agg.weights[1], 0.0);
        // and the test is then the one-cut test of G>=1
        let (a0, e0) = (
            ex.arms[0].as_ref().unwrap(),
            &ex.props[0].as_ref().unwrap().e,
        );
        let t1 = estimate_overlap(&y, a0, e0, None);
        let want = z_score(t1.theta, t1.ij_var()).abs();
        assert!((fit.agg.z_wald.abs() - want).abs() <= 1e-9 * want);
    }

    #[test]
    fn round_one_records_each_cuts_trimmed_samples_on_w() {
        let (y, mut g, w) = three_traits(600, 20);
        g[(7, 2)] = f64::NAN;
        let prm = NattoParams {
            trim: 0.2,
            ..hajek()
        };
        let shared = Shared::new(&g, &w, &prm);
        let ym = Masked::<DMatrix<f64>>::from_nan(&y).unwrap();
        let out = Outcome::new(&ym, 0, &prm).unwrap();
        let (_, round_one) = first_rounds(&shared, &[&out]);
        let mut some_trimmed = false;
        for j in 0..20 {
            let missing = &shared.missing[j];
            let arms = shared.arms(j, missing);
            let props = shared.propensities(&arms, None, &shared.base, missing);
            for c in 0..NUM_CUTS {
                let want: Option<Vec<usize>> = props[c]
                    .as_ref()
                    .map(|p| (0..600).filter(|&i| !inside(p.e[i], prm.trim)).collect());
                some_trimmed |= want.as_ref().is_some_and(|w| !w.is_empty());
                assert_eq!(round_one[j].trimmed[c], want, "variant {j} cut {c}");
            }
        }
        assert!(some_trimmed);
    }

    #[test]
    fn a_cut_trimmed_well_beyond_its_round_one_fraction_is_set_aside() {
        let (
            _,
            out,
            Exposures {
                arms, mut props, ..
            },
        ) = trim_case();
        // 40 of 600 (6.7%) outside
        set_e(&mut props, 0, |e| e[..40].fill(0.999));
        let fit = |base: Baseline| out.fit(&arms, &props, &[], None, &base);
        // 6.7% newly trimmed (none in round 1): more than max_trimmed (5%)
        assert!(fit([Some(vec![]), None]).cuts[0].is_none());
        // 20 of them trimmed in round 1 too: 3.3% newly trimmed, kept
        assert!(fit([Some((0..20).collect()), None]).cuts[0].is_some());
        // round 1 trimmed other samples: still 6.7% newly trimmed
        assert!(fit([Some((500..560).collect()), None]).cuts[0].is_none());
        // no baseline (round 1, or no round-1 fit of the cut): never set aside
        assert!(fit(NO_BASELINE).cuts[0].is_some());
    }

    #[test]
    fn a_sample_whose_eta_misses_a_call_is_left_out_of_later_rounds() {
        let (y, g, w) = three_traits(600, 20);
        let s = [10, 11, 250, 599];
        let mut gm = g.clone();
        for &i in &s {
            gm[(i, 3)] = f64::NAN;
        }
        let prm = hajek();
        let shared = Shared::new(&gm, &w, &prm);
        let ym = Masked::<DMatrix<f64>>::from_nan(&y).unwrap();
        let out = Outcome::new(&ym, 0, &prm).unwrap();
        let ctx = Ctx {
            shared: &shared,
            round_one: &[],
            out: &out,
            trait_idx: None,
        };
        // an effect at variant 3: eta is unknown where its call is missing
        let mut alpha = vec![0.0; 20];
        alpha[3] = 1.0;
        let pred = Prediction::new(&shared, &alpha, &[0.5; 20]);
        assert_eq!(pred.undetermined, s);
        let preds = [&pred];
        let stats = ctx.round(&RoundInputs::new(&shared, &preds, false), &[0.05; 20]);
        // variant 0 is fitted as if those samples missed its own call
        let j = 0;
        let designs = shared.designs(&[pred.without(j, shared.col(j))]);
        let arms = shared.arms(j, &[]);
        let props = |left_out: &[usize]| {
            shared
                .propensities(&arms, None, &designs, left_out)
                .map(|fit| fit.map(|fit| Propensity::new(fit.e, prm.trim)))
        };
        let (want, kept_all) = (
            out.fit(&arms, &props(&s), &s, None, &NO_BASELINE),
            out.fit(&arms, &props(&[]), &[], None, &NO_BASELINE),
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
        let prm = hajek();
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
