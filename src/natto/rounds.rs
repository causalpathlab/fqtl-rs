//! NATTO (Nuisance effect Accumulator to Test Treatment Outcome): one round.
//!
//! Each variant is two binary exposures (cuts `G >= 1` and `G >= 2`); each
//! cut's effect is an AIPW contrast of potential-outcome means with its own
//! cross-fitted logistic propensity and a cross-fitted expected outcome on the
//! same covariates: the confounders `W`, and the genotypes of the variants
//! selected so far, shared by every variant. The two cuts are merged into one
//! effect by ABF weights, and tested jointly by a Wald z of their
//! overlap-weighted contrasts (below), which also give the Bayes factor that
//! selects. The outcome is never residualized. How the rounds select and
//! accumulate is [`super::multi_trait`]'s.
//!
//! Both arms use one expected outcome `m = E[Y | covariates]` (`mu_1 = mu_0 =
//! m`), for the selection z and the reported effect alike. Under the null it is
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
//! functions, with a small-sample correction of each arm's variance and
//! Student's `t` on its Welch degrees of freedom as each cut's reference
//! (see [`estimate_overlap`] and [`aggregate`]). With a normal reference the
//! test runs large where an arm is small.

use super::abf::{aggregate, Aggregate};
use super::expected::{Features, KernelRidge};
use super::ipw::{estimate_aipw, estimate_overlap, z_score, Contrast, Overlap};
use super::logistic::{crossfit_propensities, CrossFit, FoldDesigns, Folds, LogitParams};
use super::multi_trait::joint_p_value;
use crate::genomics::alleles::exposed;
use crate::linalg::masked::{fill_missing_with_means, Masked, MaskedMatOps};
use crate::linalg::rand::mix_seed;
use crate::linalg::traits::MatOps;
use crate::stats::mean_sd;
use anyhow::{ensure, Result};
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
    /// Maximum number of effects.
    pub num_components: usize,
    pub num_folds: usize,
    /// Credible-set level `rho`.
    pub coverage: f64,
    /// The prior probability that a round's effect is absent, in [0, 1).
    pub null_prior: f64,
    /// A cut's samples with a propensity outside `[trim, 1 - trim]` are
    /// dropped from its contrast (not clipped: a clipped propensity is wrong),
    /// so the cut estimates the effect in its overlap population, which can
    /// differ between cuts, variants and rounds.
    pub trim: f64,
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
    /// Ridge on the propensity coefficients (all but the intercept).
    pub ridge: f64,
    /// Newton iterations a propensity fit takes at most.
    pub propensity_max_iter: usize,
    /// A propensity fit stops once a Newton step changes the penalized
    /// log-likelihood by at most this times `1 + |log-likelihood|`. Later
    /// rounds' designs have near-flat directions (rare genotypes), where
    /// 1e-8 stopped up to 0.1 in z short of the optimum; 1e-10 is within
    /// about 1e-3 with the f32 Hessian.
    pub propensity_tol: f64,
    pub seed: u64,
    /// Backfitting sweeps after the forward rounds, at most: they stop once
    /// one changes no effect (0 = the forward rounds only).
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
            null_prior: 0.5,
            trim: 0.01,
            cutoff: None,
            prior_sd_ratio: 0.2,
            min_arm: 10,
            min_arm_ess: 20.0,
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
    /// Joint Wald z of the cuts' overlap-weighted contrasts, each on its
    /// small-sample reference, with the sign of `theta`: the selection z.
    pub z_wald: Vec<f64>,
    /// `[cut][variant]`; NaN where the cut was dropped.
    pub theta_cut: [Vec<f64>; NUM_CUTS],
    pub se_cut: [Vec<f64>; NUM_CUTS],
    /// Per-cut z (0 where the variance is degenerate; the joint z leaves such a
    /// cut out, and is 0 when no cut is left).
    pub z_cut: [Vec<f64>; NUM_CUTS],
    pub w_cut: [Vec<f64>; NUM_CUTS],
    /// Whether a cut is usable (a finite se).
    pub selectable: Vec<bool>,
}

pub(super) struct VariantFit {
    pub(super) agg: Aggregate,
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

/// Per cut, its cross-fitted propensity per sample (`None`: not estimated).
pub(super) type Propensities = [Option<Vec<f64>>; NUM_CUTS];

/// One variant's round-1 propensity coefficients (on `[1, W]`), per cut and
/// fold: later rounds' fits start there, the selected genotypes' columns at 0.
pub(super) type Starts = [Option<Vec<DVector<f64>>>; NUM_CUTS];

/// One trait's expected outcome per sample; `None` where it is a constant.
pub(super) type ExpectedOutcome = Option<Arc<[f64]>>;

/// The confounders `W` and what follows from them alone, whatever the variants.
pub(super) struct Confounders {
    /// The folds' `[1, W]` designs, whose dense blocks every later design shares.
    base: FoldDesigns,
    /// Standardized: the expected outcome's inputs, with the selected genotypes.
    w_std: DMatrix<f64>,
    pub(super) params: NattoParams,
    logit: LogitParams,
}

impl Confounders {
    pub(super) fn new(w: &DMatrix<f64>, params: &NattoParams) -> Self {
        let mut label: Vec<usize> = (0..w.nrows()).map(|i| i % params.num_folds).collect();
        label.shuffle(&mut StdRng::seed_from_u64(params.seed));
        let folds = Folds::new(&label, params.num_folds);
        Self {
            base: FoldDesigns::new(w, Arc::new(folds)),
            w_std: w.scale_columns(),
            logit: LogitParams {
                ridge: params.ridge,
                max_iter: params.propensity_max_iter,
                tol: params.propensity_tol,
            },
            params: params.clone(),
        }
    }

    /// The expected outcome's features on the standardized `W` and `genotypes`.
    fn features(&self, genotypes: &[&[f64]]) -> Features {
        let (n, q) = self.w_std.shape();
        let mut z = self
            .w_std
            .clone()
            .resize_horizontally(q + genotypes.len(), 0.0);
        for (c, g) in genotypes.iter().enumerate() {
            let (mean, sd) = mean_sd(g);
            let inv = if sd > 0.0 { 1.0 / sd } else { 0.0 };
            for i in 0..n {
                z[(i, q + c)] = (g[i] - mean) * inv;
            }
        }
        Features::new(z, mix_seed(self.params.seed, RFF_SALT))
    }

    /// Every trait's expected outcome on `W` and `genotypes`, fitted on its
    /// observed samples without `skip` (ascending); `None` for a trait with a
    /// fold without any, and for all with the Hájek contrast.
    fn expected_outcomes(
        &self,
        outs: &[&Outcome],
        genotypes: &[&[f64]],
        skip: &[usize],
    ) -> Vec<ExpectedOutcome> {
        if self.params.estimator != Estimator::Aipw {
            return vec![None; outs.len()];
        }
        let (features, folds) = (&self.features(genotypes), self.base.folds());
        // one fit for every fully observed trait
        let complete = (outs.iter().find(|o| o.obs.is_none()))
            .map(|o| KernelRidge::new(features, &o.rows_without(skip), folds));
        outs.par_iter()
            .map(|o| match &o.obs {
                None => complete.as_ref().expect("fitted").predict(&o.y_all),
                Some(_) => {
                    KernelRidge::fit_predict(features, &o.rows_without(skip), folds, &o.y_all)
                }
            })
            .map(|mu| mu.map(Arc::from))
            .collect()
    }
}

/// The traits and the confounders of a fit, ready for any block of variants:
/// the first round's expected outcomes, which depend on no variant, are fitted
/// once.
pub struct NattoTraits {
    pub(super) confounders: Confounders,
    /// Each trait, or why it cannot be fitted.
    pub(super) outs: Vec<Result<Outcome, String>>,
    /// The first round's expected outcome of each trait that can be.
    pub(super) first_mus: Vec<ExpectedOutcome>,
}

impl NattoTraits {
    /// `y` (samples x traits; NaN = missing) and the confounders `w`.
    pub fn new(y: &DMatrix<f64>, w: &DMatrix<f64>, params: &NattoParams) -> Result<Self> {
        validate(y, w, params)?;
        let outs = outcomes(y, params)?;
        let confounders = Confounders::new(w, params);
        let usable: Vec<&Outcome> = outs.iter().flatten().collect();
        Ok(Self {
            first_mus: if usable.is_empty() {
                Vec::new()
            } else {
                confounders.expected_outcomes(&usable, &[], &[])
            },
            confounders,
            outs,
        })
    }

    pub(super) fn num_samples(&self) -> usize {
        self.confounders.w_std.nrows()
    }

    /// The traits that can be fitted.
    pub(super) fn usable(&self) -> Vec<&Outcome> {
        self.outs.iter().flatten().collect()
    }

    /// What the first round's expected outcomes, on the confounders alone,
    /// leave of each trait that can be fitted (NaN where missing): with the
    /// Hájek contrast, the trait itself. Traits correlated here have correlated
    /// z-scores at every variant.
    pub fn residuals(&self) -> DMatrix<f64> {
        let outs = self.usable();
        DMatrix::from_fn(self.num_samples(), outs.len(), |i, t| {
            outs[t].y_all[i] - self.first_mus[t].as_ref().map_or(0.0, |mu| mu[i])
        })
    }
}

/// The outcome-free part of a fit of one block: dosages and usable cuts.
/// Shared by every trait fitted together.
pub(super) struct Shared<'a> {
    /// Dosages, a missing call filled with its variant's observed mean (its
    /// sample is left out of whatever uses it).
    pub(super) g: Cow<'a, DMatrix<f64>>,
    /// Per variant, its samples with a missing call (ascending): left out of
    /// its own propensity fits and contrasts, and of every variant's once it
    /// is selected.
    missing: Vec<Vec<usize>>,
    pub(super) confounders: &'a Confounders,
    pub(super) cut_ok: Vec<[bool; NUM_CUTS]>,
    pub(super) cutoff: f64,
}

impl<'a> Shared<'a> {
    /// `g` NaN where a call is missing.
    pub(super) fn new(g: &'a DMatrix<f64>, confounders: &'a Confounders) -> Self {
        let (n, p) = g.shape();
        let params = &confounders.params;
        let missing: Vec<Vec<usize>> = (0..p)
            .map(|j| {
                let g_j = dosages(g, j);
                (0..n).filter(|&i| g_j[i].is_nan()).collect()
            })
            .collect();
        let folds = confounders.base.folds();
        let cut_ok = (missing.iter().enumerate())
            .map(|(j, missing)| usable_cuts(dosages(g, j), missing, folds, params.min_arm))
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
            confounders,
            cut_ok,
            cutoff: params.cutoff.unwrap_or_else(|| bonferroni_cutoff(p)),
        }
    }

    pub(super) fn col(&self, j: usize) -> &[f64] {
        dosages(&self.g, j)
    }

    /// Exposure of each usable cut of variant `j`; with `left_out` samples
    /// beyond its missing calls, a cut must still have `min_arm` samples in
    /// both arms of every training fold without them.
    fn arms(&self, j: usize, left_out: &[usize]) -> [Option<Vec<bool>>; NUM_CUTS] {
        let g_j = self.col(j);
        let ok = if left_out.len() > self.missing[j].len() {
            let folds = self.confounders.base.folds();
            usable_cuts(g_j, left_out, folds, self.confounders.params.min_arm)
        } else {
            self.cut_ok[j]
        };
        std::array::from_fn(|c| ok[c].then(|| g_j.iter().map(|&g| exposed(g, c)).collect()))
    }

    /// The genotypes of the variants `selected`.
    fn cols(&self, selected: &[usize]) -> Vec<&[f64]> {
        selected.iter().map(|&k| self.col(k)).collect()
    }

    /// The samples left out of variant `j`'s fits (ascending): its missing
    /// calls, and those of the variants `selected`.
    fn left_out(&self, selected: &[usize], j: Option<usize>) -> Vec<usize> {
        let mut rows: Vec<usize> = (selected.iter().chain(&j))
            .flat_map(|&k| &self.missing[k])
            .copied()
            .collect();
        rows.sort_unstable();
        rows.dedup();
        rows
    }

    /// Cross-fitted propensity of each of the exposures `arms` on `designs`,
    /// with its fold coefficients; the `left_out` samples are weighted 0. Fits
    /// start from `starts` (per exposure, per fold).
    fn propensities<const K: usize>(
        &self,
        arms: &[Option<Vec<bool>>; K],
        starts: Option<&[Option<Vec<DVector<f64>>>; K]>,
        designs: &FoldDesigns,
        left_out: &[usize],
    ) -> [Option<CrossFit>; K] {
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
            &self.confounders.logit,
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
pub(super) struct Outcome {
    /// Indices of the observed samples; `None` when every sample is observed.
    obs: Option<Vec<usize>>,
    /// Every sample's value, NaN where missing.
    y_all: Vec<f64>,
    /// ABF prior variance.
    pub(super) w0: f64,
    /// Fewest observed samples in each arm of a cut that is estimated.
    pub(super) min_arm: usize,
    /// See [`NattoParams::min_arm_ess`].
    min_arm_ess: f64,
    /// See [`NattoParams::trim`].
    trim: f64,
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

    /// The samples whose propensity is inside `[trim, 1 - trim]`, on which the
    /// arms of the exposure `a` can be compared; `None` when they cannot be:
    /// either arm has fewer than `min_arm` of them, an effective size under
    /// overlap weights below `min_arm_ess`, or weights that add up to less than
    /// one sample ([`Overlap`]), as when the covariates hold the variant's own
    /// genotype. A split is never set aside for its share of extreme
    /// propensities: a variant set aside has not been compared, and a neighbour
    /// in less LD would be selected in its place.
    fn comparable(&self, a: &[bool], e: &[f64]) -> Option<Vec<usize>> {
        let overlap = Overlap::new(a, e);
        if overlap.ess < self.min_arm_ess || overlap.total < 1.0 {
            return None;
        }
        let kept: Vec<usize> = (0..e.len()).filter(|&k| inside(e[k], self.trim)).collect();
        let exposed = kept.iter().filter(|&&k| a[k]).count();
        (exposed.min(kept.len() - exposed) >= self.min_arm.max(1)).then_some(kept)
    }

    /// The overlap-weighted contrast of each exposure, all on the same observed
    /// samples (the first returned); `None` where its arms cannot be compared.
    pub(super) fn contrasts<'e>(
        &self,
        exposures: impl Iterator<Item = Option<(&'e [bool], &'e [f64])>>,
        left_out: &[usize],
        mu: Option<&[f64]>,
    ) -> (Vec<usize>, Vec<Option<Contrast>>) {
        let rows = self.rows_without(left_out);
        let at = |v: &[f64]| gather(v, Some(&rows)).into_owned();
        let (y, m) = (at(&self.y_all), mu.map(at));
        let contrasts = exposures
            .map(|x| {
                let (a, e) = (gather(x?.0, Some(&rows)), at(x?.1));
                self.comparable(&a, &e)?;
                Some(estimate_overlap(&y, &a, &e, m.as_deref()))
            })
            .collect();
        (rows, contrasts)
    }

    /// Both cut contrasts of one variant on the observed samples, and their
    /// aggregate. A cut whose arms can be compared is reported by its IPW
    /// contrast on the samples kept ([`Outcome::comparable`]) and tested by its
    /// overlap contrast on all `n` ([`estimate_overlap`]), which needs no
    /// trimming.
    /// `left_out`: samples (ascending) also left out, such as the variant's
    /// missing calls. `mu`: the expected outcomes, per sample.
    pub(super) fn fit(
        &self,
        arms: &[Option<Vec<bool>>; NUM_CUTS],
        props: &Propensities,
        left_out: &[usize],
        mu: Option<&[f64]>,
    ) -> VariantFit {
        // the trait's observed samples without the left-out ones; `None`:
        // every sample
        let obs = (self.obs.is_some() || !left_out.is_empty()).then(|| self.rows_without(left_out));
        let obs = obs.as_deref();
        // the outcome and expected outcome on those samples, for every cut
        let (y, m) = (gather(&self.y_all, obs), mu.map(|m| gather(m, obs)));
        // per cut, its reported (IPW) and tested (overlap) contrasts
        let cuts: [Option<(Contrast, Contrast)>; NUM_CUTS] = std::array::from_fn(|c| {
            let a = gather(arms[c].as_ref()?, obs);
            let e = gather(props[c].as_ref()?, obs);
            let kept = self.comparable(&a, &e)?;
            let kept_rows = (kept.len() < e.len()).then_some(&kept[..]);
            let m_kept = m.as_ref().map(|m| gather(m, kept_rows));
            let effect = estimate_aipw(
                &gather(&y, kept_rows),
                &gather(&a, kept_rows),
                &gather(&e, kept_rows),
                m_kept.as_deref().map(|m| (m, m)),
            )
            .spread(&kept, e.len());
            Some((effect, estimate_overlap(&y, &a, &e, m.as_deref())))
        });
        let agg = aggregate(
            &cuts.each_ref().map(|c| c.as_ref().map(|(e, t)| (e, t))),
            self.w0,
        );
        VariantFit {
            agg,
            cuts: cuts.map(|c| c.map(|(c, _)| (c.theta, c.ij_var()))),
        }
    }
}

/// One variant's exposure per cut, its propensities and the samples
/// left out of its fits.
pub(super) struct Exposures {
    pub(super) arms: [Option<Vec<bool>>; NUM_CUTS],
    pub(super) props: Propensities,
    pub(super) left_out: Vec<usize>,
}

/// What every variant and trait of one round share: the covariates, `W` and
/// the genotypes of the variants selected so far, each a factor of its levels
/// in the propensities and a number in the expected outcomes.
pub(super) struct RoundInputs<'a> {
    sh: &'a Shared<'a>,
    selected: &'a [usize],
    designs: Cow<'a, FoldDesigns>,
}

impl<'a> RoundInputs<'a> {
    pub(super) fn new(sh: &'a Shared, selected: &'a [usize]) -> Self {
        let base = &sh.confounders.base;
        let designs = if selected.is_empty() {
            Cow::Borrowed(base)
        } else {
            Cow::Owned(base.with_factors(&sh.cols(selected)))
        };
        Self {
            sh,
            selected,
            designs,
        }
    }

    /// Every trait's expected outcome on these covariates.
    pub(super) fn expected_outcomes(&self, outs: &[&Outcome]) -> Vec<ExpectedOutcome> {
        let skip = self.sh.left_out(self.selected, None);
        let genotypes = self.sh.cols(self.selected);
        (self.sh.confounders).expected_outcomes(outs, &genotypes, &skip)
    }

    /// Variant `j`'s exposures, propensities and left-out samples, the
    /// propensity fits started from `starts`; and their coefficients.
    pub(super) fn exposures(&self, starts: Option<&Starts>, j: usize) -> (Exposures, Starts) {
        let left_out = self.sh.left_out(self.selected, Some(j));
        let arms = self.sh.arms(j, &left_out);
        let mut coefs = Starts::default();
        let mut props = Propensities::default();
        let fits = (self.sh).propensities(&arms, starts, &self.designs, &left_out);
        for (c, fit) in fits.into_iter().enumerate() {
            (props[c], coefs[c]) = fit.map(|CrossFit { e, coef }| (e, coef)).unzip();
        }
        let exposures = Exposures {
            arms,
            props,
            left_out,
        };
        (exposures, coefs)
    }

    /// Variant `j`'s heterozygous exposure (one copy against none or two) and
    /// its propensity; `None` where an arm is too small.
    pub(super) fn heterozygous(
        &self,
        j: usize,
        left_out: &[usize],
    ) -> Option<(Vec<bool>, Vec<f64>)> {
        let Confounders { base, params, .. } = self.sh.confounders;
        let one: Vec<bool> = (self.sh.col(j).iter())
            .map(|&g| exposed(g, 0) && !exposed(g, 1))
            .collect();
        if !both_arms(&one, left_out, base.folds(), params.min_arm) {
            return None;
        }
        let arms = [Some(one)];
        let [fit] = (self.sh).propensities(&arms, None, &self.designs, left_out);
        let [one] = arms;
        one.zip(Some(fit?.e))
    }
}

/// Every trait's fits of every variant in the round of `inp`, with `mus` the
/// traits' expected outcomes, and each variant's propensity coefficients. The
/// first round, without any variant selected, has no `starts`; its coefficients
/// start the later rounds' fits.
pub(super) fn round_fits(
    inp: &RoundInputs,
    starts: Option<&[Starts]>,
    outs: &[&Outcome],
    mus: &[ExpectedOutcome],
) -> (Vec<Vec<VariantFit>>, Vec<Starts>) {
    let (per_variant, coefs): (Vec<Vec<VariantFit>>, Vec<Starts>) = (0..inp.sh.g.ncols())
        .into_par_iter()
        .map(|j| {
            let (ex, coefs) = inp.exposures(starts.map(|s| &s[j]), j);
            let fits = (outs.iter().zip(mus))
                .map(|(o, m)| o.fit(&ex.arms, &ex.props, &ex.left_out, m.as_deref()))
                .collect();
            (fits, coefs)
        })
        .unzip();
    (by_trait(outs.len(), per_variant), coefs)
}

/// Each trait's fits of every variant, from each variant's of every trait.
fn by_trait(traits: usize, per_variant: Vec<Vec<VariantFit>>) -> Vec<Vec<VariantFit>> {
    let mut out: Vec<Vec<VariantFit>> = (0..traits)
        .map(|_| Vec::with_capacity(per_variant.len()))
        .collect();
    for fits in per_variant {
        for (t, f) in fits.into_iter().enumerate() {
            out[t].push(f);
        }
    }
    out
}

/// Whether both arms of the exposure `a` have at least `min_arm` samples in
/// every training fold, those `left_out` (ascending) not counted.
fn both_arms(a: &[bool], left_out: &[usize], folds: &Folds, min_arm: usize) -> bool {
    folds.train.iter().all(|tr| {
        let mut size = [0; 2];
        for &i in tr {
            if left_out.binary_search(&i).is_err() {
                size[usize::from(a[i])] += 1;
            }
        }
        size[0].min(size[1]) >= min_arm
    })
}

/// Which cuts of the dosages `g_j` have [`both_arms`].
fn usable_cuts(g_j: &[f64], left_out: &[usize], folds: &Folds, min_arm: usize) -> [bool; NUM_CUTS] {
    std::array::from_fn(|c| {
        let a: Vec<bool> = g_j.iter().map(|&g| exposed(g, c)).collect();
        both_arms(&a, left_out, folds, min_arm)
    })
}

/// Each trait of `y`, or why it cannot be fitted.
fn outcomes(y: &DMatrix<f64>, params: &NattoParams) -> Result<Vec<Result<Outcome, String>>> {
    let ym = Masked::<DMatrix<f64>>::from_nan(y)?;
    Ok((0..y.ncols())
        .map(|t| {
            if y.column(t).iter().any(|v| v.is_infinite()) {
                return Err("outcome has infinite values".into());
            }
            Outcome::new(&ym, t, params).map_err(|e| e.to_string())
        })
        .collect())
}

/// The traits of `y` (NaN = missing) that cannot be fitted, with the reason.
pub fn unusable_outcomes(y: &DMatrix<f64>, params: &NattoParams) -> Result<Vec<(usize, String)>> {
    Ok((outcomes(y, params)?.into_iter().enumerate())
        .filter_map(|(t, o)| Some((t, o.err()?)))
        .collect())
}

/// That the variants' dosages `g` go with `n` samples, and are dosages.
pub(super) fn validate_dosages(g: &DMatrix<f64>, n: usize) -> Result<()> {
    ensure!(g.nrows() == n, "y has {n} samples, genotypes {}", g.nrows());
    ensure!(g.ncols() > 0, "no variants");
    ensure!(
        g.iter()
            .all(|&v| v == 0.0 || v == 1.0 || v == 2.0 || v.is_nan()),
        "dosages must be 0, 1 or 2 (NaN where missing)"
    );
    Ok(())
}

fn validate(y: &DMatrix<f64>, w: &DMatrix<f64>, params: &NattoParams) -> Result<()> {
    let n = y.nrows();
    ensure!(
        w.nrows() == n,
        "covariates have {} rows, expected {n}",
        w.nrows()
    );
    ensure!(params.num_folds >= 2, "need at least 2 folds");
    ensure!(
        n >= 2 * params.num_folds,
        "need at least {} samples, got {n}",
        2 * params.num_folds
    );
    ensure!(
        w.iter().all(|v| v.is_finite()),
        "covariates have non-finite values"
    );
    ensure!(
        (0.0..0.5).contains(&params.trim),
        "trim must be in [0, 0.5), got {}",
        params.trim
    );
    ensure!(
        params.coverage > 0.0 && params.coverage < 1.0,
        "coverage must be in (0, 1), got {}",
        params.coverage
    );
    ensure!(
        (0.0..1.0).contains(&params.null_prior),
        "null_prior must be in [0, 1), got {}",
        params.null_prior
    );
    ensure!(
        params.cutoff.is_none_or(|c| c > 0.0),
        "cutoff must be positive"
    );
    // else every variant whose p-value is rounded to 0 would pass
    ensure!(
        (params.cutoff).is_none_or(|c| joint_p_value(std::iter::once(c)) > 0.0),
        "cutoff {} is too high: its p-value is below the smallest number",
        params.cutoff.unwrap_or_default()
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
        params.propensity_max_iter >= 1,
        "propensity_max_iter must be at least 1"
    );
    ensure!(
        params.propensity_tol.is_finite() && params.propensity_tol > 0.0,
        "propensity_tol must be positive and finite"
    );
    Ok(())
}

/// The statistics of one trait's fits of every variant.
pub(super) fn round_stats(fits: &[VariantFit]) -> RoundStats {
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
        selectable: fits.iter().map(|f| f.agg.var.is_finite()).collect(),
    }
}

#[cfg(test)]
mod tests;
