//! NATTO (Nuisance effect Accumulator to Test Treatment Outcome): one round.
//!
//! Each variant is two binary exposures, the cuts `G >= 1` and `G >= 2`. A
//! cut's effect on a trait is one contrast of its arms ([`estimate_overlap`]),
//! with a cross-fitted logistic propensity `e` and a cross-fitted expected
//! outcome `m = E[Y | covariates]` that both arms share, on the same
//! covariates: the confounders `W`, and the genotypes of the variants selected
//! so far, shared by every variant. The outcome is never residualized. That one
//! contrast is reported, tested, and gives the Bayes factor that selects; the
//! two cuts are put together in [`super::abf`]. How the rounds select and
//! accumulate is [`super::multi_trait`]'s.
//!
//! Without an effect `m` is the right expected outcome of both arms, so the
//! null z is calibrated if either the propensity or the expected outcome is
//! right. An effect is consistent only if the propensity is. The expected
//! outcome is kernel ridge on a fixed set of random features, an approximation
//! that need not converge to the true `m`. With [`Estimator::Hajek`] it is a
//! constant.
//!
//! A cut whose arms have too little overlap ([`Outcome::comparable`]) is
//! dropped: neither reported nor tested.

use super::abf::{aggregate, Aggregate};
use super::contrast::{estimate_overlap, Contrast, Overlap};
use super::expected::{Features, KernelRidge};
use super::logistic::{
    crossfit_propensities, CrossFit, Design, FoldDesigns, Folds, LogitParams, Unfinished,
};
use super::multi_trait::joint_p_value;
use super::nested::{GenotypeGivenTrait, NUM_MODES};
use crate::genomics::alleles::exposed;
use crate::linalg::masked::{fill_missing_with_means, Masked, MaskedMatOps};
use crate::linalg::rand::mix_seed;
use crate::linalg::traits::MatOps;
use crate::stats::mean_sd;
use anyhow::{ensure, Result};
use log::warn;
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};
use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Number of cut points of a 0/1/2 dosage.
pub const NUM_CUTS: usize = 2;

/// Salt of the expected outcome's random features' seed (apart from the
/// folds').
const RFF_SALT: u64 = 0x0052_4646;

/// How each cut's contrast adjusts for the outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Estimator {
    /// Cross-fitted kernel-ridge expected outcomes (augmented weighting).
    #[default]
    Aipw,
    /// A constant expected outcome: the Hájek contrast.
    Hajek,
}

/// What gives the variants' Bayes factors, and so the PIPs and the variant each
/// round selects. Its effects, their z and the test that stops the rounds are
/// the cuts' contrasts either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PipModel {
    /// Both cuts' contrasts jointly, as asymptotically normal estimates
    /// ([`super::abf`]).
    #[default]
    AsymptoticNormality,
    /// The genotype given the trait, over the modes of action
    /// ([`super::nested`]).
    Nested,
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
    /// Newton iterations a propensity fit takes at most; a cut whose fit needs
    /// more is dropped.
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
    pub pip: PipModel,
}

impl Default for NattoParams {
    fn default() -> Self {
        let logit = LogitParams::default();
        Self {
            num_components: 10,
            num_folds: 5,
            coverage: 0.95,
            null_prior: 0.5,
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
            pip: PipModel::default(),
        }
    }
}

/// Estimates of one round, per variant.
#[derive(Debug, Clone)]
pub struct RoundStats {
    /// ABF-weighted effect of the cuts and its IJ se.
    pub theta: Vec<f64>,
    pub se: Vec<f64>,
    /// The z that selects: the joint Wald test of the cuts, with the sign of
    /// `theta` (0 without a cut). It is not `theta / se`, which is too wide
    /// without an effect, as the weights favour the cut with the larger |z|.
    pub z: Vec<f64>,
    /// `[cut][variant]`; NaN where the cut was dropped.
    pub theta_cut: [Vec<f64>; NUM_CUTS],
    pub se_cut: [Vec<f64>; NUM_CUTS],
    /// Each cut's own z, on its small-sample reference.
    pub z_cut: [Vec<f64>; NUM_CUTS],
    /// Each cut's weight in `theta` (0 where it was dropped).
    pub w_cut: [Vec<f64>; NUM_CUTS],
    /// Whether a cut is usable (a finite se).
    pub selectable: Vec<bool>,
}

pub(super) struct VariantFit {
    pub(super) agg: Aggregate,
    /// `(theta, se, z)` per cut; the influence functions are not kept.
    cuts: [Option<(f64, f64, f64)>; NUM_CUTS],
}

/// `v` at `rows` (all of it for `None`).
fn gather<'a, T: Clone>(v: &'a [T], rows: Option<&[usize]>) -> Cow<'a, [T]> {
    match rows {
        None => Cow::Borrowed(v),
        Some(rows) => Cow::Owned(rows.iter().map(|&i| v[i].clone()).collect()),
    }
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
    /// Propensity fits that did not finish.
    unfinished: AtomicUsize,
    /// Variants, on a trait, whose nested fits did not.
    unfinished_nested: AtomicUsize,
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
            unfinished: AtomicUsize::new(0),
            unfinished_nested: AtomicUsize::new(0),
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
    /// start from `starts` (per exposure, per fold). `None` also where a fit
    /// does not finish: short of its optimum it would leave confounding in the
    /// contrast, and arms an overlap they do not have.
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
        .map(|fit| {
            fit.unwrap_or_else(|Unfinished| {
                self.unfinished.fetch_add(1, Ordering::Relaxed);
                None
            })
        })
    }

    /// Say how many fits did not finish, if any.
    pub(super) fn report_unfinished(&self) {
        let max_iter = self.confounders.logit.max_iter;
        let what = [
            (&self.unfinished, "propensity fits", "cuts are left out"),
            (
                &self.unfinished_nested,
                "variants' nested fits",
                "evidence on the trait is left out",
            ),
        ];
        for (count, fits, lost) in what {
            let count = count.load(Ordering::Relaxed);
            if count > 0 {
                warn!("{count} {fits} did not converge in {max_iter} iterations: their {lost}");
            }
        }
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
        })
    }

    /// The observed samples (ascending) without `skip` (ascending).
    pub(super) fn rows_without(&self, skip: &[usize]) -> Vec<usize> {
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

    /// The samples of a variant's contrasts, of which `left_out` (ascending)
    /// are not; `None` for every sample.
    fn rows(&self, left_out: &[usize]) -> Option<Vec<usize>> {
        (self.obs.is_some() || !left_out.is_empty()).then(|| self.rows_without(left_out))
    }

    /// Whether the arms of the exposure `a` can be compared: each has
    /// `min_arm` samples, an effective size under overlap weights of
    /// `min_arm_ess`, and weights that add up to one sample ([`Overlap`]),
    /// which they do not when the covariates hold the variant's own genotype.
    fn comparable(&self, a: &[bool], e: &[f64]) -> bool {
        let overlap = Overlap::new(a, e);
        let exposed = a.iter().filter(|&&a| a).count();
        exposed.min(a.len() - exposed) >= self.min_arm
            && overlap.ess >= self.min_arm_ess
            && overlap.total >= 1.0
    }

    /// The contrast of each exposure, given with its propensities, all on the
    /// samples `rows` ([`Outcome::rows`]); `None` where its arms cannot be
    /// compared. `mu`: the expected outcomes, per sample.
    pub(super) fn contrasts<const K: usize>(
        &self,
        exposures: [Option<(&[bool], &[f64])>; K],
        rows: Option<&[usize]>,
        mu: Option<&[f64]>,
    ) -> [Option<Contrast>; K] {
        let (y, m) = (gather(&self.y_all, rows), mu.map(|m| gather(m, rows)));
        exposures.map(|x| {
            let (a, e) = (gather(x?.0, rows), gather(x?.1, rows));
            (self.comparable(&a, &e)).then(|| estimate_overlap(&y, &a, &e, m.as_deref()))?
        })
    }

    /// Both cuts of a variant, and the two together.
    pub(super) fn fit(&self, ex: &Exposures, mu: Option<&[f64]>) -> VariantFit {
        let cuts = self.contrasts(ex.cuts(), self.rows(&ex.left_out).as_deref(), mu);
        VariantFit {
            agg: aggregate(&cuts, self.w0),
            cuts: cuts.map(|c| c.map(|c| (c.theta, c.var.sqrt(), c.z))),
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

impl Exposures {
    /// Each cut's exposure with its propensities.
    pub(super) fn cuts(&self) -> [Option<(&[bool], &[f64])>; NUM_CUTS] {
        std::array::from_fn(|c| self.arms[c].as_deref().zip(self.props[c].as_deref()))
    }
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

    /// The genotypes given the trait `o` and these covariates, its expected
    /// outcome `mu` among them.
    pub(super) fn given_trait(&self, o: &Outcome, mu: &ExpectedOutcome) -> GenotypeGivenTrait {
        let conf = self.sh.confounders;
        let left_out = self.sh.left_out(self.selected, None);
        let mut w = conf.w_std.clone();
        if let Some(mu) = mu {
            let q = w.ncols();
            w = w.insert_column(q, 0.0);
            w.column_mut(q).copy_from_slice(mu);
        }
        let all: Vec<usize> = (0..w.nrows()).collect();
        let x = Design::coded(
            &w,
            &self.sh.cols(self.selected),
            &o.rows_without(&left_out),
            &all,
        );
        let mut y = o.y_all.clone();
        for i in left_out {
            y[i] = f64::NAN;
        }
        GenotypeGivenTrait::new(x, &y, o.w0.sqrt(), o.min_arm, conf.logit)
    }

    /// Every variant's nested log Bayes factors on the trait `o`, one for each
    /// mode of action, with the cuts its contrasts `stats` could use; NaN
    /// without any, and where a fit does not finish.
    pub(super) fn nested_log_bfs(
        &self,
        o: &Outcome,
        mu: &ExpectedOutcome,
        stats: &RoundStats,
    ) -> Vec<[f64; NUM_MODES]> {
        const UNKNOWN: [f64; NUM_MODES] = [f64::NAN; NUM_MODES];
        let given = self.given_trait(o, mu);
        (stats.selectable.par_iter().enumerate())
            .map(|(j, &selectable)| {
                if !selectable {
                    return UNKNOWN;
                }
                let usable = stats.z_cut.each_ref().map(|z| !z[j].is_nan());
                // the selected variants' missing calls are already left out
                let modes = given.log_bfs(self.sh.col(j), &self.sh.missing[j], usable);
                modes.unwrap_or_else(|| {
                    self.sh.unfinished_nested.fetch_add(1, Ordering::Relaxed);
                    UNKNOWN
                })
            })
            .collect()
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
                .map(|(o, m)| o.fit(&ex, m.as_deref()))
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
    let all = |v: &dyn Fn(&VariantFit) -> f64| fits.iter().map(v).collect::<Vec<f64>>();
    let per_cut = |v: &dyn Fn((f64, f64, f64)) -> f64| {
        std::array::from_fn(|c| all(&|f| f.cuts[c].map_or(f64::NAN, v)))
    };
    RoundStats {
        theta: all(&|f| f.agg.theta),
        se: all(&|f| f.agg.var.sqrt()),
        z: all(&|f| f.agg.z),
        theta_cut: per_cut(&|(theta, _, _)| theta),
        se_cut: per_cut(&|(_, se, _)| se),
        z_cut: per_cut(&|(_, _, z)| z),
        w_cut: std::array::from_fn(|c| all(&|f| f.agg.weights[c])),
        selectable: fits.iter().map(|f| f.agg.var.is_finite()).collect(),
    }
}

#[cfg(test)]
mod tests;
