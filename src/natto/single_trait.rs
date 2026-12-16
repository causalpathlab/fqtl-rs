//! One trait's results, and NATTO on each trait by itself: the one-trait case
//! of [`super::multi_trait`], which describes the algorithm.

use super::multi_trait::{run, CopyEffects, MtNattoResult};
use super::nested::NUM_MODES;
use super::rounds::{
    round_fits, validate_dosages, NattoParams, NattoTraits, RoundInputs, RoundStats, Shared,
};
#[cfg(doc)]
use super::EffectShape;
use crate::stats::{mixture_mean_se, pip};
use anyhow::{anyhow, Result};
use log::{info, warn};
use nalgebra::DMatrix;
use rayon::prelude::*;

/// One trait's fit: by itself ([`fit_natto`]), or its part of a joint one
/// ([`MtNattoResult::into_traits`]).
#[derive(Debug, Clone)]
pub struct NattoResult {
    /// The first round (adjusted for the confounders alone); with effects,
    /// also the round that selected each (adjusted for the others too), and
    /// the last (adjusted for all).
    pub history: Vec<RoundStats>,
    /// `alpha[l][j]`, the probability that effect `l` is variant `j` and acts
    /// on the trait; alone, it sums to the probability that the effect is
    /// there.
    pub alpha: Vec<Vec<f64>>,
    /// Credible set of each effect (variant indices, by decreasing alpha);
    /// empty in a joint fit where the effect may well not act on the trait
    /// ([`MtNattoResult::trait_credible_sets`]).
    pub credible_sets: Vec<Vec<usize>>,
    pub effects: Vec<TraitEffect>,
    pub pip: Vec<f64>,
    /// Mean and sd of the effect over the alpha mixture of the selected
    /// effects, each with the theta and IJ se of the round that selected it
    /// (see [`mixture_mean_se`]), or the prior's 0 and sd where that could not
    /// test the variant on this trait; 0 without a selection.
    pub posterior_mean: Vec<f64>,
    pub posterior_se: Vec<f64>,
    /// Each variant's effect and its IJ se, adjusted for the effects other
    /// than its own ([`MtNattoResult::adjusted`]).
    pub theta: Vec<f64>,
    pub theta_se: Vec<f64>,
    pub cutoff: f64,
    pub backfit_sweeps_run: usize,
    /// Whether the effects stopped changing.
    pub settled: bool,
}

/// One effect on one trait, at the effect's top variant.
#[derive(Debug, Clone)]
pub struct TraitEffect {
    pub variant: usize,
    /// The probability that it acts on the trait, given that it is there; 1
    /// for a trait fitted by itself.
    pub trait_prob: f64,
    /// The weight of each mode of action ([`EffectShape::modes`]), over all the
    /// traits of the fit.
    pub modes: [f64; NUM_MODES],
    pub copies: CopyEffects,
}

/// One trait's fit in one block.
pub struct TraitFit {
    pub block: usize,
    pub trait_idx: usize,
    pub res: NattoResult,
}

impl MtNattoResult {
    /// Each trait's part of the fit.
    pub fn into_traits(self) -> Vec<NattoResult> {
        let mut parts: Vec<NattoResult> = (0..self.first.len()).map(|t| self.part(t)).collect();
        let last = if self.selecting.is_empty() {
            Vec::new()
        } else {
            self.last
        };
        for round in std::iter::once(self.first)
            .chain(self.selecting)
            .chain([last])
        {
            for (part, stats) in parts.iter_mut().zip(round) {
                part.history.push(stats);
            }
        }
        parts
    }

    /// Trait `t`'s part, but for its history.
    fn part(&self, t: usize) -> NattoResult {
        let alpha = self.trait_weights(t);
        let (theta, theta_se) = self.adjusted(t);
        let p = theta.len();
        let rounds = || self.selecting.iter().map(|r| &r[t]);
        let mean: Vec<&[f64]> = rounds().map(|r| &r.theta[..]).collect();
        // a variant that could not be tested on this trait, but was on another,
        // keeps the prior's effect: mean 0 (its theta) and sd
        let sd: Vec<Vec<f64>> = rounds()
            .map(|r| {
                (r.se.iter().zip(&r.selectable))
                    .map(|(&se, &tested)| if tested { se } else { self.prior_sd[t] })
                    .collect()
            })
            .collect();
        let (posterior_mean, posterior_se) = mixture_mean_se(p, &alpha, &mean, &sd);
        let effects = (self.credible_sets.iter().zip(&self.shapes))
            .zip(self.trait_prob(t))
            .map(|((cs, shape), trait_prob)| TraitEffect {
                variant: cs[0],
                trait_prob,
                modes: shape.modes,
                copies: shape.copies[t],
            })
            .collect();
        NattoResult {
            history: Vec::new(),
            pip: pip(&alpha, p),
            alpha,
            credible_sets: self.trait_credible_sets(t),
            effects,
            posterior_mean,
            posterior_se,
            theta,
            theta_se,
            cutoff: self.cutoff,
            backfit_sweeps_run: self.sweeps_run,
            settled: self.settled,
        }
    }
}

impl NattoResult {
    pub fn first(&self) -> &RoundStats {
        &self.history[0]
    }
    /// Adjusted for every effect: a selected variant has nothing left in it.
    pub fn last(&self) -> &RoundStats {
        self.history.last().expect("at least one round")
    }
}

/// Run NATTO on one outcome `y` (n; NaN = missing), dosages `g` (n × p, values
/// 0/1/2; NaN = a missing call) and measured confounders `w` (n × q; q may be
/// 0). The one-trait case of [`fit_natto_traits`], and of
/// [`super::fit_mt_natto`].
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
/// given `W`), and, once the variant is selected, of every variant's fits. A
/// trait that cannot be fitted (constant, too few observed values) gets its
/// own error; the others are unaffected.
///
/// For several blocks of variants, see [`NattoTraits::fit_each`].
pub fn fit_natto_traits(
    y: &DMatrix<f64>,
    g: &DMatrix<f64>,
    w: &DMatrix<f64>,
    params: &NattoParams,
) -> Result<Vec<Result<NattoResult>>> {
    NattoTraits::new(y, w, params)?.fit_each(g)
}

impl NattoTraits {
    /// Each trait by itself on the dosages `g` of one block
    /// ([`fit_natto_traits`]).
    pub fn fit_each(&self, g: &DMatrix<f64>) -> Result<Vec<Result<NattoResult>>> {
        validate_dosages(g, self.num_samples())?;
        let shared = Shared::new(g, &self.confounders);
        info!(
            "natto: n={}, p={}, traits={}, cutoff |z|={:.3}, cut1 usable {}, cut2 usable {}",
            g.nrows(),
            g.ncols(),
            self.outs.len(),
            shared.cutoff,
            shared.cut_ok.iter().filter(|c| c[0]).count(),
            shared.cut_ok.iter().filter(|c| c[1]).count()
        );
        let outs = self.usable();
        let (firsts, starts) = if outs.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let inp = RoundInputs::new(&shared, &[]);
            round_fits(&inp, None, &outs, &self.first_mus)
        };
        let fits: Vec<NattoResult> = (outs.into_par_iter().zip(firsts).zip(&self.first_mus))
            .map(|((out, first), mu)| {
                // an effect acts on the only trait there is: no trait prior
                let res = run(&shared, &starts, vec![out], &[first], vec![mu.clone()], 1.0);
                res.into_traits().pop().expect("one trait")
            })
            .collect();
        shared.report_unfinished();
        let params = &self.confounders.params;
        let unsettled = fits.iter().filter(|f| !f.settled).count();
        if unsettled > 0 && params.backfit_sweeps > 0 {
            warn!(
                "{unsettled} traits' effects still changed after {} sweeps",
                params.backfit_sweeps
            );
        }
        let mut fits = fits.into_iter();
        Ok((self.outs.iter())
            .map(|o| match o {
                Ok(_) => Ok(fits.next().expect("one fit per usable trait")),
                Err(why) => Err(anyhow!("{why}")),
            })
            .collect())
    }
}
