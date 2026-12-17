//! The NATTO algorithm, on one trait or several together: each round's effect
//! is one variant acting on some of the traits. With one trait it is
//! [`super::fit_natto`].
//!
//! The traits share the exposure side. One propensity per variant and cut, on
//! the confounders `W` and the variants selected so far, serves every trait;
//! the expected outcome on the same covariates, the contrasts and their
//! z-scores are each trait's own ([`super::rounds`]). A trait's outcome is
//! used as given.
//!
//! A round then, for every variant `j`:
//!
//! 1. takes each trait's Bayes factor `BF_jt` of an effect against none, of
//!    both cuts jointly, or one for each mode of action ([`super::nested`]);
//! 2. averages them over the sets of traits the variant may act on
//!    ([`crate::stats::multi_trait`]), and over the modes, one for all the
//!    traits of an effect: `BF_j`, and the probability `gamma_jt` that it acts
//!    on trait `t`;
//! 3. tests that it acts on no trait: the traits' squared Wald z summed, on
//!    as many degrees of freedom as traits, valid when the traits are
//!    independent given the covariates. What else they share, such as an
//!    environment, belongs in `W`.
//!
//! The posterior of the single effect is `alpha_j`: the prior gives no effect
//! the probability `null_prior`, and the variants that can be tested an equal
//! share of the rest. A round adds an effect when its credible set holds a variant
//! whose test passes the cutoff.
//!
//! # Accumulating the effects
//!
//! A selected effect is a nuisance to every later round. It is one variant,
//! so it adds one covariate, the genotype `G_k` of its top variant `k` as a
//! factor of levels 0, 1 and 2 (both cuts), to the covariates every variant
//! and every trait share:
//!
//! ```text
//! W^(l) = (W^(l-1), G_k)
//! ```
//!
//! `k` is no exception. Given its own genotype it has no overlap, so nothing
//! to test, and neither has a copy of it; they are not selected again for
//! that reason alone. A variant in LD with `k` is left with what it has
//! besides `k`. A trait the effect does not act on has a covariate it does not
//! need, which costs overlap but no validity.
//!
//! # Correcting the choices
//!
//! The first choice may be a neighbour of the variant that acts, or lie
//! between two that do. So a sweep selects each effect again given the
//! others, which is also where its own estimates come from, drops the weakest
//! until all pass the test, and looks for new ones. Sweeps stop when one
//! changes nothing: every effect then passes given the others, and no other
//! variant does.

use super::contrast::{ij_cov, Contrast};
use super::nested::NUM_MODES;
use super::rounds::{
    round_fits, round_stats, validate_dosages, ExpectedOutcome, NattoTraits, Outcome, RoundInputs,
    RoundStats, Shared, Starts, VariantFit, NUM_CUTS,
};
use super::{NattoParams, PipModel};
use crate::genomics::alleles::exposed;
use crate::stats::multi_trait::{over_trait_sets, select, trait_weights};
use crate::stats::{credible_set, normalize_log_weights, pip};
use anyhow::{bail, ensure, Result};
use log::{info, warn};
use nalgebra::DMatrix;
use statrs::distribution::{ChiSquared, ContinuousCDF};
use std::cell::OnceCell;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Debug, Clone)]
pub struct MtNattoParams {
    /// Each trait's rounds; `cutoff` is that of one trait's z, taken for the
    /// joint test at the same p-value.
    pub natto: NattoParams,
    /// The prior probability that an effect acts on a given trait, in (0, 1].
    pub trait_prior: f64,
}

impl Default for MtNattoParams {
    fn default() -> Self {
        Self {
            natto: NattoParams::default(),
            trait_prior: 0.5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MtNattoResult {
    /// Per trait, its first round: adjusted for the confounders alone.
    pub first: Vec<RoundStats>,
    /// Per effect and trait, the round that selected it: adjusted for the
    /// other effects too.
    pub selecting: Vec<Vec<RoundStats>>,
    /// Per trait, its last round: adjusted for every effect. A selected
    /// variant has nothing left to estimate there ([`MtNattoResult::adjusted`]).
    pub last: Vec<RoundStats>,
    /// `alpha[l][j]`, the probability that effect `l` is variant `j`; sums to
    /// the probability that the effect is there.
    pub alpha: Vec<Vec<f64>>,
    /// `gamma[l][(j, t)]`, the probability that effect `l` acts on trait `t`
    /// if it is variant `j`.
    pub gamma: Vec<DMatrix<f64>>,
    /// Each effect's variants by decreasing `alpha`, up to the coverage given
    /// that the effect is there.
    pub credible_sets: Vec<Vec<usize>>,
    /// Each effect's shape, at its top variant.
    pub shapes: Vec<EffectShape>,
    /// Per trait, the prior sd of an effect.
    pub prior_sd: Vec<f64>,
    /// The cutoff on one trait's `|z|`; the joint test's is at its p-value.
    pub cutoff: f64,
    /// The credible sets' coverage.
    pub coverage: f64,
    /// Sweeps over the effects (see the module's documentation).
    pub sweeps_run: usize,
    /// Whether the effects stopped changing: each passes the test given the
    /// others, and no other variant does.
    pub settled: bool,
}

/// How a trait differs between the copies of an effect's variant, given the
/// other effects: effects and their se, NaN where too few samples have either
/// number of copies. Counting the other allele swaps `one` and `second`, and
/// every sign.
#[derive(Debug, Clone, Copy)]
pub struct CopyEffects {
    /// One copy against none; one or two where too few samples have two.
    pub one: (f64, f64),
    /// Two copies against one; against one or none where too few samples have
    /// none.
    pub second: (f64, f64),
    /// Two copies against none.
    pub two: (f64, f64),
}

/// The shape of an effect: which genotypes differ.
#[derive(Debug, Clone)]
pub struct EffectShape {
    /// The weight of each mode of action, from its Bayes factor over the
    /// traits: 0 against 1 and 2, 0 and 1 against 2, 1 against 0 and 2, and
    /// additive. The last is NaN without [`super::PipModel::Nested`]: an additive
    /// effect then falls on the first two, by allele frequency, so read it off
    /// `copies`.
    pub modes: [f64; NUM_MODES],
    /// Per trait.
    pub copies: Vec<CopyEffects>,
}

impl MtNattoResult {
    /// Per effect, `alpha_lj gamma_ljt`: the probability that it is variant
    /// `j` and acts on trait `t`.
    pub fn trait_weights(&self, t: usize) -> Vec<Vec<f64>> {
        trait_weights(&self.alpha, &self.gamma, t)
    }

    /// Per effect, the probability that it acts on trait `t`, given that it is
    /// there.
    pub fn trait_prob(&self, t: usize) -> Vec<f64> {
        (self.trait_weights(t).iter().zip(&self.alpha))
            .map(|(w, a)| w.iter().sum::<f64>() / a.iter().sum::<f64>())
            .collect()
    }

    /// Per effect, its credible set on trait `t`: the variants that hold, up
    /// to the coverage, the probability that it is one of them and acts on
    /// the trait, given that it is there; empty where that falls short of the
    /// coverage.
    pub fn trait_credible_sets(&self, t: usize) -> Vec<Vec<usize>> {
        (self.trait_weights(t).iter().zip(&self.alpha))
            .map(|(weights, alpha)| {
                let there: f64 = alpha.iter().sum();
                let given: Vec<f64> = weights.iter().map(|w| w / there).collect();
                let cs = credible_set(&given, self.coverage);
                let held: f64 = cs.iter().map(|&j| given[j]).sum();
                if held >= self.coverage {
                    cs
                } else {
                    Vec::new()
                }
            })
            .collect()
    }

    /// The probability that each variant acts on trait `t`.
    pub fn trait_pip(&self, t: usize) -> Vec<f64> {
        pip(&self.trait_weights(t), self.first[t].z.len())
    }

    /// Each variant's effect on trait `t` and its IJ se, adjusted for the
    /// effects other than its own: from the round that selected the effect
    /// whose credible set holds it (of several, the one it has most of), else
    /// from the last.
    pub fn adjusted(&self, t: usize) -> (Vec<f64>, Vec<f64>) {
        let last = &self.last[t];
        let (mut theta, mut se) = (last.theta.clone(), last.se.clone());
        let mut most = vec![0.0; theta.len()];
        for ((cs, alpha), rounds) in
            (self.credible_sets.iter().zip(&self.alpha)).zip(&self.selecting)
        {
            for &j in cs {
                if alpha[j] > most[j] {
                    most[j] = alpha[j];
                    (theta[j], se[j]) = (rounds[t].theta[j], rounds[t].se[j]);
                }
            }
        }
        (theta, se)
    }

    /// The probability that each variant acts on some trait.
    pub fn pip_any(&self) -> Vec<f64> {
        pip(&self.alpha, self.first[0].z.len())
    }
}

/// One selected effect.
struct MtEffect {
    /// `alpha_j`.
    alpha: Vec<f64>,
    /// The smallest p-value of the joint test in its credible set.
    p_value: f64,
    /// By decreasing `alpha`: the first is the effect's variant.
    cs: Vec<usize>,
    /// The round that selected it.
    round: Rc<Round>,
}

impl MtEffect {
    /// The variant whose genotype the effect adds to the covariates.
    fn top(&self) -> usize {
        self.cs[0]
    }
}

/// One round: every trait's statistics, and what they say together.
#[derive(Clone)]
struct Round {
    /// The variants selected before it (ascending).
    selected: Vec<usize>,
    stats: Vec<RoundStats>,
    /// The traits' expected outcomes.
    mus: Vec<ExpectedOutcome>,
    /// `log BF_jt` of the contrasts (variants x traits); NaN without a usable
    /// cut.
    log_bf: DMatrix<f64>,
    /// The p-value of no effect on any trait; NaN without a usable cut.
    p_value: Vec<f64>,
    /// See [`Fit::evidence`].
    evidence: OnceCell<Evidence>,
}

/// The traits' evidence together, per variant.
#[derive(Clone)]
struct Evidence {
    /// `log BF_j`, over the modes of action and the sets of traits; `-inf`
    /// where no trait's is known.
    log_bf: Vec<f64>,
    /// The probability of each mode of action given the variant (variants x
    /// modes); NaN where no trait's Bayes factor is known.
    modes: DMatrix<f64>,
    /// `gamma_jt` (variants x traits).
    gamma: DMatrix<f64>,
}

impl Evidence {
    /// From `log_bf[s][(j, t)]`, the log Bayes factor of variant `j` on trait
    /// `t` in its mode of action `s`; NaN where unknown, which is no evidence
    /// either way. An effect acts in one mode on all its traits, each mode as
    /// likely.
    fn new(log_bf: &[DMatrix<f64>], trait_prior: f64) -> Self {
        let of_mode: Vec<_> = (log_bf.iter())
            .map(|l| over_known_trait_sets(l, trait_prior))
            .collect();
        let (p, m) = log_bf[0].shape();
        let each = 1.0 / log_bf.len() as f64;
        let prior = vec![each.ln(); log_bf.len()];
        let mut out = Self {
            log_bf: Vec::with_capacity(p),
            modes: DMatrix::zeros(p, log_bf.len()),
            gamma: DMatrix::zeros(p, m),
        };
        for j in 0..p {
            let logs: Vec<f64> = of_mode.iter().map(|(l, _)| l[j]).collect();
            let (weights, log_bf) = select(&logs, 0.0, &prior);
            out.log_bf.push(log_bf);
            for (s, (w, (_, gamma))) in weights.into_iter().zip(&of_mode).enumerate() {
                out.modes[(j, s)] = w;
                // where nothing is known, the prior's, the same in every mode
                let w = if w.is_nan() { each } else { w };
                let mut row = out.gamma.row_mut(j);
                row += gamma.row(j) * w;
            }
        }
        out
    }

    /// The posterior `alpha` of the single effect: it is absent with prior
    /// probability `null_prior`, else on any of the variants with a Bayes factor
    /// alike. `None` when there is none.
    fn posterior(&self, null_prior: f64) -> Option<Vec<f64>> {
        let known = self.log_bf.iter().filter(|v| v.is_finite()).count();
        // the others' Bayes factor is 0
        let each = ((1.0 - null_prior) / known as f64).ln();
        (known > 0).then(|| select(&self.log_bf, null_prior, &vec![each; self.log_bf.len()]).0)
    }
}

/// [`over_trait_sets`] with a trait on which a row's log Bayes factor is
/// unknown (NaN) no evidence either way, and a row unknown on every trait
/// without any: `-inf`.
fn over_known_trait_sets(log_bf: &DMatrix<f64>, trait_prior: f64) -> (Vec<f64>, DMatrix<f64>) {
    let known = log_bf.map(|v| if v.is_nan() { 0.0 } else { v });
    let (mut logs, gamma) = over_trait_sets(&known, trait_prior);
    for (l, row) in logs.iter_mut().zip(log_bf.row_iter()) {
        if row.iter().all(|v| v.is_nan()) {
            *l = f64::NEG_INFINITY;
        }
    }
    (logs, gamma)
}

/// The p-value of the sum of the squares of independent standard normal `z`
/// (the NaN ones left out); NaN without any.
pub(super) fn joint_p_value(z: impl Iterator<Item = f64>) -> f64 {
    let (n, q) = z
        .filter(|z| !z.is_nan())
        .fold((0, 0.0), |(n, q), z| (n + 1, q + z * z));
    match n {
        0 => f64::NAN,
        n => ChiSquared::new(f64::from(n)).expect("positive").sf(q),
    }
}

/// What `chi2` exceeds with probability `level > 0`, however small (its
/// `inverse_cdf` takes `1 - level`, which rounds to 1), by bisection.
fn upper_quantile(chi2: &ChiSquared, level: f64) -> f64 {
    let (mut low, mut high) = (0.0, 1.0);
    while chi2.sf(high) > level {
        high *= 2.0;
    }
    // more halvings than the digits of a double
    for _ in 0..100 {
        let middle = 0.5 * (low + high);
        if chi2.sf(middle) > level {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// How often the joint test of `m` traits passes by chance when the traits are
/// correlated given the covariates, over how often it should: at `cutoff`, on
/// one trait's `|z|` and with a p-value above 0. `r` is the root mean square of
/// the correlations. The worst case for it, one factor every trait shares
/// equally, is taken: the sum of the squared z is then
/// `(1 + (m - 1) r) chi2_1 + (1 - r) chi2_(m - 1)`.
pub fn joint_test_inflation(m: usize, r: f64, cutoff: f64) -> f64 {
    const STEPS: u32 = 1000;
    if m < 2 || r <= 0.0 {
        return 1.0;
    }
    let level = joint_p_value(std::iter::once(cutoff));
    let chi2 = |df: usize| ChiSquared::new(df as f64).expect("positive");
    let q = upper_quantile(&chi2(m), level);
    let (shared, own) = (1.0 + (m - 1) as f64 * r.min(1.0), 1.0 - r.min(1.0));
    // over the shared factor's z: it passes alone beyond `end`, and before it
    // with the help of the rest (the midpoint rule)
    let end = (q / shared).sqrt();
    let h = end / f64::from(STEPS);
    let rest = chi2(m - 1);
    let within: f64 = (0..STEPS)
        .map(|k| h * (f64::from(k) + 0.5))
        .map(|z| 2.0 * (-0.5 * z * z).exp() * rest.sf((q - shared * z * z) / own))
        .sum::<f64>()
        * h
        / std::f64::consts::TAU.sqrt();
    (within + joint_p_value(std::iter::once(end))) / level
}

impl Round {
    /// From each trait's fits of every variant given those `selected`, with the
    /// expected outcomes `mus`.
    fn new(selected: Vec<usize>, fits: &[Vec<VariantFit>], mus: Vec<ExpectedOutcome>) -> Self {
        let stats: Vec<RoundStats> = fits.iter().map(|f| round_stats(f)).collect();
        let usable = |v: &dyn Fn(usize, usize) -> f64| {
            DMatrix::from_fn(fits[0].len(), fits.len(), |j, t| {
                if stats[t].selectable[j] {
                    v(j, t)
                } else {
                    f64::NAN
                }
            })
        };
        let z = usable(&|j, t| stats[t].z[j]);
        Self {
            selected,
            log_bf: usable(&|j, t| fits[t][j].agg.log_bf),
            p_value: (z.row_iter())
                .map(|z| joint_p_value(z.iter().copied()))
                .collect(),
            stats,
            mus,
            evidence: OnceCell::new(),
        }
    }
}

/// The effects of the copies from the two cuts' contrasts. Each cut compares
/// mixtures of genotypes: at the first, the exposed arm has two copies in a
/// share `s` of its weight, so `theta_1 = (1 - s) one + s two`; at the second,
/// the unexposed arm has one copy in a share `q`, so `theta_2 = two - q one`.
/// With one cut only, the arm that mixes has mostly one copy, and the contrast
/// stands for that. With fewer than `min_arm` samples of one copy their own
/// effects are unknown, and without any both cuts are two copies against none.
/// `cuts`: the contrasts with their propensities; `g`: the dosages; `rows`: the
/// contrasts' samples.
fn copy_effects(
    cuts: [Option<(&Contrast, &[f64])>; NUM_CUTS],
    g: &[f64],
    rows: &[usize],
    min_arm: usize,
) -> CopyEffects {
    const UNKNOWN: (f64, f64) = (f64::NAN, f64::NAN);
    let of = |c: &Contrast| (c.theta, c.var.sqrt());
    let one_copy = (rows.iter())
        .filter(|&&i| exposed(g[i], 0) && !exposed(g[i], 1))
        .count();
    let known = |effect| {
        if one_copy >= min_arm {
            effect
        } else {
            UNKNOWN
        }
    };
    let (one, second, two) = match cuts {
        [None, None] => (UNKNOWN, UNKNOWN, UNKNOWN),
        [Some((c, _)), None] => (known(of(c)), UNKNOWN, UNKNOWN),
        [None, Some((c, _))] => (UNKNOWN, known(of(c)), UNKNOWN),
        [Some(_), Some((c, _))] if one_copy == 0 => (UNKNOWN, UNKNOWN, of(c)),
        [Some((c1, e1)), Some((c2, e2))] => {
            // (s, 1 - s) and (q, 1 - q), before dividing by their sums
            let mut share = [[0.0; 2]; 2];
            for &i in rows {
                let (one, two) = (exposed(g[i], 0), exposed(g[i], 1));
                if one {
                    share[0][usize::from(!two)] += 1.0 - e1[i];
                }
                if !two {
                    share[1][usize::from(!one)] += e2[i];
                }
            }
            let [s, q] = share.map(|[a, b]| a / (a + b));
            let d = 1.0 - s + s * q;
            // `a theta_1 + b theta_2`
            let combine = |a: f64, b: f64| {
                let psi: Vec<f64> = (c1.psi.iter().zip(&c2.psi))
                    .map(|(x, y)| a * x + b * y)
                    .collect();
                (a * c1.theta + b * c2.theta, ij_cov(&psi, &psi).sqrt())
            };
            (
                known(combine(1.0 / d, -s / d)),
                known(combine((q - 1.0) / d, 1.0 / d)),
                combine(q / d, (1.0 - s) / d),
            )
        }
    };
    CopyEffects { one, second, two }
}

struct Fit<'a> {
    shared: &'a Shared<'a>,
    /// Per variant, where its propensity fits start.
    starts: &'a [Starts],
    outs: Vec<&'a Outcome>,
    trait_prior: f64,
    /// The rounds fitted so far, by their selected variants (ascending): a
    /// sweep that changes little asks for them again.
    rounds: HashMap<Vec<usize>, Rc<Round>>,
    /// The p-value a variant's joint test must reach.
    level: f64,
}

impl<'a> Fit<'a> {
    /// `fits`, `starts` and `mus`: the first round of the traits `outs`
    /// ([`round_fits`]).
    fn new(
        shared: &'a Shared<'a>,
        starts: &'a [Starts],
        outs: Vec<&'a Outcome>,
        fits: &[Vec<VariantFit>],
        mus: Vec<ExpectedOutcome>,
        trait_prior: f64,
    ) -> Self {
        let first = Rc::new(Round::new(Vec::new(), fits, mus));
        Self {
            rounds: HashMap::from([(Vec::new(), first)]),
            level: joint_p_value(std::iter::once(shared.cutoff)),
            shared,
            starts,
            outs,
            trait_prior,
        }
    }

    fn passes(&self, e: &MtEffect) -> bool {
        e.p_value <= self.level
    }

    /// Add effects while they pass, up to as many as allowed.
    fn add(&mut self, effects: &mut Vec<MtEffect>) {
        while effects.len() < self.shared.confounders.params.num_components {
            let round = self.given(effects.iter());
            // the test needs no Bayes factors, and they may be long to fit
            if !round.p_value.iter().any(|p| *p <= self.level) {
                break;
            }
            match self.select(&round) {
                Some(e) if self.passes(&e) => effects.push(e),
                _ => break,
            }
        }
    }

    /// Keep the effects that pass given the others, and look for new ones;
    /// whether neither changed the variants selected.
    fn sweep(&mut self, effects: &mut Vec<MtEffect>) -> bool {
        let before = tops(effects.iter());
        self.keep_passing(effects);
        let kept = tops(effects.iter()) == before;
        self.add(effects);
        kept && effects.len() == before.len()
    }

    /// Select each effect again given the others, and drop the weakest, until
    /// all pass.
    fn keep_passing(&mut self, effects: &mut Vec<MtEffect>) {
        loop {
            for l in 0..effects.len() {
                let round = self.given(all_but(effects, l));
                match self.select(&round) {
                    Some(e) => effects[l] = e,
                    // nothing can stand for it given the others
                    None => effects[l].p_value = f64::INFINITY,
                }
            }
            let weakest = (0..effects.len())
                .max_by(|&a, &b| effects[a].p_value.total_cmp(&effects[b].p_value));
            match weakest {
                Some(l) if !self.passes(&effects[l]) => effects.remove(l),
                _ => break,
            };
        }
    }

    /// The round given `effects`.
    fn given<'e>(&mut self, effects: impl Iterator<Item = &'e MtEffect>) -> Rc<Round> {
        let selected = tops(effects);
        if let Some(round) = self.rounds.get(&selected) {
            return round.clone();
        }
        let round = Rc::new(self.round(&selected));
        self.rounds.insert(selected, round.clone());
        round
    }

    /// Every variant on every trait, adjusted for the confounders and the
    /// variants `selected`.
    fn round(&self, selected: &[usize]) -> Round {
        let inp = RoundInputs::new(self.shared, selected);
        let mus = inp.expected_outcomes(&self.outs);
        let (fits, _) = round_fits(&inp, Some(self.starts), &self.outs, &mus);
        Round::new(selected.to_vec(), &fits, mus)
    }

    fn pip(&self) -> PipModel {
        self.shared.confounders.params.pip
    }

    /// What the traits say together in the `round`, computed on first use: the
    /// nested Bayes factors take as long as the round, and one in which no
    /// variant passes the test has no use for them.
    fn evidence<'r>(&self, round: &'r Round) -> &'r Evidence {
        round.evidence.get_or_init(|| match self.pip() {
            PipModel::AsymptoticNormality => {
                Evidence::new(std::slice::from_ref(&round.log_bf), self.trait_prior)
            }
            PipModel::Nested => {
                let inp = RoundInputs::new(self.shared, &round.selected);
                let of_trait: Vec<_> = (self.outs.iter().zip(&round.mus).zip(&round.stats))
                    .map(|((o, mu), stats)| inp.nested_log_bfs(o, mu, stats))
                    .collect();
                let (p, m) = round.log_bf.shape();
                let of_mode = |s| DMatrix::from_fn(p, m, |j, t: usize| of_trait[t][j][s]);
                let log_bf: Vec<_> = (0..NUM_MODES).map(of_mode).collect();
                Evidence::new(&log_bf, self.trait_prior)
            }
        })
    }

    /// Effect `l`'s shape given the others.
    fn shape(&self, effects: &[MtEffect], l: usize) -> EffectShape {
        let j = effects[l].top();
        let others = tops(all_but(effects, l));
        let inp = RoundInputs::new(self.shared, &others);
        let mus = match self.rounds.get(&others) {
            Some(round) => round.mus.clone(),
            None => inp.expected_outcomes(&self.outs),
        };
        let nested = self.pip() == PipModel::Nested;
        let (ex, _) = inp.exposures(Some(&self.starts[j]), j);
        let het = (!nested)
            .then(|| inp.heterozygous(j, &ex.left_out))
            .flatten();
        let [first, second] = ex.cuts();
        let splits = [first, second, het.as_ref().map(|(a, e)| (&a[..], &e[..]))];
        let mut log_bf = DMatrix::from_element(splits.len(), self.outs.len(), f64::NAN);
        let copies = (self.outs.iter().zip(&mus).enumerate())
            .map(|(t, (o, m))| {
                let rows = o.rows_without(&ex.left_out);
                let contrasts = o.contrasts(splits, Some(&rows), m.as_deref());
                for (s, c) in contrasts.iter().enumerate() {
                    if let Some(c) = c {
                        log_bf[(s, t)] = c.log_bf(o.w0);
                    }
                }
                let cuts =
                    std::array::from_fn(|c| contrasts[c].as_ref().zip(ex.props[c].as_deref()));
                copy_effects(cuts, self.shared.col(j), &rows, o.min_arm)
            })
            .collect();
        let modes = if nested {
            // the PIP's own
            let modes = &self.evidence(&effects[l].round).modes;
            std::array::from_fn(|s| modes[(j, s)])
        } else {
            let (logs, _) = over_known_trait_sets(&log_bf, self.trait_prior);
            normalize_log_weights(&logs)
                .map_or([f64::NAN; NUM_MODES], |w| [w[0], w[1], w[2], f64::NAN])
        };
        EffectShape { modes, copies }
    }

    /// The round's single effect, whether it passes the test or not; `None`
    /// when no variant has a Bayes factor.
    fn select(&self, round: &Rc<Round>) -> Option<MtEffect> {
        let params = &self.shared.confounders.params;
        let alpha = self.evidence(round).posterior(params.null_prior)?;
        let there: f64 = alpha.iter().sum();
        let given: Vec<f64> = alpha.iter().map(|a| a / there).collect();
        let cs = credible_set(&given, params.coverage);
        let p_value = (cs.iter().map(|&j| round.p_value[j])).fold(f64::INFINITY, f64::min);
        Some(MtEffect {
            alpha,
            p_value,
            cs,
            round: round.clone(),
        })
    }

    /// Forward rounds, then sweeps until one changes no effect.
    fn run(mut self) -> MtNattoResult {
        let mut effects: Vec<MtEffect> = Vec::new();
        self.add(&mut effects);
        let mut sweeps = 0;
        // without any effect there is nothing to correct
        let mut settled = effects.is_empty();
        while !settled && sweeps < self.shared.confounders.params.backfit_sweeps {
            sweeps += 1;
            settled = self.sweep(&mut effects);
        }
        let mut out = MtNattoResult {
            last: self.given(effects.iter()).stats.clone(),
            shapes: (0..effects.len())
                .map(|l| self.shape(&effects, l))
                .collect(),
            first: self.given(std::iter::empty()).stats.clone(),
            prior_sd: self.outs.iter().map(|o| o.w0.sqrt()).collect(),
            selecting: Vec::new(),
            alpha: Vec::new(),
            gamma: Vec::new(),
            credible_sets: Vec::new(),
            cutoff: self.shared.cutoff,
            coverage: self.shared.confounders.params.coverage,
            sweeps_run: sweeps,
            settled,
        };
        for e in effects {
            out.selecting.push(e.round.stats.clone());
            out.alpha.push(e.alpha);
            out.gamma.push(self.evidence(&e.round).gamma.clone());
            out.credible_sets.push(e.cs);
        }
        out
    }
}

/// The algorithm on the traits `outs` together, from their first round: its
/// `fits` and `starts` ([`round_fits`]), and its expected outcomes `mus`.
pub(super) fn run(
    shared: &Shared,
    starts: &[Starts],
    outs: Vec<&Outcome>,
    fits: &[Vec<VariantFit>],
    mus: Vec<ExpectedOutcome>,
    trait_prior: f64,
) -> MtNattoResult {
    Fit::new(shared, starts, outs, fits, mus, trait_prior).run()
}

/// Run NATTO on the columns of `y` (n x m; NaN = missing) together, with
/// dosages `g` and confounders `w` as [`super::fit_natto_traits`]'s. An error
/// if a trait cannot be fitted: leave it out first. For several blocks of
/// variants, see [`NattoTraits::fit_together`].
pub fn fit_mt_natto(
    y: &DMatrix<f64>,
    g: &DMatrix<f64>,
    w: &DMatrix<f64>,
    params: &MtNattoParams,
) -> Result<MtNattoResult> {
    NattoTraits::new(y, w, &params.natto)?.fit_together(g, params.trait_prior)
}

impl NattoTraits {
    /// The traits together on the dosages `g` of one block ([`fit_mt_natto`]).
    pub fn fit_together(&self, g: &DMatrix<f64>, trait_prior: f64) -> Result<MtNattoResult> {
        ensure!(!self.outs.is_empty(), "no traits");
        if let Some((t, why)) =
            (self.outs.iter().enumerate()).find_map(|(t, o)| Some((t, o.as_ref().err()?)))
        {
            bail!("trait {t} cannot be fitted: {why}");
        }
        ensure!(
            trait_prior > 0.0 && trait_prior <= 1.0,
            "trait_prior must be in (0, 1], got {trait_prior}"
        );
        validate_dosages(g, self.num_samples())?;
        let outs = self.usable();
        let shared = Shared::new(g, &self.confounders);
        let (fits, starts) = round_fits(
            &RoundInputs::new(&shared, &[]),
            None,
            &outs,
            &self.first_mus,
        );
        let mus = self.first_mus.clone();
        let res = run(&shared, &starts, outs, &fits, mus, trait_prior);
        shared.report_unfinished();
        let sweeps = res.sweeps_run;
        if !res.settled && sweeps > 0 {
            warn!("mt-natto: the effects still changed after {sweeps} sweeps");
        }
        info!(
            "mt-natto: n={}, p={}, traits={}: {} effects, {sweeps} sweeps",
            g.nrows(),
            g.ncols(),
            self.outs.len(),
            res.alpha.len()
        );
        Ok(res)
    }
}

/// The effects' variants, in variant order.
fn tops<'e>(effects: impl Iterator<Item = &'e MtEffect>) -> Vec<usize> {
    let mut v: Vec<usize> = effects.map(MtEffect::top).collect();
    v.sort_unstable();
    v
}

/// The effects but number `l`.
fn all_but(effects: &[MtEffect], l: usize) -> impl Iterator<Item = &MtEffect> {
    (effects.iter().enumerate())
        .filter(move |&(k, _)| k != l)
        .map(|(_, e)| e)
}

#[cfg(test)]
mod tests;
