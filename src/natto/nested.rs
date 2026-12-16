//! The nested Bayes factor of a variant: over how its copies act, from the
//! genotype given the trait rather than the trait given the genotype.
//!
//! By Bayes' rule `P(Y | G, X) / P(Y | X) = P(G | Y, X) / P(G | X)`, `X` the
//! covariates: the evidence for an effect is how much better the trait makes
//! the variant's propensity. The denominator `P(Y | X)` is the same for every
//! variant and every mode of action, so all are compared on one scale, and
//! the trait itself is never modelled. The propensity is a multinomial logit,
//!
//! ```text
//! log P(G = g | Y, X) / P(G = 0 | Y, X) = a_g(X) + s_g b Y,   b ~ N(0, tau^2)
//! ```
//!
//! with the scores `s` of a mode ([`MODES`]): what a normal trait with the
//! effect `s_g b sigma^2` of `g` copies implies. `X` holds the trait's expected
//! outcome too: if the propensity is wrong, the trait then still has no say in
//! it without an effect as long as the expected outcome is right.
//!
//! Nested: a variant's Bayes factor is the mean of its modes', each as likely
//! ([`super::multi_trait`]), so the PIP of the variant is the sum over its
//! modes, and a mode's share of it is the mode's probability given the variant.

use super::logistic::{factor_hessian, newton, penalties, Design, Fitted, LogitParams, JITTER};
use super::rounds::NUM_CUTS;
use crate::genomics::alleles::exposed;
use crate::stats::mean_sd;
use nalgebra::{DMatrix, DVector, RealField};
use num_traits::AsPrimitive;

pub const NUM_MODES: usize = 4;

/// The modes of action: each with the effect of 0, 1 and 2 copies, up to its
/// size.
pub const MODES: [(&str, [f64; 3]); NUM_MODES] = [
    ("0|12", [0.0, 1.0, 1.0]),
    ("01|2", [0.0, 0.0, 1.0]),
    ("1|02", ONE_COPY),
    ("additive", [0.0, 1.0, 2.0]),
];

/// The mode that rests on the samples of one copy.
const ONE_COPY: [f64; 3] = [0.0, 1.0, 0.0];

/// A variant's genotype given one trait and the covariates.
pub struct GenotypeGivenTrait {
    /// The covariates: the confounders, the trait's expected outcome, and the
    /// selected variants.
    x: Design,
    /// The trait, standardized; 0 where missing.
    y: DVector<f64>,
    /// 1 where the trait is observed, else 0.
    weight: DVector<f64>,
    /// Prior sd of `b`.
    tau: f64,
    min_arm: f64,
    logit: LogitParams,
}

/// The variance `x` leaves in the trait `y` (0 where its `weight` is), by least
/// squares: the model's `sigma^2`. NaN when the covariates are as many as the
/// samples.
fn variance_left(x: &Design, y: &DVector<f64>, weight: &DVector<f64>, ridge: f64) -> f64 {
    let mut gram = x.weighted_gram(
        weight,
        &mut DMatrix::<f64>::zeros(x.nrows(), x.dense_ncols()),
    );
    for (a, pen) in penalties(1, x.ncols(), ridge).enumerate() {
        gram[(a, a)] += pen + JITTER;
    }
    let Some(gram) = gram.cholesky() else {
        return f64::NAN;
    };
    let left = y - x.linear_predictor(&gram.solve(&x.tr_mul(y)));
    let df = weight.sum() - x.ncols() as f64;
    if df > 0.0 {
        left.component_mul(&left).dot(weight) / df
    } else {
        f64::NAN
    }
}

impl GenotypeGivenTrait {
    /// `y`: NaN where missing. `effect_sd`: the prior sd of an effect, in the
    /// units of `y`. `min_arm`: the fewest samples of one copy for a mode of
    /// their own.
    pub fn new(x: Design, y: &[f64], effect_sd: f64, min_arm: usize, logit: LogitParams) -> Self {
        let seen: Vec<f64> = y.iter().copied().filter(|v| !v.is_nan()).collect();
        let (mean, sd) = mean_sd(&seen);
        let weight = DVector::from_iterator(y.len(), y.iter().map(|v| f64::from(!v.is_nan())));
        let standardized = |v: &f64| if v.is_nan() { 0.0 } else { (v - mean) / sd };
        let y = DVector::from_iterator(y.len(), y.iter().map(standardized));
        Self {
            tau: effect_sd / sd / variance_left(&x, &y, &weight, logit.ridge),
            x,
            y,
            weight,
            min_arm: min_arm as f64,
            logit,
        }
    }

    /// The log Bayes factor of an effect in each mode, for the dosages `g`
    /// without the samples `left_out`; `None` if a fit does not finish. Only
    /// the cuts with `usable` arms tell genotypes apart: none or two copies that
    /// are too rare for theirs count as one. A mode the genotypes cannot show
    /// has no evidence either way, a log Bayes factor of 0.
    pub fn log_bfs(
        &self,
        g: &[f64],
        left_out: &[usize],
        usable: [bool; NUM_CUTS],
    ) -> Option<[f64; NUM_MODES]> {
        let mut weight = self.weight.clone();
        for &i in left_out {
            weight[i] = 0.0;
        }
        let copies: Vec<usize> = (g.iter())
            .map(|&g| {
                1 + usize::from(usable[1] && exposed(g, 1))
                    - usize::from(usable[0] && !exposed(g, 0))
            })
            .collect();
        let mut count = [0.0; 3];
        for (&g, w) in copies.iter().zip(&weight) {
            count[g] += w;
        }
        // the most common genotype is the reference: the fit needs it present
        let reference = (0..3).max_by(|&a, &b| count[a].total_cmp(&count[b]))?;
        let others: Vec<usize> = (0..3)
            .filter(|&c| c != reference && count[c] > 0.0)
            .collect();
        let class: Vec<usize> = (copies.iter())
            .map(|g| others.iter().position(|c| c == g).unwrap_or(others.len()))
            .collect();
        let model = Model {
            of: self,
            weight,
            class,
            k: others.len(),
        };
        let q = self.x.ncols();
        let mut start = DVector::zeros(model.k * q + 1);
        for (c, &g) in others.iter().enumerate() {
            start[c * q] = (count[g] / count[reference]).ln();
        }
        // with scores of 0, `b` has no part in the fit and stays 0
        let null = model.fit(&vec![0.0; model.k], start)?;
        let mut done: Vec<(Vec<f64>, f64)> = Vec::new();
        let mut out = [0.0; NUM_MODES];
        for (out, (_, scores)) in out.iter_mut().zip(MODES) {
            let s: Vec<f64> = (others.iter())
                .map(|&c| scores[c] - scores[reference])
                .collect();
            if s.iter().all(|&s| s == 0.0) || (scores == ONE_COPY && count[1] < self.min_arm) {
                continue;
            }
            let flipped: Vec<f64> = s.iter().map(|s| -s).collect();
            if let Some((_, v)) = done.iter().find(|(d, _)| *d == s || *d == flipped) {
                *out = *v;
                continue;
            }
            let alt = model.fit(&s, null.beta.clone())?;
            *out = alt.value
                - null.value
                - 0.5 * (self.tau.powi(2) * model.information(&alt, &s)?).ln();
            done.push((s, *out));
        }
        out.iter().all(|l| l.is_finite()).then_some(out)
    }
}

/// One variant's multinomial logit, its classes the genotypes present but the
/// reference (`k`, the class of the reference). The coefficients are the
/// classes' one after the other, then `b`; the scores `s` are the classes'.
struct Model<'a> {
    of: &'a GenotypeGivenTrait,
    weight: DVector<f64>,
    class: Vec<usize>,
    k: usize,
}

/// Per class, its probability in each sample.
type Prob = Vec<DVector<f64>>;

impl Model<'_> {
    fn penalties(&self) -> impl Iterator<Item = f64> {
        penalties(self.k, self.of.x.ncols(), self.of.logit.ridge)
    }

    fn at(&self, beta: DVector<f64>, s: &[f64]) -> Fitted<Prob> {
        let q = self.of.x.ncols();
        let b = beta[self.k * q];
        let mut prob: Prob = (0..self.k)
            .map(|c| {
                let own = beta.rows(c * q, q).into_owned();
                let mut eta = self.of.x.linear_predictor(&own);
                eta.axpy(s[c] * b, &self.of.y, 1.0);
                eta
            })
            .collect();
        let mut value = 0.0;
        for (i, &class) in self.class.iter().enumerate() {
            let top = prob.iter().fold(0.0f64, |m, p| m.max(p[i]));
            let own = prob.get(class).map_or(0.0, |p| p[i]);
            let mut z = (-top).exp();
            for p in &mut prob {
                p[i] = (p[i] - top).exp();
                z += p[i];
            }
            for p in &mut prob {
                p[i] /= z;
            }
            value += self.weight[i] * (own - top - z.ln());
        }
        value -= 0.5 * (self.penalties().zip(&beta).map(|(p, b)| p * b * b)).sum::<f64>();
        value -= 0.5 * (b / self.of.tau).powi(2);
        Fitted { beta, value, prob }
    }

    fn gradient(&self, f: &Fitted<Prob>, s: &[f64]) -> DVector<f64> {
        let (q, last) = (self.of.x.ncols(), f.beta.len() - 1);
        let mut u = DVector::zeros(f.beta.len());
        for c in 0..self.k {
            let r = DVector::from_fn(self.class.len(), |i, _| {
                self.weight[i] * (f64::from(self.class[i] == c) - f.prob[c][i])
            });
            u.rows_mut(c * q, q).copy_from(&self.of.x.tr_mul(&r));
            u[last] += s[c] * r.dot(&self.of.y);
        }
        for ((u, pen), b) in u.iter_mut().zip(self.penalties()).zip(&f.beta) {
            *u -= pen * b;
        }
        u[last] -= f.beta[last] / self.of.tau.powi(2);
        u
    }

    /// Minus the penalized log-likelihood's second derivatives, summed in the
    /// precision of `xw`, a buffer ([`Design::weighted_gram`]).
    fn hessian<T>(&self, f: &Fitted<Prob>, s: &[f64], xw: &mut DMatrix<T>) -> DMatrix<f64>
    where
        T: RealField + Copy + AsPrimitive<f64>,
        f64: AsPrimitive<T>,
    {
        let (q, n, k) = (self.of.x.ncols(), self.class.len(), self.k);
        let last = k * q;
        let mut h = DMatrix::zeros(last + 1, last + 1);
        for a in 0..k {
            for c in a..k {
                let (pa, pc) = (&f.prob[a], &f.prob[c]);
                let w = DVector::from_fn(n, |i, _| {
                    self.weight[i] * pa[i] * if a == c { 1.0 - pc[i] } else { pc[i] }
                });
                let sign = if a == c { 1.0 } else { -1.0 };
                let block = self.of.x.weighted_gram(&w, xw) * sign;
                h.view_mut((a * q, c * q), (q, q)).copy_from(&block);
                h.view_mut((c * q, a * q), (q, q)).copy_from(&block);
            }
            // sum_c s_c w_ac, times y
            let v = DVector::from_fn(n, |i, _| {
                let mean: f64 = (0..k).map(|c| s[c] * f.prob[c][i]).sum();
                self.weight[i] * f.prob[a][i] * (s[a] - mean) * self.of.y[i]
            });
            let cross = self.of.x.tr_mul(&v);
            h.view_mut((a * q, last), (q, 1)).copy_from(&cross);
            h.view_mut((last, a * q), (1, q)).tr_copy_from(&cross);
            h[(last, last)] += s[a] * v.dot(&self.of.y);
        }
        for (a, pen) in self.penalties().enumerate() {
            h[(a, a)] += pen + JITTER;
        }
        h[(last, last)] += 1.0 / self.of.tau.powi(2);
        h
    }

    /// A buffer for [`Model::hessian`].
    fn buffer<T: RealField>(&self) -> DMatrix<T> {
        DMatrix::zeros(self.class.len(), self.of.x.dense_ncols())
    }

    fn fit(&self, s: &[f64], start: DVector<f64>) -> Option<Fitted<Prob>> {
        let mut xw = self.buffer::<f32>();
        let step = |f: &Fitted<Prob>| {
            let single = self.hessian(f, s, &mut xw);
            let double = || self.hessian(f, s, &mut self.buffer::<f64>());
            let factor = factor_hessian(self.class.len(), single, double)?;
            Some(factor.solve(&self.gradient(f, s)))
        };
        newton(
            self.at(start, s),
            &self.of.logit,
            |beta| self.at(beta, s),
            step,
        )
    }

    /// The information on `b`, the covariates' coefficients at their best. In
    /// double precision: unlike Newton's steps, it is part of the result.
    fn information(&self, f: &Fitted<Prob>, s: &[f64]) -> Option<f64> {
        let l = self
            .hessian(f, s, &mut self.buffer::<f64>())
            .cholesky()?
            .unpack();
        // `b` comes last: its pivot is what the others leave of it
        let last = f.beta.len() - 1;
        Some(l[(last, last)].powi(2))
    }
}

#[cfg(test)]
mod tests;
