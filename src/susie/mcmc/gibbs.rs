//! SuSiE fit by Gibbs sampling.
//!
//! [`fit_susie_gibbs`] samples `y = sum_l x_{g_l} b_l + eps`, as SuSiE's
//! model with each effect on one variable `g_l` or off, from `X'X` and `X'y`.
//! A sweep draws each effect's variable (or none) with its size integrated
//! out, then the size; then the share of effects off and the effect variance.

use anyhow::{ensure, Result};
use nalgebra::{DMatrix, DVector};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Beta, Distribution, Gamma, StandardNormal};

use crate::stats::{ser_log_bf, ser_posterior};

/// Length of a Gibbs chain.
#[derive(Debug, Clone, Copy)]
pub struct GibbsParams {
    /// Number of posterior samples to collect.
    pub num_samples: usize,
    /// Warmup (burn-in) sweeps.
    pub warmup: usize,
    /// Thinning interval.
    pub thin: usize,
    /// RNG seed.
    pub seed: u64,
}

/// One posterior sample.
pub struct GibbsSample {
    /// The variable each effect picked, `None` for an effect that is off.
    pub selected: Vec<Option<usize>>,
    /// Each effect's size (0 when off).
    pub betas: Vec<f32>,
}

/// Result of a Gibbs fit.
pub struct GibbsResult {
    pub samples: Vec<GibbsSample>,
    /// Posterior inclusion probabilities: the share of samples in which some
    /// effect picked the variable. Length p.
    pub pip: Vec<f32>,
    /// Posterior mean of the effect `theta_j = sum_{l: g_l = j} b_l`, length p.
    pub posterior_mean_beta: Vec<f32>,
    /// Posterior standard deviation of `theta_j`, length p.
    pub posterior_std_beta: Vec<f32>,
}

/// PIP and the posterior mean and standard deviation of each variable's
/// effect, from the samples.
pub(crate) fn summarize_samples(samples: Vec<GibbsSample>, p: usize) -> GibbsResult {
    let t = samples.len() as f32;
    let (mut pip, mut sum, mut sum_sq) = (vec![0.0f32; p], vec![0.0f32; p], vec![0.0f32; p]);
    let mut theta = vec![0.0f32; p];
    for s in &samples {
        for (j, &b) in s.selected.iter().zip(&s.betas) {
            if let Some(j) = *j {
                theta[j] += b;
            }
        }
        for (i, &j) in s.selected.iter().enumerate() {
            // a variable picked by several effects counts once
            let Some(j) = j else { continue };
            if s.selected[..i].contains(&Some(j)) {
                continue;
            }
            pip[j] += 1.0;
            sum[j] += theta[j];
            sum_sq[j] += theta[j] * theta[j];
        }
        for &j in s.selected.iter().flatten() {
            theta[j] = 0.0;
        }
    }
    let posterior_mean_beta: Vec<f32> = sum.iter().map(|&m| m / t).collect();
    let posterior_std_beta = posterior_mean_beta
        .iter()
        .zip(&sum_sq)
        .map(|(&mu, &m2)| (m2 / t - mu * mu).max(0.0).sqrt())
        .collect();
    for v in &mut pip {
        *v /= t;
    }
    GibbsResult {
        samples,
        pip,
        posterior_mean_beta,
        posterior_std_beta,
    }
}

/// Shape and rate of the inverse-gamma prior on the effect variance (also in
/// `fit-susie-rss --prior-var`'s help).
const EFFECT_VAR_PRIOR: (f32, f32) = (1.0, 0.01);

/// SuSiE with a null option and unit residual variance (as the RSS model),
/// `y = sum_l x_{g_l} b_l + eps`, `eps ~ N(0, I)`, given by its sufficient
/// statistics `X'X` and `X'y`. Effect `l` is off (`g_l = None`, size 0) with
/// probability `null_prob`, else on one of the p variables, uniformly, with
/// size `b_l ~ N(0, effect_var)`.
///
/// `null_prob ~ Beta(L, 1)`: about one effect is on a priori, whatever `L`
/// (`Beta(1, 1)` would put half of them on).
///
/// The effect variance has `InvGamma(1, 0.01)`, weak but proper: when every
/// effect is off it is drawn from its prior, and a vaguer one (such as
/// `InvGamma(0.01, 0.01)`) gives draws that overflow, shutting real effects
/// out (Lindley's paradox) and then failing. Its heavy tail,
/// `P(effect_var > t) ≈ 0.01 / t`, lets it rise from a poor start.
struct RegressionModel<'a> {
    xtx: &'a DMatrix<f32>,
    xty: &'a DVector<f32>,
    num_components: usize,
    /// start of the effect variance
    effect_var: f32,
}

struct RegressionState {
    selected: Vec<Option<usize>>,
    betas: Vec<f32>,
    effect_var: f32,
    null_prob: f32,
    /// `X' (y - sum_l x_{g_l} b_l)`
    xtr: DVector<f32>,
    /// per variable, for the sweep's effect variance: the size's posterior
    /// variance, and the log prior plus the size-free part of the log
    /// Bayes factor
    var: Vec<f32>,
    base: Vec<f32>,
    /// selection weights: each variable's, then the null's
    weights: Vec<f32>,
}

/// One draw from the options with log weights `log_w` (overwritten); `None`
/// if the largest is not finite.
fn sample_log_weights(log_w: &mut [f32], rng: &mut SmallRng) -> Option<usize> {
    let max = log_w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return None;
    }
    let mut total = 0.0;
    for w in log_w.iter_mut() {
        *w = (*w - max).exp();
        total += *w;
    }
    let mut u = rng.random::<f32>() * total;
    for (j, &w) in log_w.iter().enumerate() {
        u -= w;
        if u < 0.0 {
            return Some(j);
        }
    }
    // rounding left u at or above 0: the last option with weight
    log_w.iter().rposition(|&w| w > 0.0)
}

/// `1 / x`, with `x ~ Gamma(shape, 1 / rate)`.
fn sample_inv_gamma((shape, rate): (f32, f32), rng: &mut SmallRng) -> f32 {
    let gamma = Gamma::new(shape as f64, 1.0 / rate as f64).expect("shape and rate are positive");
    (1.0 / gamma.sample(rng)) as f32
}

/// Inverse-gamma conditional (shape, rate) of the effect variance given the
/// sizes of the effects that are on.
fn effect_var_conditional(selected: &[Option<usize>], betas: &[f32]) -> (f32, f32) {
    let (a0, b0) = EFFECT_VAR_PRIOR;
    let (count, ss) = selected
        .iter()
        .zip(betas)
        .filter(|(g, _)| g.is_some())
        .fold((0.0, 0.0), |(k, ss), (_, &b)| (k + 1.0, ss + b * b));
    (a0 + count / 2.0, b0 + ss / 2.0)
}

/// Beta conditional of `null_prob`, prior `Beta(L, 1)`, given the effects
/// that are on.
fn null_prob_conditional(selected: &[Option<usize>]) -> (f32, f32) {
    let num_on = selected.iter().flatten().count();
    ((2 * selected.len() - num_on) as f32, 1.0 + num_on as f32)
}

/// Unnormalized log conditional of an effect's variable, its size integrated
/// out, from `xtr = X' r` with `r` the residual without that effect: one
/// weight per variable, then the null's. With `var` and `base` from
/// `effect_constants`, `base_j + xtr_j² var_j / 2` is the log prior plus
/// [`ser_log_bf`]`(xtr_j, d_j, tau)`.
fn selection_log_weights(
    var: &[f32],
    base: &[f32],
    null_prob: f32,
    xtr: &DVector<f32>,
    out: &mut [f32],
) {
    let (on, off) = out.split_at_mut(var.len());
    for (j, w) in on.iter_mut().enumerate() {
        *w = base[j] + 0.5 * xtr[j] * xtr[j] * var[j];
    }
    off[0] = null_prob.ln();
}

impl RegressionModel<'_> {
    /// Each variable's size posterior variance and the `X'r`-free part of its
    /// log weight (log prior plus the Bayes factor's Occam penalty), for
    /// effect variance `tau`. Unit residual variance: `d_j = x_j'x_j`.
    fn effect_constants(&self, tau: f32, null_prob: f32, var: &mut [f32], base: &mut [f32]) {
        let log_on = ((1.0 - null_prob) / var.len() as f32).ln();
        for (j, (v, c)) in var.iter_mut().zip(base.iter_mut()).enumerate() {
            let d = self.xtx[(j, j)];
            *v = ser_posterior(0.0, d, tau).1;
            *c = log_on + ser_log_bf(0.0, d, tau);
        }
    }

    /// `xtr -= X'X[:, j] b` for an effect that is on.
    fn shift(&self, xtr: &mut DVector<f32>, effect: Option<usize>, b: f32) {
        if let Some(j) = effect {
            xtr.axpy(-b, &self.xtx.column(j), 1.0);
        }
    }

    fn init(&self) -> RegressionState {
        let p = self.xty.len();
        RegressionState {
            selected: vec![None; self.num_components],
            betas: vec![0.0; self.num_components],
            effect_var: self.effect_var,
            null_prob: 0.5,
            xtr: self.xty.clone(),
            var: vec![0.0; p],
            base: vec![0.0; p],
            weights: vec![0.0; p + 1],
        }
    }

    /// Each effect in turn: its variable (or none) from the posterior with
    /// its size integrated out, then its size given the variable. Then the
    /// null probability and the effect variance.
    fn sweep(&self, state: &mut RegressionState, rng: &mut SmallRng) {
        let p = self.xty.len();
        // X'r afresh, so rounding does not build up over the sweeps
        state.xtr.copy_from(self.xty);
        for (&g, &b) in state.selected.iter().zip(&state.betas) {
            self.shift(&mut state.xtr, g, b);
        }
        self.effect_constants(
            state.effect_var,
            state.null_prob,
            &mut state.var,
            &mut state.base,
        );

        for l in 0..self.num_components {
            // X'r without effect l
            self.shift(&mut state.xtr, state.selected[l], -state.betas[l]);
            selection_log_weights(
                &state.var,
                &state.base,
                state.null_prob,
                &state.xtr,
                &mut state.weights,
            );
            match sample_log_weights(&mut state.weights, rng) {
                Some(j) if j < p => {
                    let var = state.var[j];
                    let z: f32 = StandardNormal.sample(rng);
                    state.selected[l] = Some(j);
                    state.betas[l] = var * state.xtr[j] + var.sqrt() * z;
                }
                // the null (weights are finite for finite input: checked on entry)
                _ => {
                    state.selected[l] = None;
                    state.betas[l] = 0.0;
                }
            }
            self.shift(&mut state.xtr, state.selected[l], state.betas[l]);
        }

        let (a, b) = null_prob_conditional(&state.selected);
        let beta = Beta::new(a as f64, b as f64).expect("positive");
        state.null_prob = beta.sample(rng) as f32;
        let post = effect_var_conditional(&state.selected, &state.betas);
        state.effect_var = sample_inv_gamma(post, rng);
    }
}

/// SuSiE by Gibbs sampling, from `X'X` (p × p) and `X'y` with unit residual
/// variance: `num_components` effects, effect variance sampled from
/// `effect_var` on.
pub fn fit_susie_gibbs(
    xtx: &DMatrix<f32>,
    xty: &DVector<f32>,
    params: &GibbsParams,
    num_components: usize,
    effect_var: f32,
) -> Result<GibbsResult> {
    let p = xty.len();
    ensure!(
        xtx.shape() == (p, p),
        "X'X is {:?}, X'y has {p} rows",
        xtx.shape()
    );
    ensure!(
        xtx.iter().chain(xty.iter()).all(|v| v.is_finite()),
        "X'X or X'y is not finite"
    );
    ensure!(
        effect_var > 0.0,
        "effect variance {effect_var} is not positive"
    );
    ensure!(
        num_components > 0 && params.num_samples > 0 && params.thin > 0,
        "need an effect, a sample and a thinning of at least 1"
    );
    let model = RegressionModel {
        xtx,
        xty,
        num_components,
        effect_var,
    };
    let mut rng = SmallRng::seed_from_u64(params.seed);
    let mut state = model.init();
    let mut samples = Vec::with_capacity(params.num_samples);
    for iter in 0..params.warmup + params.num_samples * params.thin {
        model.sweep(&mut state, &mut rng);
        if iter >= params.warmup && (iter - params.warmup).is_multiple_of(params.thin) {
            samples.push(GibbsSample {
                selected: state.selected.clone(),
                betas: state.betas.clone(),
            });
        }
    }
    Ok(summarize_samples(samples, p))
}

/// The sampler is checked through its kernel, not long chains:
///
/// - **Detailed balance.** Each step redraws one block `v` of the state from
///   `q(v | rest)`. It is reversible with respect to the posterior `pi` iff
///   `pi(v, rest) q(v' | rest) = pi(v', rest) q(v | rest)` for all `v, v'`,
///   i.e. iff `log pi(v, rest) - log q(v | rest)` is the same for every `v`.
///   The tests compute `pi` independently, as the model's joint density on
///   `X` and `y`, and check that for each step.
/// - **Ergodicity.** Every variable and the null keep a finite log weight from
///   any state, however extreme, and the size, Beta and inverse-gamma
///   conditionals have positive densities everywhere: any state is reachable
///   in one sweep, so the chain is irreducible and aperiodic.
#[cfg(test)]
mod tests {
    use super::*;

    struct State {
        selected: Vec<Option<usize>>,
        betas: Vec<f64>,
        tau: f64,
        null_prob: f64,
    }

    fn start() -> State {
        State {
            selected: vec![Some(1), None, Some(2)],
            betas: vec![0.7, 0.0, 0.9],
            tau: 0.8,
            null_prob: 0.4,
        }
    }

    /// `x` and `y`, and their `X'X` and `X'y`
    fn data() -> (DMatrix<f32>, DVector<f32>, DMatrix<f32>, DVector<f32>) {
        let (n, p) = (12, 4);
        // fixed, irregular values: no RNG in the test
        let x = DMatrix::from_fn(n, p, |i, j| (((i * 7 + j * 13) % 11) as f32 - 5.0) / 4.0);
        let y = DVector::from_fn(n, |i, _| 0.8 * x[(i, 2)] + ((i * 5) % 7) as f32 / 7.0 - 0.4);
        let (xtx, xty) = (x.transpose() * &x, x.transpose() * &y);
        (x, y, xtx, xty)
    }

    fn model<'a>(xtx: &'a DMatrix<f32>, xty: &'a DVector<f32>) -> RegressionModel<'a> {
        RegressionModel {
            xtx,
            xty,
            num_components: 3,
            effect_var: 1.0,
        }
    }

    /// `y - sum x_{g_l} b_l` over the effects, skipping effect `skip`
    fn residual(
        x: &DMatrix<f32>,
        y: &DVector<f32>,
        s: &State,
        skip: Option<usize>,
    ) -> DVector<f64> {
        let mut r = y.map(|v| v as f64);
        for (l, (g, &b)) in s.selected.iter().zip(&s.betas).enumerate() {
            if let (Some(j), false) = (*g, Some(l) == skip) {
                r -= x.column(j).map(|v| v as f64) * b;
            }
        }
        r
    }

    fn log_inv_gamma(v: f64, (shape, rate): (f32, f32)) -> f64 {
        -(shape as f64 + 1.0) * v.ln() - rate as f64 / v
    }

    fn log_normal(v: f64, mean: f64, var: f64) -> f64 {
        -0.5 * var.ln() - (v - mean).powi(2) / (2.0 * var)
    }

    /// log of the model's joint density, up to a constant: the likelihood,
    /// the sizes' and selections' priors, `null_prob ~ Beta(L, 1)` and
    /// `effect_var ~ InvGamma(1, 0.01)`.
    fn log_joint(x: &DMatrix<f32>, y: &DVector<f32>, s: &State) -> f64 {
        let (p, num_components) = (x.ncols() as f64, s.selected.len() as f64);
        let mut lp = -0.5 * residual(x, y, s, None).norm_squared();
        for (g, &b) in s.selected.iter().zip(&s.betas) {
            lp += match g {
                Some(_) => ((1.0 - s.null_prob) / p).ln() + log_normal(b, 0.0, s.tau),
                None => s.null_prob.ln(),
            };
        }
        lp + (num_components - 1.0) * s.null_prob.ln() + log_inv_gamma(s.tau, (1.0, 0.01))
    }

    /// Asserts that `log pi - log q` is the same at every value listed.
    fn assert_constant(values: &[f64]) {
        for v in values {
            assert!((v - values[0]).abs() < 1e-3, "log pi - log q: {values:?}");
        }
    }

    #[test]
    fn effect_step_satisfies_detailed_balance() {
        let (x, y, xtx, xty) = data();
        let m = model(&xtx, &xty);
        let (s, l, p) = (start(), 0, x.ncols());
        // the code's conditional for effect l given the rest
        let xtr = (x.transpose() * residual(&x, &y, &s, Some(l)).map(|v| v as f32))
            .column(0)
            .into_owned();
        let (mut var, mut base, mut log_w) = (vec![0.0; p], vec![0.0; p], vec![0.0; p + 1]);
        m.effect_constants(s.tau as f32, s.null_prob as f32, &mut var, &mut base);
        selection_log_weights(&var, &base, s.null_prob as f32, &xtr, &mut log_w);
        let log_norm = crate::stats::log_sum_exp(&log_w) as f64;

        let moves = [(Some(0), 0.2), (Some(2), -1.1), (Some(3), 0.9), (None, 0.0)];
        let gaps: Vec<f64> = moves
            .iter()
            .map(|&(g, b)| {
                let mut t = start();
                (t.selected[l], t.betas[l]) = (g, b);
                let log_q = match g {
                    Some(j) => {
                        let (mean, v) = (var[j] * xtr[j], var[j]);
                        log_w[j] as f64 - log_norm + log_normal(b, mean as f64, v as f64)
                    }
                    None => log_w[p] as f64 - log_norm,
                };
                log_joint(&x, &y, &t) - log_q
            })
            .collect();
        assert_constant(&gaps);
    }

    #[test]
    fn null_prob_step_satisfies_detailed_balance() {
        let (x, y, ..) = data();
        let (a, b) = null_prob_conditional(&start().selected);
        let gaps: Vec<f64> = [0.05, 0.4, 0.9]
            .iter()
            .map(|&v: &f64| {
                let log_q = (a as f64 - 1.0) * v.ln() + (b as f64 - 1.0) * (1.0 - v).ln();
                log_joint(
                    &x,
                    &y,
                    &State {
                        null_prob: v,
                        ..start()
                    },
                ) - log_q
            })
            .collect();
        assert_constant(&gaps);
    }

    #[test]
    fn effect_var_step_satisfies_detailed_balance() {
        let (x, y, ..) = data();
        let s = start();
        let betas: Vec<f32> = s.betas.iter().map(|&b| b as f32).collect();
        let post = effect_var_conditional(&s.selected, &betas);
        let gaps: Vec<f64> = [0.05, 0.8, 7.0]
            .iter()
            .map(|&v| log_joint(&x, &y, &State { tau: v, ..start() }) - log_inv_gamma(v, post))
            .collect();
        assert_constant(&gaps);
    }

    #[test]
    fn a_sweep_keeps_x_r_in_step_with_the_effects() {
        let (x, y, xtx, xty) = data();
        let m = model(&xtx, &xty);
        let mut rng = SmallRng::seed_from_u64(1);
        let mut state = m.init();
        let mut num_on = 0;
        for _ in 0..20 {
            m.sweep(&mut state, &mut rng);
            let mut r = y.clone();
            for (g, &b) in state.selected.iter().zip(&state.betas) {
                if let Some(j) = *g {
                    r -= x.column(j) * b;
                    num_on += 1;
                }
            }
            let xtr = x.transpose() * r;
            assert!((xtr - &state.xtr).amax() < 1e-4);
        }
        assert!(num_on > 0, "no effect was ever on");
    }

    #[test]
    fn every_option_stays_reachable_from_extreme_states() {
        let (_, _, xtx, xty) = data();
        let m = model(&xtx, &xty);
        let p = xty.len();
        let (mut var, mut base, mut log_w) = (vec![0.0; p], vec![0.0; p], vec![0.0; p + 1]);
        for tau in [1e-6, 1e6] {
            for null_prob in [1e-6, 0.5, 1.0 - 1e-6] {
                m.effect_constants(tau, null_prob, &mut var, &mut base);
                selection_log_weights(&var, &base, null_prob, &xty, &mut log_w);
                assert!(log_w.iter().all(|w| w.is_finite()), "{log_w:?}");
                assert!(var.iter().all(|&v| v > 0.0 && v.is_finite()));
            }
        }
        // Beta and inverse-gamma parameters stay positive, all effects on or off
        for selected in [vec![None; 3], vec![Some(0); 3]] {
            let (a, b) = null_prob_conditional(&selected);
            assert!(a > 0.0 && b > 0.0);
            let (shape, rate) = effect_var_conditional(&selected, &[0.0, 1e3, 0.0]);
            assert!(shape > 0.0 && rate > 0.0 && rate.is_finite());
        }
    }

    #[test]
    fn a_fit_needs_an_effect_and_a_draw() {
        let xtx = DMatrix::<f32>::identity(3, 3);
        let xty = DVector::<f32>::from_vec(vec![1.0, 0.0, 0.0]);
        let params = GibbsParams {
            num_samples: 2,
            warmup: 0,
            thin: 1,
            seed: 1,
        };
        assert!(fit_susie_gibbs(&xtx, &xty, &params, 1, 1.0).is_ok());
        assert!(fit_susie_gibbs(&xtx, &xty, &params, 0, 1.0).is_err());
        for bad in [
            GibbsParams {
                num_samples: 0,
                ..params
            },
            GibbsParams { thin: 0, ..params },
        ] {
            assert!(fit_susie_gibbs(&xtx, &xty, &bad, 1, 1.0).is_err());
        }
    }

    #[test]
    fn non_finite_input_is_an_error() {
        let (_, _, xtx, mut xty) = data();
        xty[1] = f32::NAN;
        let params = GibbsParams {
            num_samples: 1,
            warmup: 0,
            thin: 1,
            seed: 0,
        };
        assert!(fit_susie_gibbs(&xtx, &xty, &params, 2, 1.0).is_err());
    }

    #[test]
    fn summary_counts_a_variable_once_per_sample() {
        let samples = vec![
            // two effects on variable 1; one off
            GibbsSample {
                selected: vec![Some(1), Some(1), None],
                betas: vec![1.0, 2.0, 0.0],
            },
            GibbsSample {
                selected: vec![Some(0), Some(1), None],
                betas: vec![4.0, 1.0, 0.0],
            },
        ];
        let r = summarize_samples(samples, 3);
        assert_eq!(r.pip, vec![0.5, 1.0, 0.0]);
        // theta_1 is 3 then 1; theta_0 is 0 then 4
        assert_eq!(r.posterior_mean_beta, vec![2.0, 2.0, 0.0]);
        assert_eq!(r.posterior_std_beta, vec![2.0, 1.0, 0.0]);
    }
}
