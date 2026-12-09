use nalgebra::DVector;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::mcmc_util::engine::{EssParam, EssParamSummary};

/// Prior for one sparse regression component, bundling inclusion and effect.
///
/// The inclusion parameters must have a Gaussian prior so that ESS can sample them.
/// The `Theta` associated type represents the combined effect across all components
/// (e.g. `DVector<f32>` for single-output, `DMatrix<f32>` for multi-output).
pub trait ComponentPrior: Clone + Send + Sync {
    /// Raw inclusion parameter type (must implement EssParam for ESS).
    type Inclusion: EssParam + Clone + Send;
    /// Effect size type per component. EssParamSummary for as_slice() access.
    type Effect: EssParamSummary + Clone + Send;
    /// Combined effect across all components.
    type Theta: Clone + Send;

    /// Draw raw inclusion parameters from the prior.
    fn draw_inclusion(&self, p: usize, rng: &mut impl Rng) -> Self::Inclusion;

    /// Transform raw inclusion parameters to probabilities (length p).
    fn to_alpha(&self, raw: &Self::Inclusion) -> Vec<f32>;

    /// Prior variance on effect size (used by regression sampler for conjugate updates).
    fn effect_var(&self) -> f32;
}

/// SuSiE-style prior: logits ~ N(0, logit_var * I), alpha = softmax(logits).
/// Effect size: beta ~ N(0, effect_var). Single-output (k=1).
#[derive(Clone)]
pub struct SoftmaxNormalPrior {
    pub logit_var: f32,
    pub effect_var: f32,
}

impl SoftmaxNormalPrior {
    pub fn new(logit_var: f32, effect_var: f32) -> Self {
        Self {
            logit_var,
            effect_var,
        }
    }
}

impl ComponentPrior for SoftmaxNormalPrior {
    type Inclusion = DVector<f32>;
    type Effect = DVector<f32>; // length 1 for single-output
    type Theta = DVector<f32>; // length p

    fn draw_inclusion(&self, p: usize, rng: &mut impl Rng) -> DVector<f32> {
        let std = self.logit_var.sqrt();
        DVector::from_fn(p, |_, _| {
            let v: f64 = StandardNormal.sample(rng);
            v as f32 * std
        })
    }

    fn to_alpha(&self, raw: &DVector<f32>) -> Vec<f32> {
        crate::stats::normalize_log_weights(raw.as_slice())
            .unwrap_or_else(|| vec![f32::NAN; raw.len()])
    }

    fn effect_var(&self) -> f32 {
        self.effect_var
    }
}

/// Spike-and-slab prior: logits ~ N(0, logit_var * I), alpha = sigmoid(logits).
/// Effect size: beta ~ N(0, effect_var). Single-output (k=1).
///
/// Unlike [`SoftmaxNormalPrior`] which enforces a single-effect constraint
/// via softmax (sum-to-one), this prior uses independent per-SNP Bernoulli
/// gates via sigmoid, allowing multiple SNPs to be simultaneously active
/// within a single component.
#[derive(Clone)]
pub struct BernoulliNormalPrior {
    pub logit_var: f32,
    pub effect_var: f32,
}

impl BernoulliNormalPrior {
    pub fn new(logit_var: f32, effect_var: f32) -> Self {
        Self {
            logit_var,
            effect_var,
        }
    }
}

impl ComponentPrior for BernoulliNormalPrior {
    type Inclusion = DVector<f32>;
    type Effect = DVector<f32>; // length 1 for single-output
    type Theta = DVector<f32>; // length p

    fn draw_inclusion(&self, p: usize, rng: &mut impl Rng) -> DVector<f32> {
        let std = self.logit_var.sqrt();
        DVector::from_fn(p, |_, _| {
            let v: f64 = StandardNormal.sample(rng);
            v as f32 * std
        })
    }

    fn to_alpha(&self, raw: &DVector<f32>) -> Vec<f32> {
        raw.iter().map(|&x| crate::stats::sigmoid(x)).collect()
    }

    fn effect_var(&self) -> f32 {
        self.effect_var
    }
}
