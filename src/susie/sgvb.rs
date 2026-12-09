//! SuSiE and related sparse priors fit by SGVB: model settings, the training loop, and the
//! per-block individual-level fit (`fit_block_sgvb`). Shared by `susie::rss`.

use crate::engine::candle_core::{DType, Device, Tensor};
use crate::engine::candle_nn::{AdamW, Optimizer, VarBuilder, VarMap};
use crate::engine::sgvb::{
    samples_local_reparam_loss, AnalyticalKL, BiSusieVar, FixedGaussianLikelihood,
    FixedGaussianPrior, GaussianRegressionSgvb, IndependentGateVariational, LocalReparamSample,
    MixtureGaussianPrior, PriorKind, RegressionSgvb, SgvbParams, SpikeSlabVar, SusieVar,
    VariationalDistribution, WeightedGaussianLikelihood,
};
use crate::linalg::traits::ConvertMatOps;
use crate::summary_stats::pipeline::BlockFitResult;
use crate::summary_stats::rss::ObservedGroup;
use anyhow::{ensure, Result};
use log::{info, warn};
use nalgebra::DMatrix;
use rand::prelude::*;
use std::collections::VecDeque;

/// Prior type for effect sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorType {
    /// Fixed single-Gaussian prior; grid search over prior_vars, pick best ELBO.
    Single,
    /// Mixture-of-Gaussians (ash) prior; prior_vars grid becomes the τ² mixture
    /// components with learnable weights. Single fit, no grid search.
    Ash,
}

/// Model type for SGVB fine-mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    Susie,
    BiSusie,
    SpikeSlab,
}

/// Configuration for SGVB fine-mapping.
#[derive(Debug, Clone)]
pub struct SgvbFitParams {
    pub model_type: ModelType,
    pub prior_type: PriorType,
    pub num_components: usize,
    pub num_sgvb_samples: usize,
    pub learning_rate: f64,
    pub num_iterations: usize,
    pub batch_size: usize,
    pub prior_vars: Vec<f32>,
    pub elbo_window: usize,
    pub seed: u64,
    /// Infinitesimal prior variance σ²_inf for polygenic background.
    /// When > 0, a dense `GaussianRegressionSgvb` with prior variance
    /// σ²_inf / p is fitted alongside the sparse SuSiE term.
    pub sigma2_inf: f32,
    /// Prior concentration for SuSiE alpha (PIP prior).
    /// Each SNP gets prior probability prior_alpha / p.
    /// Default 1.0 (uniform prior).
    pub prior_alpha: f64,
}

impl Default for SgvbFitParams {
    fn default() -> Self {
        Self {
            model_type: ModelType::Susie,
            prior_type: PriorType::Single,
            num_components: 10,
            num_sgvb_samples: 20,
            learning_rate: 0.01,
            num_iterations: 500,
            batch_size: 1000,
            prior_vars: vec![0.05, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25, 0.3, 0.5],
            elbo_window: 50,
            seed: 42,
            sigma2_inf: 0.0,
            prior_alpha: 1.0,
        }
    }
}

impl SgvbFitParams {
    /// Number of result slots: prior_vars.len() for grid search, 1 for ash.
    pub fn num_prior_results(&self) -> usize {
        match self.prior_type {
            PriorType::Single => self.prior_vars.len(),
            PriorType::Ash => 1,
        }
    }
}

/// One prior's fit.
pub(crate) struct PriorFitResult {
    /// Trailing-window average ELBO.
    pub elbo: f32,
    /// The same, per output column; empty when the columns share parameters
    /// (BiSuSiE), so the ELBO does not split.
    pub column_elbos: Vec<f32>,
    pub pip: DMatrix<f32>,
    pub effect_mean: DMatrix<f32>,
    pub effect_std: DMatrix<f32>,
}

/// Result from fitting a single block with per-prior-var results (SGVB-specific).
#[derive(Debug)]
pub struct PerPriorFitResult {
    /// Per-prior-var average ELBOs.
    pub per_prior_elbos: Vec<f32>,
    /// Per-prior-var PIPs, shape (p, k) each.
    pub per_prior_pips: Vec<DMatrix<f32>>,
    /// Per-prior-var effect means, shape (p, k) each.
    pub per_prior_effects: Vec<DMatrix<f32>>,
    /// Per-prior-var effect stds, shape (p, k) each.
    pub per_prior_stds: Vec<DMatrix<f32>>,
    /// Per-prior-var ELBO of each output column (k each); empty when the
    /// columns share parameters, so the prior is chosen for the whole block.
    pub per_prior_column_elbos: Vec<Vec<f32>>,
}

/// Index of the largest finite value (0 if none is finite).
fn argmax(values: impl Iterator<Item = f32>) -> usize {
    values
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}

impl PerPriorFitResult {
    pub(crate) fn from_fits(fits: Vec<PriorFitResult>) -> Self {
        let mut out = Self {
            per_prior_elbos: Vec::new(),
            per_prior_pips: Vec::new(),
            per_prior_effects: Vec::new(),
            per_prior_stds: Vec::new(),
            per_prior_column_elbos: Vec::new(),
        };
        for f in fits {
            out.per_prior_elbos.push(f.elbo);
            out.per_prior_pips.push(f.pip);
            out.per_prior_effects.push(f.effect_mean);
            out.per_prior_stds.push(f.effect_std);
            out.per_prior_column_elbos.push(f.column_elbos);
        }
        out
    }

    /// Zero results for `num_priors` priors on `p` variants × `k` columns, each
    /// with ELBO `elbo` and no column ELBOs.
    pub fn zeros(p: usize, k: usize, num_priors: usize, elbo: f32) -> Self {
        Self {
            per_prior_elbos: vec![elbo; num_priors],
            per_prior_pips: vec![DMatrix::zeros(p, k); num_priors],
            per_prior_effects: vec![DMatrix::zeros(p, k); num_priors],
            per_prior_stds: vec![DMatrix::zeros(p, k); num_priors],
            per_prior_column_elbos: vec![Vec::new(); num_priors],
        }
    }

    /// Add the fit of one group of columns on its observed variants: its
    /// results go to the group's rows and columns, its ELBOs add up. Column
    /// ELBOs are dropped once a group has none.
    pub(crate) fn add_group(&mut self, group: &ObservedGroup, fit: PerPriorFitResult) {
        for i in 0..self.per_prior_elbos.len() {
            self.per_prior_elbos[i] += fit.per_prior_elbos[i];
            group.scatter(&fit.per_prior_pips[i], &mut self.per_prior_pips[i]);
            group.scatter(&fit.per_prior_effects[i], &mut self.per_prior_effects[i]);
            group.scatter(&fit.per_prior_stds[i], &mut self.per_prior_stds[i]);
            let cols = &mut self.per_prior_column_elbos[i];
            match fit.per_prior_column_elbos[i].as_slice() {
                [] => cols.clear(),
                elbos if !cols.is_empty() => {
                    for (&t, &e) in group.cols.iter().zip(elbos) {
                        cols[t] = e;
                    }
                }
                _ => {}
            }
        }
    }

    /// The prior chosen for each output column: the argmax of that column's
    /// ELBO, or of the block ELBO when the ELBO does not split by column.
    pub fn best_priors(&self) -> Vec<usize> {
        let k = self.per_prior_pips.first().map_or(0, |m| m.ncols());
        let by_column = !self.per_prior_column_elbos.is_empty()
            && self.per_prior_column_elbos.iter().all(|c| c.len() == k);
        if by_column {
            (0..k)
                .map(|t| argmax(self.per_prior_column_elbos.iter().map(|c| c[t])))
                .collect()
        } else {
            vec![argmax(self.per_prior_elbos.iter().copied()); k]
        }
    }

    /// Each column's results under its chosen prior ([`Self::best_priors`]).
    pub fn best_result(&self) -> BlockFitResult {
        let best = self.best_priors();
        let pick = |per_prior: &[DMatrix<f32>]| {
            let mut out = per_prior[0].clone();
            for (t, &i) in best.iter().enumerate() {
                out.set_column(t, &per_prior[i].column(t));
            }
            out
        };
        let avg_elbo = match best.first() {
            Some(&b) if best.iter().any(|&i| i != b) => best
                .iter()
                .enumerate()
                .map(|(t, &i)| self.per_prior_column_elbos[i][t])
                .sum(),
            b => {
                let b = b.copied().unwrap_or(0);
                self.per_prior_elbos.get(b).copied().unwrap_or(0.0)
            }
        };
        BlockFitResult {
            pip: pick(&self.per_prior_pips),
            effect_mean: pick(&self.per_prior_effects),
            effect_std: pick(&self.per_prior_stds),
            avg_elbo,
        }
    }
}

/// KL of a regression module's coefficients from its prior, per output column (k).
pub(crate) fn prior_kl_columns<V: VariationalDistribution, P: AnalyticalKL>(
    m: &RegressionSgvb<V, P>,
) -> Result<Tensor> {
    let v = &m.variational;
    Ok(m.prior.kl_elements(&v.mean()?, &v.var()?)?.sum(0)?)
}

/// Trailing-window average of each column's ELBO.
pub(crate) struct ColumnElbos {
    window: usize,
    values: VecDeque<Vec<f32>>,
}

impl ColumnElbos {
    pub(crate) fn new(window: usize) -> Self {
        Self {
            window,
            values: VecDeque::with_capacity(window),
        }
    }

    /// Record one step: the expected log-likelihood minus the KL terms, each a
    /// (k) tensor.
    pub(crate) fn push(&mut self, llik: &Tensor, kls: &[Tensor]) -> Result<()> {
        let mut elbo = llik.clone();
        for kl in kls {
            elbo = (elbo - kl)?;
        }
        if self.values.len() == self.window {
            self.values.pop_front();
        }
        self.values.push_back(elbo.detach().to_vec1()?);
        Ok(())
    }

    pub(crate) fn average(&self) -> Vec<f32> {
        let Some(first) = self.values.front() else {
            return Vec::new();
        };
        let mut sum = vec![0.0f32; first.len()];
        for v in &self.values {
            for (s, x) in sum.iter_mut().zip(v) {
                *s += x;
            }
        }
        sum.iter().map(|s| s / self.values.len() as f32).collect()
    }
}

/// Fit a fine-mapping model for a single LD block: every column of `y_block`
/// (NaN = missing) at once, each with its own prior from the grid (except
/// BiSuSiE, whose columns share parameters). A column's missing samples are left
/// out of its likelihood; a column with fewer than 2 observed values, or a
/// constant one, gets zero results with a warning.
pub fn fit_block_sgvb(
    x_block: &DMatrix<f32>,
    y_block: &DMatrix<f32>,
    confounders: Option<&DMatrix<f32>>,
    config: &SgvbFitParams,
    device: &Device,
) -> Result<BlockFitResult> {
    let per_prior = fit_block_inner(x_block, y_block, None, confounders, config, device)?;
    Ok(per_prior.best_result())
}

type PriorFactory = Box<dyn Fn(&VarBuilder) -> anyhow::Result<PriorKind>>;

/// Build prior-construction closures from config: one per grid point for Single,
/// one mixture for Ash.
pub(crate) fn make_priors_for_config(config: &SgvbFitParams) -> Vec<(PriorFactory, String)> {
    match config.prior_type {
        PriorType::Single => config
            .prior_vars
            .iter()
            .map(|&pv| {
                let factory: PriorFactory = Box::new(move |_vb: &VarBuilder| {
                    Ok(PriorKind::Fixed(FixedGaussianPrior::new(pv.sqrt())))
                });
                (factory, format!("prior_var={:.3}", pv))
            })
            .collect(),
        PriorType::Ash => {
            let prior_vars = config.prior_vars.clone();
            let factory: PriorFactory = Box::new(move |vb: &VarBuilder| {
                let tau_sq: Vec<f64> = std::iter::once(1e-10)
                    .chain(prior_vars.iter().map(|&v| v as f64))
                    .collect();
                let mixture = MixtureGaussianPrior::from_grid(vb.pp("mix_prior"), tau_sq)?;
                Ok(PriorKind::Mixture(mixture))
            });
            vec![(factory, "ash prior".to_string())]
        }
    }
}

fn fit_block_inner(
    x_block: &DMatrix<f32>,
    y_block: &DMatrix<f32>,
    var_block: Option<&DMatrix<f32>>,
    confounders: Option<&DMatrix<f32>>,
    config: &SgvbFitParams,
    device: &Device,
) -> Result<PerPriorFitResult> {
    let n = x_block.nrows();
    let p = x_block.ncols();
    let k = y_block.ncols();

    let x_tensor = x_block.to_tensor(device)?.contiguous()?;
    // missing entries: 0 in y and in the mask
    let unusable: Vec<usize> = (0..k)
        .filter(|&t| {
            let obs: Vec<f32> = y_block
                .column(t)
                .iter()
                .copied()
                .filter(|v| !v.is_nan())
                .collect();
            obs.len() < 2 || obs.iter().all(|&v| v == obs[0])
        })
        .collect();
    for &t in &unusable {
        warn!("SGVB: column {t} has fewer than 2 observed values or is constant; not fitted");
    }
    let any_missing = y_block.iter().any(|v| v.is_nan());
    ensure!(
        !(any_missing && var_block.is_some()),
        "missing values in y are not supported with a variance block"
    );
    let mask = any_missing
        .then(|| y_block.map(|v| if v.is_nan() { 0.0f32 } else { 1.0 }))
        .map(|m| -> Result<_> { Ok(m.to_tensor(device)?.contiguous()?) })
        .transpose()?;
    let y_tensor = y_block
        .map(|v| if v.is_nan() { 0.0 } else { v })
        .to_tensor(device)?
        .contiguous()?;
    let var_tensor = var_block
        .map(|v| -> Result<_> { Ok(v.to_tensor(device)?.contiguous()?) })
        .transpose()?;
    let conf_tensor = confounders
        .map(|c| -> Result<_> { Ok(c.to_tensor(device)?.contiguous()?) })
        .transpose()?;

    let use_minibatch = n > config.batch_size;

    let tensors = BlockTensors {
        x: x_tensor,
        y: y_tensor,
        mask,
        var: var_tensor,
        conf: conf_tensor,
        p,
        k,
        n,
        use_minibatch,
    };

    let mut fits = Vec::new();
    for (make_prior, label) in make_priors_for_config(config) {
        let mut fit = fit_with_prior(&tensors, &make_prior, config, device)?;
        info!("  {}, avg_elbo={:.2}", label, fit.elbo);
        for &t in &unusable {
            for m in [&mut fit.pip, &mut fit.effect_mean, &mut fit.effect_std] {
                m.column_mut(t).fill(0.0);
            }
        }
        fits.push(fit);
    }
    Ok(PerPriorFitResult::from_fits(fits))
}

pub(crate) enum GeneticModel {
    Susie(RegressionSgvb<SusieVar, PriorKind>),
    BiSusie(RegressionSgvb<BiSusieVar, PriorKind>),
    SpikeSlab(RegressionSgvb<SpikeSlabVar, PriorKind>),
}

pub(crate) struct GeneticModelSpec<'a> {
    pub vb: &'a VarBuilder<'a>,
    pub x_design: Tensor,
    pub sgvb_config: SgvbParams,
    pub model_type: ModelType,
    pub num_components: usize,
    pub p: usize,
    pub k: usize,
    pub prior: PriorKind,
}

impl GeneticModel {
    pub fn new(spec: GeneticModelSpec) -> Result<Self> {
        let prior = spec.prior;
        Ok(match spec.model_type {
            ModelType::Susie => {
                let var_dist = SusieVar::new_with_null(
                    spec.vb.pp("susie"),
                    spec.num_components,
                    spec.p,
                    spec.k,
                )?;
                Self::Susie(RegressionSgvb::from_variational(
                    var_dist,
                    spec.x_design,
                    prior,
                    spec.sgvb_config,
                ))
            }
            ModelType::BiSusie => {
                let var_dist = BiSusieVar::new_with_null(
                    spec.vb.pp("bisusie"),
                    spec.num_components,
                    spec.p,
                    spec.k,
                )?;
                Self::BiSusie(RegressionSgvb::from_variational(
                    var_dist,
                    spec.x_design,
                    prior,
                    spec.sgvb_config,
                ))
            }
            ModelType::SpikeSlab => {
                let var_dist = SpikeSlabVar::new(spec.vb.pp("ss"), spec.p, spec.k, 0.01)?;
                Self::SpikeSlab(RegressionSgvb::from_variational(
                    var_dist,
                    spec.x_design,
                    prior,
                    spec.sgvb_config,
                ))
            }
        })
    }

    pub fn local_reparam_sample(
        &self,
        num_samples: usize,
        x_batch: &Tensor,
    ) -> Result<LocalReparamSample> {
        match self {
            Self::Susie(m) => local_reparam_with_design(m, num_samples, x_batch),
            Self::BiSusie(m) => local_reparam_with_design(m, num_samples, x_batch),
            Self::SpikeSlab(m) => local_reparam_with_design(m, num_samples, x_batch),
        }
    }

    /// The genetic KL terms (effect prior and selection) of each output column,
    /// shape (k); `None` for BiSuSiE, whose columns share the selection.
    pub fn kl_columns(&self, prior_alpha: f64) -> Result<Option<Tensor>> {
        Ok(match self {
            Self::Susie(m) => {
                Some((prior_kl_columns(m)? + m.variational.kl_categorical_columns(prior_alpha)?)?)
            }
            Self::SpikeSlab(m) => {
                Some((prior_kl_columns(m)? + m.variational.kl_bernoulli_columns(prior_alpha)?)?)
            }
            Self::BiSusie(_) => None,
        })
    }

    /// Selection KL: categorical for SuSiE, Bernoulli for spike-slab.
    pub fn kl_selection(&self, prior_alpha: f64) -> Result<Tensor> {
        Ok(match self {
            Self::Susie(m) => m.variational.kl_categorical(prior_alpha)?,
            Self::BiSusie(m) => m.variational.kl_categorical(prior_alpha)?,
            Self::SpikeSlab(m) => m.variational.kl_bernoulli(prior_alpha)?,
        })
    }

    pub fn extract_results(&self) -> Result<(Tensor, Tensor, Tensor)> {
        match self {
            Self::Susie(m) => extract_flat_results(m.variational.pip()?, &m.variational),
            Self::BiSusie(m) => extract_flat_results(m.variational.pip()?, &m.variational),
            Self::SpikeSlab(m) => extract_flat_results(m.variational.pip()?, &m.variational),
        }
    }
}

fn extract_flat_results(
    pip: Tensor,
    var_dist: &impl VariationalDistribution,
) -> Result<(Tensor, Tensor, Tensor)> {
    let eff_mean = var_dist.mean()?;
    let eff_std = var_dist.var()?.sqrt()?;
    Ok((pip, eff_mean, eff_std))
}

/// Precomputed tensors for block fitting.
struct BlockTensors {
    pub x: Tensor,
    pub y: Tensor,
    /// Observed entries of y (n, k), 1 or 0; `None` = all observed.
    pub mask: Option<Tensor>,
    /// Per-observation variance (n, k). None → unit variance (FixedGaussianLikelihood).
    pub var: Option<Tensor>,
    pub conf: Option<Tensor>,
    pub p: usize,
    pub k: usize,
    pub n: usize,
    pub use_minibatch: bool,
}

/// Run the SGVB training loop and return the average ELBO over the trailing window.
pub(crate) fn run_sgvb_loop(
    optimizer: &mut AdamW,
    num_iterations: usize,
    elbo_window: usize,
    mut step_fn: impl FnMut() -> Result<Tensor>,
) -> Result<f32> {
    let mut elbo_buffer: VecDeque<f32> = VecDeque::with_capacity(elbo_window);

    for _iter in 0..num_iterations {
        let loss = step_fn()?;
        optimizer.backward_step(&loss)?;

        let elbo_val = -loss.to_scalar::<f32>()?;
        if elbo_buffer.len() == elbo_window {
            elbo_buffer.pop_front();
        }
        elbo_buffer.push_back(elbo_val);
    }

    Ok(if elbo_buffer.is_empty() {
        0.0
    } else {
        elbo_buffer.iter().sum::<f32>() / elbo_buffer.len() as f32
    })
}

/// Train with a given prior.
fn fit_with_prior(
    tensors: &BlockTensors,
    make_prior: &dyn Fn(&VarBuilder) -> Result<PriorKind>,
    config: &SgvbFitParams,
    device: &Device,
) -> Result<PriorFitResult> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);

    let sgvb_config = SgvbParams {
        num_samples: config.num_sgvb_samples,
        kl_weight: 1.0,
    };

    let conf_model: Option<GaussianRegressionSgvb<FixedGaussianPrior>> =
        if let Some(ref ct) = tensors.conf {
            let conf_prior = FixedGaussianPrior::new(1.0);
            Some(GaussianRegressionSgvb::new(
                vb.pp("conf"),
                ct.clone(),
                tensors.k,
                conf_prior,
                sgvb_config.clone(),
            )?)
        } else {
            None
        };

    let genetic = GeneticModel::new(GeneticModelSpec {
        vb: &vb,
        x_design: tensors.x.clone(),
        sgvb_config,
        model_type: config.model_type,
        num_components: config.num_components,
        p: tensors.p,
        k: tensors.k,
        prior: make_prior(&vb)?,
    })?;

    let mut optimizer = AdamW::new_lr(varmap.all_vars(), config.learning_rate)?;
    let mut rng = StdRng::seed_from_u64(config.seed);
    let mut column_elbos = ColumnElbos::new(config.elbo_window);

    let avg_elbo = run_sgvb_loop(
        &mut optimizer,
        config.num_iterations,
        config.elbo_window,
        || {
            let (x_batch, y_batch, mask_batch, var_batch, conf_batch) = if tensors.use_minibatch {
                let indices: Vec<u32> = (0..config.batch_size)
                    .map(|_| rng.random_range(0..tensors.n as u32))
                    .collect();
                let idx_tensor = Tensor::from_vec(indices, (config.batch_size,), device)?;
                let xb = tensors.x.index_select(&idx_tensor, 0)?;
                let yb = tensors.y.index_select(&idx_tensor, 0)?;
                let mb = tensors
                    .mask
                    .as_ref()
                    .map(|m| m.index_select(&idx_tensor, 0))
                    .transpose()?;
                let vb = tensors
                    .var
                    .as_ref()
                    .map(|v| v.index_select(&idx_tensor, 0))
                    .transpose()?;
                let cb = tensors
                    .conf
                    .as_ref()
                    .map(|ct| ct.index_select(&idx_tensor, 0))
                    .transpose()?;
                (xb, yb, mb, vb, cb)
            } else {
                (
                    tensors.x.clone(),
                    tensors.y.clone(),
                    tensors.mask.clone(),
                    tensors.var.clone(),
                    tensors.conf.clone(),
                )
            };

            let mut samples: Vec<LocalReparamSample> = Vec::new();
            let gen_sample = genetic.local_reparam_sample(config.num_sgvb_samples, &x_batch)?;
            samples.push(gen_sample);

            if let Some(ref cm) = conf_model {
                let conf_sample = if tensors.use_minibatch {
                    local_reparam_with_design(
                        cm,
                        config.num_sgvb_samples,
                        conf_batch.as_ref().unwrap(),
                    )?
                } else {
                    cm.forward(config.num_sgvb_samples)?
                };
                samples.push(conf_sample);
            }

            let base_loss = if let Some(ref vb) = var_batch {
                let likelihood = WeightedGaussianLikelihood::new(y_batch, vb)?;
                samples_local_reparam_loss(&samples, &likelihood, 1.0)?
            } else {
                let mut likelihood = FixedGaussianLikelihood::new(y_batch, 1.0);
                if let Some(m) = mask_batch {
                    likelihood = likelihood.with_mask(m);
                }
                if let Some(kl_gen) = genetic.kl_columns(config.prior_alpha)? {
                    let etas: Vec<&Tensor> = samples.iter().map(|s| &s.eta).collect();
                    let llik = likelihood.log_likelihood_by_column(&etas)?.mean(0)?;
                    let mut kls = vec![kl_gen];
                    if let Some(ref cm) = conf_model {
                        kls.push(prior_kl_columns(cm)?);
                    }
                    column_elbos.push(&llik, &kls)?;
                }
                samples_local_reparam_loss(&samples, &likelihood, 1.0)?
            };
            let kl_sel = genetic.kl_selection(config.prior_alpha)?;
            Ok((base_loss + kl_sel)?)
        },
    )?;

    let (pip_tensor, eff_mean_tensor, eff_std_tensor) = genetic.extract_results()?;
    Ok(PriorFitResult {
        elbo: avg_elbo,
        column_elbos: column_elbos.average(),
        pip: <DMatrix<f32> as ConvertMatOps>::from_tensor(&pip_tensor)?,
        effect_mean: <DMatrix<f32> as ConvertMatOps>::from_tensor(&eff_mean_tensor)?,
        effect_std: <DMatrix<f32> as ConvertMatOps>::from_tensor(&eff_std_tensor)?,
    })
}

/// Compute local reparameterization sample with a custom design matrix (for minibatch).
fn local_reparam_with_design<V: VariationalDistribution, P: AnalyticalKL>(
    model: &RegressionSgvb<V, P>,
    num_samples: usize,
    x_batch: &Tensor,
) -> Result<LocalReparamSample> {
    let theta_mean = model.variational.mean()?;
    let theta_var = model.variational.var()?;

    let eta_mean = x_batch.matmul(&theta_mean)?;
    let x_sq = x_batch.sqr()?;
    let eta_var = x_sq.matmul(&theta_var)?;

    let (nb, k) = eta_mean.dims2()?;
    let device = eta_mean.device();
    let dtype = eta_mean.dtype();

    let half_s = num_samples / 2;
    let epsilon = if half_s > 0 {
        let eps_half = Tensor::randn(0f32, 1f32, (half_s, nb, k), device)?.to_dtype(dtype)?;
        let eps_neg = eps_half.neg()?;
        if num_samples % 2 == 1 {
            let eps_extra = Tensor::randn(0f32, 1f32, (1, nb, k), device)?.to_dtype(dtype)?;
            Tensor::cat(&[eps_half, eps_neg, eps_extra], 0)?
        } else {
            Tensor::cat(&[eps_half, eps_neg], 0)?
        }
    } else {
        Tensor::randn(0f32, 1f32, (1, nb, k), device)?.to_dtype(dtype)?
    };

    let eta_std = (eta_var + 1e-8)?.sqrt()?;
    let eta = eta_mean
        .unsqueeze(0)?
        .broadcast_add(&epsilon.broadcast_mul(&eta_std.unsqueeze(0)?)?)?;

    let kl = model.prior.kl_from_gaussian(&theta_mean, &theta_var)?;
    Ok(LocalReparamSample { eta, kl })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_distr::{Distribution, StandardNormal};

    /// Standardized X (n × p); `y0` = 2·x3 + noise, `y1` = noise.
    fn data(n: usize, p: usize) -> (DMatrix<f32>, DMatrix<f32>) {
        let mut rng = StdRng::seed_from_u64(5);
        let x = DMatrix::from_fn(n, p, |_, _| StandardNormal.sample(&mut rng));
        let y = DMatrix::from_fn(n, 2, |i, t| {
            let e: f32 = StandardNormal.sample(&mut rng);
            if t == 0 {
                2.0 * x[(i, 3)] + e
            } else {
                e
            }
        });
        (x, y)
    }

    /// Variant `j` has the largest PIP of column `t`, above 0.5.
    fn assert_top(pip: &DMatrix<f32>, t: usize, j: usize) {
        let col = pip.column(t);
        let top = col.iamax();
        assert!(top == j && col[j] > 0.5, "top {top}, PIP {}", col[j]);
    }

    fn config() -> SgvbFitParams {
        SgvbFitParams {
            num_components: 3,
            num_iterations: 400,
            prior_vars: vec![0.001, 1.0],
            ..Default::default()
        }
    }

    #[test]
    fn a_block_without_columns_gives_empty_results() {
        let best = PerPriorFitResult::zeros(5, 0, 2, 1.0).best_result();
        assert_eq!(best.pip.shape(), (5, 0));
    }

    #[test]
    fn column_elbos_add_up_to_the_block_elbo() {
        let (x, y) = data(200, 20);
        let res = fit_block_inner(&x, &y, None, None, &config(), &Device::Cpu).unwrap();
        for (total, cols) in res.per_prior_elbos.iter().zip(&res.per_prior_column_elbos) {
            let sum: f32 = cols.iter().sum();
            assert!((sum - total).abs() < 1e-3 * total.abs(), "{sum} vs {total}");
        }
    }

    #[test]
    fn each_column_gets_its_own_prior() {
        let (x, y) = data(200, 20);
        let res = fit_block_inner(&x, &y, None, None, &config(), &Device::Cpu).unwrap();
        assert_eq!(res.best_priors(), vec![1, 0]);
        let best = res.best_result();
        assert_eq!(best.pip.column(0), res.per_prior_pips[1].column(0));
        assert_eq!(best.pip.column(1), res.per_prior_pips[0].column(1));
        assert_top(&best.pip, 0, 3);
    }

    #[test]
    fn missing_values_are_left_out() {
        let (x, mut y) = data(300, 20);
        for i in (0..300).step_by(3) {
            y[(i, 0)] = f32::NAN;
        }
        y.column_mut(1).fill(f32::NAN);
        let res = fit_block_sgvb(&x, &y, None, &config(), &Device::Cpu).unwrap();
        assert!(res.pip.iter().all(|v| v.is_finite()));
        assert_top(&res.pip, 0, 3);
        // an all-missing column is not fitted
        assert!(res.pip.column(1).iter().all(|&v| v == 0.0));
    }
}
