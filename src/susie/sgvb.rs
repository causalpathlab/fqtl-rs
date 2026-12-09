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
use crate::linalg::masked::{Masked, MaskedMatOps};
use crate::linalg::traits::ConvertMatOps;
use crate::stats::CredibleSet;
use crate::summary_stats::pipeline::BlockFitResult;
use crate::summary_stats::rss::ObservedGroup;
use crate::susie::susie_credible_sets;
use anyhow::{ensure, Result};
use log::{info, warn};
use nalgebra::DMatrix;
use rand::prelude::*;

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
#[derive(Debug, Clone)]
pub struct PriorFitResult {
    /// Trailing-window average ELBO.
    pub elbo: f32,
    /// Its share of each output column (k), adding up to `elbo`. When the
    /// columns share parameters (BiSuSiE) the ELBO does not split, and each
    /// column gets an even share: every column then picks the same prior.
    pub column_elbos: Vec<f32>,
    /// Shape (p, k).
    pub pip: DMatrix<f32>,
    pub posterior_mean: DMatrix<f32>,
    pub posterior_se: DMatrix<f32>,
    /// Per column, its credible sets (none for spike-and-slab).
    pub credible_sets: Vec<Vec<CredibleSet>>,
}

impl PriorFitResult {
    /// Read a trained model's results; credible sets are pure in `x` (the
    /// genotypes of the fitted variants).
    pub(crate) fn new(
        genetic: &GeneticModel,
        elbo: LoopElbo,
        k: usize,
        x: &DMatrix<f32>,
    ) -> Result<Self> {
        let (pip, posterior_mean, posterior_se) = genetic.extract_results()?;
        let from = <DMatrix<f32> as ConvertMatOps>::from_tensor;
        let credible_sets = match genetic.alpha()? {
            // (L, p, k) -> per column, alpha[l][j]
            Some(a) => a
                .to_dtype(DType::F32)?
                .permute((2, 0, 1))?
                .contiguous()?
                .to_vec3::<f32>()?
                .iter()
                .map(|alpha| susie_credible_sets(alpha, x))
                .collect(),
            None => vec![Vec::new(); k],
        };
        Ok(Self {
            credible_sets,
            column_elbos: elbo
                .columns
                .unwrap_or_else(|| vec![elbo.total / k.max(1) as f32; k]),
            elbo: elbo.total,
            pip: from(&pip)?,
            posterior_mean: from(&posterior_mean)?,
            posterior_se: from(&posterior_se)?,
        })
    }

    /// Zero results on `p` variants × `k` columns with ELBO `elbo`.
    fn zeros(p: usize, k: usize, elbo: f32) -> Self {
        Self {
            elbo,
            column_elbos: vec![elbo / k.max(1) as f32; k],
            pip: DMatrix::zeros(p, k),
            posterior_mean: DMatrix::zeros(p, k),
            posterior_se: DMatrix::zeros(p, k),
            credible_sets: vec![Vec::new(); k],
        }
    }
}

/// Result from fitting a single block: one fit per prior of the grid.
#[derive(Debug)]
pub struct PerPriorFitResult {
    pub fits: Vec<PriorFitResult>,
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
    /// Zero results for `num_priors` priors on `p` variants × `k` columns, each
    /// with ELBO `elbo`.
    pub fn zeros(p: usize, k: usize, num_priors: usize, elbo: f32) -> Self {
        Self {
            fits: vec![PriorFitResult::zeros(p, k, elbo); num_priors],
        }
    }

    /// Add the fit of one group of columns on its observed variants: its
    /// results go to the group's rows and columns, its ELBOs add up.
    pub(crate) fn add_group(&mut self, group: &ObservedGroup, other: PerPriorFitResult) {
        for (f, g) in self.fits.iter_mut().zip(other.fits) {
            f.elbo += g.elbo;
            group.scatter(&g.pip, &mut f.pip);
            group.scatter(&g.posterior_mean, &mut f.posterior_mean);
            group.scatter(&g.posterior_se, &mut f.posterior_se);
            for (&t, sets) in group.cols.iter().zip(&g.credible_sets) {
                f.credible_sets[t] = group.scatter_sets(sets);
            }
            for (&t, e) in group.cols.iter().zip(g.column_elbos) {
                f.column_elbos[t] = e;
            }
        }
    }

    /// The prior chosen for each output column: the argmax of that column's
    /// ELBO.
    pub fn best_priors(&self) -> Vec<usize> {
        let k = self.fits.first().map_or(0, |f| f.column_elbos.len());
        (0..k)
            .map(|t| argmax(self.fits.iter().map(|f| f.column_elbos[t])))
            .collect()
    }

    /// The summed ELBO of each column under its chosen prior.
    pub fn best_avg_elbo(&self) -> f32 {
        self.best_priors()
            .iter()
            .enumerate()
            .map(|(t, &i)| self.fits[i].column_elbos[t])
            .sum()
    }

    /// Each column's results under its chosen prior ([`Self::best_priors`]).
    pub fn best_result(&self) -> BlockFitResult {
        let best = self.best_priors();
        let pick = |m: fn(&PriorFitResult) -> &DMatrix<f32>| {
            let mut out = m(&self.fits[0]).clone();
            for (t, &i) in best.iter().enumerate() {
                out.set_column(t, &m(&self.fits[i]).column(t));
            }
            out
        };
        BlockFitResult {
            pip: pick(|f| &f.pip),
            posterior_mean: pick(|f| &f.posterior_mean),
            posterior_se: pick(|f| &f.posterior_se),
            credible_sets: best
                .iter()
                .enumerate()
                .map(|(t, &i)| self.fits[i].credible_sets[t].clone())
                .collect(),
            avg_elbo: self.best_avg_elbo(),
        }
    }
}

/// One training step: the loss to minimize and, when asked for, each output
/// column's ELBO (k); `None` when the ELBO does not split by column.
pub(crate) struct Step {
    pub loss: Tensor,
    pub column_elbos: Option<Tensor>,
}

/// Each column's ELBO in one step: the expected log-likelihood by column,
/// `llik` (S, k) averaged over samples, minus the genetic KL and the prior KL
/// of an `extra` module (confounders or intercept). `None` when the ELBO does
/// not split by column.
pub(crate) fn column_elbos<V: VariationalDistribution, P: AnalyticalKL>(
    genetic: &GeneticModel,
    prior_alpha: f64,
    llik: impl FnOnce() -> crate::engine::candle_core::Result<Tensor>,
    extra: Option<&RegressionSgvb<V, P>>,
) -> Result<Option<Tensor>> {
    let Some(kl) = genetic.kl_columns(prior_alpha)? else {
        return Ok(None);
    };
    let mut elbo = (llik()?.mean(0)? - kl)?;
    if let Some(m) = extra {
        elbo = (elbo - prior_kl_columns(m)?)?;
    }
    Ok(Some(elbo))
}

/// KL of a regression module's coefficients from its prior, per output column (k).
fn prior_kl_columns<V: VariationalDistribution, P: AnalyticalKL>(
    m: &RegressionSgvb<V, P>,
) -> Result<Tensor> {
    let v = &m.variational;
    Ok(m.prior.kl_elements(&v.mean()?, &v.var()?)?.sum(0)?)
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
    let ym = Masked::<DMatrix<f32>>::from_nan(y_block)?;
    let (counts, constant) = (ym.column_counts()?, ym.constant_columns()?);
    let unusable: Vec<usize> = (0..k)
        .filter(|&t| {
            counts[t] < 2.0 || constant[t] || y_block.column(t).iter().any(|v| v.is_infinite())
        })
        .collect();
    for &t in &unusable {
        warn!(
            "SGVB: column {t} has fewer than 2 observed values, is constant or has infinite \
             values; not fitted"
        );
    }
    let any_missing = counts.iter().any(|&c| c < n as f32);
    ensure!(
        !(any_missing && var_block.is_some()),
        "missing values in y are not supported with a variance block"
    );
    let mask = any_missing
        .then(|| -> Result<_> { Ok(ym.mask.to_tensor(device)?.contiguous()?) })
        .transpose()?;
    let y_tensor = ym.values.to_tensor(device)?.contiguous()?;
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
        let mut fit = fit_with_prior(&tensors, x_block, &make_prior, config, device)?;
        info!("  {}, avg_elbo={:.2}", label, fit.elbo);
        for &t in &unusable {
            for m in [&mut fit.pip, &mut fit.posterior_mean, &mut fit.posterior_se] {
                m.column_mut(t).fill(0.0);
            }
            fit.credible_sets[t].clear();
        }
        fits.push(fit);
    }
    Ok(PerPriorFitResult { fits })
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

    /// Single-effect weights, shape (L, p, k); `None` for spike-and-slab.
    pub fn alpha(&self) -> Result<Option<Tensor>> {
        Ok(match self {
            Self::Susie(m) => Some(m.variational.alpha()?),
            Self::BiSusie(m) => Some(m.variational.alpha_joint()?),
            Self::SpikeSlab(_) => None,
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

/// Trailing-window average ELBO of a training run.
pub(crate) struct LoopElbo {
    pub total: f32,
    /// Per output column; `None` when the ELBO does not split by column.
    pub columns: Option<Vec<f32>>,
}

/// Run the SGVB training loop and return the average ELBO over the trailing
/// window. `step_fn(in_window)` should return column ELBOs only when
/// `in_window`.
pub(crate) fn run_sgvb_loop(
    optimizer: &mut AdamW,
    num_iterations: usize,
    elbo_window: usize,
    mut step_fn: impl FnMut(bool) -> Result<Step>,
) -> Result<LoopElbo> {
    let start = num_iterations.saturating_sub(elbo_window);
    let mut total = 0.0f32;
    let mut columns: Option<Vec<f32>> = None;
    for iter in 0..num_iterations {
        let in_window = iter >= start;
        let step = step_fn(in_window)?;
        optimizer.backward_step(&step.loss)?;
        if !in_window {
            continue;
        }
        total -= step.loss.to_scalar::<f32>()?;
        if let Some(c) = step.column_elbos {
            let c: Vec<f32> = c.detach().to_vec1()?;
            match &mut columns {
                Some(sum) => sum.iter_mut().zip(&c).for_each(|(s, x)| *s += x),
                None => columns = Some(c),
            }
        }
    }
    let len = (num_iterations - start).max(1) as f32;
    Ok(LoopElbo {
        total: total / len,
        columns: columns.map(|c| c.iter().map(|x| x / len).collect()),
    })
}

/// Train with a given prior.
fn fit_with_prior(
    tensors: &BlockTensors,
    x_block: &DMatrix<f32>,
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

    let elbo = run_sgvb_loop(
        &mut optimizer,
        config.num_iterations,
        config.elbo_window,
        |in_window| {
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

            let (base_loss, column_elbos) = if let Some(ref vb) = var_batch {
                let likelihood = WeightedGaussianLikelihood::new(y_batch, vb)?;
                (
                    samples_local_reparam_loss(&samples, &likelihood, 1.0)?,
                    None,
                )
            } else {
                let mut likelihood = FixedGaussianLikelihood::new(y_batch, 1.0);
                if let Some(m) = mask_batch {
                    likelihood = likelihood.with_mask(m);
                }
                let column_elbos = if in_window {
                    let etas: Vec<&Tensor> = samples.iter().map(|s| &s.eta).collect();
                    column_elbos(
                        &genetic,
                        config.prior_alpha,
                        || likelihood.log_likelihood_by_column(&etas),
                        conf_model.as_ref(),
                    )?
                } else {
                    None
                };
                (
                    samples_local_reparam_loss(&samples, &likelihood, 1.0)?,
                    column_elbos,
                )
            };
            let kl_sel = genetic.kl_selection(config.prior_alpha)?;
            Ok(Step {
                loss: (base_loss + kl_sel)?,
                column_elbos,
            })
        },
    )?;
    PriorFitResult::new(&genetic, elbo, tensors.k, x_block)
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
        for f in &res.fits {
            let sum: f32 = f.column_elbos.iter().sum();
            assert!(
                (sum - f.elbo).abs() < 1e-3 * f.elbo.abs(),
                "{sum} vs {}",
                f.elbo
            );
        }
    }

    #[test]
    fn each_column_gets_its_own_prior() {
        let (x, y) = data(200, 20);
        let res = fit_block_inner(&x, &y, None, None, &config(), &Device::Cpu).unwrap();
        assert_eq!(res.best_priors(), vec![1, 0]);
        let best = res.best_result();
        assert_eq!(best.pip.column(0), res.fits[1].pip.column(0));
        assert_eq!(best.pip.column(1), res.fits[0].pip.column(1));
        assert_top(&best.pip, 0, 3);
    }

    #[test]
    fn missing_values_are_left_out() {
        let (x, mut y) = data(300, 20);
        for i in (0..300).step_by(3) {
            y[(i, 0)] = f32::NAN;
        }
        y.column_mut(1).fill(f32::NAN);
        let mut y = y.insert_column(2, 0.0);
        y.set_column(2, &y.column(0).clone_owned());
        y[(4, 2)] = f32::INFINITY;
        let res = fit_block_sgvb(&x, &y, None, &config(), &Device::Cpu).unwrap();
        assert!(res.pip.iter().all(|v| v.is_finite()));
        assert_top(&res.pip, 0, 3);
        // an all-missing column, or one with an infinite value, is not fitted
        assert!(res.pip.column(1).iter().all(|&v| v == 0.0));
        assert!(res.pip.column(2).iter().all(|&v| v == 0.0));
    }
}
