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
use anyhow::Result;
use clap::ValueEnum;
use log::info;
use nalgebra::DMatrix;
use rand::prelude::*;
use std::collections::VecDeque;

/// Compute device selection for SGVB fitting.
#[derive(ValueEnum, Clone, Debug, PartialEq)]
#[clap(rename_all = "lowercase")]
pub enum ComputeDevice {
    Cpu,
    Cuda,
    Metal,
}

impl ComputeDevice {
    /// Create a candle `Device` from this enum.
    pub fn to_device(&self, device_no: usize) -> Result<Device> {
        Ok(match self {
            ComputeDevice::Metal => Device::new_metal(device_no)?,
            ComputeDevice::Cuda => Device::new_cuda(device_no)?,
            ComputeDevice::Cpu => Device::Cpu,
        })
    }
}

/// Prior type for effect sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorType {
    /// Fixed single-Gaussian prior; grid search over prior_vars, pick best ELBO.
    Single,
    /// Mixture-of-Gaussians (ash) prior; prior_vars grid becomes the τ² mixture
    /// components with learnable weights. Single fit, no grid search.
    Ash,
}

impl std::str::FromStr for PriorType {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "single" | "fixed" => Ok(Self::Single),
            "ash" | "mixture" | "mix" => Ok(Self::Ash),
            _ => anyhow::bail!("Unknown prior type: {} (expected: single, ash)", s),
        }
    }
}

/// Model type for SGVB fine-mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    Susie,
    BiSusie,
    SpikeSlab,
}

impl std::str::FromStr for ModelType {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "susie" => Ok(Self::Susie),
            "bisusie" => Ok(Self::BiSusie),
            "spike-slab" | "spikeslab" | "ss" => Ok(Self::SpikeSlab),
            _ => anyhow::bail!("Unknown model type: {}", s),
        }
    }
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

/// Internal result tuple: (avg_elbo, pip, effect_mean, effect_std).
pub(crate) type PriorFitResult = (f32, DMatrix<f32>, DMatrix<f32>, DMatrix<f32>);

/// Result from fitting a single block with per-prior-var results (SGVB-specific).
#[derive(Debug)]
pub struct BlockFitResultDetailed {
    /// Per-prior-var average ELBOs.
    pub per_prior_elbos: Vec<f32>,
    /// Per-prior-var PIPs, shape (p, k) each.
    pub per_prior_pips: Vec<DMatrix<f32>>,
    /// Per-prior-var effect means, shape (p, k) each.
    pub per_prior_effects: Vec<DMatrix<f32>>,
    /// Per-prior-var effect stds, shape (p, k) each.
    pub per_prior_stds: Vec<DMatrix<f32>>,
}

impl BlockFitResultDetailed {
    /// Pick the best prior by local ELBO argmax.
    pub fn best_result(&self) -> BlockFitResult {
        select_best_prior(self)
    }
}

/// Select the best prior by ELBO argmax from a `BlockFitResultDetailed`.
fn select_best_prior(detailed: &BlockFitResultDetailed) -> BlockFitResult {
    let best_idx = detailed
        .per_prior_elbos
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap_or(0);
    BlockFitResult {
        pip: detailed.per_prior_pips[best_idx].clone(),
        effect_mean: detailed.per_prior_effects[best_idx].clone(),
        effect_std: detailed.per_prior_stds[best_idx].clone(),
        avg_elbo: detailed.per_prior_elbos[best_idx],
    }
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
pub(crate) struct BlockTensors {
    pub x: Tensor,
    pub y: Tensor,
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

/// Train with a given prior. Returns (avg_elbo, pip, effect_mean, effect_std).
pub(crate) fn fit_with_prior(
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

    let avg_elbo = run_sgvb_loop(
        &mut optimizer,
        config.num_iterations,
        config.elbo_window,
        || {
            let (x_batch, y_batch, var_batch, conf_batch) = if tensors.use_minibatch {
                let indices: Vec<u32> = (0..config.batch_size)
                    .map(|_| rng.random_range(0..tensors.n as u32))
                    .collect();
                let idx_tensor = Tensor::from_vec(indices, (config.batch_size,), device)?;
                let xb = tensors.x.index_select(&idx_tensor, 0)?;
                let yb = tensors.y.index_select(&idx_tensor, 0)?;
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
                (xb, yb, vb, cb)
            } else {
                (
                    tensors.x.clone(),
                    tensors.y.clone(),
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
                let likelihood = FixedGaussianLikelihood::new(y_batch, 1.0);
                samples_local_reparam_loss(&samples, &likelihood, 1.0)?
            };
            let kl_sel = genetic.kl_selection(config.prior_alpha)?;
            Ok((base_loss + kl_sel)?)
        },
    )?;

    let (pip_tensor, eff_mean_tensor, eff_std_tensor) = genetic.extract_results()?;
    let pip: DMatrix<f32> = <DMatrix<f32> as ConvertMatOps>::from_tensor(&pip_tensor)?;
    let eff_mean: DMatrix<f32> = <DMatrix<f32> as ConvertMatOps>::from_tensor(&eff_mean_tensor)?;
    let eff_std: DMatrix<f32> = <DMatrix<f32> as ConvertMatOps>::from_tensor(&eff_std_tensor)?;

    Ok((avg_elbo, pip, eff_mean, eff_std))
}

/// Compute local reparameterization sample with a custom design matrix (for minibatch).
pub(crate) fn local_reparam_with_design<V: VariationalDistribution, P: AnalyticalKL>(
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

// Re-export shared types that were moved to summary_stats::pipeline

/// Fit a fine-mapping model for a single LD block.
pub fn fit_block_sgvb(
    x_block: &DMatrix<f32>,
    y_block: &DMatrix<f32>,
    confounders: Option<&DMatrix<f32>>,
    config: &SgvbFitParams,
    device: &Device,
) -> Result<BlockFitResult> {
    let detailed = fit_block_inner(x_block, y_block, None, confounders, config, device)?;
    Ok(detailed.best_result())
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
) -> Result<BlockFitResultDetailed> {
    let n = x_block.nrows();
    let p = x_block.ncols();
    let k = y_block.ncols();

    let x_tensor = x_block.to_tensor(device)?.contiguous()?;
    let y_tensor = y_block.to_tensor(device)?.contiguous()?;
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
        var: var_tensor,
        conf: conf_tensor,
        p,
        k,
        n,
        use_minibatch,
    };

    let mut elbos_vec: Vec<f32> = Vec::new();
    let mut pips_vec: Vec<DMatrix<f32>> = Vec::new();
    let mut effects_vec: Vec<DMatrix<f32>> = Vec::new();
    let mut stds_vec: Vec<DMatrix<f32>> = Vec::new();

    for (make_prior, label) in make_priors_for_config(config) {
        let (avg_elbo, pip, eff_mean, eff_std) =
            fit_with_prior(&tensors, &make_prior, config, device)?;
        info!("  {}, avg_elbo={:.2}", label, avg_elbo);
        elbos_vec.push(avg_elbo);
        pips_vec.push(pip);
        effects_vec.push(eff_mean);
        stds_vec.push(eff_std);
    }

    Ok(BlockFitResultDetailed {
        per_prior_elbos: elbos_vec,
        per_prior_pips: pips_vec,
        per_prior_effects: effects_vec,
        per_prior_stds: stds_vec,
    })
}
