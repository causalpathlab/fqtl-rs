use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use clap::{Args, ValueEnum};
use fqtl_rs::io::tensor::IoOps;
use log::info;
use serde::Serialize;

use super::common::{at_least, positive, DeviceArgs, RunArgs};
use fqtl_rs::io::results::output_path;
use fqtl_rs::io::text::read_lines;
use fqtl_rs::io::TableFormat;
use fqtl_rs::regression::{
    fit_regression, write_intercepts, CoefPrior, ConstantColumn, DesignKind, Likelihood,
    RegressionParams,
};
use std::path::{Path, PathBuf};

struct LoadedTensor {
    tensor: Tensor,
    col_names: Option<Vec<Box<str>>>,
}

fn load_tensor(path: &Path, device: &Device, with_row_names: bool) -> Result<LoadedTensor> {
    let path_str = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Invalid path"))?;
    let (tensor, col_names) = match TableFormat::from_path(path_str) {
        TableFormat::Csv => (Tensor::from_csv(path_str, None)?, None),
        TableFormat::Parquet => {
            let mat_with_names = if with_row_names {
                Tensor::from_parquet(path_str)?
            } else {
                Tensor::from_parquet_no_row_names(path_str)?
            };
            let cols = if mat_with_names.cols.is_empty() {
                None
            } else {
                Some(mat_with_names.cols)
            };
            (mat_with_names.mat, cols)
        }
        TableFormat::Text => (Tensor::from_tsv(path_str, None)?, None),
    };
    // Convert to f32 on CPU before moving to device (Metal doesn't support f64->f32 conversion)
    let tensor = if tensor.dtype() != DType::F32 {
        tensor.to_dtype(DType::F32)?
    } else {
        tensor
    };
    let tensor = tensor.to_device(device)?;
    Ok(LoadedTensor { tensor, col_names })
}

/// Names, one per line, from `path` (plain or gzipped).
fn load_names(path: &Option<PathBuf>) -> Result<Option<Vec<Box<str>>>> {
    let Some(p) = path else { return Ok(None) };
    let p_str = p
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Invalid path {p:?}"))?;
    let names = read_lines(p_str)?;
    info!("Loaded {} names from {:?}", names.len(), p);
    Ok(Some(names))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LikelihoodType {
    /// Gaussian: y ~ N(X*β, exp(X_var*γ))
    Gaussian,
    /// Poisson: y ~ Poisson(exp(X*β))
    Poisson,
    /// Negative binomial: y ~ NB(exp(X*β), exp(X_var*γ))
    Negbin,
}

/// Variational family for the coefficients.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum VariationalType {
    /// Mean-field Gaussian
    Gaussian,
    /// Sum of single effects
    Susie,
}

#[derive(Args, Debug, Serialize)]
#[serde(rename_all = "kebab-case")]
pub struct FitRegressionArgs {
    #[arg(
        short,
        long,
        help_heading = "Input",
        help = "Design matrix X (parquet or delimited text)"
    )]
    pub x: PathBuf,

    #[arg(
        short,
        long,
        help_heading = "Input",
        help = "Response matrix Y (parquet or delimited text), same rows as X"
    )]
    pub y: PathBuf,

    #[arg(
        long,
        help_heading = "Input",
        help = "Design matrix for the scale model, the log-variance (gaussian) or log-dispersion (negbin), which has its own intercept; default: the intercept only"
    )]
    pub x_var: Option<PathBuf>,

    #[arg(
        long,
        help_heading = "Input",
        help = "File with feature names (one per line)"
    )]
    pub feature_names: Option<PathBuf>,

    #[arg(
        long,
        help_heading = "Input",
        help = "File with output names (one per line)"
    )]
    pub output_names: Option<PathBuf>,

    #[arg(
        long,
        help_heading = "Input",
        help = "Parquet files have row names in column 0"
    )]
    pub with_row_names: bool,

    #[arg(
        long,
        value_enum,
        default_value = "gaussian",
        help_heading = "Model",
        help = "Likelihood of Y"
    )]
    pub likelihood: LikelihoodType,

    #[arg(
        long,
        value_enum,
        default_value = "gaussian",
        help_heading = "Model",
        help = "Variational family for the coefficients"
    )]
    pub model: VariationalType,

    #[arg(
        short = 'L',
        long,
        default_value_t = 10,
        help_heading = "Model",
        help = "Number of SuSiE components L (--model susie)"
    )]
    pub num_components: usize,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 500,
        help_heading = "SGVB",
        help = "Gradient steps"
    )]
    pub num_iterations: usize,

    #[arg(
        long,
        value_parser = positive::<f64>(),
        default_value_t = 0.01,
        help_heading = "SGVB",
        help = "AdamW learning rate"
    )]
    pub learning_rate: f64,

    #[arg(
        value_parser = at_least(1),
        long,
        default_value_t = 50,
        help_heading = "SGVB",
        help = "Monte Carlo samples per gradient step"
    )]
    pub num_mc_samples: usize,

    #[command(flatten)]
    #[serde(flatten)]
    pub device: DeviceArgs,

    #[command(flatten)]
    #[serde(flatten)]
    pub run: RunArgs,
}

impl From<LikelihoodType> for Likelihood {
    fn from(l: LikelihoodType) -> Self {
        match l {
            LikelihoodType::Gaussian => Likelihood::Gaussian,
            LikelihoodType::Poisson => Likelihood::Poisson,
            LikelihoodType::Negbin => Likelihood::Negbin,
        }
    }
}

impl FitRegressionArgs {
    fn params(&self) -> RegressionParams {
        RegressionParams {
            likelihood: self.likelihood.into(),
            coef_prior: match self.model {
                VariationalType::Gaussian => CoefPrior::Gaussian,
                VariationalType::Susie => CoefPrior::Susie {
                    num_components: self.num_components,
                },
            },
            num_iterations: self.num_iterations,
            learning_rate: self.learning_rate,
            num_mc_samples: self.num_mc_samples,
        }
    }
}

/// The tables a fit may write.
pub const FILES: [&str; 4] = [
    "mean.parquet",
    "intercept.parquet",
    "var.parquet",
    "disp.parquet",
];

/// Fit and write the outputs; returns the run summary for the parameters file.
pub fn run(args: &FitRegressionArgs) -> Result<serde_json::Value> {
    // flag errors before any file is read
    if args.model == VariationalType::Susie && args.num_components == 0 {
        anyhow::bail!("--num-components must be greater than 0 with --model susie");
    }
    if args.likelihood == LikelihoodType::Poisson && args.x_var.is_some() {
        anyhow::bail!("--x-var is not used with Poisson likelihood (only Gaussian and Negbin)");
    }

    args.run.init()?;
    let device = args.device.to_device()?;
    info!("Using device: {:?}", device);

    info!("Loading X from {:?}", args.x);
    let x_loaded = load_tensor(&args.x, &device, args.with_row_names)?;
    info!("  X shape: {:?}", x_loaded.tensor.dims());

    info!("Loading Y from {:?}", args.y);
    let y_loaded = load_tensor(&args.y, &device, args.with_row_names)?;
    info!("  Y shape: {:?}", y_loaded.tensor.dims());

    let (x_var, x_var_names) = match &args.x_var {
        Some(path) => {
            info!("Loading X_var from {:?}", path);
            let loaded = load_tensor(path, &device, args.with_row_names)?;
            info!("  X_var shape: {:?}", loaded.tensor.dims());
            (Some(loaded.tensor), loaded.col_names)
        }
        None => (None, None),
    };

    // Use column names from parquet if available, otherwise fall back to CLI args
    let feature_names = load_names(&args.feature_names)?.or(x_loaded.col_names);
    let output_names = load_names(&args.output_names)?.or(y_loaded.col_names);

    let x = x_loaded.tensor;
    let y = y_loaded.tensor;
    let summary = serde_json::json!({
        "num_samples": x.dim(0)?,
        "num_features": x.dim(1)?,
        "num_outputs": y.dim(1)?,
    });

    info!(
        "Likelihood: {:?}, coefficients: {:?}",
        args.likelihood, args.model
    );
    let fit = fit_regression(x, y, x_var, &args.params()).map_err(|e| {
        // a constant column, by name where there are names
        let Some(c) = e.downcast_ref::<ConstantColumn>() else {
            return e;
        };
        let (names, design) = match c.design {
            DesignKind::Mean => (feature_names.as_deref(), "X"),
            DesignKind::Scale => (x_var_names.as_deref(), "--x-var"),
        };
        match names.and_then(|n| n.get(c.column)) {
            Some(name) => anyhow::anyhow!(
                "{name:?} of {design} is constant: fit-regression fits an intercept of its own, \
                 so leave that column out"
            ),
            None => e,
        }
    })?;

    let output_names = output_names.as_deref();
    let path = output_path(&args.run.output, "mean.parquet");
    fit.mean
        .write_parquet(&path, feature_names.as_deref(), output_names)?;
    info!("Saved mean to {path}");
    let path = output_path(&args.run.output, "intercept.parquet");
    write_intercepts(&path, output_names, &fit.intercepts()?)?;
    info!("Saved intercepts to {path}");
    if let Some(scale) = fit.scale.as_ref().filter(|s| s.model.has_coefs()) {
        let path = output_path(&args.run.output, &format!("{}.parquet", scale.name));
        scale
            .model
            .write_parquet(&path, x_var_names.as_deref(), output_names)?;
        info!("Saved {} to {path}", scale.name);
    }
    Ok(summary)
}
