use anyhow::Result;
use clap::{Args, ValueEnum};
use fqtl_rs::engine::candle_core::{DType, Device, Tensor};
use fqtl_rs::io::tensor::IoOps;
use log::info;
use serde::Serialize;

use super::common::{at_least, positive, DeviceArgs, RunArgs};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use fqtl_rs::engine::sgvb::VariationalOutput;
use fqtl_rs::regression::{fit_regression, CoefPrior, Likelihood, RegressionParams};

//
// Helper functions
//

fn get_format_ext(path: &Path) -> String {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let name_lower = name.to_lowercase();

    if name_lower.ends_with(".gz") {
        let stem = &name[..name.len() - 3];
        Path::new(stem)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase()
    } else {
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase()
    }
}

struct LoadedTensor {
    tensor: Tensor,
    col_names: Option<Vec<Box<str>>>,
}

fn load_tensor(path: &Path, device: &Device, with_row_names: bool) -> Result<LoadedTensor> {
    let path_str = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Invalid path"))?;
    let (tensor, col_names) = match get_format_ext(path).as_str() {
        "csv" => (Tensor::from_csv(path_str, None)?, None),
        "parquet" | "pq" => {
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
        _ => (Tensor::from_tsv(path_str, None)?, None),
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

fn load_names(path: &Option<PathBuf>) -> Result<Option<Vec<Box<str>>>> {
    match path {
        Some(p) => {
            let file = File::open(p)?;
            let reader = BufReader::new(file);
            let names: Vec<Box<str>> = reader
                .lines()
                .map(|l| l.map(|s| s.into_boxed_str()))
                .collect::<std::io::Result<_>>()?;
            info!("Loaded {} names from {:?}", names.len(), p);
            Ok(Some(names))
        }
        None => Ok(None),
    }
}

//
// CLI types
//

#[derive(Clone, Debug, ValueEnum, Serialize)]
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
#[derive(Clone, Debug, ValueEnum, Serialize)]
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
        help = "Design matrix for the variance model (default: intercept only)"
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

impl From<&LikelihoodType> for Likelihood {
    fn from(l: &LikelihoodType) -> Self {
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
            likelihood: (&self.likelihood).into(),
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

//
// Main entry point
//

/// Fit and write the outputs; returns the run summary for the parameters file.
pub fn run(args: &FitRegressionArgs) -> Result<serde_json::Value> {
    // Validate argument combinations
    if matches!(args.model, VariationalType::Susie) && args.num_components == 0 {
        anyhow::bail!("--num-components must be greater than 0 with --model susie");
    }

    if matches!(args.likelihood, LikelihoodType::Poisson) && args.x_var.is_some() {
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

    if y_loaded.tensor.dim(0)? != x_loaded.tensor.dim(0)? {
        anyhow::bail!("X and Y must have same number of rows");
    }

    let x_var = match &args.x_var {
        Some(path) => {
            info!("Loading X_var from {:?}", path);
            let loaded = load_tensor(path, &device, args.with_row_names)?;
            info!("  X_var shape: {:?}", loaded.tensor.dims());
            if loaded.tensor.dim(0)? != x_loaded.tensor.dim(0)? {
                anyhow::bail!("X_var must have same number of rows as X");
            }
            Some(loaded.tensor)
        }
        None => None,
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
    let params = args.params();
    let fit = fit_regression(x, y, x_var, &params)?;

    let out = &args.run.output;
    let path = format!("{out}.mean.parquet");
    fit.mean
        .write_parquet(&path, feature_names.as_deref(), output_names.as_deref())?;
    info!("Saved mean to {path}");
    if let (Some(scale), Some(name)) = (&fit.scale, params.likelihood.scale_name()) {
        let path = format!("{out}.{name}.parquet");
        scale.variational.to_melted_parquet(
            &path,
            (None, None),
            (output_names.as_deref(), None),
        )?;
        info!("Saved {name} to {path}");
    }
    Ok(summary)
}
