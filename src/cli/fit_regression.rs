use anyhow::Result;
use clap::{Args, ValueEnum};
use fqtl_rs::engine::candle_core::{DType, Device, Tensor};
use fqtl_rs::engine::candle_nn::{Optimizer, VarBuilder, VarMap};
use fqtl_rs::io::tensor::IoOps;
use log::info;
use serde::Serialize;

use super::common::{at_least, positive, DeviceArgs, RunArgs};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use fqtl_rs::engine::sgvb::{
    composite_local_reparam_loss, local_reparam_loss, samples_local_reparam_loss, CompositeModel,
    GaussianLikelihood, GaussianPrior, GaussianRegressionSgvb, NegativeBinomialLikelihood,
    PoissonLikelihood, RegressionSgvb, SgvbParams, SusieVar, VariationalOutput,
};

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

fn load_x_var(
    path: &Option<PathBuf>,
    n: usize,
    dtype: DType,
    device: &Device,
    with_row_names: bool,
) -> Result<Tensor> {
    if let Some(ref p) = path {
        info!("Loading X_var from {:?}", p);
        let loaded = load_tensor(p, device, with_row_names)?;
        info!("  X_var shape: {:?}", loaded.tensor.dims());
        if loaded.tensor.dim(0)? != n {
            anyhow::bail!("X_var must have same number of rows as X");
        }
        Ok(loaded.tensor)
    } else {
        info!("Using intercept-only for variance");
        Ok(Tensor::ones((n, 1), dtype, device)?)
    }
}

fn save_output<V: VariationalOutput>(
    var: &V,
    output: &str,
    suffix: &str,
    row_names: Option<&[Box<str>]>,
    col_names: Option<&[Box<str>]>,
) -> Result<()> {
    let path = format!("{output}.{suffix}.parquet");
    var.to_melted_parquet(&path, (row_names, None), (col_names, None))?;
    info!("Saved {} to {}", suffix, path);
    Ok(())
}

//
// Generic training loop
//

fn train<L, P>(
    iters: usize,
    optimizer: &mut impl Optimizer,
    loss_fn: L,
    pip_fn: Option<P>,
) -> Result<()>
where
    L: Fn() -> Result<Tensor>,
    P: Fn() -> Result<String>,
{
    info!("Training for {} iterations", iters);
    for i in 0..iters {
        let loss = loss_fn()?;
        optimizer.backward_step(&loss)?;

        if i % 50 == 0 || i == iters - 1 {
            let loss_val: f32 = loss.to_scalar()?;
            let elbo_val = -loss_val;
            match &pip_fn {
                Some(f) => info!(
                    "iter {:4}: loss = {:10.4}, ELBO = {:10.4}, PIPs: {}",
                    i,
                    loss_val,
                    elbo_val,
                    f()?
                ),
                None => info!(
                    "iter {:4}: loss = {:10.4}, ELBO = {:10.4}",
                    i, loss_val, elbo_val
                ),
            }
        }
    }
    Ok(())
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

//
// Model runners
//

struct RegressionContext<'a> {
    args: &'a FitRegressionArgs,
    x: Tensor,
    y: Tensor,
    vb: VarBuilder<'a>,
    varmap: &'a VarMap,
    config: SgvbParams,
    feature_names: Option<&'a [Box<str>]>,
    output_names: Option<&'a [Box<str>]>,
}

fn run_gaussian_gaussian(ctx: RegressionContext) -> Result<()> {
    let RegressionContext {
        args,
        x,
        y,
        vb,
        varmap,
        config,
        feature_names,
        output_names,
    } = ctx;
    let (n, p, k) = (x.dim(0)?, x.dim(1)?, y.dim(1)?);
    let x_var = load_x_var(&args.x_var, n, DType::F32, x.device(), args.with_row_names)?;
    let p_var = x_var.dim(1)?;

    let model_mean = GaussianRegressionSgvb::new(
        vb.pp("mean"),
        x,
        k,
        GaussianPrior::new(vb.pp("prior_mean"), 1.0)?,
        config.clone(),
    )?;
    let model_var = GaussianRegressionSgvb::new(
        vb.pp("var"),
        x_var,
        k,
        GaussianPrior::new(vb.pp("prior_var"), 1.0)?,
        config.clone(),
    )?;
    let composite = CompositeModel::new(vec![model_mean, model_var]);
    let likelihood = GaussianLikelihood::new(y);

    // Create optimizer AFTER models are created so varmap contains all variables
    let mut optimizer =
        fqtl_rs::engine::candle_nn::AdamW::new_lr(varmap.all_vars(), args.learning_rate)?;

    info!("Mean module: {} features", p);
    info!("Variance module: {} features", p_var);

    train(
        args.num_iterations,
        &mut optimizer,
        || {
            Ok(composite_local_reparam_loss(
                &composite,
                &likelihood,
                config.num_samples,
                1.0,
            )?)
        },
        None::<fn() -> Result<String>>,
    )?;

    info!(
        "Mean coefficients shape: {:?}",
        composite.modules[0].coef_mean()?.dims()
    );
    info!(
        "Variance coefficients shape: {:?}",
        composite.modules[1].coef_mean()?.dims()
    );

    save_output(
        &composite.modules[0].variational,
        &args.run.output,
        "mean",
        feature_names,
        output_names,
    )?;
    save_output(
        &composite.modules[1].variational,
        &args.run.output,
        "var",
        None,
        output_names,
    )
}

fn run_gaussian_susie(ctx: RegressionContext) -> Result<()> {
    let RegressionContext {
        args,
        x,
        y,
        vb,
        varmap,
        config,
        feature_names,
        output_names,
    } = ctx;
    let (n, p, k) = (x.dim(0)?, x.dim(1)?, y.dim(1)?);
    let x_var = load_x_var(&args.x_var, n, DType::F32, x.device(), args.with_row_names)?;
    let p_var = x_var.dim(1)?;

    let susie = SusieVar::new(vb.pp("susie_mean"), args.num_components, p, k)?;
    let model_mean = RegressionSgvb::from_variational(
        susie,
        x,
        GaussianPrior::new(vb.pp("prior_mean"), 1.0)?,
        config.clone(),
    )?;
    let model_var = GaussianRegressionSgvb::new(
        vb.pp("var"),
        x_var,
        k,
        GaussianPrior::new(vb.pp("prior_var"), 1.0)?,
        config.clone(),
    )?;
    let likelihood = GaussianLikelihood::new(y);

    // Create optimizer AFTER models are created so varmap contains all variables
    let mut optimizer =
        fqtl_rs::engine::candle_nn::AdamW::new_lr(varmap.all_vars(), args.learning_rate)?;

    info!(
        "Mean module: {} features, Susie(L={})",
        p, args.num_components
    );
    info!("Variance module: {} features, Gaussian", p_var);

    train(
        args.num_iterations,
        &mut optimizer,
        || {
            let lr_samples = vec![
                model_mean.forward(config.num_samples)?,
                model_var.forward(config.num_samples)?,
            ];
            Ok(samples_local_reparam_loss(&lr_samples, &likelihood, 1.0)?)
        },
        None::<fn() -> Result<String>>,
    )?;

    info!(
        "Mean coefficients shape: {:?}",
        model_mean.coef_mean()?.dims()
    );
    info!(
        "Variance coefficients shape: {:?}",
        model_var.coef_mean()?.dims()
    );

    save_output(
        &model_mean.variational,
        &args.run.output,
        "mean",
        feature_names,
        output_names,
    )?;
    save_output(
        &model_var.variational,
        &args.run.output,
        "var",
        None,
        output_names,
    )
}

fn run_poisson_gaussian(ctx: RegressionContext) -> Result<()> {
    let RegressionContext {
        args,
        x,
        y,
        vb,
        varmap,
        config,
        feature_names,
        output_names,
    } = ctx;
    let k = y.dim(1)?;
    let model = GaussianRegressionSgvb::new(
        vb.pp("model"),
        x,
        k,
        GaussianPrior::new(vb.pp("prior"), 1.0)?,
        config.clone(),
    )?;
    let likelihood = PoissonLikelihood::new(y);

    // Create optimizer AFTER models are created so varmap contains all variables
    let mut optimizer =
        fqtl_rs::engine::candle_nn::AdamW::new_lr(varmap.all_vars(), args.learning_rate)?;

    train(
        args.num_iterations,
        &mut optimizer,
        || {
            Ok(local_reparam_loss(
                &model,
                &likelihood,
                config.num_samples,
                1.0,
            )?)
        },
        None::<fn() -> Result<String>>,
    )?;

    info!("Coefficients shape: {:?}", model.coef_mean()?.dims());
    save_output(
        &model.variational,
        &args.run.output,
        "mean",
        feature_names,
        output_names,
    )
}

fn run_poisson_susie(ctx: RegressionContext) -> Result<()> {
    let RegressionContext {
        args,
        x,
        y,
        vb,
        varmap,
        config,
        feature_names,
        output_names,
    } = ctx;
    let (p, k) = (x.dim(1)?, y.dim(1)?);
    let susie = SusieVar::new(vb.pp("susie"), args.num_components, p, k)?;
    let model = RegressionSgvb::from_variational(
        susie,
        x,
        GaussianPrior::new(vb.pp("prior"), 1.0)?,
        config.clone(),
    )?;
    let likelihood = PoissonLikelihood::new(y);

    // Create optimizer AFTER models are created so varmap contains all variables
    let mut optimizer =
        fqtl_rs::engine::candle_nn::AdamW::new_lr(varmap.all_vars(), args.learning_rate)?;

    train(
        args.num_iterations,
        &mut optimizer,
        || {
            Ok(local_reparam_loss(
                &model,
                &likelihood,
                config.num_samples,
                1.0,
            )?)
        },
        None::<fn() -> Result<String>>,
    )?;

    info!("Coefficients shape: {:?}", model.coef_mean()?.dims());
    save_output(
        &model.variational,
        &args.run.output,
        "mean",
        feature_names,
        output_names,
    )
}

fn run_negbin_gaussian(ctx: RegressionContext) -> Result<()> {
    let RegressionContext {
        args,
        x,
        y,
        vb,
        varmap,
        config,
        feature_names,
        output_names,
    } = ctx;
    let (n, p, k) = (x.dim(0)?, x.dim(1)?, y.dim(1)?);
    let x_var = load_x_var(&args.x_var, n, DType::F32, x.device(), args.with_row_names)?;
    let p_var = x_var.dim(1)?;

    let model_mean = GaussianRegressionSgvb::new(
        vb.pp("mean"),
        x,
        k,
        GaussianPrior::new(vb.pp("prior_mean"), 1.0)?,
        config.clone(),
    )?;
    let model_disp = GaussianRegressionSgvb::new(
        vb.pp("disp"),
        x_var,
        k,
        GaussianPrior::new(vb.pp("prior_disp"), 1.0)?,
        config.clone(),
    )?;
    let composite = CompositeModel::new(vec![model_mean, model_disp]);
    let likelihood = NegativeBinomialLikelihood::new(y);

    // Create optimizer AFTER models are created so varmap contains all variables
    let mut optimizer =
        fqtl_rs::engine::candle_nn::AdamW::new_lr(varmap.all_vars(), args.learning_rate)?;

    info!("Mean module: {} features", p);
    info!("Dispersion module: {} features", p_var);

    train(
        args.num_iterations,
        &mut optimizer,
        || {
            Ok(composite_local_reparam_loss(
                &composite,
                &likelihood,
                config.num_samples,
                1.0,
            )?)
        },
        None::<fn() -> Result<String>>,
    )?;

    info!(
        "Mean coefficients shape: {:?}",
        composite.modules[0].coef_mean()?.dims()
    );
    info!(
        "Dispersion coefficients shape: {:?}",
        composite.modules[1].coef_mean()?.dims()
    );

    save_output(
        &composite.modules[0].variational,
        &args.run.output,
        "mean",
        feature_names,
        output_names,
    )?;
    save_output(
        &composite.modules[1].variational,
        &args.run.output,
        "disp",
        None,
        output_names,
    )
}

fn run_negbin_susie(ctx: RegressionContext) -> Result<()> {
    let RegressionContext {
        args,
        x,
        y,
        vb,
        varmap,
        config,
        feature_names,
        output_names,
    } = ctx;
    let (n, p, k) = (x.dim(0)?, x.dim(1)?, y.dim(1)?);
    let x_var = load_x_var(&args.x_var, n, DType::F32, x.device(), args.with_row_names)?;
    let p_var = x_var.dim(1)?;

    let susie = SusieVar::new(vb.pp("susie_mean"), args.num_components, p, k)?;
    let model_mean = RegressionSgvb::from_variational(
        susie,
        x,
        GaussianPrior::new(vb.pp("prior_mean"), 1.0)?,
        config.clone(),
    )?;
    let model_disp = GaussianRegressionSgvb::new(
        vb.pp("disp"),
        x_var,
        k,
        GaussianPrior::new(vb.pp("prior_disp"), 1.0)?,
        config.clone(),
    )?;
    let likelihood = NegativeBinomialLikelihood::new(y);

    // Create optimizer AFTER models are created so varmap contains all variables
    let mut optimizer =
        fqtl_rs::engine::candle_nn::AdamW::new_lr(varmap.all_vars(), args.learning_rate)?;

    info!(
        "Mean module: {} features, Susie(L={})",
        p, args.num_components
    );
    info!("Dispersion module: {} features, Gaussian", p_var);

    train(
        args.num_iterations,
        &mut optimizer,
        || {
            let lr_samples = vec![
                model_mean.forward(config.num_samples)?,
                model_disp.forward(config.num_samples)?,
            ];
            Ok(samples_local_reparam_loss(&lr_samples, &likelihood, 1.0)?)
        },
        None::<fn() -> Result<String>>,
    )?;

    info!(
        "Mean coefficients shape: {:?}",
        model_mean.coef_mean()?.dims()
    );
    info!(
        "Dispersion coefficients shape: {:?}",
        model_disp.coef_mean()?.dims()
    );

    save_output(
        &model_mean.variational,
        &args.run.output,
        "mean",
        feature_names,
        output_names,
    )?;
    save_output(
        &model_disp.variational,
        &args.run.output,
        "disp",
        None,
        output_names,
    )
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

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let config = SgvbParams::new(args.num_mc_samples);

    info!(
        "Likelihood: {}",
        match args.likelihood {
            LikelihoodType::Gaussian => "Gaussian",
            LikelihoodType::Poisson => "Poisson",
            LikelihoodType::Negbin => "Negative Binomial",
        }
    );
    info!(
        "Variational: {}",
        match args.model {
            VariationalType::Gaussian => "Gaussian".to_string(),
            VariationalType::Susie => format!("Susie(L={})", args.num_components),
        }
    );

    let feat_ref = feature_names.as_deref();
    let out_ref = output_names.as_deref();

    let mk_ctx = |x, y, vb| RegressionContext {
        args,
        x,
        y,
        vb,
        varmap: &varmap,
        config: config.clone(),
        feature_names: feat_ref,
        output_names: out_ref,
    };

    match (&args.likelihood, &args.model) {
        (LikelihoodType::Gaussian, VariationalType::Gaussian) => {
            run_gaussian_gaussian(mk_ctx(x, y, vb))
        }
        (LikelihoodType::Gaussian, VariationalType::Susie) => run_gaussian_susie(mk_ctx(x, y, vb)),
        (LikelihoodType::Poisson, VariationalType::Gaussian) => {
            run_poisson_gaussian(mk_ctx(x, y, vb))
        }
        (LikelihoodType::Poisson, VariationalType::Susie) => run_poisson_susie(mk_ctx(x, y, vb)),
        (LikelihoodType::Negbin, VariationalType::Gaussian) => {
            run_negbin_gaussian(mk_ctx(x, y, vb))
        }
        (LikelihoodType::Negbin, VariationalType::Susie) => run_negbin_susie(mk_ctx(x, y, vb)),
    }?;
    Ok(summary)
}
