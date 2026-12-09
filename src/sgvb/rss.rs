use crate::candle_util::candle_core::{DType, Device, Tensor};
use crate::candle_util::candle_nn::{AdamW, VarBuilder, VarMap};
use crate::candle_util::sgvb::{
    samples_local_reparam_loss, FixedGaussianPrior, GaussianRegressionSGVB, RssLikelihood,
    SGVBConfig,
};
use crate::matrix_util::traits::ConvertMatOps;
use anyhow::Result;
use log::info;
use nalgebra::DMatrix;

use super::config::{BlockFitResultDetailed, FitConfig, PriorFitResult};
use super::models::{GeneticModel, GeneticModelSpec};
use super::training::run_sgvb_loop;
use crate::summary_stats::common::RssParams;
use crate::summary_stats::rss_svd::RssSvdNal;

/// Fit a fine-mapping model for a single LD block using RSS likelihood.
///
/// Uses the eigenspace projection approach (Zhu & Stephens 2017, YPARK/zqtl):
/// z-scores are projected through the SVD of X/√n into K-dimensional space,
/// avoiding explicit R = X'X/n and operating in the efficient K-space.
///
/// Model averaging is performed over the prior_var grid.
/// When `config.sigma2_inf > 0`, an additional intercept component is included.
pub fn fit_block_rss(
    x_block: &DMatrix<f32>,
    z_block: &DMatrix<f32>,
    config: &FitConfig,
    rss: &RssParams,
    device: &Device,
) -> Result<BlockFitResultDetailed> {
    let p = x_block.ncols();
    let k = z_block.ncols();

    let svd = RssSvdNal::from_genotypes(x_block, rss.max_rank, rss.lambda)?;
    let x_design = svd.x_design().to_tensor(device)?.contiguous()?;
    let kk = svd.effective_rank();

    info!(
        "  RSS block: p={}, K={}, T={}, λ={:.2e}, σ²_inf={:.2e}",
        p, kk, k, rss.lambda, config.sigma2_inf,
    );

    // Local LDSC intercept estimation and z-score rescaling
    let mut z_corrected;
    let z_block = if rss.ldsc_intercept {
        z_corrected = z_block.clone();
        let (intercepts, slopes) = svd.ldsc_correct_zscores_inplace(&mut z_corrected);
        for tt in 0..k {
            if intercepts[tt] > 1.01 || slopes[tt].abs() > 0.01 {
                info!(
                    "    LDSC trait {}: intercept={:.3}, slope(h)={:.4}",
                    tt, intercepts[tt], slopes[tt],
                );
            }
        }
        &z_corrected
    } else {
        z_block
    };

    let y_tilde = svd
        .project_zscores(z_block)
        .to_tensor(device)?
        .contiguous()?;
    let rss_lik = RssLikelihood::from_projected(y_tilde);
    let mut results: Vec<PriorFitResult> = Vec::new();

    let intercept_design: Option<Tensor> = if config.sigma2_inf > 0.0 {
        let ones_p = DMatrix::<f32>::from_element(p, 1, 1.0);
        Some(
            svd.project_zscores(&ones_p)
                .to_tensor(device)?
                .contiguous()?,
        )
    } else {
        None
    };

    for (make_prior, label) in super::make_priors_for_config(config) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);

        let sgvb_config = SGVBConfig {
            num_samples: config.num_sgvb_samples,
            kl_weight: 1.0,
        };

        let genetic = GeneticModel::new(GeneticModelSpec {
            vb: &vb,
            x_design: x_design.clone(),
            sgvb_config: sgvb_config.clone(),
            model_type: config.model_type,
            num_components: config.num_components,
            p,
            k,
            prior: make_prior(&vb)?,
        })?;

        let intercept_model: Option<GaussianRegressionSGVB<FixedGaussianPrior>> =
            if let Some(ref int_design) = intercept_design {
                let int_prior = FixedGaussianPrior::new(config.sigma2_inf);
                Some(GaussianRegressionSGVB::new(
                    vb.pp("intercept"),
                    int_design.clone(),
                    k,
                    int_prior,
                    sgvb_config,
                )?)
            } else {
                None
            };

        let mut optimizer = AdamW::new_lr(varmap.all_vars(), config.learning_rate)?;

        let avg_elbo = run_sgvb_loop(
            &mut optimizer,
            config.num_iterations,
            config.elbo_window,
            || {
                let gen_sample =
                    genetic.local_reparam_sample(config.num_sgvb_samples, &x_design)?;
                let mut samples = vec![gen_sample];
                if let Some(ref im) = intercept_model {
                    samples.push(im.forward(config.num_sgvb_samples)?);
                }

                let loss = samples_local_reparam_loss(&samples, &rss_lik, 1.0)?;
                let kl_cat = genetic.kl_selection(config.prior_alpha)?;
                Ok((loss + kl_cat)?)
            },
        )?;

        let (pip_tensor, eff_mean_tensor, eff_std_tensor) = genetic.extract_results()?;
        let pip: DMatrix<f32> = <DMatrix<f32> as ConvertMatOps>::from_tensor(&pip_tensor)?;
        let eff_mean: DMatrix<f32> =
            <DMatrix<f32> as ConvertMatOps>::from_tensor(&eff_mean_tensor)?;
        let eff_std: DMatrix<f32> = <DMatrix<f32> as ConvertMatOps>::from_tensor(&eff_std_tensor)?;

        info!("  {}, avg_elbo={:.2}", label, avg_elbo);
        results.push((avg_elbo, pip, eff_mean, eff_std));
    }

    let elbos: Vec<f32> = results.iter().map(|(e, _, _, _)| *e).collect();
    let pips: Vec<DMatrix<f32>> = results.iter().map(|(_, p, _, _)| p.clone()).collect();
    let effects: Vec<DMatrix<f32>> = results.iter().map(|(_, _, e, _)| e.clone()).collect();
    let stds: Vec<DMatrix<f32>> = results.iter().map(|(_, _, _, s)| s.clone()).collect();

    Ok(BlockFitResultDetailed {
        per_prior_elbos: elbos,
        per_prior_pips: pips,
        per_prior_effects: effects,
        per_prior_stds: stds,
    })
}
