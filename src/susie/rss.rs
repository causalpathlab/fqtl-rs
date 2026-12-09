//! SuSiE on summary statistics (RSS likelihood) fit by SGVB, plus post-hoc refinement of
//! high-PIP variants.

use super::sgvb::{
    prior_kl_columns, run_sgvb_loop, ColumnElbos, GeneticModel, GeneticModelSpec,
    PerPriorFitResult, PriorFitResult, SgvbFitParams,
};
use crate::engine::candle_core::{DType, Device, Tensor};
use crate::engine::candle_nn::{AdamW, VarBuilder, VarMap};
use crate::engine::sgvb::{
    samples_local_reparam_loss, FixedGaussianPrior, GaussianRegressionSgvb, RssLikelihood,
    SgvbParams,
};
use crate::linalg::dmatrix::{subset_columns, subset_rows};
use crate::linalg::traits::{ConvertMatOps, MatOps};
use crate::summary_stats::pipeline::{BlockFitResult, RssParams};
use crate::summary_stats::rss::RssSvd;
use crate::summary_stats::LdBlock;
use anyhow::Result;
use log::info;
use nalgebra::DMatrix;
use rustc_hash::FxHashMap;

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
    config: &SgvbFitParams,
    rss: &RssParams,
    device: &Device,
) -> Result<PerPriorFitResult> {
    let p = x_block.ncols();
    let k = z_block.ncols();

    let svd = RssSvd::from_genotypes(x_block, rss.max_rank, rss.lambda)?;
    let x_design = svd.x_design().to_tensor(device)?.contiguous()?;
    let kk = svd.effective_rank();

    info!(
        "  RSS block: p={}, K={}, T={}, λ={:.2e}, σ²_inf={:.2e}",
        p, kk, k, rss.lambda, config.sigma2_inf,
    );

    // Local LDSC intercept correction, then projection into the eigenspace
    let y_tilde = svd
        .project_zscores_ldsc(z_block, rss.ldsc_intercept)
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

    for (make_prior, label) in super::sgvb::make_priors_for_config(config) {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);

        let sgvb_config = SgvbParams {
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

        let intercept_model: Option<GaussianRegressionSgvb<FixedGaussianPrior>> =
            if let Some(ref int_design) = intercept_design {
                let int_prior = FixedGaussianPrior::new(config.sigma2_inf);
                Some(GaussianRegressionSgvb::new(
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
        let mut column_elbos = ColumnElbos::new(config.elbo_window);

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

                if let Some(kl_gen) = genetic.kl_columns(config.prior_alpha)? {
                    let etas: Vec<&Tensor> = samples.iter().map(|s| &s.eta).collect();
                    let llik = rss_lik.log_likelihood_by_column(&etas)?.mean(0)?;
                    let mut kls = vec![kl_gen];
                    if let Some(ref im) = intercept_model {
                        kls.push(prior_kl_columns(im)?);
                    }
                    column_elbos.push(&llik, &kls)?;
                }
                let loss = samples_local_reparam_loss(&samples, &rss_lik, 1.0)?;
                let kl_cat = genetic.kl_selection(config.prior_alpha)?;
                Ok((loss + kl_cat)?)
            },
        )?;

        let (pip_tensor, eff_mean_tensor, eff_std_tensor) = genetic.extract_results()?;
        info!("  {}, avg_elbo={:.2}", label, avg_elbo);
        results.push(PriorFitResult {
            elbo: avg_elbo,
            column_elbos: column_elbos.average(),
            pip: <DMatrix<f32> as ConvertMatOps>::from_tensor(&pip_tensor)?,
            effect_mean: <DMatrix<f32> as ConvertMatOps>::from_tensor(&eff_mean_tensor)?,
            effect_std: <DMatrix<f32> as ConvertMatOps>::from_tensor(&eff_std_tensor)?,
        });
    }

    Ok(PerPriorFitResult::from_fits(results))
}

/// Find the elbow/knee point in sorted (descending) candidates.
fn find_pip_elbow(candidates: &[(usize, f32)]) -> usize {
    let n = candidates.len();
    if n < 3 {
        return n;
    }
    debug_assert!(
        candidates.windows(2).all(|w| w[0].1 >= w[1].1),
        "find_pip_elbow requires descending-sorted input"
    );

    let mid_pip = candidates[n / 2].1;
    let null_thresh = (2.0 * mid_pip).max(0.01);
    let above_null = candidates.partition_point(|&(_, p)| p >= null_thresh);
    if above_null < 3 {
        return above_null;
    }

    let y1 = candidates[0].1 as f64;
    let x2 = (above_null - 1) as f64;
    let y2 = candidates[above_null - 1].1 as f64;

    let dy = y2 - y1;
    let line_len = (x2 * x2 + dy * dy).sqrt();
    if line_len < 1e-12 {
        return above_null;
    }

    let mut max_dist = 0.0f64;
    let mut elbow_idx = 0;
    for (i, &(_, pip)) in candidates.iter().enumerate().take(above_null - 1).skip(1) {
        let px = i as f64;
        let py = pip as f64 - y1;
        let dist = (px * dy - py * x2).abs() / line_len;
        if dist > max_dist {
            max_dist = dist;
            elbow_idx = i;
        }
    }

    elbow_idx + 1
}

/// Parameters for joint refinement of high-PIP variants.
pub struct RefinementParams {
    pub max_variants: usize,
    pub user_lambda: Option<f64>,
    pub ldsc_intercept: bool,
}

/// Input data for joint refinement.
pub struct RefinementInput<'a> {
    pub blocks: &'a [LdBlock],
    pub genotypes: &'a DMatrix<f32>,
    pub zscores: &'a DMatrix<f32>,
    pub snp_ids: &'a [Box<str>],
    pub num_traits: usize,
}

/// Joint refinement: refit a single model on high-PIP variants selected by elbow.
pub fn refine_high_pip_variants(
    mut globally_averaged: Vec<(usize, BlockFitResult)>,
    input: &RefinementInput<'_>,
    fit_config: &SgvbFitParams,
    params: &RefinementParams,
    device: &Device,
) -> Result<Vec<(usize, BlockFitResult)>> {
    let max_variants = params.max_variants;
    let blocks = input.blocks;
    let genotypes = input.genotypes;
    let zscores = input.zscores;
    let snp_ids = input.snp_ids;
    let t = input.num_traits;
    let mut candidates: Vec<(usize, f32)> = Vec::new();
    for (block_idx, result) in &globally_averaged {
        let block = &blocks[*block_idx];
        for snp_j in 0..block.num_snps() {
            let max_pip = (0..t).map(|k| result.pip[(snp_j, k)]).fold(0f32, f32::max);
            candidates.push((block.snp_start + snp_j, max_pip));
        }
    }

    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

    let elbow_n = find_pip_elbow(&candidates);
    let elbow_pip = candidates
        .get(elbow_n.saturating_sub(1))
        .map_or(0.0, |c| c.1);
    candidates.truncate(elbow_n);

    if candidates.len() < 2 {
        info!(
            "Refinement: elbow at {} variants (PIP >= {:.4}), too few — skipping",
            elbow_n, elbow_pip,
        );
        return Ok(globally_averaged);
    }

    if candidates.len() > max_variants {
        log::warn!(
            "Refinement: elbow selected {} variants, capping at {}",
            candidates.len(),
            max_variants,
        );
        candidates.truncate(max_variants);
    }

    let p_sel = candidates.len();
    info!(
        "Refinement: elbow at {} variants (PIP >= {:.4}), fitting joint model",
        p_sel, elbow_pip,
    );

    let sel_indices: Vec<usize> = candidates.iter().map(|&(j, _)| j).collect();
    let mut x_joint = subset_columns(genotypes, sel_indices.iter().copied())?;
    let z_joint = subset_rows(zscores, sel_indices.iter().copied())?;
    x_joint.scale_columns_inplace();

    let n = genotypes.nrows();
    let joint_max_rank = n.min(p_sel);
    let joint_lambda = params.user_lambda.unwrap_or(0.1 / joint_max_rank as f64);

    let mut joint_config = fit_config.clone();
    joint_config.num_components = joint_config.num_components.min(p_sel / 2).max(1);
    joint_config.seed = fit_config.seed.wrapping_add(999);

    let rss_params = RssParams {
        max_rank: joint_max_rank,
        lambda: joint_lambda,
        ldsc_intercept: params.ldsc_intercept,
    };

    let joint_result = fit_block_rss(&x_joint, &z_joint, &joint_config, &rss_params, device)?;
    let refined = joint_result.best_result();

    info!(
        "Refinement: joint ELBO={:.2}, L={}",
        refined.avg_elbo, joint_config.num_components,
    );

    let mut hits: Vec<(f32, usize, usize)> = Vec::new();
    for (j_new, &(j_global, _)) in candidates.iter().enumerate() {
        for trait_k in 0..t {
            let pip = refined.pip[(j_new, trait_k)];
            if pip >= 0.5 {
                hits.push((pip, j_global, trait_k));
            }
        }
    }
    hits.sort_by(|a, b| b.0.total_cmp(&a.0));
    for &(pip, global_snp, trait_k) in hits.iter().take(10) {
        let z = zscores[(global_snp, trait_k)];
        info!(
            "  ** refined {}: trait={}, pip={:.4}, z={:.2}",
            snp_ids[global_snp], trait_k, pip, z,
        );
    }

    let sel_lookup: FxHashMap<usize, usize> = candidates
        .iter()
        .enumerate()
        .map(|(j_new, &(j_global, _))| (j_global, j_new))
        .collect();

    for (block_idx, result) in &mut globally_averaged {
        let block = &blocks[*block_idx];
        for snp_j in 0..block.num_snps() {
            let global_snp = block.snp_start + snp_j;
            if let Some(&j_new) = sel_lookup.get(&global_snp) {
                for trait_k in 0..t {
                    result.pip[(snp_j, trait_k)] = refined.pip[(j_new, trait_k)];
                    result.effect_mean[(snp_j, trait_k)] = refined.effect_mean[(j_new, trait_k)];
                    result.effect_std[(snp_j, trait_k)] = refined.effect_std[(j_new, trait_k)];
                }
            }
        }
    }

    Ok(globally_averaged)
}
