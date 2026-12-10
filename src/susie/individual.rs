//! fit-susie's fit of one LD block, as susieR documents it for covariates
//! (the finemapping vignette): the covariates and an intercept are
//! regressed out of both the phenotype and the genotypes
//! (`remove.covariate.effects`), then `susie()` runs at its defaults on the
//! residuals, with the genotypes standardized. Regressing them out of the
//! phenotype alone would let a variant correlated with a covariate (an
//! ancestry-informative one) pick up the covariate's effect.

use crate::engine::candle_core::Device;
use crate::linalg::traits::ConvertMatOps;
use crate::stats::{is_degenerate, mean_sd};
use crate::summary_stats::pipeline::BlockFitResult;
use crate::summary_stats::rss::{observed_groups, ObservedGroup};
use crate::summary_stats::{compute_block_sumstats, compute_yty_diagonal};
use crate::susie::cavi::{fit_susie_cavi_traits, CaviSusieParams};
use crate::susie::prs::cavi_block_result;
use anyhow::{anyhow, ensure, Result};
use nalgebra::DMatrix;

/// susieR's `remove.covariate.effects`: the residuals of the columns of `m`
/// (n × k, all observed) after least squares on an intercept and the
/// covariates `w` (n × c), by the normal equations as susieR solves them
/// (a pseudo-inverse when the covariates are collinear).
pub fn remove_covariate_effects(m: &DMatrix<f64>, w: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let n = m.nrows();
    ensure!(
        w.nrows() == n,
        "covariates have {} rows, not {n}",
        w.nrows()
    );
    let z = DMatrix::from_fn(
        n,
        w.ncols() + 1,
        |i, j| if j == 0 { 1.0 } else { w[(i, j - 1)] },
    );
    let zt = z.transpose();
    let (a, b) = (&zt * &z, &zt * m);
    let coef = match a.clone().cholesky() {
        Some(chol) => chol.solve(&b),
        None => a
            .svd(true, true)
            .solve(&b, 1e-10)
            .map_err(|e| anyhow!("regressing out covariates: {e}"))?,
    };
    Ok(m - z * coef)
}

/// Each column of `y` (NaN = missing) with the covariates `w` regressed out
/// on its observed rows ([`remove_covariate_effects`]); NaN where missing.
/// Columns missing the same rows share one fit. A column that cannot be used
/// (too few observed values for the covariates, or no variance left) comes
/// back as `(column, reason)`, all NaN.
pub fn residual_traits(y: &DMatrix<f64>, w: &DMatrix<f64>) -> (DMatrix<f64>, Vec<(usize, String)>) {
    let mut out = DMatrix::<f64>::from_element(y.nrows(), y.ncols(), f64::NAN);
    let mut skipped = Vec::new();
    for group in observed_groups(y) {
        let n = group.rows.len();
        let fitted = (|| {
            ensure!(
                n > w.ncols() + 2,
                "only {n} observed values for {} covariates",
                w.ncols()
            );
            let y_obs = y.select_rows(&group.rows).select_columns(&group.cols);
            remove_covariate_effects(&y_obs, &w.select_rows(&group.rows))
        })();
        let resid = match fitted {
            Ok(r) => r,
            Err(e) => {
                skipped.extend(group.cols.iter().map(|&c| (c, e.to_string())));
                continue;
            }
        };
        for (k, &c) in group.cols.iter().enumerate() {
            let r: Vec<f64> = resid.column(k).iter().copied().collect();
            let (m, sd) = mean_sd(&r);
            if is_degenerate(m, sd) {
                skipped.push((c, "no variance left after regressing out covariates".into()));
                continue;
            }
            for (&i, &v) in group.rows.iter().zip(&r) {
                out[(i, c)] = v;
            }
        }
    }
    skipped.sort_by_key(|(c, _)| *c);
    (out, skipped)
}

/// One group of traits observing the same samples, ready for `susie()`.
struct Prepared {
    /// The genotypes with the covariates regressed out, standardized.
    x: DMatrix<f64>,
    /// Each variant's sd after the covariates are regressed out (1 for a
    /// variant with none left), as susieR's `csd`.
    csd: Vec<f64>,
    /// The group's residual traits.
    y: DMatrix<f64>,
}

/// The genotypes `x` (dosages, NaN = missing call) on the group's rows, a
/// missing call filled with the variant's mean there, with the covariates
/// regressed out ([`remove_covariate_effects`]) and each column centred and
/// scaled by its sd (n - 1), as `susie(standardize = TRUE)`. A variant
/// constant on these rows has no variance and stays 0 (susieR's `csd = 1`).
fn prepare(
    x: &DMatrix<f32>,
    y: &DMatrix<f64>,
    w: &DMatrix<f64>,
    group: &ObservedGroup,
) -> Result<Prepared> {
    let rows = &group.rows;
    let n = rows.len();
    ensure!(n > 2, "only {n} observed values");
    let mut xg = DMatrix::<f64>::zeros(n, x.ncols());
    let mut constant = vec![false; x.ncols()];
    for j in 0..x.ncols() {
        let obs: Vec<f64> = rows
            .iter()
            .map(|&i| f64::from(x[(i, j)]))
            .filter(|v| !v.is_nan())
            .collect();
        let mean = obs.iter().sum::<f64>() / obs.len().max(1) as f64;
        constant[j] = obs.iter().all(|&v| v == obs[0]);
        if !constant[j] {
            for (r, &i) in rows.iter().enumerate() {
                let v = f64::from(x[(i, j)]);
                xg[(r, j)] = if v.is_nan() { mean } else { v };
            }
        }
    }
    let mut xr = remove_covariate_effects(&xg, &w.select_rows(rows))?;
    let mut csd = vec![1.0; x.ncols()];
    for (j, mut col) in xr.column_iter_mut().enumerate() {
        if constant[j] {
            col.fill(0.0);
            continue;
        }
        let mean = col.sum() / n as f64;
        let sd = (col.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0)).sqrt();
        csd[j] = if sd > 0.0 { sd } else { 1.0 };
        col.apply(|v| *v = (*v - mean) / csd[j]);
    }
    Ok(Prepared {
        x: xr,
        csd,
        y: y.select_rows(rows).select_columns(&group.cols),
    })
}

/// Marginal z-scores (variants × the group's traits) of the prepared data.
fn marginal_z(p: &Prepared) -> DMatrix<f32> {
    let (x, y) = (p.x.map(|v| v as f32), p.y.map(|v| v as f32));
    let mut z = DMatrix::<f32>::zeros(x.ncols(), y.ncols());
    for rec in compute_block_sumstats(&x, &y, &compute_yty_diagonal(&y), 0) {
        z[(rec.snp_idx, rec.trait_idx)] = rec.z;
    }
    z
}

/// Fit one LD block's traits as `susie()` after susieR's covariate recipe:
/// `x` the block's dosages (individuals × variants, NaN = missing call), `y`
/// the traits with the covariates `w` already regressed out
/// ([`residual_traits`]; NaN = missing). Each group of traits observing the
/// same individuals is fitted on those, with the covariates regressed out of
/// the genotypes there. Returns the block result (posterior means and sds
/// per allele, as susieR's `coef` and `susie_get_posterior_sd`; credible
/// sets pure in the residual genotypes) and the marginal z-scores
/// (variants × traits) of the residual genotypes. A group that cannot be
/// fitted gets zero results and NaN z-scores, with a warning.
pub fn fit_block_susie(
    x: &DMatrix<f32>,
    y: &DMatrix<f64>,
    w: &DMatrix<f64>,
    params: &CaviSusieParams,
) -> Result<(BlockFitResult, DMatrix<f32>)> {
    let (p, k) = (x.ncols(), y.ncols());
    let mut out = BlockFitResult::zeros(p, k, 0.0);
    let mut z = DMatrix::<f32>::from_element(p, k, f32::NAN);
    let (mut elbo_sum, mut num_fitted) = (0.0f32, 0usize);
    for group in observed_groups(y) {
        let prepared = match prepare(x, y, w, &group) {
            Ok(g) => g,
            Err(e) => {
                log::warn!("traits {:?} skipped: {e:#}", group.cols);
                continue;
            }
        };
        let x32 = prepared.x.map(|v| v as f32);
        let fits =
            fit_susie_cavi_traits(&prepared.x.to_tensor(&Device::Cpu)?, &prepared.y, params)?;
        let (mut fit, nf) = cavi_block_result(fits, &x32, &prepared.csd);
        let zg = marginal_z(&prepared);
        for (g, &c) in group.cols.iter().enumerate() {
            out.pip.set_column(c, &fit.pip.column(g));
            out.posterior_mean
                .set_column(c, &fit.posterior_mean.column(g));
            out.posterior_se.set_column(c, &fit.posterior_se.column(g));
            out.credible_sets[c] = std::mem::take(&mut fit.credible_sets[g]);
            z.set_column(c, &zg.column(g));
        }
        elbo_sum += fit.avg_elbo * nf as f32;
        num_fitted += nf;
    }
    out.avg_elbo = elbo_sum / num_fitted.max(1) as f32;
    Ok((out, z))
}

/// The marginal z-scores (variants × traits) [`fit_block_susie`] reports,
/// without the fit: for a block that is not fitted.
pub fn block_marginal_z(
    x: &DMatrix<f32>,
    y: &DMatrix<f64>,
    w: &DMatrix<f64>,
) -> Result<DMatrix<f32>> {
    let mut z = DMatrix::<f32>::from_element(x.ncols(), y.ncols(), f32::NAN);
    for group in observed_groups(y) {
        let zg = marginal_z(&prepare(x, y, w, &group)?);
        for (g, &c) in group.cols.iter().enumerate() {
            z.set_column(c, &zg.column(g));
        }
    }
    Ok(z)
}
