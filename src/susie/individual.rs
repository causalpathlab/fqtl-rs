//! fit-susie's fit of one LD block, as susieR documents it for covariates
//! (the finemapping vignette): the covariates and an intercept are
//! regressed out of both the phenotype and the genotypes
//! (`remove.covariate.effects`), then `susie()` runs at its defaults on the
//! residuals, with the genotypes standardized. Regressing them out of the
//! phenotype alone would let a variant correlated with a covariate (an
//! ancestry-informative one) pick up the covariate's effect.

use crate::engine::candle_core::Device;
use crate::linalg::traits::ConvertMatOps;
use crate::stats::mean_sd_sample;
use crate::summary_stats::pipeline::{BlockFitResult, ElboMean};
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

/// Whether a column with sd `before` has none left once the covariates are
/// regressed out (sd `after`): the covariates explain it, and what remains is
/// rounding. Data may come in f32 (precision about 1e-7), so the threshold
/// sits above that.
fn explained_by_covariates(before: f64, after: f64) -> bool {
    after <= 1e-6 * before
}

/// The traits (columns of `y`, NaN = missing) that cannot be fitted with the
/// covariates `w`, with the reason: too few observed values for the
/// covariates, or no variance left once they are regressed out on the
/// trait's observed rows.
pub fn unusable_traits(y: &DMatrix<f64>, w: &DMatrix<f64>) -> Vec<(usize, String)> {
    let mut skipped = Vec::new();
    for group in observed_groups(y) {
        let n = group.rows.len();
        if n <= w.ncols() + 2 {
            let why = format!("only {n} observed values for {} covariates", w.ncols());
            skipped.extend(group.cols.iter().map(|&c| (c, why.clone())));
            continue;
        }
        let y_obs = y.select_rows(&group.rows).select_columns(&group.cols);
        let resid = match remove_covariate_effects(&y_obs, &w.select_rows(&group.rows)) {
            Ok(r) => r,
            Err(e) => {
                skipped.extend(group.cols.iter().map(|&c| (c, e.to_string())));
                continue;
            }
        };
        for (k, &c) in group.cols.iter().enumerate() {
            let (_, before) = mean_sd_sample(y_obs.column(k).as_slice());
            let (_, after) = mean_sd_sample(resid.column(k).as_slice());
            if explained_by_covariates(before, after) {
                skipped.push((c, "no variance left after regressing out covariates".into()));
            }
        }
    }
    skipped.sort_by_key(|(c, _)| *c);
    skipped
}

/// One group of traits observing the same samples, ready for `susie()`.
struct Prepared {
    /// The variants with variance left after the covariates are regressed
    /// out (indices into the block's).
    kept: Vec<usize>,
    /// Their genotypes, the covariates regressed out, standardized.
    x: DMatrix<f64>,
    /// Their sds after the covariates are regressed out (susieR's `csd`).
    csd: Vec<f64>,
    /// The group's traits, the covariates regressed out.
    y: DMatrix<f64>,
}

/// The group's traits and the genotypes `x` (dosages, NaN = missing call) on
/// its rows, with the covariates regressed out of both
/// ([`remove_covariate_effects`], one solve), and the genotypes centred and
/// scaled by their sd (n - 1), as `susie(standardize = TRUE)`. A missing
/// call is filled with the variant's mean on these rows first (susieR takes
/// no missing genotypes). A variant with no variance left
/// ([`explained_by_covariates`]) is left out: it carries no information, and
/// susieR would hand it about p times the prior weight of the others.
fn prepare(
    x: &DMatrix<f32>,
    y: &DMatrix<f64>,
    w: &DMatrix<f64>,
    group: &ObservedGroup,
) -> Result<Prepared> {
    let (rows, p, k) = (&group.rows, x.ncols(), group.cols.len());
    let n = rows.len();
    ensure!(
        n > w.ncols() + 2,
        "only {n} observed values for {} covariates",
        w.ncols()
    );
    // [X | y] on the group's rows
    let mut xy = DMatrix::<f64>::zeros(n, p + k);
    let mut raw_sd = Vec::with_capacity(p);
    for j in 0..p {
        let obs = rows
            .iter()
            .map(|&i| f64::from(x[(i, j)]))
            .filter(|v| !v.is_nan());
        let mean = obs.clone().sum::<f64>() / obs.count().max(1) as f64;
        let mut col = xy.column_mut(j);
        for (r, &i) in rows.iter().enumerate() {
            let v = f64::from(x[(i, j)]);
            col[r] = if v.is_nan() { mean } else { v };
        }
        raw_sd.push(mean_sd_sample(col.as_slice()).1);
    }
    for (c, &t) in group.cols.iter().enumerate() {
        for (r, &i) in rows.iter().enumerate() {
            xy[(r, p + c)] = y[(i, t)];
        }
    }
    let resid = remove_covariate_effects(&xy, &w.select_rows(rows))?;
    drop(xy);
    let mut kept = Vec::new();
    let mut csd = Vec::new();
    for (j, &before) in raw_sd.iter().enumerate() {
        let (_, sd) = mean_sd_sample(resid.column(j).as_slice());
        if before > 0.0 && !explained_by_covariates(before, sd) {
            kept.push(j);
            csd.push(sd);
        }
    }
    let mut xs = resid.select_columns(&kept);
    for (mut col, &sd) in xs.column_iter_mut().zip(&csd) {
        let mean = col.mean();
        col.apply(|v| *v = (*v - mean) / sd);
    }
    Ok(Prepared {
        kept,
        x: xs,
        csd,
        y: resid.columns(p, k).into_owned(),
    })
}

/// The prepared group's marginal z-scores, into `z` (the block's variants ×
/// traits) at its kept variants and its traits; `x32` is its genotypes in
/// f32.
fn marginal_z_into(g: &Prepared, x32: &DMatrix<f32>, cols: &[usize], z: &mut DMatrix<f32>) {
    let y = g.y.map(|v| v as f32);
    for rec in compute_block_sumstats(x32, &y, &compute_yty_diagonal(&y), 0) {
        z[(g.kept[rec.snp_idx], cols[rec.trait_idx])] = rec.z;
    }
}

/// Fit one group's traits: its block result over the kept variants
/// (posterior means and sds per allele), the number of traits fitted, its
/// marginal z-scores written into `z`, and the kept variants.
fn fit_group(
    x: &DMatrix<f32>,
    y: &DMatrix<f64>,
    w: &DMatrix<f64>,
    group: &ObservedGroup,
    params: &CaviSusieParams,
    z: &mut DMatrix<f32>,
) -> Result<(BlockFitResult, usize, Vec<usize>)> {
    let g = prepare(x, y, w, group)?;
    ensure!(!g.kept.is_empty(), "no variant has variance left");
    let x32 = g.x.map(|v| v as f32);
    let fits = fit_susie_cavi_traits(&g.x.to_tensor(&Device::Cpu)?, &g.y, params)?;
    let (mut fit, num_fitted) = cavi_block_result(fits, &x32, &group.cols);
    // per allele, as susieR's coef and susie_get_posterior_sd
    for (r, &sd) in g.csd.iter().enumerate() {
        let sd = sd as f32;
        fit.posterior_mean
            .row_mut(r)
            .iter_mut()
            .for_each(|v| *v /= sd);
        fit.posterior_se
            .row_mut(r)
            .iter_mut()
            .for_each(|v| *v /= sd);
    }
    marginal_z_into(&g, &x32, &group.cols, z);
    Ok((fit, num_fitted, g.kept))
}

/// Fit one LD block's traits as `susie()` after susieR's covariate recipe:
/// `x` the block's dosages (individuals × variants, NaN = missing call), `y`
/// its traits (NaN = missing), `w` the covariates. Each group of traits
/// observing the same individuals is fitted on those, with the covariates
/// regressed out of the traits and the genotypes there ([`prepare`]).
/// Returns the block result (posterior means and sds per allele, as susieR's
/// `coef` and `susie_get_posterior_sd`; credible sets pure in the residual
/// genotypes) and the marginal z-scores (variants × traits) of the residual
/// genotypes. A group that cannot be fitted gets zero results and NaN
/// z-scores, with a warning; so does a variant left out.
pub fn fit_block_susie(
    x: &DMatrix<f32>,
    y: &DMatrix<f64>,
    w: &DMatrix<f64>,
    params: &CaviSusieParams,
) -> Result<(BlockFitResult, DMatrix<f32>)> {
    let (p, k) = (x.ncols(), y.ncols());
    let mut out = BlockFitResult::zeros(p, k, 0.0);
    let mut z = DMatrix::<f32>::from_element(p, k, f32::NAN);
    let mut elbo = ElboMean::default();
    for group in observed_groups(y) {
        match fit_group(x, y, w, &group, params, &mut z) {
            Ok((fit, num_fitted, kept)) => {
                elbo.add(fit.avg_elbo, num_fitted);
                out.absorb(fit, &kept, &group.cols);
            }
            Err(e) => log::warn!("traits {:?} not fitted: {e:#}", group.cols),
        }
    }
    out.avg_elbo = elbo.mean();
    Ok((out, z))
}

/// The marginal z-scores (variants × traits) [`fit_block_susie`] reports,
/// without the fit: for a block that is not fitted. A group that cannot be
/// prepared gets NaN.
pub fn block_marginal_z(x: &DMatrix<f32>, y: &DMatrix<f64>, w: &DMatrix<f64>) -> DMatrix<f32> {
    let mut z = DMatrix::<f32>::from_element(x.ncols(), y.ncols(), f32::NAN);
    for group in observed_groups(y) {
        match prepare(x, y, w, &group) {
            Ok(g) => marginal_z_into(&g, &g.x.map(|v| v as f32), &group.cols, &mut z),
            Err(e) => log::warn!("traits {:?}: no marginal z-scores: {e:#}", group.cols),
        }
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal};

    /// 200 individuals: 6 variants (variant 2 causal), a covariate `w`.
    fn data() -> (DMatrix<f32>, DMatrix<f64>, DMatrix<f64>) {
        let mut rng = StdRng::seed_from_u64(7);
        let n = 200;
        let w = DMatrix::from_fn(n, 1, |_, _| StandardNormal.sample(&mut rng));
        let x = DMatrix::from_fn(n, 6, |_, _| {
            let u: f64 = StandardNormal.sample(&mut rng);
            (u.abs() * 1.5).round().min(2.0) as f32
        });
        let y = DMatrix::from_fn(n, 1, |i, _| {
            let e: f64 = StandardNormal.sample(&mut rng);
            f64::from(x[(i, 2)]) + 0.5 * w[(i, 0)] + e
        });
        (x, y, w)
    }

    #[test]
    fn variants_without_variance_are_left_out() {
        let (mut x, y, w) = data();
        // variant 0 monomorphic, variant 4 a multiple of the covariate (up
        // to f32 rounding)
        x.column_mut(0).fill(1.0);
        for i in 0..x.nrows() {
            x[(i, 4)] = (3.0 * w[(i, 0)]) as f32;
        }
        assert!(unusable_traits(&y, &w).is_empty());
        let params = CaviSusieParams {
            num_components: 3,
            ..CaviSusieParams::default()
        };
        let (fit, z) = fit_block_susie(&x, &y, &w, &params).unwrap();
        for j in [0, 4] {
            assert_eq!(fit.pip[(j, 0)], 0.0, "variant {j}");
            assert_eq!(fit.posterior_mean[(j, 0)], 0.0, "variant {j}");
            assert!(z[(j, 0)].is_nan(), "variant {j}");
        }
        assert!(fit.pip[(2, 0)] > 0.99, "{}", fit.pip[(2, 0)]);
        let sets = &fit.credible_sets[0];
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].members[0].0, 2);
    }

    #[test]
    fn a_group_that_cannot_be_fitted_leaves_the_others() {
        let (x, y, w) = data();
        // a second trait observed on 2 individuals only
        let mut y2 = DMatrix::from_element(y.nrows(), 2, f64::NAN);
        y2.set_column(0, &y.column(0));
        y2[(0, 1)] = 1.0;
        y2[(1, 1)] = 2.0;
        let (fit, z) = fit_block_susie(&x, &y2, &w, &CaviSusieParams::default()).unwrap();
        assert!(fit.pip[(2, 0)] > 0.99);
        assert!(fit.pip.column(1).iter().all(|&v| v == 0.0));
        assert!(z.column(1).iter().all(|v| v.is_nan()));
        let zs = block_marginal_z(&x, &y2, &w);
        assert!(zs[(2, 0)].abs() > 5.0 && zs[(2, 1)].is_nan());
    }
}
