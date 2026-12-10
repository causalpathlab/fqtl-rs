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
    /// The variants with variance left after the covariates are regressed
    /// out (indices into the block's).
    kept: Vec<usize>,
    /// Their genotypes, the covariates regressed out, standardized.
    x: DMatrix<f64>,
    /// Their sds after the covariates are regressed out (susieR's `csd`).
    csd: Vec<f64>,
    /// The group's residual traits.
    y: DMatrix<f64>,
}

/// A variant whose sd after the covariates are regressed out is at most this
/// fraction of its sd before has none left: the covariates explain it, and
/// what remains is rounding. Genotypes are stored in f32 (precision about
/// 1e-7), so the threshold sits above that.
const RESIDUAL_SD_TOL: f64 = 1e-6;

/// The sample sd (n - 1) of `v`, and its mean.
fn mean_sd_n1(v: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = v.clone().count() as f64;
    let mean = v.clone().sum::<f64>() / n;
    let ss: f64 = v.map(|x| (x - mean).powi(2)).sum();
    (mean, (ss / (n - 1.0)).sqrt())
}

/// The genotypes `x` (dosages, NaN = missing call) on the group's rows, with
/// the covariates regressed out ([`remove_covariate_effects`]) and each
/// column centred and scaled by its sd (n - 1), as `susie(standardize =
/// TRUE)`. A missing call is filled with the variant's mean on these rows
/// before the covariates are regressed out (susieR takes no missing
/// genotypes). A variant with no variance left ([`RESIDUAL_SD_TOL`]) is left
/// out: it carries no information, and susieR would hand it about p times
/// the prior weight of the others.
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
    for j in 0..x.ncols() {
        let obs = rows
            .iter()
            .map(|&i| f64::from(x[(i, j)]))
            .filter(|v| !v.is_nan());
        let mean = obs.clone().sum::<f64>() / obs.count().max(1) as f64;
        for (r, &i) in rows.iter().enumerate() {
            let v = f64::from(x[(i, j)]);
            xg[(r, j)] = if v.is_nan() { mean } else { v };
        }
    }
    let xr = remove_covariate_effects(&xg, &w.select_rows(rows))?;
    let (mut kept, mut csd, mut cols) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..x.ncols() {
        let (_, raw_sd) = mean_sd_n1(xg.column(j).iter().copied());
        let (mean, sd) = mean_sd_n1(xr.column(j).iter().copied());
        if raw_sd > 0.0 && sd > RESIDUAL_SD_TOL * raw_sd {
            kept.push(j);
            csd.push(sd);
            cols.push(xr.column(j).map(|v| (v - mean) / sd));
        }
    }
    Ok(Prepared {
        kept,
        x: if cols.is_empty() {
            DMatrix::zeros(n, 0)
        } else {
            DMatrix::from_columns(&cols)
        },
        csd,
        y: y.select_rows(rows).select_columns(&group.cols),
    })
}

/// Marginal z-scores (the block's variants × the group's traits) of the
/// prepared data; NaN for a variant left out.
fn marginal_z(p: &Prepared, num_snps: usize) -> DMatrix<f32> {
    let (x, y) = (p.x.map(|v| v as f32), p.y.map(|v| v as f32));
    let mut z = DMatrix::<f32>::from_element(num_snps, y.ncols(), f32::NAN);
    for rec in compute_block_sumstats(&x, &y, &compute_yty_diagonal(&y), 0) {
        z[(p.kept[rec.snp_idx], rec.trait_idx)] = rec.z;
    }
    z
}

/// Fit one LD block's traits as `susie()` after susieR's covariate recipe:
/// `x` the block's dosages (individuals × variants, NaN = missing call), `y`
/// the traits with the covariates `w` already regressed out
/// ([`residual_traits`]; NaN = missing). Each group of traits observing the
/// same individuals is fitted on those, with the covariates regressed out of
/// the genotypes there ([`prepare`]). Returns the block result (posterior
/// means and sds per allele, as susieR's `coef` and
/// `susie_get_posterior_sd`; credible sets pure in the residual genotypes)
/// and the marginal z-scores (variants × traits) of the residual genotypes.
/// A group that cannot be fitted gets zero results and NaN z-scores, with a
/// warning; so does a variant left out.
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
        let fitted = (|| {
            let g = prepare(x, y, w, &group)?;
            ensure!(!g.kept.is_empty(), "no variant has variance left");
            let fits = fit_susie_cavi_traits(&g.x.to_tensor(&Device::Cpu)?, &g.y, params)?;
            let x32 = g.x.map(|v| v as f32);
            Ok((cavi_block_result(fits, &x32, &g.csd, &group.cols), g))
        })();
        let ((mut fit, nf), g) = match fitted {
            Ok(f) => f,
            Err(e) => {
                log::warn!("traits {:?} not fitted: {e:#}", group.cols);
                continue;
            }
        };
        let zg = marginal_z(&g, p);
        for (c, &t) in group.cols.iter().enumerate() {
            for (jj, &j) in g.kept.iter().enumerate() {
                out.pip[(j, t)] = fit.pip[(jj, c)];
                out.posterior_mean[(j, t)] = fit.posterior_mean[(jj, c)];
                out.posterior_se[(j, t)] = fit.posterior_se[(jj, c)];
            }
            let mut sets = std::mem::take(&mut fit.credible_sets[c]);
            for cs in &mut sets {
                for m in &mut cs.members {
                    m.0 = g.kept[m.0];
                }
            }
            out.credible_sets[t] = sets;
            z.set_column(t, &zg.column(c));
        }
        elbo_sum += fit.avg_elbo * nf as f32;
        num_fitted += nf;
    }
    out.avg_elbo = elbo_sum / num_fitted.max(1) as f32;
    Ok((out, z))
}

/// The marginal z-scores (variants × traits) [`fit_block_susie`] reports,
/// without the fit: for a block that is not fitted. A group that cannot be
/// prepared gets NaN.
pub fn block_marginal_z(x: &DMatrix<f32>, y: &DMatrix<f64>, w: &DMatrix<f64>) -> DMatrix<f32> {
    let mut z = DMatrix::<f32>::from_element(x.ncols(), y.ncols(), f32::NAN);
    for group in observed_groups(y) {
        match prepare(x, y, w, &group) {
            Ok(g) => {
                let zg = marginal_z(&g, x.ncols());
                for (c, &t) in group.cols.iter().enumerate() {
                    z.set_column(t, &zg.column(c));
                }
            }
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
        let (y, _) = residual_traits(&y, &w);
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
