use anyhow::{ensure, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;

use super::super::CoefPrior;
use super::ops::{reparam, Design};
use super::traits::{LocalReparamMoments, VariationalDistribution};
use super::variational_gaussian::GaussianVar;
use super::variational_susie::SusieVar;
use super::GaussianPrior;
use crate::io::parquet::{Column, TableWriter};

/// The linear model η = b + Xθ with its variational posterior q(θ) of
/// (features × outputs) coefficients, of one family, under a Gaussian prior
/// N(0, τ²) with τ learned, and a per-output intercept b, a point estimate
/// outside that prior. With no features, η = b.
pub struct RegressionSgvb {
    /// None with no features
    coefs: Option<Coefs>,
    intercept: Intercept,
    /// n, the number of samples
    num_samples: usize,
}

/// The coefficients θ: their posterior, prior and design.
struct Coefs {
    q: Box<dyn VariationalDistribution + Send + Sync>,
    prior: GaussianPrior,
    /// X, (n, p)
    design: Design,
}

/// A per-output intercept, (1, k): its starting value plus a learned shift
/// (a variable cannot start at a given tensor).
struct Intercept {
    start: Tensor,
    shift: Tensor,
}

impl RegressionSgvb {
    /// The model of k outputs on the design `x_design` (n, p), with q of the
    /// family of `coef_prior`, and an intercept started at `start` (1, k);
    /// its variables are made under `vb`.
    pub(crate) fn new(
        vb: VarBuilder,
        x_design: Tensor,
        k: usize,
        coef_prior: CoefPrior,
        start: Tensor,
    ) -> Result<Self> {
        let (n, p) = x_design.dims2()?;
        ensure!(start.dims() == [1, k], "the intercept must be (1, {k})");
        let shift = vb.get_with_hints((1, k), "intercept", candle_nn::Init::Const(0.0))?;
        let intercept = Intercept { start, shift };
        let coefs = if p > 0 {
            let q: Box<dyn VariationalDistribution + Send + Sync> = match coef_prior {
                CoefPrior::Gaussian => Box::new(GaussianVar::new(vb.pp("q"), p, k)?),
                CoefPrior::Susie { num_components } => {
                    ensure!(num_components > 0, "SuSiE needs at least one component");
                    Box::new(SusieVar::new(vb.pp("q"), num_components, p, k)?)
                }
            };
            Some(Coefs {
                q,
                prior: GaussianPrior::new(vb.pp("prior"), 1.0)?,
                design: Design::new(x_design)?,
            })
        } else {
            None
        };
        Ok(Self {
            coefs,
            intercept,
            num_samples: n,
        })
    }

    /// Whether the model has coefficients (any features).
    pub fn has_coefs(&self) -> bool {
        self.coefs.is_some()
    }

    fn coefs(&self) -> Result<&Coefs> {
        self.coefs
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("this model has no features"))
    }

    /// The per-output intercept, (1, k).
    pub fn intercept(&self) -> Result<Tensor> {
        Ok((&self.intercept.start + &self.intercept.shift)?)
    }

    /// Posterior mean of the coefficients, (p, k), or an error with no
    /// features.
    pub fn coef_mean(&self) -> Result<Tensor> {
        Ok(self.coefs()?.q.mean()?)
    }

    /// Posterior SD of the coefficients, (p, k), or an error with no
    /// features.
    pub fn coef_sd(&self) -> Result<Tensor> {
        Ok(self.coefs()?.q.var()?.sqrt()?)
    }

    /// Write the posterior as a long parquet table: one row per
    /// coefficient, by feature (`row`) and output (`column`), with its
    /// `mean`, `std` and the family's further statistics (SuSiE: `pip`).
    pub fn write_parquet(
        &self,
        path: &str,
        feature_names: Option<&[Box<str>]>,
        output_names: Option<&[Box<str>]>,
    ) -> Result<()> {
        let mut stats = vec![("mean", self.coef_mean()?), ("std", self.coef_sd()?)];
        stats.extend(self.coefs()?.q.extra_stats()?);
        write_melted(path, feature_names, output_names, &stats)
    }

    /// The local reparameterization trick: η is drawn in n-space from its
    /// moments under q, η = E\[η\] ± √V\[η\] ⊙ ε, instead of drawing θ in
    /// p-space. Draws come in antithetic pairs (ε, −ε), so the noise of an
    /// even number of draws has mean exactly zero; an odd count adds one
    /// unpaired draw. Returns the draws, (S, n, k), and KL(q || prior).
    pub(crate) fn forward(&self, num_samples: usize) -> Result<(Tensor, Tensor)> {
        if num_samples == 0 {
            anyhow::bail!("forward needs at least one Monte Carlo sample");
        }
        let b = self.intercept()?;
        let Some(c) = &self.coefs else {
            // an intercept alone: η = b exactly, and no KL
            let k = b.dim(1)?;
            let eta = b
                .reshape((1, 1, k))?
                .broadcast_as((num_samples, self.num_samples, k))?;
            return Ok((eta, Tensor::zeros((), b.dtype(), b.device())?));
        };
        let LocalReparamMoments {
            eta_mean,
            eta_var,
            kl,
        } = c.q.local_reparam(&c.design, &c.prior)?;
        let eta_mean = eta_mean.broadcast_add(&b)?;
        let (n, k) = eta_mean.dims2()?;
        let normal = |s: usize| -> candle_core::Result<Tensor> {
            Tensor::randn(0f32, 1f32, (s, n, k), eta_mean.device())?.to_dtype(eta_mean.dtype())
        };
        let mut eps = Vec::with_capacity(3);
        if num_samples >= 2 {
            let half = normal(num_samples / 2)?;
            eps.extend([half.clone(), half.neg()?]);
        }
        if num_samples % 2 == 1 {
            eps.push(normal(1)?);
        }
        let eta_std = (eta_var + 1e-8)?.sqrt()?;
        let eta = reparam(&eta_mean, &eta_std, &Tensor::cat(&eps, 0)?)?;
        Ok((eta, kl))
    }
}

/// Intercepts, each (1, k), as a parquet table, one row per output: its
/// name (`column`, numbered from 0 when `output_names` is None) and each
/// intercept, under its own name.
pub fn write_intercepts(
    path: &str,
    output_names: Option<&[Box<str>]>,
    intercepts: &[(String, Tensor)],
) -> Result<()> {
    let values = host_values(intercepts.iter().map(|(_, b)| b))?;
    let k = values.first().map_or(0, Vec::len);
    let names = names_or_numbers(output_names, k, "output")?;
    let mut columns = vec![("column", Column::Str(&names))];
    columns.extend(
        intercepts
            .iter()
            .zip(&values)
            .map(|((name, _), v)| (name.as_str(), Column::F32(v))),
    );
    write_one_row_group(path, &columns)
}

/// `stats`, each (rows, columns), melted row-major into a long parquet
/// table: one row per entry, named by its `row` and `column` (numbered from
/// 0 when `row_names` or `column_names` is None), with each statistic.
fn write_melted(
    path: &str,
    row_names: Option<&[Box<str>]>,
    column_names: Option<&[Box<str>]>,
    stats: &[(&str, Tensor)],
) -> Result<()> {
    let (num_rows, num_cols) = stats[0].1.dims2()?;
    let row_names = names_or_numbers(row_names, num_rows, "row")?;
    let column_names = names_or_numbers(column_names, num_cols, "column")?;
    let rows: Vec<Box<str>> = row_names
        .iter()
        .flat_map(|r| std::iter::repeat_n(r.clone(), num_cols))
        .collect();
    let cols: Vec<Box<str>> = (0..num_rows).flat_map(|_| column_names.clone()).collect();
    let values = host_values(stats.iter().map(|(_, t)| t))?;
    let mut columns = vec![("row", Column::Str(&rows)), ("column", Column::Str(&cols))];
    columns.extend(
        stats
            .iter()
            .zip(&values)
            .map(|((n, _), v)| (*n, Column::F32(v))),
    );
    write_one_row_group(path, &columns)
}

/// The `given` names of `n` things (`what`s), or 0, 1, … without them.
fn names_or_numbers(given: Option<&[Box<str>]>, n: usize, what: &str) -> Result<Vec<Box<str>>> {
    match given {
        Some(names) => {
            ensure!(names.len() == n, "{n} {what}s but {} names", names.len());
            Ok(names.to_vec())
        }
        None => Ok((0..n).map(|i| i.to_string().into()).collect()),
    }
}

/// Each tensor's values on the host, flattened.
fn host_values<'a>(tensors: impl Iterator<Item = &'a Tensor>) -> Result<Vec<Vec<f32>>> {
    Ok(tensors
        .map(|t| t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>())
        .collect::<candle_core::Result<Vec<_>>>()?)
}

/// Named columns as a parquet table of one row group.
fn write_one_row_group(path: &str, columns: &[(&str, Column)]) -> Result<()> {
    let schema: Vec<_> = columns.iter().map(|(n, c)| (*n, c.column_type())).collect();
    let mut writer = TableWriter::create(path, &schema, &[])?;
    writer.write_row_group(&columns.iter().map(|(_, c)| *c).collect::<Vec<_>>())?;
    writer.close()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::parquet::{read_table, ColumnData};
    use candle_core::DType;
    use candle_nn::VarMap;

    /// Both families give (p, k) coefficients, S draws of η, (n, k) each,
    /// and a posterior table with the family's columns.
    #[test]
    fn both_families_sample_and_write_their_posterior() -> Result<()> {
        let (n, p, k, s) = (50, 20, 2, 7);
        let x = Tensor::randn(0f32, 1f32, (n, p), &Device::Cpu)?;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("q.parquet");
        let path = path.to_str().unwrap();
        for (name, prior, columns) in [
            (
                "gauss",
                CoefPrior::Gaussian,
                &["row", "column", "mean", "std"][..],
            ),
            (
                "susie",
                CoefPrior::Susie { num_components: 3 },
                &["row", "column", "mean", "std", "pip"][..],
            ),
        ] {
            let start = Tensor::zeros((1, k), DType::F32, &Device::Cpu)?;
            let model = RegressionSgvb::new(vb.pp(name), x.clone(), k, prior, start)?;
            assert_eq!(model.coef_sd()?.dims(), &[p, k]);
            assert_eq!(model.forward(s)?.0.dims(), &[s, n, k]);
            assert!(model.forward(0).is_err());
            model.write_parquet(path, None, None)?;
            let table = read_table(path)?;
            let names: Vec<&str> = table.iter().map(|(n, _)| n.as_ref()).collect();
            assert_eq!(names, columns);
            assert_eq!(table[2].1.len(), p * k);
        }
        Ok(())
    }

    #[test]
    fn statistics_melt_into_named_rows() -> Result<()> {
        let mean = Tensor::new(&[[1f32, 2.], [3., 4.], [5., 6.]], &Device::Cpu)?;
        let stats = [("mean", mean.clone()), ("std", mean.ones_like()?)];
        let rows: Vec<Box<str>> = vec!["a".into(), "b".into(), "c".into()];
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("q.parquet");
        let path = path.to_str().unwrap();
        write_melted(path, Some(&rows), None, &stats)?;

        let table = read_table(path)?;
        let names: Vec<&str> = table.iter().map(|(n, _)| n.as_ref()).collect();
        assert_eq!(names, ["row", "column", "mean", "std"]);
        let strs = |i: usize| match &table[i].1 {
            ColumnData::Str(v) => v.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
            other => panic!("not text: {other:?}"),
        };
        assert_eq!(strs(0), ["a", "a", "b", "b", "c", "c"]);
        assert_eq!(strs(1), ["0", "1", "0", "1", "0", "1"]);
        assert_eq!(table[2].1, ColumnData::F32(vec![1., 2., 3., 4., 5., 6.]));
        assert!(write_melted(path, Some(&rows[..2]), None, &stats).is_err());
        Ok(())
    }
}
