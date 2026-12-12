use anyhow::{ensure, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;

use super::super::CoefPrior;
use super::ops::Design;
use super::traits::{LocalReparamMoments, VariationalDistribution};
use super::variational_gaussian::GaussianVar;
use super::variational_susie::SusieVar;
use super::GaussianPrior;
use crate::io::parquet::{Column, TableWriter};

/// The linear model η = Xθ with its variational posterior q(θ) of
/// (features × outputs) coefficients, of one family, under a Gaussian prior
/// N(0, τ²) with τ learned.
pub struct RegressionSgvb {
    q: Box<dyn VariationalDistribution + Send + Sync>,
    prior: GaussianPrior,
    /// X, (n, p)
    x_design: Design,
    /// X ⊙ X, for the variance of η
    x_sq: Design,
}

impl RegressionSgvb {
    /// The model of k outputs on the design `x_design` (n, p), with q of the
    /// family of `coef_prior`; its variables are made under `vb`.
    pub(crate) fn new(
        vb: VarBuilder,
        x_design: Tensor,
        k: usize,
        coef_prior: CoefPrior,
    ) -> Result<Self> {
        let p = x_design.dim(1)?;
        let q: Box<dyn VariationalDistribution + Send + Sync> = match coef_prior {
            CoefPrior::Gaussian => Box::new(GaussianVar::new(vb.pp("q"), p, k)?),
            CoefPrior::Susie { num_components } => {
                ensure!(num_components > 0, "SuSiE needs at least one component");
                Box::new(SusieVar::new(vb.pp("q"), num_components, p, k)?)
            }
        };
        Ok(Self {
            q,
            prior: GaussianPrior::new(vb.pp("prior"), 1.0)?,
            x_sq: Design::new(x_design.sqr()?),
            x_design: Design::new(x_design),
        })
    }

    /// Posterior mean of the coefficients, (p, k).
    pub fn coef_mean(&self) -> Result<Tensor> {
        Ok(self.q.mean()?)
    }

    /// Posterior SD of the coefficients, (p, k).
    pub fn coef_sd(&self) -> Result<Tensor> {
        Ok(self.q.var()?.sqrt()?)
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
        stats.extend(self.q.extra_stats()?);
        write_melted(path, feature_names, output_names, &stats)
    }

    /// The local reparameterization trick: η is drawn in n-space from its
    /// moments under q, η = E[η] ± √V[η] ⊙ ε, instead of drawing θ in
    /// p-space. Draws come in antithetic pairs (ε, −ε), so the noise of an
    /// even number of draws has mean exactly zero; an odd count adds one
    /// unpaired draw. Returns the draws, (S, n, k), and KL(q || prior).
    pub(crate) fn forward(&self, num_samples: usize) -> Result<(Tensor, Tensor)> {
        if num_samples == 0 {
            anyhow::bail!("forward needs at least one Monte Carlo sample");
        }
        let LocalReparamMoments {
            eta_mean,
            eta_var,
            kl,
        } = self
            .q
            .local_reparam(&self.x_design, &self.x_sq, &self.prior)?;
        let (n, k) = eta_mean.dims2()?;
        let eta_std = (eta_var + 1e-8)?.sqrt()?.unsqueeze(0)?;
        let eta_mean = eta_mean.unsqueeze(0)?;
        let noise = |s: usize| -> candle_core::Result<Tensor> {
            Tensor::randn(0f32, 1f32, (s, n, k), eta_mean.device())?
                .to_dtype(eta_mean.dtype())?
                .broadcast_mul(&eta_std)
        };
        let mut draws = Vec::with_capacity(3);
        if num_samples >= 2 {
            let half = noise(num_samples / 2)?;
            draws.push(eta_mean.broadcast_add(&half)?);
            draws.push(eta_mean.broadcast_sub(&half)?);
        }
        if num_samples % 2 == 1 {
            draws.push(eta_mean.broadcast_add(&noise(1)?)?);
        }
        Ok((Tensor::cat(&draws, 0)?, kl))
    }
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
    let names = |given: Option<&[Box<str>]>, n: usize, what: &str| -> Result<Vec<Box<str>>> {
        match given {
            Some(names) => {
                ensure!(names.len() == n, "{n} {what}s but {} names", names.len());
                Ok(names.to_vec())
            }
            None => Ok((0..n).map(|i| i.to_string().into()).collect()),
        }
    };
    let row_names = names(row_names, num_rows, "row")?;
    let column_names = names(column_names, num_cols, "column")?;
    let rows: Vec<Box<str>> = row_names
        .iter()
        .flat_map(|r| std::iter::repeat_n(r.clone(), num_cols))
        .collect();
    let cols: Vec<Box<str>> = (0..num_rows).flat_map(|_| column_names.clone()).collect();
    let values = stats
        .iter()
        .map(|(_, t)| t.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>())
        .collect::<candle_core::Result<Vec<_>>>()?;

    let mut columns = vec![("row", Column::Str(&rows)), ("column", Column::Str(&cols))];
    columns.extend(
        stats
            .iter()
            .zip(&values)
            .map(|((n, _), v)| (*n, Column::F32(v))),
    );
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
            let model = RegressionSgvb::new(vb.pp(name), x.clone(), k, prior)?;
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
