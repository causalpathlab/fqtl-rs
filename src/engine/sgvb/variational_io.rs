use anyhow::{ensure, Result};
use candle_core::{Device, Tensor};

use super::traits::VariationalDistribution;
use crate::io::parquet::{Column, TableWriter};

/// A fitted q written as a long parquet table: one row per coefficient,
/// named by its `row` (feature) and `column` (output), with its posterior
/// `mean`, `std` and any further statistics of the family.
pub trait VariationalOutput {
    /// Write to `path`; rows and columns without names are numbered from 0.
    fn to_melted_parquet(
        &self,
        path: &str,
        row_names: Option<&[Box<str>]>,
        column_names: Option<&[Box<str>]>,
    ) -> Result<()>;
}

impl VariationalOutput for super::GaussianVar {
    fn to_melted_parquet(
        &self,
        path: &str,
        row_names: Option<&[Box<str>]>,
        column_names: Option<&[Box<str>]>,
    ) -> Result<()> {
        let stats = [("mean", self.mean()?), ("std", self.std()?)];
        write_melted(path, row_names, column_names, &stats)
    }
}

impl VariationalOutput for super::SusieVar {
    fn to_melted_parquet(
        &self,
        path: &str,
        row_names: Option<&[Box<str>]>,
        column_names: Option<&[Box<str>]>,
    ) -> Result<()> {
        let stats = [
            ("mean", self.mean()?),
            ("std", self.var()?.sqrt()?),
            ("pip", self.pip()?),
        ];
        write_melted(path, row_names, column_names, &stats)
    }
}

/// `stats`, each (rows, columns), melted row-major into one table.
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
    use crate::engine::sgvb::SusieVar;
    use crate::io::parquet::{read_table, ColumnData};
    use candle_core::DType;
    use candle_nn::{VarBuilder, VarMap};

    #[test]
    fn a_susie_posterior_melts_into_named_rows() -> Result<()> {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let susie = SusieVar::new(vb, 2, 3, 2)?;
        let rows: Vec<Box<str>> = vec!["a".into(), "b".into(), "c".into()];
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("q.parquet");
        let path = path.to_str().unwrap();
        susie.to_melted_parquet(path, Some(&rows), None)?;

        let table = read_table(path)?;
        let names: Vec<&str> = table.iter().map(|(n, _)| n.as_ref()).collect();
        assert_eq!(names, ["row", "column", "mean", "std", "pip"]);
        let strs = |i: usize| match &table[i].1 {
            ColumnData::Str(v) => v.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
            other => panic!("not text: {other:?}"),
        };
        assert_eq!(strs(0), ["a", "a", "b", "b", "c", "c"]);
        assert_eq!(strs(1), ["0", "1", "0", "1", "0", "1"]);
        assert!(susie
            .to_melted_parquet(path, Some(&rows[..2]), None)
            .is_err());
        Ok(())
    }
}
