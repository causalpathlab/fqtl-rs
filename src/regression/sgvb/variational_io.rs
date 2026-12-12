use anyhow::{ensure, Result};
use candle_core::{Device, Tensor};

use crate::io::parquet::{Column, TableWriter};

/// `stats`, each (rows, columns), melted row-major into a long parquet
/// table: one row per entry, named by its `row` and `column` (numbered from
/// 0 when `row_names` or `column_names` is None), with each statistic.
pub(super) fn write_melted(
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
