//! Reading a numeric matrix from a delimited text or a parquet file.

use crate::io::parquet::read_numeric_columns;
use crate::io::text::read_lines_of_numbers;

use candle_core::{Device, Tensor};

/// The matrix in a delimited text file of numbers alone (no header).
pub fn read_delimited(path: &str, delim: char) -> anyhow::Result<Tensor> {
    let rows = read_lines_of_numbers(path, delim)?;
    anyhow::ensure!(!rows.is_empty(), "No data in file");
    let dims = (rows.len(), rows[0].len());
    let data: Vec<f32> = rows.into_iter().flatten().collect();
    Ok(Tensor::from_vec(data, dims, &Device::Cpu)?)
}

/// The numeric columns of a parquet file and their names, without its first
/// column if that holds the row names.
pub fn read_parquet(path: &str, with_row_names: bool) -> anyhow::Result<(Tensor, Vec<Box<str>>)> {
    let columns = read_numeric_columns(path, usize::from(with_row_names))?;
    anyhow::ensure!(!columns.is_empty(), "{path}: no column of numbers");
    let dims = (columns.len(), columns[0].1.len());
    let (names, values): (Vec<_>, Vec<_>) = columns.into_iter().unzip();
    let by_column = Tensor::from_vec(values.concat(), dims, &Device::Cpu)?;
    Ok((by_column.t()?.contiguous()?, names))
}

#[cfg(test)]
mod tests;
