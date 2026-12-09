use anyhow::Result;
use candle_core::Tensor;
use parquet::basic::{Compression, ConvertedType, Type as ParquetType, ZstdLevel};
use parquet::data_type::{ByteArray, ByteArrayType, FloatType};
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::types::Type;
use std::fs::File;
use std::sync::Arc;

use super::traits::VariationalDistribution;

//
// Traits
//

/// Trait for outputting variational distribution parameters.
pub trait VariationalOutput {
    /// Write to parquet in melted (long) format with row/column names.
    fn to_melted_parquet(
        &self,
        file_path: &str,
        row_names: (Option<&[Box<str>]>, Option<&str>),
        column_names: (Option<&[Box<str>]>, Option<&str>),
    ) -> Result<()>;
}

/// Extended output trait for sparse variational distributions (e.g., Susie).
pub trait SparseVariationalOutput: VariationalOutput {
    /// Write to parquet in melted format (delegates to to_melted_parquet).
    fn to_parquet_sparse(
        &self,
        file_path: &str,
        row_names: Option<&[Box<str>]>,
        column_names: Option<&[Box<str>]>,
    ) -> Result<()> {
        self.to_melted_parquet(file_path, (row_names, None), (column_names, None))
    }
}

//
// Helper functions
//

fn melt_tensor(tensor: &Tensor) -> Result<(Vec<f32>, Vec<usize>, Vec<usize>)> {
    let tensor = tensor.to_device(&candle_core::Device::Cpu)?;
    let dims = tensor.dims();
    let (nrows, ncols) = (dims[0], dims[1]);

    let data: Vec<f32> = tensor.flatten_all()?.to_vec1()?;

    let mut row_idx = Vec::with_capacity(data.len());
    let mut col_idx = Vec::with_capacity(data.len());

    for i in 0..nrows {
        for j in 0..ncols {
            row_idx.push(i);
            col_idx.push(j);
        }
    }

    Ok((data, row_idx, col_idx))
}

fn indices_to_names(indices: &[usize], names: Option<&[Box<str>]>) -> Vec<ByteArray> {
    indices
        .iter()
        .map(|&i| {
            if let Some(names) = names {
                ByteArray::from(names[i].as_ref())
            } else {
                ByteArray::from(i.to_string().as_bytes())
            }
        })
        .collect()
}

/// Write melted data to parquet file.
fn write_melted_parquet(
    file_path: &str,
    schema_name: &str,
    row_title: &str,
    col_title: &str,
    rows: &[ByteArray],
    cols: &[ByteArray],
    value_columns: &[(&str, &[f32])],
) -> Result<()> {
    let mut fields: Vec<(&str, ParquetType, ConvertedType)> = vec![
        (row_title, ParquetType::BYTE_ARRAY, ConvertedType::UTF8),
        (col_title, ParquetType::BYTE_ARRAY, ConvertedType::UTF8),
    ];
    for (name, _) in value_columns {
        fields.push((name, ParquetType::FLOAT, ConvertedType::NONE));
    }

    let schema = Arc::new(
        Type::group_type_builder(schema_name)
            .with_fields(
                fields
                    .iter()
                    .map(|(name, ptype, ctype)| {
                        Arc::new(
                            Type::primitive_type_builder(name, *ptype)
                                .with_repetition(parquet::basic::Repetition::REQUIRED)
                                .with_converted_type(*ctype)
                                .build()
                                .unwrap(),
                        )
                    })
                    .collect(),
            )
            .build()?,
    );

    let file = File::create(file_path)?;
    let zstd_level = ZstdLevel::try_new(5)?;
    let props = Arc::new(
        WriterProperties::builder()
            .set_compression(Compression::ZSTD(zstd_level))
            .build(),
    );
    let mut writer = SerializedFileWriter::new(file, schema, props)?;
    let mut row_group = writer.next_row_group()?;

    // Write string columns
    for data in [rows, cols] {
        if let Some(mut col_writer) = row_group.next_column()? {
            col_writer
                .typed::<ByteArrayType>()
                .write_batch(data, None, None)?;
            col_writer.close()?;
        }
    }

    // Write value columns
    for (_, values) in value_columns {
        if let Some(mut col_writer) = row_group.next_column()? {
            col_writer
                .typed::<FloatType>()
                .write_batch(values, None, None)?;
            col_writer.close()?;
        }
    }

    row_group.close()?;
    writer.close()?;
    Ok(())
}

//
// GaussianVar implementation
//

impl VariationalOutput for super::GaussianVar {
    fn to_melted_parquet(
        &self,
        file_path: &str,
        row_names: (Option<&[Box<str>]>, Option<&str>),
        column_names: (Option<&[Box<str>]>, Option<&str>),
    ) -> Result<()> {
        let mean = VariationalDistribution::mean(self)?;
        let std = self.std()?;

        let (mean_vals, row_idx, col_idx) = melt_tensor(&mean)?;
        let (std_vals, _, _) = melt_tensor(&std)?;

        let rows = indices_to_names(&row_idx, row_names.0);
        let cols = indices_to_names(&col_idx, column_names.0);

        write_melted_parquet(
            file_path,
            "GaussianVar",
            row_names.1.unwrap_or("row"),
            column_names.1.unwrap_or("column"),
            &rows,
            &cols,
            &[("mean", &mean_vals), ("std", &std_vals)],
        )
    }
}

//
// SusieVar implementation
//

impl VariationalOutput for super::SusieVar {
    fn to_melted_parquet(
        &self,
        file_path: &str,
        row_names: (Option<&[Box<str>]>, Option<&str>),
        column_names: (Option<&[Box<str>]>, Option<&str>),
    ) -> Result<()> {
        let mean = self.theta_mean()?;
        let std = VariationalDistribution::var(self)?.sqrt()?;
        let pip = self.pip()?;

        let (mean_vals, row_idx, col_idx) = melt_tensor(&mean)?;
        let (std_vals, _, _) = melt_tensor(&std)?;
        let (pip_vals, _, _) = melt_tensor(&pip)?;

        let rows = indices_to_names(&row_idx, row_names.0);
        let cols = indices_to_names(&col_idx, column_names.0);

        write_melted_parquet(
            file_path,
            "SusieVar",
            row_names.1.unwrap_or("row"),
            column_names.1.unwrap_or("column"),
            &rows,
            &cols,
            &[("mean", &mean_vals), ("std", &std_vals), ("pip", &pip_vals)],
        )
    }
}

impl SparseVariationalOutput for super::SusieVar {}

impl VariationalOutput for super::BiSusieVar {
    fn to_melted_parquet(
        &self,
        file_path: &str,
        row_names: (Option<&[Box<str>]>, Option<&str>),
        column_names: (Option<&[Box<str>]>, Option<&str>),
    ) -> Result<()> {
        let mean = self.theta_mean()?;
        let std = VariationalDistribution::var(self)?.sqrt()?;
        let pip = self.pip()?;

        let (mean_vals, row_idx, col_idx) = melt_tensor(&mean)?;
        let (std_vals, _, _) = melt_tensor(&std)?;
        let (pip_vals, _, _) = melt_tensor(&pip)?;

        let rows = indices_to_names(&row_idx, row_names.0);
        let cols = indices_to_names(&col_idx, column_names.0);

        write_melted_parquet(
            file_path,
            "BiSusieVar",
            row_names.1.unwrap_or("predictor"),
            column_names.1.unwrap_or("outcome"),
            &rows,
            &cols,
            &[("mean", &mean_vals), ("std", &std_vals), ("pip", &pip_vals)],
        )
    }
}

impl SparseVariationalOutput for super::BiSusieVar {}

//
// Tests
//

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};
    use candle_nn::{VarBuilder, VarMap};
    use tempfile::tempdir;

    #[test]
    fn test_parquet_with_names() -> Result<()> {
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &Device::Cpu);
        let susie = super::super::SusieVar::new(vb, 2, 5, 2)?;

        let row_names: Vec<Box<str>> = (0..5).map(|i| format!("gene_{}", i).into()).collect();
        let col_names: Vec<Box<str>> = vec!["output_0".into(), "output_1".into()];

        let dir = tempdir()?;
        let pq_path = dir.path().join("named.parquet");
        susie.to_melted_parquet(
            pq_path.to_str().unwrap(),
            (Some(&row_names), Some("row")),
            (Some(&col_names), None),
        )?;
        assert!(pq_path.exists());

        Ok(())
    }
}
