use parquet::basic::Type as ParquetType;
use parquet::basic::{Compression, ConvertedType, ZstdLevel};
use parquet::data_type::ByteArray;
use parquet::data_type::{ByteArrayType, DoubleType, FloatType, Int32Type, Int64Type};
use parquet::file::properties::WriterProperties;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::{SerializedFileWriter, SerializedRowGroupWriter};
use parquet::record::RowAccessor;
use parquet::schema::types::Type as SchemaType;
use rustc_hash::FxHashSet as HashSet;
use std::any::TypeId;
use std::fs::File;
use std::sync::Arc;

pub struct ParquetReader {
    pub row_major_data: Vec<f64>,
    pub row_names: Vec<Box<str>>,
    pub column_names: Vec<Box<str>>,
}

impl ParquetReader {
    /// Create a new parquet reader for a matrix with row and column
    /// names.
    ///
    /// * `row_name_index`: if `None`, no column is treated as row names
    ///   (row names will be generated as "0", "1", "2", ...)
    ///
    /// * `select_column_index`: if `None`, use all the other columns
    ///
    /// * `select_column_names`: if `None`, use all the other columns
    pub fn new(
        file_path: &str,
        row_name_index: Option<usize>,
        select_columns_index: Option<&[usize]>,
        select_columns_names: Option<&[Box<str>]>,
    ) -> anyhow::Result<Self> {
        let file = File::open(file_path)?;
        let reader = SerializedFileReader::new(file)?;
        let metadata = reader.metadata();
        let nrows = metadata.file_metadata().num_rows() as usize;
        let fields = metadata.file_metadata().schema().get_fields();

        let select_columns: HashSet<usize> = {
            let mut indices: HashSet<usize> = Default::default();

            // Add indices from `select_columns_index` if provided
            if let Some(select) = select_columns_index {
                indices.extend(select.iter().copied());
            }

            // Add indices from `select_columns_names` if provided
            if let Some(names) = select_columns_names {
                indices.extend(fields.iter().enumerate().filter_map(|(j, f)| {
                    if names.iter().any(|name| name.as_ref() == f.name()) {
                        Some(j)
                    } else {
                        None
                    }
                }));
            }

            // Default to all columns if neither is provided
            if indices.is_empty() {
                (0..fields.len()).collect()
            } else {
                indices
            }
        };

        // Get the type of the row name column for later use (if specified)
        let row_name_type = row_name_index.map(|idx| fields[idx].get_physical_type());

        let select_indices = fields
            .iter()
            .enumerate()
            .filter_map(|(j, f)| {
                // Exclude row_name_index column if specified
                let is_row_name_col = row_name_index == Some(j);
                if select_columns.contains(&j) && !is_row_name_col {
                    let tt = f.get_physical_type();
                    match tt {
                        parquet::basic::Type::FLOAT
                        | parquet::basic::Type::DOUBLE
                        | parquet::basic::Type::INT32
                        | parquet::basic::Type::INT64 => Some((tt, j)),
                        _ => None,
                    }
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();

        if select_indices.is_empty() {
            return Err(anyhow::anyhow!("no available columns"));
        }

        let ncols = select_indices.len();

        let column_names: Vec<Box<str>> = select_indices
            .iter()
            .map(|&(_, j)| fields[j].name().to_string().into_boxed_str())
            .collect();

        let row_iter = reader.get_row_iter(None)?;
        let mut row_names: Vec<Box<str>> = Vec::with_capacity(nrows);
        let mut row_major_data: Vec<f64> = Vec::with_capacity(nrows * ncols);

        for (row_counter, record) in row_iter.enumerate() {
            let row = record?;
            // Handle different column types for row names
            let row_name: Box<str> = match (row_name_index, row_name_type) {
                (Some(idx), Some(parquet::basic::Type::BYTE_ARRAY)) => {
                    row.get_string(idx)?.clone().into_boxed_str()
                }
                (Some(idx), Some(parquet::basic::Type::DOUBLE)) => {
                    row.get_double(idx)?.to_string().into_boxed_str()
                }
                (Some(idx), Some(parquet::basic::Type::FLOAT)) => {
                    row.get_float(idx)?.to_string().into_boxed_str()
                }
                (Some(idx), Some(parquet::basic::Type::INT32)) => {
                    row.get_int(idx)?.to_string().into_boxed_str()
                }
                (Some(idx), Some(parquet::basic::Type::INT64)) => {
                    row.get_long(idx)?.to_string().into_boxed_str()
                }
                (Some(idx), Some(_)) => {
                    // Fallback: try string, or use row index
                    row.get_string(idx)
                        .map(|s| s.clone().into_boxed_str())
                        .unwrap_or_else(|_| row_counter.to_string().into_boxed_str())
                }
                // No row name column specified, generate numeric names
                (None, _) | (_, None) => row_counter.to_string().into_boxed_str(),
            };
            row_names.push(row_name);

            let numbers: anyhow::Result<Vec<f64>> =
                select_indices
                    .iter()
                    .try_fold(Vec::with_capacity(ncols), |mut acc, &(tt, j)| {
                        let x = match tt {
                            parquet::basic::Type::DOUBLE => row.get_double(j)?,
                            parquet::basic::Type::FLOAT => row.get_float(j)? as f64,
                            parquet::basic::Type::INT32 => row.get_int(j)? as f64,
                            parquet::basic::Type::INT64 => row.get_long(j)? as f64,
                            _ => {
                                unimplemented!("we just support integer and float/double for now")
                            }
                        };
                        acc.push(x);
                        Ok(acc)
                    });

            row_major_data.extend(numbers?);
        }

        Ok(Self {
            row_major_data,
            row_names,
            column_names,
        })
    }
}

/// write down a string vector of `Box<str>` to `row_group_writer` by creating a
/// new `column_writer`
pub fn parquet_add_bytearray<'a>(
    row_group_writer: &mut SerializedRowGroupWriter<'a, File>,
    data: &[ByteArray],
) -> anyhow::Result<()> {
    if let Some(mut column_writer) = row_group_writer.next_column()? {
        let typed_writer = column_writer.typed::<ByteArrayType>();
        typed_writer.write_batch(data, None, None)?;
        column_writer.close()?;
    }

    Ok(())
}

/// write down a string vector of `Box<str>` to `row_group_writer` by creating a
/// new `column_writer`
pub fn parquet_add_string_column<'a>(
    row_group_writer: &mut SerializedRowGroupWriter<'a, File>,
    data: &[Box<str>],
) -> anyhow::Result<()> {
    let data_bytearray = data
        .iter()
        .map(|x| ByteArray::from(x.as_ref()))
        .collect::<Vec<_>>();

    parquet_add_bytearray(row_group_writer, &data_bytearray)?;
    Ok(())
}

/// Each value of `data` through `f`, or an error naming `ty` if one does not fit.
fn convert<T, U>(data: &[T], f: impl Fn(&T) -> Option<U>, ty: &str) -> anyhow::Result<Vec<U>> {
    let mut out = Vec::with_capacity(data.len());
    for x in data {
        out.push(f(x).ok_or_else(|| anyhow::anyhow!("a value does not fit in {ty}"))?);
    }
    Ok(out)
}

/// write down a numeric vector to `row_group_writer` by creating a
/// new `column_writer`
pub fn parquet_add_numeric_column<'a, T: 'static + num_traits::ToPrimitive>(
    row_group_writer: &mut SerializedRowGroupWriter<'a, File>,
    data: &[T],
) -> anyhow::Result<()> {
    if TypeId::of::<T>() == TypeId::of::<f64>() {
        if let Some(mut column_writer) = row_group_writer.next_column()? {
            let typed_writer = column_writer.typed::<DoubleType>();
            let data = convert(data, T::to_f64, "f64")?;
            typed_writer.write_batch(&data, None, None)?;
            column_writer.close()?;
        }
    } else if TypeId::of::<T>() == TypeId::of::<f32>() {
        if let Some(mut column_writer) = row_group_writer.next_column()? {
            let typed_writer = column_writer.typed::<FloatType>();
            let data = convert(data, T::to_f32, "f32")?;
            typed_writer.write_batch(&data, None, None)?;
            column_writer.close()?;
        }
    } else if TypeId::of::<T>() == TypeId::of::<i32>()
        || TypeId::of::<T>() == TypeId::of::<u32>()
        || TypeId::of::<T>() == TypeId::of::<usize>()
    {
        if let Some(mut column_writer) = row_group_writer.next_column()? {
            let typed_writer = column_writer.typed::<Int32Type>();
            let data = convert(data, T::to_i32, "i32")?;
            typed_writer.write_batch(&data, None, None)?;
            column_writer.close()?;
        }
    } else if TypeId::of::<T>() == TypeId::of::<i64>() || TypeId::of::<T>() == TypeId::of::<u64>() {
        if let Some(mut column_writer) = row_group_writer.next_column()? {
            let typed_writer = column_writer.typed::<Int64Type>();
            let data = convert(data, T::to_i64, "i64")?;
            typed_writer.write_batch(&data, None, None)?;
            column_writer.close()?;
        }
    } else {
        return Err(anyhow::anyhow!("Unsupported data type"));
    }

    Ok(())
}

/// One column of a tidy table for [`write_named_table`]. Borrows its data.
pub enum Column<'a> {
    Str(&'a [Box<str>]),
    F32(&'a [f32]),
    I32(&'a [i32]),
    I64(&'a [i64]),
}

/// Write a mixed-type table to parquet with NO leading key column: exactly the
/// columns given, in that order. The keyless sibling of [`write_named_table`],
/// for tables whose name column sits elsewhere, or that have none.
pub fn write_table(file_path: &str, columns: &[(Box<str>, Column)]) -> anyhow::Result<()> {
    let n = columns.first().map_or(0, |(_, c)| c.len());
    anyhow::ensure!(
        columns.iter().all(|(_, c)| c.len() == n),
        "write_table: every column must have the same length"
    );
    let names: Vec<Box<str>> = columns.iter().map(|(n, _)| n.clone()).collect();
    let types: Vec<ParquetType> = columns.iter().map(|(_, c)| c.parquet_type()).collect();
    let schema = Arc::new(
        SchemaType::group_type_builder("2dMatrix")
            .with_fields(column_fields(&names, &types)?)
            .build()?,
    );
    let file = std::fs::File::create(file_path)?;
    let props = Arc::new(
        WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(5)?))
            .build(),
    );
    let mut fw = SerializedFileWriter::new(file, schema, props)?;
    let mut rg = fw.next_row_group()?;
    for (_, col) in columns {
        match col {
            Column::Str(d) => parquet_add_string_column(&mut rg, d)?,
            Column::F32(d) => parquet_add_numeric_column(&mut rg, d)?,
            Column::I32(d) => parquet_add_numeric_column(&mut rg, d)?,
            Column::I64(d) => parquet_add_numeric_column(&mut rg, d)?,
        }
    }
    rg.close()?;
    fw.close()?;
    Ok(())
}

impl Column<'_> {
    /// Number of rows this column carries.
    pub fn len(&self) -> usize {
        match self {
            Column::Str(d) => d.len(),
            Column::F32(d) => d.len(),
            Column::I32(d) => d.len(),
            Column::I64(d) => d.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn parquet_type(&self) -> ParquetType {
        match self {
            Column::Str(_) => ParquetType::BYTE_ARRAY,
            Column::F32(_) => ParquetType::FLOAT,
            Column::I32(_) => ParquetType::INT32,
            Column::I64(_) => ParquetType::INT64,
        }
    }
}

/// One REQUIRED primitive field per (name, type); strings carry the UTF8
/// converted type.
fn column_fields(
    names: &[Box<str>],
    types: &[ParquetType],
) -> anyhow::Result<Vec<Arc<SchemaType>>> {
    names
        .iter()
        .zip(types)
        .map(|(name, &ty)| {
            let b = SchemaType::primitive_type_builder(name, ty)
                .with_repetition(parquet::basic::Repetition::REQUIRED);
            let b = if ty == ParquetType::BYTE_ARRAY {
                b.with_converted_type(ConvertedType::UTF8)
            } else {
                b
            };
            Ok(Arc::new(b.build()?))
        })
        .collect()
}

/// An owned column of a table, as [`read_table`] returns it.
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnData {
    Str(Vec<Box<str>>),
    F32(Vec<f32>),
    I32(Vec<i32>),
    I64(Vec<i64>),
}

impl ColumnData {
    /// The column, borrowed for [`write_table`].
    pub fn as_column(&self) -> Column<'_> {
        match self {
            ColumnData::Str(d) => Column::Str(d),
            ColumnData::F32(d) => Column::F32(d),
            ColumnData::I32(d) => Column::I32(d),
            ColumnData::I64(d) => Column::I64(d),
        }
    }

    /// An empty column of the same type.
    fn empty_like(&self) -> Self {
        match self {
            ColumnData::Str(_) => ColumnData::Str(Vec::new()),
            ColumnData::F32(_) => ColumnData::F32(Vec::new()),
            ColumnData::I32(_) => ColumnData::I32(Vec::new()),
            ColumnData::I64(_) => ColumnData::I64(Vec::new()),
        }
    }

    /// Append `other`'s `rows` (a column of the same type).
    fn extend_from(&mut self, other: &Self, rows: std::ops::Range<usize>) -> anyhow::Result<()> {
        match (self, other) {
            (ColumnData::Str(a), ColumnData::Str(b)) => a.extend_from_slice(&b[rows]),
            (ColumnData::F32(a), ColumnData::F32(b)) => a.extend_from_slice(&b[rows]),
            (ColumnData::I32(a), ColumnData::I32(b)) => a.extend_from_slice(&b[rows]),
            (ColumnData::I64(a), ColumnData::I64(b)) => a.extend_from_slice(&b[rows]),
            _ => anyhow::bail!("columns of different types"),
        }
        Ok(())
    }
}

/// Read a table [`write_table`] wrote: each column's name and values, in order.
pub fn read_table(file_path: &str) -> anyhow::Result<Vec<(Box<str>, ColumnData)>> {
    use anyhow::Context;
    let file = File::open(file_path).with_context(|| format!("opening {file_path}"))?;
    let reader = SerializedFileReader::new(file).with_context(|| format!("reading {file_path}"))?;
    let schema = reader.metadata().file_metadata().schema();
    let mut columns = schema
        .get_fields()
        .iter()
        .map(|f| {
            let data = match f.get_physical_type() {
                ParquetType::BYTE_ARRAY => ColumnData::Str(Vec::new()),
                ParquetType::FLOAT => ColumnData::F32(Vec::new()),
                ParquetType::INT32 => ColumnData::I32(Vec::new()),
                ParquetType::INT64 => ColumnData::I64(Vec::new()),
                other => anyhow::bail!("{file_path}: column {} is {other}", f.name()),
            };
            Ok((Box::<str>::from(f.name()), data))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    for row in reader.get_row_iter(None)? {
        let row = row.with_context(|| format!("reading {file_path}"))?;
        for (i, (_, data)) in columns.iter_mut().enumerate() {
            match data {
                ColumnData::Str(d) => d.push(row.get_string(i)?.as_str().into()),
                ColumnData::F32(d) => d.push(row.get_float(i)?),
                ColumnData::I32(d) => d.push(row.get_int(i)?),
                ColumnData::I64(d) => d.push(row.get_long(i)?),
            }
        }
    }
    Ok(columns)
}

/// Merge the tables `inputs` (rows in order of an INT32 `block` column) into
/// `output`, rows in block order: each block's rows as one input holds them.
/// The columns must agree, and a block may be in one input only. Returns the
/// number of rows written.
pub fn merge_tables_by_block(inputs: &[String], output: &str) -> anyhow::Result<usize> {
    use anyhow::{bail, ensure, Context};
    let tables = inputs
        .iter()
        .map(|path| read_table(path))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let Some(first) = tables.first() else {
        bail!("no tables to merge into {output}");
    };
    for (path, table) in inputs.iter().zip(&tables) {
        ensure!(
            table.len() == first.len()
                && table.iter().zip(first).all(|((a, x), (b, y))| {
                    a == b && std::mem::discriminant(x) == std::mem::discriminant(y)
                }),
            "{path}: columns differ from {}'s",
            inputs[0]
        );
    }
    let block_col = first
        .iter()
        .position(|(name, _)| name.as_ref() == "block")
        .with_context(|| format!("{}: no block column", inputs[0]))?;

    // (block, input, rows) of each run of rows in one block
    let mut runs: Vec<(i32, usize, std::ops::Range<usize>)> = Vec::new();
    for (i, table) in tables.iter().enumerate() {
        let ColumnData::I32(blocks) = &table[block_col].1 else {
            bail!("{}: the block column is not INT32", inputs[i]);
        };
        let mut start = 0;
        for end in 1..=blocks.len() {
            if end == blocks.len() || blocks[end] != blocks[start] {
                if end < blocks.len() {
                    ensure!(
                        blocks[end] > blocks[start],
                        "{}: rows are not in block order ({} after {})",
                        inputs[i],
                        blocks[end],
                        blocks[start]
                    );
                }
                runs.push((blocks[start], i, start..end));
                start = end;
            }
        }
    }
    runs.sort_by_key(|(block, input, _)| (*block, *input));
    for pair in runs.windows(2) {
        ensure!(
            pair[0].0 != pair[1].0,
            "block {} is in both {} and {}",
            pair[0].0,
            inputs[pair[0].1],
            inputs[pair[1].1]
        );
    }

    let mut merged: Vec<(Box<str>, ColumnData)> = first
        .iter()
        .map(|(name, data)| (name.clone(), data.empty_like()))
        .collect();
    for (_, i, rows) in &runs {
        for ((_, out), (_, data)) in merged.iter_mut().zip(&tables[*i]) {
            out.extend_from(data, rows.clone())?;
        }
    }
    let columns: Vec<(Box<str>, Column)> = merged
        .iter()
        .map(|(name, data)| (name.clone(), data.as_column()))
        .collect();
    write_table(output, &columns)?;
    let rows = merged.first().map_or(0, |(_, d)| d.as_column().len());
    log::info!("Merged {} tables into {output}: {rows} rows", inputs.len());
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Files from pandas, polars or arrow come in every codec, Snappy by
    /// default: each must read.
    #[test]
    fn files_in_every_common_codec_are_read() {
        use parquet::basic::{BrotliLevel, GzipLevel};
        let dir = tempfile::tempdir().unwrap();
        for codec in [
            Compression::SNAPPY,
            Compression::GZIP(GzipLevel::default()),
            Compression::LZ4_RAW,
            Compression::BROTLI(BrotliLevel::default()),
            Compression::ZSTD(ZstdLevel::default()),
        ] {
            let path = dir.path().join(format!("{codec}.parquet"));
            let path = path.to_str().unwrap();
            let schema = Arc::new(
                SchemaType::group_type_builder("t")
                    .with_fields(column_fields(&["v".into()], &[ParquetType::FLOAT]).unwrap())
                    .build()
                    .unwrap(),
            );
            let props = Arc::new(WriterProperties::builder().set_compression(codec).build());
            let file = std::fs::File::create(path).unwrap();
            let mut fw = SerializedFileWriter::new(file, schema, props).unwrap();
            let mut rg = fw.next_row_group().unwrap();
            parquet_add_numeric_column(&mut rg, &[1.5f32, 2.5]).unwrap();
            rg.close().unwrap();
            fw.close().unwrap();
            let table = read_table(path).unwrap_or_else(|e| panic!("{codec}: {e:#}"));
            assert!(
                matches!(&table[0].1, ColumnData::F32(v) if v == &[1.5, 2.5]),
                "{codec}"
            );
        }
    }

    fn write(path: &str, names: &[&str], blocks: &[i32]) {
        let x: Vec<Box<str>> = names.iter().map(|&n| n.into()).collect();
        let v: Vec<f32> = blocks.iter().map(|&b| b as f32 / 2.0).collect();
        write_table(
            path,
            &[
                ("x".into(), Column::Str(&x)),
                ("block".into(), Column::I32(blocks)),
                ("v".into(), Column::F32(&v)),
            ],
        )
        .unwrap();
    }

    #[test]
    fn a_table_reads_back_as_written() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.parquet").to_str().unwrap().to_owned();
        write(&path, &["a", "b"], &[0, 3]);
        let table = read_table(&path).unwrap();
        assert_eq!(
            table,
            vec![
                ("x".into(), ColumnData::Str(vec!["a".into(), "b".into()])),
                ("block".into(), ColumnData::I32(vec![0, 3])),
                ("v".into(), ColumnData::F32(vec![0.0, 1.5])),
            ]
        );
    }

    #[test]
    fn tables_merge_in_block_order_and_a_block_comes_from_one_table() {
        let dir = tempfile::tempdir().unwrap();
        let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
        write(&p("a"), &["a0", "a0b", "a3"], &[0, 0, 3]);
        write(&p("b"), &["b1", "b2"], &[1, 2]);
        write(&p("c"), &[], &[]);
        assert_eq!(
            merge_tables_by_block(&[p("a"), p("b"), p("c")], &p("m")).unwrap(),
            5
        );
        let ColumnData::Str(x) = &read_table(&p("m")).unwrap()[0].1 else {
            panic!("x is a string column");
        };
        assert_eq!(x.join(","), "a0,a0b,b1,b2,a3");

        write(&p("d"), &["d3"], &[3]);
        let err = merge_tables_by_block(&[p("a"), p("d")], &p("m2")).unwrap_err();
        assert!(err.to_string().contains("block 3 is in both"), "{err}");
    }
}
