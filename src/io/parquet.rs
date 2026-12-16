use parquet::basic::Type as ParquetType;
use parquet::basic::{Compression, ConvertedType, ZstdLevel};
use parquet::data_type::ByteArray;
use parquet::data_type::{ByteArrayType, FloatType, Int32Type, Int64Type};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::writer::SerializedFileWriter;
use parquet::record::RowAccessor;
use parquet::schema::types::ColumnPath;
use parquet::schema::types::Type as SchemaType;
use rustc_hash::FxHashSet as HashSet;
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
    /// * `select_columns_index`: if `None`, use all the other columns
    ///
    /// * `select_columns_names`: if `None`, use all the other columns
    pub fn new(
        file_path: &str,
        row_name_index: Option<usize>,
        select_columns_index: Option<&[usize]>,
        select_columns_names: Option<&[Box<str>]>,
    ) -> anyhow::Result<Self> {
        use anyhow::Context;
        let file = File::open(file_path).with_context(|| format!("opening {file_path}"))?;
        let reader =
            SerializedFileReader::new(file).with_context(|| format!("reading {file_path}"))?;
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
                            // the column filter keeps numeric columns only
                            _ => unreachable!("non-numeric column {j} passed the filter"),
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

/// The format of the tables fqtl writes, in each file's key-value metadata
/// under [`FORMAT_KEY`]; raised when a column changes meaning or type.
pub const FORMAT_VERSION: &str = "3";
/// The key-value metadata key of [`FORMAT_VERSION`].
pub const FORMAT_KEY: &str = "fqtl.format";

/// A column's type in a table: REQUIRED strings (UTF8), floats or integers,
/// or a nullable INT32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnType {
    Str,
    F32,
    I32,
    I64,
    OptI32,
}

/// One column of a table, borrowed.
#[derive(Clone, Copy, Debug)]
pub enum Column<'a> {
    Str(&'a [Box<str>]),
    F32(&'a [f32]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    OptI32(&'a [Option<i32>]),
}

impl Column<'_> {
    /// Number of rows this column carries.
    pub fn len(&self) -> usize {
        match self {
            Column::Str(d) => d.len(),
            Column::F32(d) => d.len(),
            Column::I32(d) => d.len(),
            Column::I64(d) => d.len(),
            Column::OptI32(d) => d.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The rows `range` of this column.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Column<'_> {
        match self {
            Column::Str(d) => Column::Str(&d[range]),
            Column::F32(d) => Column::F32(&d[range]),
            Column::I32(d) => Column::I32(&d[range]),
            Column::I64(d) => Column::I64(&d[range]),
            Column::OptI32(d) => Column::OptI32(&d[range]),
        }
    }

    pub fn column_type(&self) -> ColumnType {
        match self {
            Column::Str(_) => ColumnType::Str,
            Column::F32(_) => ColumnType::F32,
            Column::I32(_) => ColumnType::I32,
            Column::I64(_) => ColumnType::I64,
            Column::OptI32(_) => ColumnType::OptI32,
        }
    }
}

/// A table's columns by name, in order, as [`read_table`] returns them.
pub type Table = Vec<(Box<str>, ColumnData)>;

/// An owned column of a table, as [`read_table`] returns it.
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnData {
    Str(Vec<Box<str>>),
    F32(Vec<f32>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    OptI32(Vec<Option<i32>>),
}

impl ColumnData {
    /// The column, borrowed.
    pub fn as_column(&self) -> Column<'_> {
        match self {
            ColumnData::Str(d) => Column::Str(d),
            ColumnData::F32(d) => Column::F32(d),
            ColumnData::I32(d) => Column::I32(d),
            ColumnData::I64(d) => Column::I64(d),
            ColumnData::OptI32(d) => Column::OptI32(d),
        }
    }

    pub fn len(&self) -> usize {
        self.as_column().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A file written as a hidden `.{name}.tmp` beside `path` and renamed to
/// `path` by [`Staged::commit`], so no reader sees it half written, and a
/// run killed mid-write leaves nothing under its prefix; removed if dropped
/// before.
pub(crate) struct Staged {
    path: String,
    tmp: String,
    committed: bool,
}

impl Staged {
    pub(crate) fn create(path: &str) -> anyhow::Result<(Self, File)> {
        use anyhow::Context;
        let p = std::path::Path::new(path);
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .with_context(|| format!("{path} names no file"))?;
        let tmp = p
            .with_file_name(format!(".{name}.tmp"))
            .to_string_lossy()
            .into_owned();
        let file = File::create(&tmp).with_context(|| format!("creating {tmp}"))?;
        let staged = Self {
            path: path.to_owned(),
            tmp,
            committed: false,
        };
        Ok((staged, file))
    }

    /// The hidden file written in place of `path`.
    pub(crate) fn tmp(&self) -> &str {
        &self.tmp
    }

    pub(crate) fn commit(mut self) -> anyhow::Result<()> {
        use anyhow::Context;
        std::fs::rename(&self.tmp, &self.path)
            .with_context(|| format!("renaming {} to {}", self.tmp, self.path))?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

/// Write a table whose rows are in order of its INT32 `block` column, one
/// row group per block (see [`TableWriter`]). Columns named in
/// `bloom_filters` get one, for lookups of a value (a variant, a trait).
pub fn write_table_by_block(
    path: &str,
    columns: &[(&str, Column)],
    bloom_filters: &[&str],
) -> anyhow::Result<()> {
    let num_rows = columns.first().map_or(0, |(_, c)| c.len());
    anyhow::ensure!(
        columns.iter().all(|(_, c)| c.len() == num_rows),
        "{path}: columns of different lengths"
    );
    let Some((_, Column::I32(blocks))) = columns.iter().find(|(name, _)| *name == "block") else {
        anyhow::bail!("{path}: no INT32 block column");
    };
    let schema: Vec<(&str, ColumnType)> = columns
        .iter()
        .map(|(name, c)| (*name, c.column_type()))
        .collect();
    let mut writer = TableWriter::create(path, &schema, bloom_filters)?;
    let mut start = 0;
    for run in blocks.chunk_by(|a, b| a == b) {
        let rows = start..start + run.len();
        let group: Vec<Column> = columns.iter().map(|(_, c)| c.slice(rows.clone())).collect();
        writer.write_row_group(&group)?;
        start = rows.end;
    }
    writer.close()
}

/// A parquet table written a row group at a time: ZSTD, page statistics,
/// [`FORMAT_VERSION`] in its metadata, and in place only once closed. If
/// the table has an INT32 `block` column, each row group must hold one
/// block, after the last: its statistics then name the block (min = max),
/// so a reader of one block or region skips the rest, and
/// [`merge_tables_by_block`] can move whole row groups.
pub struct TableWriter {
    path: String,
    types: Vec<ColumnType>,
    block_col: Option<usize>,
    last_block: Option<i32>,
    writer: SerializedFileWriter<File>,
    staged: Staged,
}

impl TableWriter {
    /// Create `path` for a table of `schema`'s columns; those named in
    /// `bloom_filters` get a bloom filter.
    pub fn create(
        path: &str,
        schema: &[(&str, ColumnType)],
        bloom_filters: &[&str],
    ) -> anyhow::Result<Self> {
        use parquet::basic::Repetition;
        let fields = schema
            .iter()
            .map(|&(name, ty)| {
                let (physical, repetition) = match ty {
                    ColumnType::Str => (ParquetType::BYTE_ARRAY, Repetition::REQUIRED),
                    ColumnType::F32 => (ParquetType::FLOAT, Repetition::REQUIRED),
                    ColumnType::I32 => (ParquetType::INT32, Repetition::REQUIRED),
                    ColumnType::I64 => (ParquetType::INT64, Repetition::REQUIRED),
                    ColumnType::OptI32 => (ParquetType::INT32, Repetition::OPTIONAL),
                };
                let b =
                    SchemaType::primitive_type_builder(name, physical).with_repetition(repetition);
                let b = if ty == ColumnType::Str {
                    b.with_converted_type(ConvertedType::UTF8)
                } else {
                    b
                };
                Ok(Arc::new(b.build()?))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let root = Arc::new(
            SchemaType::group_type_builder("table")
                .with_fields(fields)
                .build()?,
        );
        let mut props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::try_new(5)?))
            .set_key_value_metadata(Some(vec![KeyValue::new(
                FORMAT_KEY.to_owned(),
                FORMAT_VERSION.to_owned(),
            )]));
        for &name in bloom_filters {
            anyhow::ensure!(
                schema.iter().any(|&(n, _)| n == name),
                "{path}: no column {name} for a bloom filter"
            );
            props = props.set_column_bloom_filter_enabled(ColumnPath::from(name), true);
        }
        anyhow::ensure!(
            schema
                .iter()
                .all(|&(n, t)| n != "block" || t == ColumnType::I32),
            "{path}: the block column must be INT32"
        );
        let (staged, file) = Staged::create(path)?;
        Ok(Self {
            path: path.to_owned(),
            types: schema.iter().map(|&(_, t)| t).collect(),
            block_col: schema.iter().position(|&s| s == ("block", ColumnType::I32)),
            last_block: None,
            writer: SerializedFileWriter::new(file, root, Arc::new(props.build()))?,
            staged,
        })
    }

    /// Write `columns` (the table's, in order, of one length) as a row
    /// group; no row group if they are empty.
    pub fn write_row_group(&mut self, columns: &[Column]) -> anyhow::Result<()> {
        use anyhow::{ensure, Context};
        let n = columns.first().map_or(0, Column::len);
        ensure!(
            columns.len() == self.types.len()
                && columns
                    .iter()
                    .zip(&self.types)
                    .all(|(c, &t)| c.len() == n && c.column_type() == t),
            "{}: a row group's columns must be the table's, of one length",
            self.path
        );
        if n == 0 {
            return Ok(());
        }
        if let Some(Column::I32(blocks)) = self.block_col.map(|k| columns[k]) {
            let block = blocks[0];
            ensure!(
                blocks.iter().all(|&b| b == block),
                "{}: a row group holds more than one block",
                self.path
            );
            if let Some(last) = self.last_block {
                ensure!(
                    block > last,
                    "{}: rows are not in block order ({block} after {last})",
                    self.path
                );
            }
            self.last_block = Some(block);
        }
        let mut rg = self.writer.next_row_group()?;
        for col in columns {
            let mut w = rg
                .next_column()?
                .with_context(|| format!("{}: more columns than the schema", self.path))?;
            match col {
                Column::Str(d) => {
                    let bytes: Vec<ByteArray> =
                        d.iter().map(|s| ByteArray::from(s.as_ref())).collect();
                    w.typed::<ByteArrayType>().write_batch(&bytes, None, None)?
                }
                Column::F32(d) => w.typed::<FloatType>().write_batch(d, None, None)?,
                Column::I32(d) => w.typed::<Int32Type>().write_batch(d, None, None)?,
                Column::I64(d) => w.typed::<Int64Type>().write_batch(d, None, None)?,
                Column::OptI32(d) => {
                    let defined: Vec<i16> = d.iter().map(|v| i16::from(v.is_some())).collect();
                    let values: Vec<i32> = d.iter().flatten().copied().collect();
                    w.typed::<Int32Type>()
                        .write_batch(&values, Some(&defined), None)?
                }
            };
            w.close()?;
        }
        rg.close()?;
        Ok(())
    }

    /// Finish the file and put it in place.
    pub fn close(self) -> anyhow::Result<()> {
        self.writer.close()?;
        self.staged.commit()
    }
}

fn open_table(path: &str) -> anyhow::Result<SerializedFileReader<File>> {
    use anyhow::Context;
    let file = File::open(path).with_context(|| format!("opening {path}"))?;
    SerializedFileReader::new(file).with_context(|| format!("reading {path}"))
}

/// A column of a table being read.
struct Leaf {
    /// its index among the schema's leaves
    index: usize,
    name: Box<str>,
    ty: ColumnType,
    /// OPTIONAL, as pandas, polars and arrow write every column: read as
    /// [`ColumnType::OptI32`] if INT32, else an error only if a value is null
    nullable: bool,
}

/// The table's columns named in `select`, in that order (an error if one is
/// missing), or all of them in the file's order.
fn table_columns(
    reader: &SerializedFileReader<File>,
    path: &str,
    select: Option<&[&str]>,
) -> anyhow::Result<Vec<Leaf>> {
    use anyhow::{bail, ensure};
    let meta = reader.metadata().file_metadata();
    ensure!(
        meta.schema().get_fields().iter().all(|f| f.is_primitive()),
        "{path}: a nested column; only flat tables are read"
    );
    let leaves = meta.schema_descr().columns();
    let leaf = |index: usize| -> anyhow::Result<Leaf> {
        let c = &leaves[index];
        let nullable = c.max_def_level() > 0;
        let ty = match c.physical_type() {
            ParquetType::BYTE_ARRAY => ColumnType::Str,
            ParquetType::FLOAT => ColumnType::F32,
            ParquetType::INT32 if nullable => ColumnType::OptI32,
            ParquetType::INT32 => ColumnType::I32,
            ParquetType::INT64 => ColumnType::I64,
            t => bail!("{path}: column {} is {t}", c.name()),
        };
        Ok(Leaf {
            index,
            name: c.name().into(),
            ty,
            nullable,
        })
    };
    match select {
        None => (0..leaves.len()).map(leaf).collect(),
        Some(names) => names
            .iter()
            .map(|&name| match leaves.iter().position(|c| c.name() == name) {
                Some(k) => leaf(k),
                None => bail!("{path}: no {name} column"),
            })
            .collect(),
    }
}

/// Every value of a column chunk with `num_rows` rows: its non-null values
/// and, if `defined` is given, its definition levels.
fn read_chunk<T: parquet::data_type::DataType>(
    mut reader: parquet::column::reader::ColumnReaderImpl<T>,
    num_rows: usize,
    mut defined: Option<&mut Vec<i16>>,
) -> anyhow::Result<Vec<T::T>> {
    let mut values = Vec::with_capacity(num_rows);
    let mut read = 0;
    while read < num_rows {
        let (records, _, _) =
            reader.read_records(num_rows - read, defined.as_deref_mut(), None, &mut values)?;
        anyhow::ensure!(
            records > 0,
            "a column chunk ended after {read} of {num_rows} rows"
        );
        read += records;
    }
    Ok(values)
}

/// Row group `index`'s values of `columns` (from [`table_columns`]).
fn read_row_group(
    reader: &SerializedFileReader<File>,
    path: &str,
    index: usize,
    columns: &[Leaf],
) -> anyhow::Result<Table> {
    use anyhow::Context;
    use parquet::column::reader::ColumnReader as R;
    let group = reader.get_row_group(index)?;
    let num_rows = usize::try_from(group.metadata().num_rows())?;
    columns
        .iter()
        .map(|leaf| {
            let context = || format!("{path}: row group {index}, column {}", leaf.name);
            let mut defined = Vec::new();
            let levels = leaf.nullable.then_some(&mut defined);
            let column = group.get_column_reader(leaf.index).with_context(context)?;
            let data = match (leaf.ty, column) {
                (ColumnType::Str, R::ByteArrayColumnReader(r)) => ColumnData::Str(
                    read_chunk(r, num_rows, levels)
                        .with_context(context)?
                        .iter()
                        .map(|b| b.as_utf8().map(Into::into))
                        .collect::<Result<_, _>>()
                        .with_context(context)?,
                ),
                (ColumnType::F32, R::FloatColumnReader(r)) => {
                    ColumnData::F32(read_chunk(r, num_rows, levels).with_context(context)?)
                }
                (ColumnType::I32, R::Int32ColumnReader(r)) => {
                    ColumnData::I32(read_chunk(r, num_rows, levels).with_context(context)?)
                }
                (ColumnType::I64, R::Int64ColumnReader(r)) => {
                    ColumnData::I64(read_chunk(r, num_rows, levels).with_context(context)?)
                }
                (ColumnType::OptI32, R::Int32ColumnReader(r)) => {
                    ColumnData::OptI32(read_optional(r, num_rows, true).with_context(context)?)
                }
                (ty, _) => anyhow::bail!("{}: not a {ty:?} column", context()),
            };
            // a null is read only into a nullable integer
            anyhow::ensure!(data.len() == num_rows, "{}: has nulls", context());
            Ok((leaf.name.clone(), data))
        })
        .collect()
}

/// A numeric table keyed by its first column, as [`read_numeric_table`]
/// returns it.
pub struct NumericTable {
    /// Data column names (the id column excluded).
    pub names: Vec<Box<str>>,
    /// Row ids, in the file's order.
    pub ids: Vec<Box<str>>,
    /// One vector per data column, one value per row; NaN where null.
    pub columns: Vec<Vec<f64>>,
}

/// Read a table of numbers keyed by an id column, from any writer (pandas,
/// polars, arrow, R).
///
/// The id column is the index pandas recorded in the file's metadata, if it
/// named one (`df.set_index("iid")`), else the first column; its values are
/// text or integers. pandas' unnamed index columns (`__index_level_*`) are
/// skipped. Every other column must be a plain float, integer or boolean,
/// read as f64 with a null as NaN; text, decimals, dates and timestamps are
/// refused, since their values are not plain numbers.
pub fn read_numeric_table(path: &str) -> anyhow::Result<NumericTable> {
    use anyhow::{bail, ensure, Context};
    use parquet::column::reader::ColumnReader as R;
    let reader = open_table(path)?;
    let meta = reader.metadata().file_metadata();
    let leaves = meta.schema_descr().columns();
    ensure!(
        meta.schema().get_fields().iter().all(|f| f.is_primitive())
            && leaves.iter().all(|c| c.max_rep_level() == 0),
        "{path}: a nested or repeated column; only flat tables are read"
    );
    let position = |name: &str| leaves.iter().position(|c| c.name() == name);
    let id_col = match pandas_named_index(path, meta.key_value_metadata())? {
        Some(name) => position(&name)
            .with_context(|| format!("{path}: no column {name}, the pandas index"))?,
        None => (0..leaves.len())
            .find(|&k| !leaves[k].name().starts_with("__index_level_"))
            .with_context(|| format!("{path}: no columns"))?,
    };
    let data_cols: Vec<usize> = (0..leaves.len())
        .filter(|&k| k != id_col && !leaves[k].name().starts_with("__index_level_"))
        .collect();
    let kind = |k: usize| leaf_kind(&leaves[k]);
    let id_kind = kind(id_col);
    ensure!(
        matches!(id_kind, Some(LeafKind::Text | LeafKind::Int { .. })),
        "{path}: id column {} is {}; ids must be text or integers",
        leaves[id_col].name(),
        type_name(&leaves[id_col])
    );
    let kinds: Vec<LeafKind> = data_cols
        .iter()
        .map(|&k| match kind(k) {
            Some(kind) if kind != LeafKind::Text => Ok(kind),
            _ => bail!(
                "{path}: column {} is {}, not a number; every column but the id must be numeric",
                leaves[k].name(),
                type_name(&leaves[k])
            ),
        })
        .collect::<anyhow::Result<_>>()?;

    let mut ids: Vec<Box<str>> = Vec::new();
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); data_cols.len()];
    for g in 0..reader.num_row_groups() {
        let group = reader.get_row_group(g)?;
        let num_rows = usize::try_from(group.metadata().num_rows())?;
        let context = |k: usize| format!("{path}: row group {g}, column {}", leaves[k].name());
        let column = |k: usize| group.get_column_reader(k).with_context(|| context(k));
        let nullable = |k: usize| leaves[k].max_def_level() > 0;

        let id_text = |v: Option<String>| -> anyhow::Result<Box<str>> {
            v.map(Into::into)
                .with_context(|| format!("{path}: a null in id column {}", leaves[id_col].name()))
        };
        let unsigned = matches!(id_kind, Some(LeafKind::Int { unsigned: true }));
        let (n, k) = (num_rows, id_col);
        let group_ids: Vec<Option<String>> = match column(k)? {
            R::ByteArrayColumnReader(r) => read_optional(r, n, nullable(k))?
                .into_iter()
                .map(|v| v.map(|b| b.as_utf8().map(str::to_string)).transpose())
                .collect::<Result<_, _>>()
                .with_context(|| context(k))?,
            R::Int32ColumnReader(r) => read_optional(r, n, nullable(k))?
                .into_iter()
                .map(|v| {
                    v.map(|x| {
                        if unsigned {
                            (x as u32).to_string()
                        } else {
                            x.to_string()
                        }
                    })
                })
                .collect(),
            R::Int64ColumnReader(r) => read_optional(r, n, nullable(k))?
                .into_iter()
                .map(|v| {
                    v.map(|x| {
                        if unsigned {
                            (x as u64).to_string()
                        } else {
                            x.to_string()
                        }
                    })
                })
                .collect(),
            _ => bail!("{}: not a text or integer column", context(k)),
        };
        for v in group_ids {
            ids.push(id_text(v)?);
        }

        for ((col, &k), &kind) in columns.iter_mut().zip(&data_cols).zip(&kinds) {
            let unsigned = kind == LeafKind::Int { unsigned: true };
            let values = match column(k)? {
                R::FloatColumnReader(r) => read_f64(r, n, nullable(k), |x| x as f64),
                R::DoubleColumnReader(r) => read_f64(r, n, nullable(k), |x| x),
                R::Int32ColumnReader(r) if unsigned => {
                    read_f64(r, n, nullable(k), |x| x as u32 as f64)
                }
                R::Int32ColumnReader(r) => read_f64(r, n, nullable(k), |x| x as f64),
                R::Int64ColumnReader(r) if unsigned => {
                    read_f64(r, n, nullable(k), |x| x as u64 as f64)
                }
                R::Int64ColumnReader(r) => read_f64(r, n, nullable(k), |x| x as f64),
                R::BoolColumnReader(r) => read_f64(r, n, nullable(k), |x| f64::from(u8::from(x))),
                _ => bail!("{}: not a numeric column", context(k)),
            };
            col.extend(values.with_context(|| context(k))?);
        }
    }
    Ok(NumericTable {
        names: data_cols.iter().map(|&k| leaves[k].name().into()).collect(),
        ids,
        columns,
    })
}

/// What [`read_numeric_table`] reads a column as.
#[derive(Clone, Copy, PartialEq, Eq)]
enum LeafKind {
    Text,
    Float,
    Int { unsigned: bool },
    Bool,
}

/// A column's kind from its physical and logical (or legacy converted) type;
/// `None` for anything else, such as a decimal, date or timestamp.
fn leaf_kind(c: &parquet::schema::types::ColumnDescriptor) -> Option<LeafKind> {
    use parquet::basic::LogicalType as L;
    let physical = c.physical_type();
    let int = matches!(physical, ParquetType::INT32 | ParquetType::INT64);
    match (c.logical_type_ref(), c.converted_type()) {
        (Some(L::Integer(i)), _) if int => Some(LeafKind::Int {
            unsigned: !i.is_signed,
        }),
        (Some(L::String | L::Enum), _) if physical == ParquetType::BYTE_ARRAY => {
            Some(LeafKind::Text)
        }
        (Some(_), _) => None,
        (None, ConvertedType::NONE) => match physical {
            ParquetType::BYTE_ARRAY => Some(LeafKind::Text),
            ParquetType::FLOAT | ParquetType::DOUBLE => Some(LeafKind::Float),
            ParquetType::INT32 | ParquetType::INT64 => Some(LeafKind::Int { unsigned: false }),
            ParquetType::BOOLEAN => Some(LeafKind::Bool),
            _ => None,
        },
        (None, ConvertedType::UTF8 | ConvertedType::ENUM)
            if physical == ParquetType::BYTE_ARRAY =>
        {
            Some(LeafKind::Text)
        }
        (None, t) if int => match t {
            ConvertedType::INT_8
            | ConvertedType::INT_16
            | ConvertedType::INT_32
            | ConvertedType::INT_64 => Some(LeafKind::Int { unsigned: false }),
            ConvertedType::UINT_8
            | ConvertedType::UINT_16
            | ConvertedType::UINT_32
            | ConvertedType::UINT_64 => Some(LeafKind::Int { unsigned: true }),
            _ => None,
        },
        (None, _) => None,
    }
}

/// A column's type as an error message names it.
fn type_name(c: &parquet::schema::types::ColumnDescriptor) -> String {
    match (c.logical_type_ref(), c.converted_type()) {
        (Some(l), _) => format!("{l:?}"),
        (None, ConvertedType::NONE) => c.physical_type().to_string(),
        (None, t) => t.to_string(),
    }
}

/// The column pandas recorded as the table's named index, from the `pandas`
/// key-value metadata; `None` if there is none (an unnamed or range index,
/// or a table pandas did not write). Several named index levels are an error.
fn pandas_named_index(path: &str, kv: Option<&Vec<KeyValue>>) -> anyhow::Result<Option<String>> {
    let Some(json) = kv
        .and_then(|kv| kv.iter().find(|k| k.key == "pandas"))
        .and_then(|k| k.value.as_deref())
    else {
        return Ok(None);
    };
    let Ok(meta) = serde_json::from_str::<serde_json::Value>(json) else {
        return Ok(None);
    };
    let named: Vec<&str> = meta["index_columns"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| c.as_str())
        .filter(|c| !c.starts_with("__index_level_"))
        .collect();
    match named[..] {
        [] => Ok(None),
        [name] => Ok(Some(name.to_string())),
        _ => anyhow::bail!(
            "{path}: a pandas index of several levels ({}); reset_index() and keep one id column first",
            named.join(", ")
        ),
    }
}

/// A numeric column chunk's `num_rows` values as f64, NaN where null.
fn read_f64<T: parquet::data_type::DataType>(
    reader: parquet::column::reader::ColumnReaderImpl<T>,
    num_rows: usize,
    nullable: bool,
    to_f64: impl Fn(T::T) -> f64,
) -> anyhow::Result<Vec<f64>> {
    Ok(read_optional(reader, num_rows, nullable)?
        .into_iter()
        .map(|v| v.map_or(f64::NAN, &to_f64))
        .collect())
}

/// A column chunk's `num_rows` values, `None` where null.
fn read_optional<T: parquet::data_type::DataType>(
    reader: parquet::column::reader::ColumnReaderImpl<T>,
    num_rows: usize,
    nullable: bool,
) -> anyhow::Result<Vec<Option<T::T>>> {
    if !nullable {
        return Ok(read_chunk(reader, num_rows, None)?
            .into_iter()
            .map(Some)
            .collect());
    }
    let mut defined = Vec::new();
    let mut values = read_chunk(reader, num_rows, Some(&mut defined))?.into_iter();
    Ok(defined
        .iter()
        .map(|&d| if d > 0 { values.next() } else { None })
        .collect())
}

/// Read a whole table: each column's name and values, in order.
pub fn read_table(path: &str) -> anyhow::Result<Table> {
    let reader = open_table(path)?;
    let columns = table_columns(&reader, path, None)?;
    let mut table: Table = Vec::new();
    for g in 0..reader.num_row_groups() {
        let group = read_row_group(&reader, path, g, &columns)?;
        if table.is_empty() {
            table = group;
            continue;
        }
        for ((_, all), (_, part)) in table.iter_mut().zip(group) {
            match (all, part) {
                (ColumnData::Str(a), ColumnData::Str(p)) => a.extend(p),
                (ColumnData::F32(a), ColumnData::F32(p)) => a.extend(p),
                (ColumnData::I32(a), ColumnData::I32(p)) => a.extend(p),
                (ColumnData::I64(a), ColumnData::I64(p)) => a.extend(p),
                (ColumnData::OptI32(a), ColumnData::OptI32(p)) => a.extend(p),
                _ => unreachable!("row groups share the table's column types"),
            }
        }
    }
    if table.is_empty() {
        let empty = |ty| match ty {
            ColumnType::Str => ColumnData::Str(vec![]),
            ColumnType::F32 => ColumnData::F32(vec![]),
            ColumnType::I32 => ColumnData::I32(vec![]),
            ColumnType::I64 => ColumnData::I64(vec![]),
            ColumnType::OptI32 => ColumnData::OptI32(vec![]),
        };
        table = columns
            .into_iter()
            .map(|leaf| (leaf.name, empty(leaf.ty)))
            .collect();
    }
    Ok(table)
}

/// Call `f` with each row group of the table at `path` in turn: the columns
/// named in `select`, in that order (an error, before any row is read, if
/// the table lacks one). Only one row group is held at a time.
pub fn for_each_row_group(
    path: &str,
    select: &[&str],
    mut f: impl FnMut(Table) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let reader = open_table(path)?;
    let columns = table_columns(&reader, path, Some(select))?;
    for g in 0..reader.num_row_groups() {
        f(read_row_group(&reader, path, g, &columns)?)?;
    }
    Ok(())
}

/// An error unless a table's key-value metadata `kv` name this fqtl's
/// [`FORMAT_VERSION`].
fn check_format(path: &str, kv: Option<&Vec<KeyValue>>) -> anyhow::Result<()> {
    let format = kv
        .and_then(|kv| kv.iter().find(|k| k.key == FORMAT_KEY))
        .and_then(|k| k.value.as_deref());
    match format {
        Some(FORMAT_VERSION) => Ok(()),
        Some(v) => anyhow::bail!(
            "{path}: written in fqtl's table format {v}; this fqtl reads format {FORMAT_VERSION}"
        ),
        None => anyhow::bail!("{path}: not a table fqtl wrote (no {FORMAT_KEY} in its metadata)"),
    }
}

/// An error unless the table at `path` is in this fqtl's [`FORMAT_VERSION`].
pub fn ensure_format(path: &str) -> anyhow::Result<()> {
    let reader = open_table(path)?;
    check_format(path, reader.metadata().file_metadata().key_value_metadata())
}

/// The block of a row group a [`TableWriter`] wrote, from its INT32 column
/// `block_col`'s statistics; an error unless it holds one block.
fn row_group_block(
    group: &parquet::file::metadata::RowGroupMetaData,
    block_col: usize,
) -> anyhow::Result<i32> {
    use parquet::file::statistics::Statistics;
    let Some(Statistics::Int32(stats)) = group.column(block_col).statistics() else {
        anyhow::bail!("the block column has no INT32 statistics");
    };
    match (stats.min_opt(), stats.max_opt()) {
        (Some(&min), Some(&max)) if min == max => Ok(min),
        (Some(min), Some(max)) => {
            anyhow::bail!("a row group holds blocks {min} to {max}, not one block")
        }
        _ => anyhow::bail!("the block column has no min and max"),
    }
}

/// Merge the tables `inputs`, each written by a [`TableWriter`] with a
/// `block` column, into `output`: their row groups (one per block) in block
/// order. Each row group's column chunks are copied as they are on disk,
/// with their bloom filters and page indexes: nothing is decoded. The
/// schemas and metadata must agree, and a block may be in one input only.
/// Returns the number of rows written.
pub fn merge_tables_by_block(inputs: &[String], output: &str) -> anyhow::Result<usize> {
    use anyhow::{bail, ensure, Context};
    use parquet::bloom_filter::Sbbf;
    use parquet::column::writer::ColumnCloseResult;
    use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader};
    let tables = inputs
        .iter()
        .map(|path| {
            let file = File::open(path).with_context(|| format!("opening {path}"))?;
            let meta = ParquetMetaDataReader::new()
                .with_page_index_policy(PageIndexPolicy::Optional)
                .parse_and_finish(&file)
                .with_context(|| format!("reading {path}"))?;
            Ok((file, meta))
        })
        .collect::<anyhow::Result<Vec<(File, ParquetMetaData)>>>()?;
    let Some((_, first)) = tables.first() else {
        bail!("no tables to merge into {output}");
    };
    let schema = first.file_metadata().schema();
    let key_values = first.file_metadata().key_value_metadata();
    check_format(&inputs[0], key_values)?;
    for (path, (_, meta)) in inputs.iter().zip(&tables) {
        ensure!(
            meta.file_metadata().schema() == schema,
            "{path}: columns differ from {}'s",
            inputs[0]
        );
        ensure!(
            meta.file_metadata().key_value_metadata() == key_values,
            "{path}: metadata (the format version) differs from {}'s",
            inputs[0]
        );
    }
    let block_col = schema
        .get_fields()
        .iter()
        .position(|f| f.name() == "block" && f.get_physical_type() == ParquetType::INT32)
        .with_context(|| format!("{}: no INT32 block column", inputs[0]))?;

    // (block, input, row group) of every row group
    let mut groups: Vec<(i32, usize, usize)> = Vec::new();
    for (i, (_, meta)) in tables.iter().enumerate() {
        for (g, rg) in meta.row_groups().iter().enumerate() {
            if rg.num_rows() == 0 {
                continue;
            }
            let block = row_group_block(rg, block_col)
                .with_context(|| format!("{}, row group {g}", inputs[i]))?;
            groups.push((block, i, g));
        }
    }
    groups.sort_unstable();
    for pair in groups.windows(2) {
        ensure!(
            pair[0].0 != pair[1].0,
            "block {} is in both {} and {}",
            pair[0].0,
            inputs[pair[0].1],
            inputs[pair[1].1]
        );
    }

    let props = WriterProperties::builder()
        .set_key_value_metadata(key_values.cloned())
        .build();
    let (staged, file) = Staged::create(output)?;
    let mut writer = SerializedFileWriter::new(
        file,
        first.file_metadata().schema_descr().root_schema_ptr(),
        Arc::new(props),
    )?;
    let mut rows = 0;
    for &(_, i, g) in &groups {
        let (file, meta) = &tables[i];
        let rg = meta.row_group(g);
        let column_index = meta.column_index().and_then(|c| c.get(g));
        let offset_index = meta.offset_index().and_then(|o| o.get(g));
        let mut out = writer.next_row_group()?;
        for (c, chunk) in rg.columns().iter().enumerate() {
            let close = ColumnCloseResult {
                bytes_written: u64::try_from(chunk.compressed_size())?,
                rows_written: u64::try_from(rg.num_rows())?,
                metadata: chunk.clone(),
                bloom_filter: Sbbf::read_from_column_chunk(chunk, file)
                    .with_context(|| format!("{}: a bloom filter", inputs[i]))?,
                column_index: column_index.and_then(|r| r.get(c)).cloned(),
                offset_index: offset_index.and_then(|r| r.get(c)).cloned(),
            };
            out.append_column(file, close)?;
        }
        out.close()?;
        rows += usize::try_from(rg.num_rows())?;
    }
    writer.close()?;
    staged.commit()?;
    log::info!("Merged {} tables into {output}: {rows} rows", inputs.len());
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table of one INT32 `block` column, written by parquet itself in
    /// `codec`, a row group per entry of `groups`, whatever its blocks, in
    /// fqtl's table `format` if given.
    fn write_raw(path: &str, codec: Compression, groups: &[&[i32]], format: Option<&str>) {
        let field = SchemaType::primitive_type_builder("block", ParquetType::INT32)
            .with_repetition(parquet::basic::Repetition::REQUIRED)
            .build()
            .unwrap();
        let schema = Arc::new(
            SchemaType::group_type_builder("t")
                .with_fields(vec![Arc::new(field)])
                .build()
                .unwrap(),
        );
        let kv = format.map(|f| vec![KeyValue::new(FORMAT_KEY.to_owned(), f.to_owned())]);
        let props = Arc::new(
            WriterProperties::builder()
                .set_compression(codec)
                .set_key_value_metadata(kv)
                .build(),
        );
        let mut fw = SerializedFileWriter::new(File::create(path).unwrap(), schema, props).unwrap();
        for blocks in groups {
            let mut rg = fw.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<Int32Type>()
                .write_batch(blocks, None, None)
                .unwrap();
            col.close().unwrap();
            rg.close().unwrap();
        }
        fw.close().unwrap();
    }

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
            write_raw(path, codec, &[&[1, 2], &[3]], None);
            let table = read_table(path).unwrap_or_else(|e| panic!("{codec}: {e:#}"));
            assert_eq!(table[0].1, ColumnData::I32(vec![1, 2, 3]), "{codec}");
        }
    }

    /// pandas, polars and arrow write every column OPTIONAL: such a column
    /// reads as required unless a value is null (a nullable INT32 reads as
    /// one).
    #[test]
    fn optional_columns_of_other_writers_read() {
        use parquet::basic::Repetition;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.parquet").to_str().unwrap().to_owned();
        let field = |name: &str, ty| {
            Arc::new(
                SchemaType::primitive_type_builder(name, ty)
                    .with_repetition(Repetition::OPTIONAL)
                    .build()
                    .unwrap(),
            )
        };
        let schema = Arc::new(
            SchemaType::group_type_builder("t")
                .with_fields(vec![
                    field("v", ParquetType::FLOAT),
                    field("w", ParquetType::FLOAT),
                    field("k", ParquetType::INT32),
                ])
                .build()
                .unwrap(),
        );
        let props = Arc::new(WriterProperties::builder().build());
        let mut fw =
            SerializedFileWriter::new(File::create(&path).unwrap(), schema, props).unwrap();
        let mut rg = fw.next_row_group().unwrap();
        for (values, defined) in [(&[1.5f32, 2.5][..], [1, 1]), (&[3.5][..], [1, 0])] {
            let mut c = rg.next_column().unwrap().unwrap();
            c.typed::<FloatType>()
                .write_batch(values, Some(&defined), None)
                .unwrap();
            c.close().unwrap();
        }
        let mut c = rg.next_column().unwrap().unwrap();
        c.typed::<Int32Type>()
            .write_batch(&[7], Some(&[0, 1]), None)
            .unwrap();
        c.close().unwrap();
        rg.close().unwrap();
        fw.close().unwrap();

        let mut seen = vec![];
        for_each_row_group(&path, &["v", "k"], |g| {
            seen = g.into_iter().map(|(_, d)| d).collect();
            Ok(())
        })
        .unwrap();
        assert_eq!(
            seen,
            [
                ColumnData::F32(vec![1.5, 2.5]),
                ColumnData::OptI32(vec![None, Some(7)])
            ]
        );
        let err = read_table(&path).unwrap_err();
        assert!(err.to_string().contains("column w: has nulls"), "{err}");
    }

    #[test]
    fn a_nullable_integer_reads_back_with_its_nulls() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.parquet").to_str().unwrap().to_owned();
        let cs = [Some(1), None, None, Some(2), None];
        write_table_by_block(
            &path,
            &[
                ("block", Column::I32(&[0, 0, 1, 1, 2])),
                ("cs", Column::OptI32(&cs)),
            ],
            &[],
        )
        .unwrap();
        let table = read_table(&path).unwrap();
        assert_eq!(table[1].1, ColumnData::OptI32(cs.to_vec()));
        let reader = open_table(&path).unwrap();
        let kv = reader
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .unwrap();
        assert!(kv
            .iter()
            .any(|k| k.key == FORMAT_KEY && k.value.as_deref() == Some(FORMAT_VERSION)));
    }

    /// A table of a string `x`, an INT32 `block` and a float `v`, one row
    /// group per block, a bloom filter on `x`.
    fn write(path: &str, names: &[&str], blocks: &[i32]) {
        let x: Vec<Box<str>> = names.iter().map(|&n| n.into()).collect();
        let v: Vec<f32> = blocks.iter().map(|&b| b as f32 / 2.0).collect();
        write_table_by_block(
            path,
            &[
                ("x", Column::Str(&x)),
                ("block", Column::I32(blocks)),
                ("v", Column::F32(&v)),
            ],
            &["x"],
        )
        .unwrap();
    }

    #[test]
    fn each_block_is_a_row_group_with_its_statistics_and_bloom_filter() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.parquet").to_str().unwrap().to_owned();
        write(&path, &["a", "b", "c", "d", "e"], &[0, 0, 2, 2, 5]);
        let reader = SerializedFileReader::new(File::open(&path).unwrap()).unwrap();
        let groups = reader.metadata().row_groups();
        assert_eq!(groups.len(), 3);
        for (rg, block) in groups.iter().zip([0, 2, 5]) {
            // min = max = the block: a reader skips the other blocks
            assert_eq!(row_group_block(rg, 1).unwrap(), block);
            assert!(rg.column(0).bloom_filter_offset().is_some());
            assert!(rg.column(2).bloom_filter_offset().is_none());
        }

        // a reader may take a few columns, a row group at a time
        let mut seen = Vec::new();
        for_each_row_group(&path, &["v", "x"], |group| {
            let names: Vec<&str> = group.iter().map(|(n, _)| n.as_ref()).collect();
            assert_eq!(names, ["v", "x"]);
            let ColumnData::Str(x) = &group[1].1 else {
                panic!("x is a string column")
            };
            seen.push(x.join(""));
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, ["ab", "cd", "e"]);
        let err = for_each_row_group(&path, &["x", "y"], |_| Ok(())).unwrap_err();
        assert!(err.to_string().contains("no y column"), "{err}");

        // rows not in block order are refused, and leave no file behind
        let bad = dir.path().join("bad.parquet").to_str().unwrap().to_owned();
        let x: Vec<Box<str>> = vec!["a".into(), "b".into()];
        let err = write_table_by_block(
            &bad,
            &[("x", Column::Str(&x)), ("block", Column::I32(&[3, 1]))],
            &[],
        )
        .unwrap_err();
        assert!(err.to_string().contains("block order"), "{err}");
        let names: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, ["t.parquet"]);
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

        // the merged table keeps a row group per block, and the bloom filter
        let reader = SerializedFileReader::new(File::open(p("m")).unwrap()).unwrap();
        assert_eq!(reader.metadata().num_row_groups(), 4);
        assert!(reader
            .metadata()
            .row_group(0)
            .column(0)
            .bloom_filter_offset()
            .is_some());
        // copied as written: the bloom filter still finds its values, and the
        // format version is kept
        let bloom = parquet::bloom_filter::Sbbf::read_from_column_chunk(
            reader.metadata().row_group(0).column(0),
            &File::open(p("m")).unwrap(),
        )
        .unwrap()
        .unwrap();
        assert!(bloom.check(&ByteArray::from("a0b")));
        assert!(!bloom.check(&ByteArray::from("b1")));
        assert!(reader
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .unwrap()
            .iter()
            .any(|k| k.key == FORMAT_KEY));

        write(&p("d"), &["d3"], &[3]);
        let err = merge_tables_by_block(&[p("a"), p("d")], &p("m2")).unwrap_err();
        assert!(err.to_string().contains("block 3 is in both"), "{err}");

        // a row group of several blocks cannot be merged by block
        write_raw(
            &p("e"),
            Compression::SNAPPY,
            &[&[1, 4]],
            Some(FORMAT_VERSION),
        );
        let err = merge_tables_by_block(&[p("e")], &p("m3")).unwrap_err();
        assert!(format!("{err:#}").contains("blocks 1 to 4"), "{err:#}");

        // only tables of this fqtl's format merge
        write_raw(&p("f"), Compression::SNAPPY, &[&[1]], None);
        let err = merge_tables_by_block(&[p("f")], &p("m4")).unwrap_err();
        assert!(err.to_string().contains("not a table fqtl wrote"), "{err}");
        write_raw(&p("g"), Compression::SNAPPY, &[&[1]], Some("0"));
        let err = merge_tables_by_block(&[p("g")], &p("m5")).unwrap_err();
        assert!(err.to_string().contains("table format 0"), "{err}");
    }
}
