use super::*;
use crate::io::parquet::{write_table_by_block, Column};

fn rows(t: &Tensor) -> Vec<Vec<f32>> {
    t.to_vec2().unwrap()
}

#[test]
fn delimited_numbers_are_read_row_by_row() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.tsv");
    let path = path.to_str().unwrap();
    std::fs::write(path, "1\t2\t3\n4\t5\t6\n").unwrap();
    let x = read_delimited(path, '\t').unwrap();
    assert_eq!(rows(&x), [[1., 2., 3.], [4., 5., 6.]]);
    std::fs::write(path, "").unwrap();
    assert!(read_delimited(path, '\t').is_err());
}

#[test]
fn a_parquet_matrix_is_its_numeric_columns() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.parquet");
    let path = path.to_str().unwrap();
    let names: [Box<str>; 2] = ["a".into(), "b".into()];
    let columns = [
        ("block", Column::I32(&[0, 1])),
        ("x1", Column::F32(&[1.5, 2.5])),
        ("name", Column::Str(&names)),
        ("x2", Column::I64(&[3, 4])),
    ];
    write_table_by_block(path, &columns, &[]).unwrap();
    let (x, cols) = read_parquet(path, false).unwrap();
    assert_eq!(cols, ["block".into(), "x1".into(), "x2".into()]);
    assert_eq!(rows(&x), [[0., 1.5, 3.], [1., 2.5, 4.]]);
    // the first column, whatever its type, holds the rows' names
    let (x, cols) = read_parquet(path, true).unwrap();
    assert_eq!(cols, ["x1".into(), "x2".into()]);
    assert_eq!(rows(&x), [[1.5, 3.], [2.5, 4.]]);
}

/// Columns as other writers store them: what is a number is decided as for
/// the other tables of numbers read ([`crate::io::parquet::read_numeric_table`]).
#[test]
fn a_parquet_matrix_takes_every_type_of_number_and_nothing_else() {
    use parquet::data_type::{DoubleType, Int32Type};
    use parquet::file::{properties::WriterProperties, writer::SerializedFileWriter};
    use parquet::schema::parser::parse_message_type;
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.parquet");
    let write = |values: &[f64], levels: &[i16]| {
        let schema = "message t { required int32 day (DATE); required int32 count (INTEGER(32,false)); optional double x; }";
        let schema = Arc::new(parse_message_type(schema).unwrap());
        let properties = Arc::new(WriterProperties::default());
        let file = std::fs::File::create(&path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, properties).unwrap();
        let mut group = writer.next_row_group().unwrap();
        for ints in [[20_000, 20_001], [7, -1]] {
            let mut column = group.next_column().unwrap().unwrap();
            let typed = column.typed::<Int32Type>();
            typed.write_batch(&ints, None, None).unwrap();
            column.close().unwrap();
        }
        let mut column = group.next_column().unwrap().unwrap();
        let typed = column.typed::<DoubleType>();
        typed.write_batch(values, Some(levels), None).unwrap();
        column.close().unwrap();
        group.close().unwrap();
        writer.close().unwrap();
        read_parquet(path.to_str().unwrap(), false)
    };
    let (x, cols) = write(&[0.5, 1.5], &[1, 1]).unwrap();
    assert_eq!(cols, ["count".into(), "x".into()]);
    assert_eq!(rows(&x), [[7., 0.5], [u32::MAX as f32, 1.5]]);
    let err = write(&[0.5], &[1, 0]).unwrap_err();
    assert!(format!("{err:#}").contains("column x"), "{err:#}");
}
