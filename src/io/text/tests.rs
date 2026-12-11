use super::*;
use crate::io::test_support::write_gz_members;

////////////////////////////////////
// First-line header detection     //
////////////////////////////////////

////////////////////////////////////
// Multi-member gzip (BGZF)        //
////////////////////////////////////

/// `bgzip` output is a concatenation of independent gzip members, each with an
/// `FEXTRA` field. A reader that stops at the end of the first member returns
/// a prefix of the file with no error at all.
#[test]
fn a_multi_member_gzip_is_read_to_the_end() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("names.txt.gz");
    write_gz_members(&path, "CD8A\nMS4A1\nLYZ\nNKG7\nGNLY\n", 3, true);

    let got: Vec<String> = open_buf_reader(path.to_str().unwrap())
        .unwrap()
        .lines()
        .map(|l| l.unwrap())
        .collect();
    assert_eq!(got, ["CD8A", "MS4A1", "LYZ", "NKG7", "GNLY"]);
}

////////////////////////////////////
// Bad input is an error            //
////////////////////////////////////

#[test]
fn a_cell_that_does_not_parse_names_its_file_and_line() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.tsv");
    std::fs::write(&path, "# comment\n1\t2\n3\tx\n").unwrap();
    let path = path.to_str().unwrap();
    let err = read_lines_of_types::<f32>(path, "\t", -1).err().unwrap();
    assert!(format!("{err:#}").contains(&format!("{path}:3")), "{err:#}");
}

#[test]
fn a_read_error_is_reported_not_a_short_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.tsv");
    std::fs::write(&path, b"a\tb\n\xff\xfe\tc\nd\te\n").unwrap();
    assert!(read_lines_of_words_delim(path.to_str().unwrap(), "\t", -1).is_err());
}

#[test]
fn bgzf_output_is_blocked_gzip_that_tabix_reads() {
    use std::io::{Read, Write};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.bed.gz").to_str().unwrap().to_owned();
    let line = "1\t100\t101\trs1\t0.5\n";
    let mut w = open_bgzf_writer(&path).unwrap();
    for _ in 0..20_000 {
        w.write_all(line.as_bytes()).unwrap();
    }
    w.finish().unwrap();

    let bytes = std::fs::read(&path).unwrap();
    // gzip with FEXTRA, its first subfield "BC" (the block size)
    assert_eq!(&bytes[..4], &[0x1f, 0x8b, 8, 4]);
    assert_eq!(&bytes[12..14], b"BC");
    // and it ends with BGZF's empty end-of-file block
    let eof = [
        0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0xff, 6, 0, 0x42, 0x43, 2, 0, 0x1b, 0, 3, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    assert!(bytes.ends_with(&eof));

    let mut text = String::new();
    open_buf_reader(&path)
        .unwrap()
        .read_to_string(&mut text)
        .unwrap();
    assert_eq!(text, line.repeat(20_000));
}

////////////////////////////////////
// Id tables: tsv, csv, parquet     //
////////////////////////////////////

/// The table every format below holds: ids, then `age`, `pc1`, `x`; one
/// missing `pc1` (row b) and one missing `age` (row c).
const ID_TABLE_TSV: &str = "iid\tage\tpc1\tx\na\t30\t0.5\t1.25\nb\t41\t\t-2\nc\tNA\t-1.5\t0\n";

fn assert_same_id_table(got: &IdTable, path: &str) {
    let names: Vec<&str> = got.names.iter().map(|s| s.as_ref()).collect();
    assert_eq!(names, ["age", "pc1", "x"], "{path}");
    let ids: Vec<&str> = got.ids.iter().map(|s| s.as_ref()).collect();
    assert_eq!(ids, ["a", "b", "c"], "{path}");
    let want: [(&str, [f64; 3]); 3] = [
        ("a", [30.0, 0.5, 1.25]),
        ("b", [41.0, f64::NAN, -2.0]),
        ("c", [f64::NAN, -1.5, 0.0]),
    ];
    for (id, w) in want {
        let row = &got.rows[id];
        for (g, w) in row.iter().zip(w) {
            assert!(
                g == &w || (g.is_nan() && w.is_nan()),
                "{path} {id}: {row:?}"
            );
        }
    }
}

/// A parquet table as pandas writes it: every column OPTIONAL, ids as UTF-8,
/// doubles and int64 with nulls, plus pandas' own index column.
fn write_pandas_parquet(path: &std::path::Path) {
    use parquet::data_type::{ByteArray, ByteArrayType, DoubleType, FloatType, Int64Type};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    let schema = parse_message_type(
        "message schema {
            optional binary iid (STRING);
            optional int64 age;
            optional double pc1;
            optional float x;
            optional int64 __index_level_0__;
        }",
    )
    .unwrap();
    let props = std::sync::Arc::new(parquet::file::properties::WriterProperties::builder().build());
    let file = File::create(path).unwrap();
    let mut w = SerializedFileWriter::new(file, std::sync::Arc::new(schema), props).unwrap();
    let mut g = w.next_row_group().unwrap();
    let all = [1i16, 1, 1];
    let mut c = g.next_column().unwrap().unwrap();
    let ids: Vec<ByteArray> = ["a", "b", "c"].iter().map(|s| (*s).into()).collect();
    c.typed::<ByteArrayType>()
        .write_batch(&ids, Some(&all), None)
        .unwrap();
    c.close().unwrap();
    let mut c = g.next_column().unwrap().unwrap();
    c.typed::<Int64Type>()
        .write_batch(&[30, 41], Some(&[1, 1, 0]), None)
        .unwrap();
    c.close().unwrap();
    let mut c = g.next_column().unwrap().unwrap();
    c.typed::<DoubleType>()
        .write_batch(&[0.5, -1.5], Some(&[1, 0, 1]), None)
        .unwrap();
    c.close().unwrap();
    let mut c = g.next_column().unwrap().unwrap();
    c.typed::<FloatType>()
        .write_batch(&[1.25, -2.0, 0.0], Some(&all), None)
        .unwrap();
    c.close().unwrap();
    let mut c = g.next_column().unwrap().unwrap();
    c.typed::<Int64Type>()
        .write_batch(&[10, 11, 12], Some(&all), None)
        .unwrap();
    c.close().unwrap();
    g.close().unwrap();
    w.close().unwrap();
}

#[test]
fn an_id_table_reads_the_same_from_tsv_csv_and_parquet() {
    let dir = tempfile::tempdir().unwrap();
    let csv = ID_TABLE_TSV.replace('\t', ",");
    let files = [
        ("t.tsv", ID_TABLE_TSV.to_string()),
        ("t.csv", csv.clone()),
        (
            "t.txt",
            ID_TABLE_TSV.replace('\t', " ").replace("  ", " NA "),
        ),
    ];
    let mut paths = Vec::new();
    for (name, body) in files {
        let p = dir.path().join(name);
        std::fs::write(&p, body).unwrap();
        paths.push(p);
    }
    let gz = dir.path().join("t.csv.gz");
    write_gz_members(&gz, &csv, 1, false);
    paths.push(gz);
    let pq = dir.path().join("t.parquet");
    write_pandas_parquet(&pq);
    paths.push(pq);
    for p in paths {
        let p = p.to_str().unwrap();
        assert_same_id_table(&read_id_table(p).unwrap(), p);
    }
}

#[test]
fn a_parquet_id_table_with_a_text_data_column_is_refused() {
    use parquet::data_type::{ByteArray, ByteArrayType};
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.parquet");
    let schema = parse_message_type(
        "message schema { required binary iid (STRING); required binary sex (STRING); }",
    )
    .unwrap();
    let props = std::sync::Arc::new(parquet::file::properties::WriterProperties::builder().build());
    let file = File::create(&path).unwrap();
    let mut w = SerializedFileWriter::new(file, std::sync::Arc::new(schema), props).unwrap();
    let mut g = w.next_row_group().unwrap();
    for vals in [["a", "b"], ["F", "M"]] {
        let mut c = g.next_column().unwrap().unwrap();
        let v: Vec<ByteArray> = vals.iter().map(|s| (*s).into()).collect();
        c.typed::<ByteArrayType>()
            .write_batch(&v, None, None)
            .unwrap();
        c.close().unwrap();
    }
    g.close().unwrap();
    w.close().unwrap();
    let err = read_id_table(path.to_str().unwrap())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("sex"), "{err}");
}
