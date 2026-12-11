use super::*;
use crate::io::test_support::{write_gz_members, write_parquet, PqColumn, PqValues};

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
    let all: &[i16] = &[1, 1, 1];
    write_parquet(
        path,
        "message schema {
            optional binary iid (STRING);
            optional int64 age;
            optional double pc1;
            optional float x;
            optional int64 __index_level_0__;
        }",
        &[],
        &[
            (PqValues::Str(&["a", "b", "c"]), Some(all), None),
            (PqValues::I64(&[30, 41]), Some(&[1, 1, 0]), None),
            (PqValues::F64(&[0.5, -1.5]), Some(&[1, 0, 1]), None),
            (PqValues::F32(&[1.25, -2.0, 0.0]), Some(all), None),
            (PqValues::I64(&[10, 11, 12]), Some(all), None),
        ],
    );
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

/// Read `path` and return the error message.
fn id_table_error(path: &std::path::Path) -> String {
    read_id_table(path.to_str().unwrap())
        .err()
        .unwrap()
        .to_string()
}

#[test]
fn a_parquet_id_table_with_a_text_data_column_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.parquet");
    write_parquet(
        &path,
        "message schema { required binary iid (STRING); required binary sex (STRING); }",
        &[],
        &[
            (PqValues::Str(&["a", "b"]), None, None),
            (PqValues::Str(&["F", "M"]), None, None),
        ],
    );
    let err = id_table_error(&path);
    assert!(err.contains("sex"), "{err}");
}

/// `df.set_index("iid").to_parquet()` stores the index as the last column and
/// names it in the `pandas` metadata.
#[test]
fn a_pandas_named_index_is_the_id_column() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.parquet");
    let all: &[i16] = &[1, 1, 1];
    write_parquet(
        &path,
        "message schema {
            optional int64 age;
            optional double pc1;
            optional float x;
            optional binary iid (STRING);
        }",
        &[("pandas", r#"{"index_columns": ["iid"], "columns": []}"#)],
        &[
            (PqValues::I64(&[30, 41]), Some(&[1, 1, 0]), None),
            (PqValues::F64(&[0.5, -1.5]), Some(&[1, 0, 1]), None),
            (PqValues::F32(&[1.25, -2.0, 0.0]), Some(all), None),
            (PqValues::Str(&["a", "b", "c"]), Some(all), None),
        ],
    );
    assert_same_id_table(
        &read_id_table(path.to_str().unwrap()).unwrap(),
        "pandas index",
    );
}

#[test]
fn parquet_booleans_and_unsigned_integers_read_as_their_values() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.parquet");
    write_parquet(
        &path,
        "message schema {
            required int32 iid (INTEGER(32, false));
            required boolean male;
            required int64 count (INTEGER(64, false));
        }",
        &[],
        &[
            (PqValues::I32(&[3_000_000_000_u32 as i32, 7]), None, None),
            (PqValues::Bool(&[true, false]), None, None),
            (PqValues::I64(&[-1, 2]), None, None),
        ],
    );
    let t = read_id_table(path.to_str().unwrap()).unwrap();
    let ids: Vec<&str> = t.ids.iter().map(|s| s.as_ref()).collect();
    assert_eq!(ids, ["3000000000", "7"]);
    assert_eq!(t.rows["3000000000"], [1.0, u64::MAX as f64]);
    assert_eq!(t.rows["7"], [0.0, 2.0]);
}

/// A decimal or timestamp is stored as an integer; reading the raw integer
/// would give a wrong number, so it is refused, and so is a repeated column.
#[test]
fn parquet_decimals_timestamps_and_repeated_columns_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let cases: [(&str, &str, PqColumn, &str); 3] = [
        (
            "decimal",
            "required int32 bmi (DECIMAL(5, 2));",
            (PqValues::I32(&[2345, 2010]), None, None),
            "bmi",
        ),
        (
            "timestamp",
            "required int64 visit (TIMESTAMP(MILLIS, true));",
            (PqValues::I64(&[1, 2]), None, None),
            "visit",
        ),
        (
            "repeated",
            "repeated int64 dose;",
            (PqValues::I64(&[1, 2]), Some(&[1, 1]), Some(&[0, 0])),
            "repeated",
        ),
    ];
    for (name, field, column, want) in cases {
        let path = dir.path().join(format!("{name}.parquet"));
        let schema = format!("message schema {{ required binary iid (STRING); {field} }}");
        write_parquet(
            &path,
            &schema,
            &[],
            &[(PqValues::Str(&["a", "b"]), None, None), column],
        );
        let err = id_table_error(&path);
        assert!(err.contains(want), "{name}: {err}");
    }
}

/// R's `write.csv` and pandas' `to_csv` add a row-name column with an empty
/// header; any case of the extension picks the format.
#[test]
fn a_csv_with_row_names_or_an_upper_case_extension_reads_the_same() {
    let dir = tempfile::tempdir().unwrap();
    let csv = ID_TABLE_TSV.replace('\t', ",");
    let mut with_names = String::new();
    for (i, line) in csv.lines().enumerate() {
        let name = if i == 0 {
            "\"\"".to_string()
        } else {
            format!("\"{i}\"")
        };
        with_names.push_str(&format!("{name},{line}\n"));
    }
    for (file, body) in [("r.csv", with_names), ("T.CSV", csv)] {
        let p = dir.path().join(file);
        std::fs::write(&p, body).unwrap();
        let p = p.to_str().unwrap();
        assert_same_id_table(&read_id_table(p).unwrap(), p);
    }
}

#[test]
fn a_table_format_follows_the_extension_in_any_case() {
    use TableFormat::*;
    for (path, want) in [
        ("a.parquet", Parquet),
        ("a.PQ", Parquet),
        ("a.csv", Csv),
        ("a.Csv.GZ", Csv),
        ("a.csv.bgz", Csv),
        ("a.tsv.gz", Text),
        ("a.txt", Text),
        ("csv", Text),
    ] {
        assert_eq!(TableFormat::from_path(path), want, "{path}");
    }
}
