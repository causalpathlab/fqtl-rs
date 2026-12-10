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
