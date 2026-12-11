//! Fixture helpers shared by the io test modules.

use std::io::Write;

/// Encode `text` as `members` concatenated gzip members, optionally giving each
/// one a BGZF-style `FEXTRA` field. Multi-member gzip is what `bgzip` and the
/// pipelines that post-process a file with it produce. With `members == 1` the
/// bytes of `text` go through unchanged.
pub fn write_gz_members(path: &std::path::Path, text: &str, members: usize, bgzf_extra: bool) {
    assert!(members > 0);
    let payloads: Vec<String> = if members == 1 {
        vec![text.to_string()]
    } else {
        let lines: Vec<&str> = text.lines().collect();
        let per = lines.len().div_ceil(members).max(1);
        lines
            .chunks(per)
            .map(|chunk| {
                let mut payload = chunk.join("\n");
                payload.push('\n');
                payload
            })
            .collect()
    };

    let mut bytes: Vec<u8> = Vec::new();
    for payload in payloads {
        let mut builder = flate2::GzBuilder::new();
        if bgzf_extra {
            // The `BC` subfield BGZF puts in every block: id, 2-byte length,
            // then the block size. Its value is never read back here -- what
            // matters is that the member carries an extra field at all.
            builder = builder.extra(vec![b'B', b'C', 2, 0, 0, 0]);
        }
        let mut enc = builder.write(Vec::new(), flate2::Compression::default());
        enc.write_all(payload.as_bytes()).expect("write gz member");
        bytes.extend(enc.finish().expect("finish gz member"));
    }
    std::fs::write(path, bytes).expect("write gz file");
}

/// The values of one column given to [`write_parquet`]: its non-null values
/// only.
pub enum PqValues<'a> {
    Str(&'a [&'a str]),
    F64(&'a [f64]),
    F32(&'a [f32]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    Bool(&'a [bool]),
}

/// One column for [`write_parquet`]: values, definition levels (`None` for
/// a required column) and repetition levels (`None` unless repeated).
pub type PqColumn<'a> = (PqValues<'a>, Option<&'a [i16]>, Option<&'a [i16]>);

/// Write a parquet file of one row group, as another program would: `schema`
/// in parquet's message syntax, `columns` in its order, and key-value
/// metadata `kv` (such as pandas' `pandas` entry).
pub fn write_parquet(
    path: &std::path::Path,
    schema: &str,
    kv: &[(&str, &str)],
    columns: &[PqColumn],
) {
    use parquet::data_type::{
        BoolType, ByteArray, ByteArrayType, DoubleType, FloatType, Int32Type, Int64Type,
    };
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use std::sync::Arc;
    let schema = Arc::new(parquet::schema::parser::parse_message_type(schema).unwrap());
    let kv = kv
        .iter()
        .map(|(k, v)| KeyValue::new(k.to_string(), v.to_string()))
        .collect();
    let props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(kv))
            .build(),
    );
    let file = std::fs::File::create(path).unwrap();
    let mut w = SerializedFileWriter::new(file, schema, props).unwrap();
    let mut g = w.next_row_group().unwrap();
    for (values, def, rep) in columns {
        let mut c = g.next_column().unwrap().unwrap();
        match values {
            PqValues::Str(v) => {
                let v: Vec<ByteArray> = v.iter().map(|s| (*s).into()).collect();
                c.typed::<ByteArrayType>().write_batch(&v, *def, *rep)
            }
            PqValues::F64(v) => c.typed::<DoubleType>().write_batch(v, *def, *rep),
            PqValues::F32(v) => c.typed::<FloatType>().write_batch(v, *def, *rep),
            PqValues::I32(v) => c.typed::<Int32Type>().write_batch(v, *def, *rep),
            PqValues::I64(v) => c.typed::<Int64Type>().write_batch(v, *def, *rep),
            PqValues::Bool(v) => c.typed::<BoolType>().write_batch(v, *def, *rep),
        }
        .unwrap();
        c.close().unwrap();
    }
    g.close().unwrap();
    w.close().unwrap();
}
