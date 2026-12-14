/// Default `env_logger` filter when verbose mode is on. Promotes everything to
/// info. (The k-NN backend, instant-distance, emits no `log` output, so no
/// per-crate pin is needed here.) Override via `RUST_LOG=...`.
pub const VERBOSE_LOG_FILTER: &str = "info";

/// Default `env_logger` filter when verbose mode is off: warnings, and the
/// progress of long loops (`progress::TARGET`). Jobs run by Slurm or the
/// MCP server set `RUST_LOG=info` instead.
pub const QUIET_LOG_FILTER: &str = "warn,fqtl_rs::progress=info";

use crate::io::TableFormat;
use anyhow::{bail, Context, Result};
use flate2::read::MultiGzDecoder;
use log::{info, warn};
use nalgebra::DMatrix;
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::num::NonZero;
use std::path::Path;

#[cfg(test)]
mod tests;

/// Define a Delimiter enum to handle both &str and `Vec<char>`
pub enum Delimiter {
    Str(String),
    Chars(Vec<char>),
}

impl From<&str> for Delimiter {
    fn from(s: &str) -> Self {
        Delimiter::Str(s.to_string())
    }
}

impl From<Vec<char>> for Delimiter {
    fn from(chars: Vec<char>) -> Self {
        Delimiter::Chars(chars)
    }
}

impl From<&[char]> for Delimiter {
    fn from(chars: &[char]) -> Self {
        Delimiter::Chars(chars.to_vec())
    }
}

impl<const N: usize> From<&[char; N]> for Delimiter {
    fn from(chars: &[char; N]) -> Self {
        Delimiter::Chars(chars.to_vec())
    }
}

/// Read every line of `input_file_path` (gzipped or not) into memory.
pub fn read_lines(input_file_path: &str) -> anyhow::Result<Vec<Box<str>>> {
    let buf: Box<dyn BufRead> = open_buf_reader(input_file_path)?;
    let mut lines = vec![];
    for x in buf.lines() {
        lines.push(x?.into_boxed_str());
    }
    Ok(lines)
}

pub struct ReadLinesResult<T: Send> {
    pub lines: Vec<Vec<T>>,
    pub header: Vec<Box<str>>,
}

///
/// Generic function to read lines and parse them into a vector of words or types.
///
/// * `input_file` - file name--either gzipped or not
/// * `hdr_line` - location of a header line (-1 = no header line)
/// * `parse_header_fn` - function to split the header line into names
/// * `parse_fn` - function to parse each line into the desired type
///
pub fn read_lines_of_words_generic<T>(
    input_file: &str,
    hdr_line: i64,
    parse_header_fn: impl Fn(&str) -> Vec<Box<str>> + Sync,
    parse_fn: impl Fn(&str) -> anyhow::Result<Vec<T>> + Sync,
) -> anyhow::Result<ReadLinesResult<T>>
where
    T: Send,
{
    let buf_reader: Box<dyn BufRead> = open_buf_reader(input_file)?;

    fn is_not_comment_line(line: &str) -> bool {
        !(line.starts_with('#') || line.starts_with('%'))
    }

    // (line number from 1, text) of every line that is not a comment
    let mut lines_raw: Vec<(usize, Box<str>)> = Vec::new();
    for (i, line) in buf_reader.lines().enumerate() {
        let line = line.with_context(|| format!("{input_file}:{}", i + 1))?;
        if is_not_comment_line(&line) {
            lines_raw.push((i + 1, line.into_boxed_str()));
        }
    }

    let mut header = vec![];
    let body = if hdr_line < 0 {
        &lines_raw[..]
    } else {
        let n_skip = hdr_line as usize;
        anyhow::ensure!(
            lines_raw.len() > n_skip,
            "{input_file}: no header at line {}",
            n_skip + 1
        );
        header.extend(parse_header_fn(&lines_raw[n_skip].1));
        &lines_raw[(n_skip + 1)..]
    };

    // Parsing takes more time, so lines are parsed in parallel, in order
    let lines = body
        .par_iter()
        .map(|(no, s)| parse_fn(s).with_context(|| format!("{input_file}:{no}")))
        .collect::<anyhow::Result<_>>()?;
    Ok(ReadLinesResult { lines, header })
}

///
/// Specialized function to read lines and parse them into a vector of types.
///
/// * `input_file` - file name--either gzipped or not
/// * `delim` - delimiter
/// * `hdr_line` - location of a header line (-1 = no header line)
///
pub fn read_lines_of_types<T>(
    input_file: &str,
    delim: impl Into<Delimiter>,
    hdr_line: i64,
) -> anyhow::Result<ReadLinesResult<T>>
where
    T: Send + std::str::FromStr + std::fmt::Display,
    <T as std::str::FromStr>::Err: std::fmt::Debug,
{
    let delim = delim.into(); // Convert the input delimiter into the Delimiter enum

    let parse = |x: &str| {
        x.parse::<T>()
            .map_err(|e| anyhow::anyhow!("cannot parse '{x}': {e:?}"))
    };
    let parse_fn = move |line: &str| -> anyhow::Result<Vec<T>> {
        match &delim {
            Delimiter::Str(s) => line.split(s.as_str()).map(parse).collect(),
            Delimiter::Chars(chars) => line.split(chars.as_slice()).map(parse).collect(),
        }
    };

    let parse_header_fn = |line: &str| -> Vec<Box<str>> {
        line.split_whitespace()
            .map(|x| x.to_owned().into_boxed_str())
            .collect()
    };

    read_lines_of_words_generic(input_file, hdr_line, parse_header_fn, parse_fn)
}

///
/// Specialized function to read lines and parse them into a vector of words.
///
/// * `input_file` - file name--either gzipped or not
/// * `hdr_line` - location of a header line (-1 = no header line)
///
pub fn read_lines_of_words(
    input_file: &str,
    hdr_line: i64,
) -> anyhow::Result<ReadLinesResult<Box<str>>> {
    let parse_fn = |line: &str| -> Vec<Box<str>> {
        line.split_whitespace()
            .map(|x| x.to_owned().into_boxed_str())
            .collect()
    };

    read_lines_of_words_generic(input_file, hdr_line, parse_fn, |line| Ok(parse_fn(line)))
}

/// Trim a field and strip one pair of symmetric quotes.
///
/// Only a field quoted at BOTH ends is a quoted field. Trimming either end
/// on its own corrupts content that merely happens to start or finish with a
/// quote: a GTF attribute column reads `gene_id "X"; gene_name "Y"`, which
/// ends in a quote it needs, and losing it leaves the attribute unparseable.
/// This is the same rule the delimited tokenizer applies to every field, so
/// any caller inspecting raw lines (header sniffing, previews) can match it.
pub fn unquote_field(x: &str) -> &str {
    let t = x.trim();
    for q in ['"', '\''] {
        if t.len() >= 2 && t.starts_with(q) && t.ends_with(q) {
            return &t[q.len_utf8()..t.len() - q.len_utf8()];
        }
    }
    t
}

/// Read lines and split them into words by `delim`.
///
/// * `input_file` - file name, gzipped or not
/// * `delim` - delimiter
/// * `hdr_line` - location of a header line (-1 = no header line)
pub fn read_lines_of_words_delim(
    input_file: &str,
    delim: impl Into<Delimiter>,
    hdr_line: i64,
) -> anyhow::Result<ReadLinesResult<Box<str>>> {
    let delim = delim.into(); // Convert the input delimiter into the Delimiter enum

    // Outer quotes come off here, once, rather than at each consumer.
    //
    // A csv writer that quotes every field yields `"x"` where the caller asked
    // for `x`, so a name match fails and a reader that falls back to reading by
    // POSITION then silently takes whichever columns happen to sit there. The
    // name-list reader in this same file already unquoted; the general reader
    // did not, which is the inconsistency this removes.
    //
    // This splitter cannot honour a quoted field containing the delimiter
    // anyway, so trimming the outer quotes loses nothing it had.
    // Every field is also trimmed. That is wider than unquoting and worth
    // stating: it is what removes the trailing \r on CRLF input, and it applies
    // to every delimited file the workspace reads through here.
    //
    // Only a field quoted at BOTH ends is a quoted field. Trimming either end
    // on its own corrupts content that merely happens to start or finish with a
    // quote: a GTF attribute column reads `gene_id "X"; gene_name "Y"`, which
    // ends in a quote it needs, and losing it leaves the attribute unparseable.
    let parse_fn = |line: &str| -> Vec<Box<str>> {
        match &delim {
            Delimiter::Str(s) => line
                .split(s.as_str())
                .map(|x| unquote_field(x).to_owned().into_boxed_str())
                .collect(),
            Delimiter::Chars(chars) => line
                .split(chars.as_slice())
                .map(|x| unquote_field(x).to_owned().into_boxed_str())
                .collect(),
        }
    };

    read_lines_of_words_generic(input_file, hdr_line, parse_fn, |line| Ok(parse_fn(line)))
}

////////////////////////////////////////////////////////////
// Name lists (a column of feature / gene names)           //
////////////////////////////////////////////////////////////

/// File extensions [`open_buf_reader`] decompresses.
pub const COMPRESSED_EXTENSIONS: [&str; 3] = ["gz", "bgz", "bgzf"];

///
/// Open a file for reading, and return a buffered reader
/// * `input_file` - file name--either gzipped or not
pub fn open_buf_reader(input_file: &str) -> anyhow::Result<Box<dyn BufRead>> {
    // take a look at the extension
    // return buffered reader accordingly
    let ext = Path::new(input_file).extension().and_then(|x| x.to_str());
    match ext {
        Some(z) if COMPRESSED_EXTENSIONS.contains(&z) => {
            let input_file =
                File::open(input_file).with_context(|| format!("opening {input_file}"))?;
            // `MultiGzDecoder`, not `GzDecoder`: BGZF and anything else
            // written by `bgzip` is a concatenation of gzip members, and a
            // decoder that stops after the first one drops the rest of the
            // file silently, with no error and no short read.
            let decoder = MultiGzDecoder::new(input_file);
            // A wide buffer over the inflater: a body read one line at a time
            // would otherwise refill through it every few kilobytes.
            Ok(Box::new(BufReader::with_capacity(1 << 20, decoder)))
        }
        _ => {
            let input_file =
                File::open(input_file).with_context(|| format!("opening {input_file}"))?;
            Ok(Box::new(BufReader::new(input_file)))
        }
    }
}

///
/// Open a file for writing, and return a buffered writer
/// * `output_file` - file name--either gzipped or not
pub fn open_buf_writer(output_file: &str) -> anyhow::Result<Box<dyn std::io::Write>> {
    // we can simply override with stdout
    if output_file.eq_ignore_ascii_case("stdout") {
        return Ok(Box::new(std::io::BufWriter::new(std::io::stdout())));
    }

    if output_file.eq_ignore_ascii_case("stderr") {
        return Ok(Box::new(std::io::BufWriter::new(std::io::stderr())));
    }

    let file = File::create(output_file).with_context(|| format!("creating {output_file}"))?;
    match Path::new(output_file).extension().and_then(|x| x.to_str()) {
        Some("gz") => Ok(Box::new(BufWriter::new(flate2::write::GzEncoder::new(
            file,
            flate2::Compression::default(),
        )))),
        _ => Ok(Box::new(BufWriter::new(file))),
    }
}

/// A BGZF file being written (gzip blocks that `bgzip`/`tabix` read),
/// compressed on worker threads. Call `finish` to see the last write's
/// error; dropping it finishes silently.
pub type BgzfWriter = noodles_bgzf::io::MultithreadedWriter<File>;

/// Create a BGZF file at `path`, compressed on as many threads as the
/// current rayon pool has.
pub fn open_bgzf_writer(path: &str) -> anyhow::Result<BgzfWriter> {
    let file = File::create(path).with_context(|| format!("creating {path}"))?;
    let workers = NonZero::new(rayon::current_num_threads()).unwrap_or(NonZero::<usize>::MIN);
    Ok(BgzfWriter::with_worker_count(workers, file))
}

/// Ensure the parent directory of an output path/prefix exists.
///
/// CLI subcommands typically take an `--out` value used as a *file
/// prefix* (e.g. `results/run1` → writes `results/run1.foo.parquet`).
/// Creates the parent directory tree (`results/`) if missing, but
/// never creates a directory named after the prefix itself
/// (`results/run1/`).
///
/// `Path::parent()` returns `Some("")` for a bare filename like
/// `"run1"`; `create_dir_all` would error on that, so skip it.
pub fn mkdir_parent(path: &str) -> anyhow::Result<()> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Write a table [`read_id_table`] reads: a header `iid` then `names`, and one
/// row per id of `values` (ids × names) in full precision, so it reads back
/// to the same numbers.
pub fn write_id_table(
    path: &str,
    ids: &[Box<str>],
    names: &[Box<str>],
    values: &DMatrix<f64>,
) -> Result<()> {
    let mut w = open_buf_writer(path)?;
    write!(w, "iid")?;
    for name in names {
        write!(w, "\t{name}")?;
    }
    writeln!(w)?;
    for (id, row) in ids.iter().zip(values.row_iter()) {
        write!(w, "{id}")?;
        for v in row.iter() {
            write!(w, "\t{v}")?;
        }
        writeln!(w)?;
    }
    w.flush()?;
    info!("wrote {path}");
    Ok(())
}

/// A numeric table keyed by its first column (individual id).
pub struct IdTable {
    /// Data column names (the id column excluded).
    pub names: Vec<Box<str>>,
    /// Row ids, in the file's order.
    pub ids: Vec<Box<str>>,
    pub rows: HashMap<Box<str>, Vec<f64>>,
}

/// Read a table with a header whose first column is the individual id.
///
/// The format follows the extension ([`TableFormat::from_path`]):
/// - parquet: a flat table, its data columns numeric, a null as missing
///   ([`crate::io::parquet::read_numeric_table`]);
/// - csv: comma-separated, with no comma inside a quoted field;
/// - otherwise tab-separated, or, without tabs, split on whitespace.
///
/// In a text table an empty cell, `NA` or any non-numeric cell is missing,
/// and every row must have one cell per column. A first column with an empty
/// header is row names, as R's `write.csv` and pandas' `to_csv` write them,
/// and is dropped: the id column is the one after it.
pub fn read_id_table(path: &str) -> Result<IdTable> {
    let format = TableFormat::from_path(path);
    let (names, lines) = if format == TableFormat::Parquet {
        let t = crate::io::parquet::read_numeric_table(path)?;
        let lines = (t.ids.into_iter().enumerate())
            .map(|(i, id)| (id, t.columns.iter().map(|c| c[i]).collect()))
            .collect();
        (t.names, lines)
    } else {
        read_text_id_rows(path, format)?
    };
    let mut rows = HashMap::default();
    let mut ids = Vec::with_capacity(lines.len());
    for (id, vals) in lines {
        if rows.insert(id.clone(), vals).is_some() {
            bail!("duplicate id '{id}' in {path}");
        }
        ids.push(id);
    }
    info!("read {} rows from {path}", rows.len());
    Ok(IdTable { names, ids, rows })
}

/// A text id table's data column names and its rows (id, values).
type IdRows = (Vec<Box<str>>, Vec<(Box<str>, Vec<f64>)>);

fn read_text_id_rows(path: &str, format: TableFormat) -> Result<IdRows> {
    let tab = if format == TableFormat::Csv {
        read_lines_of_words_delim(path, &[','][..], 0)?
    } else {
        let tab = read_lines_of_words_delim(path, &['\t'][..], 0)?;
        if tab.header.len() > 1 {
            tab
        } else {
            read_lines_of_words(path, 0)?
        }
    };
    // R's and pandas' row names: a first column without a header
    let skip = usize::from(tab.header.len() > 1 && tab.header[0].is_empty());
    if skip > 0 {
        info!("{path}: dropped the first column, row names with no header");
    }
    let names: Vec<Box<str>> = tab.header.iter().skip(skip + 1).cloned().collect();
    let mut rows = Vec::with_capacity(tab.lines.len());
    let mut bad = 0usize;
    for line in tab.lines {
        if line.iter().all(|c| c.is_empty()) {
            continue;
        }
        if line.len() != tab.header.len() {
            bail!(
                "{path}: row '{}' has {} cells, the header {}",
                line[skip],
                line.len(),
                tab.header.len()
            );
        }
        let vals: Vec<f64> = line[skip + 1..]
            .iter()
            .map(|v| {
                v.parse::<f64>().unwrap_or_else(|_| {
                    bad += 1;
                    f64::NAN
                })
            })
            .collect();
        rows.push((line[skip].clone(), vals));
    }
    if bad > 0 {
        warn!("{path}: {bad} non-numeric cells read as missing");
    }
    Ok((names, rows))
}
