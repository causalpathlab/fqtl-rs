/// Default `env_logger` filter when verbose mode is on. Promotes everything to
/// info. (The k-NN backend, instant-distance, emits no `log` output, so no
/// per-crate pin is needed here.) Override via `RUST_LOG=...`.
pub const VERBOSE_LOG_FILTER: &str = "info";

/// Default `env_logger` filter when verbose mode is off.
pub const QUIET_LOG_FILTER: &str = "warn";

use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter};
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

///
/// Read every line of the input_file into memory
///
/// * `input_file` - file name--either gzipped or not
///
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
/// * `parse_fn` - function to parse each line into the desired type
///
pub fn read_lines_of_words_generic<T>(
    input_file: &str,
    hdr_line: i64,
    parse_header_fn: impl Fn(&str) -> Vec<Box<str>> + Sync,
    parse_fn: impl Fn(&str) -> Vec<T> + Sync,
) -> anyhow::Result<ReadLinesResult<T>>
where
    T: Send,
{
    let buf_reader: Box<dyn BufRead> = open_buf_reader(input_file)?;

    fn is_not_comment_line(line: &str) -> bool {
        !(line.starts_with('#') || line.starts_with('%'))
    }

    let lines_raw: Vec<Box<str>> = buf_reader
        .lines()
        .map_while(Result::ok)
        .map(|x| x.into_boxed_str())
        .filter(|x| is_not_comment_line(x.as_ref()))
        .collect();

    let mut header = vec![];

    // Parsing takes more time, so split them into parallel jobs
    let mut lines: Vec<(usize, Vec<T>)> = if hdr_line < 0 {
        lines_raw
            .iter()
            .enumerate()
            .par_bridge()
            .map(|(i, s)| (i, parse_fn(s)))
            .collect()
    } else {
        let n_skip = hdr_line as usize;
        if lines_raw.len() < (n_skip + 1) {
            return Err(anyhow::anyhow!("not enough data"));
        }

        header.extend(parse_header_fn(&lines_raw[n_skip]));

        lines_raw[(n_skip + 1)..]
            .iter()
            .enumerate()
            .par_bridge()
            .map(|(i, s)| (i, parse_fn(s)))
            .collect()
    };

    if lines.len() > 100_000 {
        lines.par_sort_by_key(|&(i, _)| i);
    } else {
        lines.sort_by_key(|&(i, _)| i);
    }

    let lines = lines.into_iter().map(|(_, x)| x).collect();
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

    let parse_fn = move |line: &str| -> Vec<T> {
        match &delim {
            Delimiter::Str(s) => line
                .split(s.as_str())
                .map(|x| x.parse::<T>().expect("failed to parse"))
                .collect(),
            Delimiter::Chars(chars) => line
                .split(chars.as_slice())
                .map(|x| x.parse::<T>().expect("failed to parse"))
                .collect(),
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

    read_lines_of_words_generic(input_file, hdr_line, parse_fn, parse_fn)
}

///
/// Specialized function to read lines and parse them into a vector of words.
///
/// * `input_file` - file name--either gzipped or not
/// * `delim` - delimiter
/// * `hdr_line` - location of a header line (-1 = no header line)
///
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

    read_lines_of_words_generic(input_file, hdr_line, parse_fn, parse_fn)
}

////////////////////////////////////////////////////////////
// Name lists (a column of feature / gene names)           //
////////////////////////////////////////////////////////////

///
/// Open a file for reading, and return a buffered reader
/// * `input_file` - file name--either gzipped or not
pub fn open_buf_reader(input_file: &str) -> anyhow::Result<Box<dyn BufRead>> {
    // take a look at the extension
    // return buffered reader accordingly
    let ext = Path::new(input_file).extension().and_then(|x| x.to_str());
    match ext {
        Some("gz") | Some("bgz") | Some("bgzf") => {
            let input_file = File::open(input_file)?;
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
            // dbg!(input_file);
            let input_file = File::open(input_file)?;
            Ok(Box::new(BufReader::new(input_file)))
        }
    }
}

////////////////////////////////////
// First-line inspection of a table //
////////////////////////////////////

/// Open a BGZF writer with htslib thread pool for parallel compression.
pub fn open_bgzf_writer(
    path: &str,
    tpool: Option<&rust_htslib::tpool::ThreadPool>,
) -> anyhow::Result<rust_htslib::bgzf::Writer> {
    let mut writer = rust_htslib::bgzf::Writer::from_path(path)?;
    if let Some(tp) = tpool {
        writer.set_thread_pool(tp)?;
    }
    Ok(writer)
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

    // take a look at the extension
    let output_file = Path::new(output_file);
    let ext = output_file.extension().and_then(|x| x.to_str());

    match ext {
        Some("gz") => {
            let output_file = File::create(output_file)?;
            let encoder =
                flate2::write::GzEncoder::new(output_file, flate2::Compression::default());
            Ok(Box::new(BufWriter::new(encoder)))
        }
        _ => {
            let output_file = File::create(output_file)?;
            Ok(Box::new(BufWriter::new(output_file)))
        }
    }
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
