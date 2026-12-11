pub mod genotype;
pub mod parquet;
pub mod plink;
pub mod results;
pub mod tensor;
pub mod text;

#[cfg(test)]
mod test_support;

/// The format of a table file, from its extension in any case, after any
/// compression suffix ([`text::COMPRESSED_EXTENSIONS`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableFormat {
    /// `.parquet` or `.pq`
    Parquet,
    /// `.csv`
    Csv,
    /// anything else: tab- or whitespace-separated text
    Text,
}

impl TableFormat {
    pub fn from_path(path: &str) -> Self {
        let lower = path.to_lowercase();
        let name = text::COMPRESSED_EXTENSIONS
            .iter()
            .find_map(|z| lower.strip_suffix(&format!(".{z}")))
            .unwrap_or(&lower);
        match std::path::Path::new(name)
            .extension()
            .and_then(|e| e.to_str())
        {
            Some("parquet" | "pq") => Self::Parquet,
            Some("csv") => Self::Csv,
            _ => Self::Text,
        }
    }
}
