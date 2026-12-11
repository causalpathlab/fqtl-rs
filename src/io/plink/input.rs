//! Reading a PLINK BED region into a [`GenotypeMatrix`], with individual
//! filtering.

use crate::io::genotype::{
    filter_individuals, parse_individual_ids, GenomicRegion, GenotypeMatrix, GenotypeReader,
};
use crate::io::plink::BedReader;
use anyhow::{ensure, Result};
use log::info;

/// A PLINK BED region and the individuals to keep from it.
#[derive(Debug, Clone)]
pub struct GenotypeInputParams {
    pub bed_prefix: Box<str>,
    pub chromosome: Option<Box<str>>,
    pub left_bound: Option<u64>,
    pub right_bound: Option<u64>,
    /// Subsample to at most this many individuals.
    pub max_individuals: Option<usize>,
    /// Keep only these individuals (file path or comma-separated IIDs).
    pub keep: Option<Box<str>>,
    /// Remove these individuals (file path or comma-separated IIDs).
    pub remove: Option<Box<str>>,
    /// Fill each missing call with its variant's mean dosage as it is read;
    /// else keep it as NaN, for a fit that masks or imputes it.
    pub fill_missing_by_mean: bool,
}

/// Read a PLINK BED region, then apply `keep` / `remove` individual filtering.
pub fn read_genotypes(args: &GenotypeInputParams) -> Result<GenotypeMatrix> {
    let region = GenomicRegion::new(args.chromosome.clone(), args.left_bound, args.right_bound);

    let mut reader = BedReader::new(&args.bed_prefix)?;
    reader.fill_missing_by_mean(args.fill_missing_by_mean);
    let mut geno = reader.read(args.max_individuals, Some(region))?;

    // Apply --keep / --remove individual filtering
    let filter = match (&args.keep, &args.remove) {
        (Some(value), _) => Some(("--keep", value, true)),
        (None, Some(value)) => Some(("--remove", value, false)),
        (None, None) => None,
    };
    if let Some((flag, value, keep)) = filter {
        let (ids, read_as) = parse_individual_ids(value)?;
        let rows: Vec<usize> = (0..geno.num_individuals())
            .filter(|&i| ids.contains(geno.individual_ids[i].as_ref()) == keep)
            .collect();
        ensure!(
            !rows.is_empty(),
            "{flag} {value} (read as {read_as}) leaves no genotyped individual{}",
            match args.max_individuals {
                Some(n) => format!(" among the first {n} (--max-individuals)"),
                None => String::new(),
            }
        );
        let n_before = geno.num_individuals();
        filter_individuals(&mut geno, &rows);
        info!(
            "{flag}: kept {}/{} individuals",
            geno.num_individuals(),
            n_before
        );
    }
    Ok(geno)
}
