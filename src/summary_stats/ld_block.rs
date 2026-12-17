use crate::io::genotype::GenotypeMatrix;
use crate::linalg::masked::{center_scale_observed, fill_missing_with_means};
use crate::linalg::traits::{MatOps, RandomizedAlgs};
use anyhow::{Context, Result};
use log::{info, warn};
use nalgebra::DMatrix;
use rand::seq::index::sample;
use rand::SeedableRng;

use crate::genomics::annotations::{match_genes, Gene};
use crate::genomics::coordinates::{canonical_chr, chr_eq};
use rustc_hash::FxHashMap as HashMap;

/// An LD block: contiguous range of SNPs
#[derive(Debug, Clone)]
pub struct LdBlock {
    pub block_idx: usize,
    pub snp_start: usize, // inclusive index into global SNP array
    pub snp_end: usize,   // exclusive
    pub chr: Box<str>,
    /// First position, as in the `.bim` (from 1).
    pub bp_start: u64,
    /// Last position, included.
    pub bp_end: u64,
}

impl LdBlock {
    pub fn num_snps(&self) -> usize {
        self.snp_end - self.snp_start
    }
}

/// Configuration for LD block estimation
#[derive(Debug, Clone)]
pub struct LdBlockParams {
    pub num_landmarks: usize,
    pub num_components: usize,
    /// Merge blocks smaller than this. `None` disables merging.
    pub min_block_snps: Option<usize>,
    /// Split blocks larger than this. `None` disables splitting.
    pub max_block_snps: Option<usize>,
    pub seed: u64,
}

/// Estimate LD blocks from genotype data using Nystrom + rSVD. A missing (NaN) call
/// counts as its variant's mean.
///
/// 1. Sample S landmark SNPs -> N x S matrix -> rSVD -> U (N x k)
/// 2. Project all SNPs: v_j = U' x x_j -> M x k SNP embedding
/// 3. Segment: rolling distance d_j = ||v_j - v_{j+1}||^2, cut at peaks
///
/// `num_landmarks`, `num_components` and `max_block_snps` (when set) must be
/// at least 1; there is no "0 = full rank" here.
pub fn estimate_ld_blocks(
    genotypes: &DMatrix<f32>,
    positions: &[u64],
    chromosomes: &[Box<str>],
    params: &LdBlockParams,
) -> Result<Vec<LdBlock>> {
    let LdBlockParams {
        num_landmarks,
        num_components,
        min_block_snps,
        max_block_snps,
        seed,
    } = *params;
    let n = genotypes.nrows();
    let m = genotypes.ncols();

    if m == 0 {
        anyhow::bail!("No SNPs to estimate LD blocks from");
    }
    anyhow::ensure!(
        num_landmarks > 0 && num_components > 0 && max_block_snps != Some(0),
        "LD blocks need at least one landmark, component and SNP per block"
    );

    let num_landmarks = num_landmarks.min(m);
    let num_components = num_components.min(num_landmarks);

    info!(
        "Estimating LD blocks: {} SNPs, {} landmarks, {} components",
        m, num_landmarks, num_components
    );

    // Step 1: Sample landmark SNPs and compute rSVD basis
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let landmark_indices: Vec<usize> = {
        let mut idx: Vec<usize> = sample(&mut rng, m, num_landmarks).into_vec();
        idx.sort_unstable();
        idx
    };

    let mut x_landmarks = DMatrix::<f32>::zeros(n, num_landmarks);
    for (j, &snp_idx) in landmark_indices.iter().enumerate() {
        x_landmarks.set_column(j, &genotypes.column(snp_idx));
    }
    fill_missing_with_means(&mut x_landmarks);
    x_landmarks.scale_columns_inplace();

    let (u, _sigma, _v) = x_landmarks.rsvd(num_components)?;
    // U is N x k basis for individual PC space

    info!("Computed rSVD basis: {} x {}", u.nrows(), u.ncols());

    // Step 2: Project all SNPs into embedding space: v_j = U' x_j
    // Compute V = U' X -> k x M, then transpose to M x k
    let embeddings = if genotypes.iter().any(|v| v.is_nan()) {
        // in column chunks, each missing call filled by its variant's mean
        const CHUNK: usize = 1024;
        let mut e = DMatrix::<f32>::zeros(m, u.ncols());
        for start in (0..m).step_by(CHUNK) {
            let len = CHUNK.min(m - start);
            let mut x = genotypes.columns(start, len).clone_owned();
            fill_missing_with_means(&mut x);
            e.rows_mut(start, len)
                .copy_from(&(u.transpose() * x).transpose());
        }
        e
    } else {
        (u.transpose() * genotypes).transpose() // M x k
    };

    // Step 3: Compute consecutive distances
    let mut distances = vec![0.0f32; m.saturating_sub(1)];
    for j in 0..m.saturating_sub(1) {
        // Also cut at chromosome boundaries (infinite distance)
        if !chr_eq(&chromosomes[j], &chromosomes[j + 1]) {
            distances[j] = f32::INFINITY;
        } else {
            let diff = embeddings.row(j + 1) - embeddings.row(j);
            distances[j] = diff.dot(&diff);
        }
    }

    if distances.is_empty() {
        // Single SNP
        return Ok(vec![LdBlock {
            block_idx: 0,
            snp_start: 0,
            snp_end: 1,
            chr: chromosomes[0].clone(),
            bp_start: positions[0],
            bp_end: positions[0],
        }]);
    }

    // Step 4: Smooth distances with moving average
    let window = 5.min(distances.len());
    let smoothed = smooth_moving_average(&distances, window);

    // Step 5: Find peaks above threshold
    let finite_vals: Vec<f32> = smoothed.iter().copied().filter(|x| x.is_finite()).collect();
    let mean_d = finite_vals.iter().sum::<f32>() / finite_vals.len().max(1) as f32;
    let var_d = finite_vals
        .iter()
        .map(|x| (x - mean_d).powi(2))
        .sum::<f32>()
        / finite_vals.len().max(1) as f32;
    let std_d = var_d.sqrt();
    let threshold = mean_d + 2.0 * std_d;

    // Find candidate cut points (peaks above threshold or chromosome boundaries)
    let mut cut_points: Vec<usize> = Vec::new();
    for j in 0..smoothed.len() {
        if smoothed[j] > threshold || !smoothed[j].is_finite() {
            // Check if local peak (or chromosome boundary)
            if !smoothed[j].is_finite() {
                cut_points.push(j + 1); // cut after position j
            } else {
                let is_peak = (j == 0 || smoothed[j] >= smoothed[j - 1])
                    && (j == smoothed.len() - 1 || smoothed[j] >= smoothed[j + 1]);
                if is_peak {
                    cut_points.push(j + 1);
                }
            }
        }
    }

    // Step 6: Enforce min/max block size constraints
    let blocks = build_blocks_from_cuts(
        &cut_points,
        m,
        positions,
        chromosomes,
        min_block_snps,
        max_block_snps,
    );

    info!("Estimated {} LD blocks", blocks.len());
    Ok(blocks)
}

/// Load LD blocks from a BED file (chr, start, end): a block holds the
/// variants at positions `start + 1..=end`, BED counting from 0 and leaving
/// the end out. Warns of variants in no block.
pub fn read_ld_blocks(
    path: &str,
    snp_positions: &[u64],
    snp_chromosomes: &[Box<str>],
) -> Result<Vec<LdBlock>> {
    use crate::io::text::read_lines_of_words_delim;

    let mut regions: Vec<(Box<str>, u64, u64)> = Vec::new();
    for fields in read_lines_of_words_delim(path, &['\t'], -1)?.lines {
        if fields.iter().all(|f| f.is_empty()) {
            continue;
        }
        let line = fields.join("\t");
        anyhow::ensure!(
            fields.len() >= 3,
            "{path}: an LD block line needs 3 columns (chr, start, end): {line}"
        );
        let coordinate = |f: &str| {
            (f.parse::<u64>()).with_context(|| format!("{path}: bad coordinate in line: {line}"))
        };
        let (start, end) = (coordinate(&fields[1])?, coordinate(&fields[2])?);
        regions.push((fields[0].clone(), start.saturating_add(1), end));
    }

    info!("Loaded {} LD block regions from {}", regions.len(), path);

    // Assign SNPs to blocks
    let mut blocks = Vec::new();
    let m = snp_positions.len();

    for (region_idx, (chr, bp_start, bp_end)) in regions.iter().enumerate() {
        let mut snp_start = None;
        let mut snp_end = None;

        for j in 0..m {
            if chr_eq(snp_chromosomes[j].as_ref(), chr.as_ref())
                && (*bp_start..=*bp_end).contains(&snp_positions[j])
            {
                if snp_start.is_none() {
                    snp_start = Some(j);
                }
                snp_end = Some(j + 1);
            }
        }

        if let (Some(start), Some(end)) = (snp_start, snp_end) {
            blocks.push(LdBlock {
                block_idx: region_idx,
                snp_start: start,
                snp_end: end,
                chr: chr.clone(),
                bp_start: *bp_start,
                bp_end: *bp_end,
            });
        }
    }

    // Re-index block_idx sequentially
    for (i, block) in blocks.iter_mut().enumerate() {
        block.block_idx = i;
    }

    info!("Assigned SNPs to {} non-empty LD blocks", blocks.len());
    let mut in_block = vec![false; m];
    for b in &blocks {
        in_block[b.snp_start..b.snp_end].fill(true);
    }
    let outside = in_block.iter().filter(|&&b| !b).count();
    if outside > 0 {
        warn!("{outside} of {m} variants are in no LD block of {path}: left out");
    }
    Ok(blocks)
}

/// Create uniform-size blocks (fallback when no estimation needed).
pub fn compute_uniform_ld_blocks(
    num_snps: usize,
    block_size: usize,
    positions: &[u64],
    chromosomes: &[Box<str>],
) -> Vec<LdBlock> {
    let mut blocks = Vec::new();
    let mut start = 0;

    while start < num_snps {
        let mut end = (start + block_size).min(num_snps);

        // Don't split across chromosomes
        if end < num_snps && end > start + 1 && !chr_eq(&chromosomes[end - 1], &chromosomes[end]) {
            // end is already at a chromosome boundary, keep it
        }
        // Also break at chromosome boundaries within the block
        for j in (start + 1)..end {
            if !chr_eq(&chromosomes[j], &chromosomes[start]) {
                end = j;
                break;
            }
        }

        blocks.push(LdBlock {
            block_idx: blocks.len(),
            snp_start: start,
            snp_end: end,
            chr: chromosomes[start].clone(),
            bp_start: positions[start],
            bp_end: positions[end - 1],
        });

        start = end;
    }

    blocks
}

fn smooth_moving_average(values: &[f32], window: usize) -> Vec<f32> {
    let n = values.len();
    let half = window / 2;
    let mut smoothed = vec![0.0f32; n];

    for i in 0..n {
        if !values[i].is_finite() {
            smoothed[i] = f32::INFINITY;
            continue;
        }
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        let mut sum = 0.0f32;
        let mut count = 0;
        for val in &values[lo..hi] {
            if val.is_finite() {
                sum += val;
                count += 1;
            }
        }
        smoothed[i] = if count > 0 { sum / count as f32 } else { 0.0 };
    }

    smoothed
}

fn build_blocks_from_cuts(
    cut_points: &[usize],
    num_snps: usize,
    positions: &[u64],
    chromosomes: &[Box<str>],
    min_block_snps: Option<usize>,
    max_block_snps: Option<usize>,
) -> Vec<LdBlock> {
    let mut boundaries: Vec<usize> = Vec::new();
    boundaries.push(0);
    for &cp in cut_points {
        if cp > 0 && cp < num_snps {
            boundaries.push(cp);
        }
    }
    boundaries.push(num_snps);
    boundaries.sort_unstable();
    boundaries.dedup();

    // Split blocks that exceed max size (boundaries are already sorted,
    // and sub-boundaries are inserted in order, so no re-sort needed)
    let refined = if let Some(max_snps) = max_block_snps {
        let mut r: Vec<usize> = vec![0];
        for w in boundaries.windows(2) {
            let (start, end) = (w[0], w[1]);
            let size = end - start;
            if size > max_snps {
                let num_sub = size.div_ceil(max_snps);
                let sub_size = size / num_sub;
                for i in 1..num_sub {
                    r.push(start + i * sub_size);
                }
            }
            r.push(end);
        }
        r
    } else {
        boundaries
    };

    // Merge blocks that are below min size
    let merged = if let Some(min_snps) = min_block_snps {
        let mut m: Vec<usize> = vec![refined[0]];
        for i in 1..refined.len() {
            let prev = *m.last().unwrap();
            let cur = refined[i];
            if cur - prev < min_snps && i < refined.len() - 1 {
                continue;
            }
            m.push(cur);
        }
        m
    } else {
        refined
    };

    // Build LdBlock structs
    let mut blocks = Vec::new();
    for w in merged.windows(2) {
        let (start, end) = (w[0], w[1]);
        if start >= end {
            continue;
        }
        blocks.push(LdBlock {
            block_idx: blocks.len(),
            snp_start: start,
            snp_end: end,
            chr: chromosomes[start].clone(),
            bp_start: positions[start],
            bp_end: positions[end - 1],
        });
    }

    blocks
}

/// Traits assigned to LD blocks by [`assign_traits`].
#[derive(Debug, Clone, Default)]
pub struct TraitAssignment {
    /// Trait indices of each block, in the order of `blocks`.
    pub per_block: Vec<Vec<usize>>,
    /// Traits left out, with the reason.
    pub skipped: Vec<(usize, String)>,
}

/// Assign each trait to the LD block holding its gene's TSS.
///
/// A trait is matched to its gene by name ([`match_genes`]). The TSS goes to the block of the nearest variant on
/// its chromosome (`chromosomes` and `positions` of every variant, which the
/// blocks' `snp_start..snp_end` index), so a TSS in a gap between blocks still
/// lands in one. A trait is skipped when no gene matches, the gene's
/// chromosome has no variant, its TSS lies outside the genotyped span, or the
/// nearest variant is in none of `blocks`. Without `genes`, every trait goes
/// to every block.
pub fn assign_traits(
    blocks: &[LdBlock],
    chromosomes: &[Box<str>],
    positions: &[u64],
    trait_names: &[Box<str>],
    genes: Option<&[Gene]>,
) -> TraitAssignment {
    let Some(genes) = genes else {
        return TraitAssignment {
            per_block: vec![(0..trait_names.len()).collect(); blocks.len()],
            skipped: Vec::new(),
        };
    };
    // variants of each chromosome, sorted by position: (position, variant)
    let mut by_chr: HashMap<&str, Vec<(u64, usize)>> = HashMap::default();
    for (j, (chr, &pos)) in chromosomes.iter().zip(positions).enumerate() {
        by_chr.entry(canonical_chr(chr)).or_default().push((pos, j));
    }
    for v in by_chr.values_mut() {
        v.sort_unstable();
    }

    let mut out = TraitAssignment {
        per_block: vec![Vec::new(); blocks.len()],
        skipped: Vec::new(),
    };
    for (t, (name, gene)) in trait_names
        .iter()
        .zip(match_genes(trait_names, genes))
        .enumerate()
    {
        let Some(gene) = gene else {
            out.skipped.push((t, format!("no gene record for {name}")));
            continue;
        };
        let Some(vars) = by_chr.get(canonical_chr(&gene.chromosome)) else {
            out.skipped
                .push((t, format!("no variant on chromosome {}", gene.chromosome)));
            continue;
        };
        let (first, last) = (vars[0].0, vars[vars.len() - 1].0);
        if gene.tss < first || gene.tss > last {
            out.skipped.push((
                t,
                format!(
                    "TSS {}:{} outside the genotyped span",
                    gene.chromosome, gene.tss
                ),
            ));
            continue;
        }
        // nearest variant: the one at or after the TSS, or the one before it
        let i = vars.partition_point(|&(pos, _)| pos < gene.tss);
        let nearest =
            if i > 0 && (i == vars.len() || gene.tss - vars[i - 1].0 <= vars[i].0 - gene.tss) {
                vars[i - 1].1
            } else {
                vars[i].1
            };
        match blocks
            .iter()
            .position(|b| (b.snp_start..b.snp_end).contains(&nearest))
        {
            Some(b) => out.per_block[b].push(t),
            None => out.skipped.push((
                t,
                format!("TSS {}:{} in no selected block", gene.chromosome, gene.tss),
            )),
        }
    }
    out
}

/// LD blocks: an external BED file, or estimation settings.
#[derive(Debug, Clone)]
pub struct LdBlockInputParams {
    /// External LD block file (BED: chr, start, end); estimated when `None`.
    pub file: Option<Box<str>>,
    /// Settings for estimating blocks from genotypes.
    pub estimate: LdBlockParams,
}

/// LD blocks for `geno`: read from `args.file`, else estimated from the
/// genotypes (a single block when there are too few variants to split). An
/// error if no block holds a variant.
pub fn select_ld_blocks(geno: &GenotypeMatrix, args: &LdBlockInputParams) -> Result<Vec<LdBlock>> {
    let m = geno.num_snps();
    anyhow::ensure!(m > 0, "no variant to put in LD blocks");
    let min_block_snps = args.estimate.min_block_snps.unwrap_or(0);
    let blocks = if let Some(ref block_file) = args.file {
        info!("Loading LD blocks from {}", block_file);
        let blocks = read_ld_blocks(block_file, &geno.positions, &geno.chromosomes)?;
        anyhow::ensure!(
            !blocks.is_empty(),
            "no LD block of {block_file} holds any of the {m} variants: are they of the same \
             chromosome and genome assembly?"
        );
        blocks
    } else if m > min_block_snps * 2 {
        info!("Estimating LD blocks via Nystrom + rSVD");
        estimate_ld_blocks(
            &geno.genotypes,
            &geno.positions,
            &geno.chromosomes,
            &args.estimate,
        )?
    } else {
        info!("Too few SNPs for block estimation, using single block");
        compute_uniform_ld_blocks(m, m, &geno.positions, &geno.chromosomes)
    };
    Ok(blocks)
}

/// Standardized genotypes of one LD block, shape (n, block variants).
pub fn block_genotypes(geno: &GenotypeMatrix, block: &LdBlock) -> DMatrix<f32> {
    let mut x_block = geno
        .genotypes
        .columns(block.snp_start, block.num_snps())
        .clone_owned();
    if x_block.iter().any(|v| v.is_nan()) {
        // missing calls (genotypes read without imputation): each column
        // standardized on its observed rows, a missing call at the mean (0)
        center_scale_observed(&mut x_block);
    } else {
        x_block.scale_columns_inplace();
    }
    x_block
}

/// Test block `c` on chromosome 1: `m` variants from variant `start`, at
/// positions equal to their indices.
#[cfg(test)]
pub(crate) fn test_block(c: usize, start: usize, m: usize) -> LdBlock {
    LdBlock {
        block_idx: c,
        snp_start: start,
        snp_end: start + m,
        chr: "1".into(),
        bp_start: start as u64,
        bp_end: (start + m) as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genomics::annotations::GeneId;
    use crate::genomics::coordinates::Strand;
    use crate::io::genotype::test_genotypes;
    use crate::linalg::masked::{Masked, MaskedMatOps};
    use crate::linalg::traits::SampleOps;

    #[test]
    fn traits_go_to_the_block_of_their_tss() {
        let positions = vec![100, 200, 300, 1000, 1100, 1200];
        let block = |i: usize, s: usize, e: usize| LdBlock {
            block_idx: i,
            snp_start: s,
            snp_end: e,
            chr: "1".into(),
            bp_start: positions[s],
            bp_end: positions[e - 1],
        };
        let blocks = vec![block(0, 0, 3), block(1, 3, 6)];
        let chromosomes: Vec<Box<str>> = vec!["1".into(); 6];
        let gene = |id: &str, name: &str, chr: &str, tss: u64| Gene {
            gene_id: GeneId::Ensembl(id.into()),
            gene_name: Some(name.into()),
            chromosome: chr.into(),
            tss,
            strand: Strand::Forward,
        };
        let genes = vec![
            gene("ENSG01.3", "A", "chr1", 250), // in block 0
            gene("ENSG02", "B", "chr1", 1150),  // in block 1
            gene("ENSG03", "C", "chr1", 600),   // gap: nearest variant is in block 0
            gene("ENSG04", "D", "chr2", 150),   // no variant on chr2
            gene("ENSG05", "E", "chr1", 5000),  // outside the genotyped region
        ];
        let names: Vec<Box<str>> = ["ENSG01", "B", "ENSG03.1", "D", "ENSG05", "F"]
            .iter()
            .map(|&s| s.into())
            .collect();
        let got = assign_traits(
            &blocks,
            &chromosomes,
            &positions,
            &names,
            Some(genes.as_slice()),
        );
        assert_eq!(got.per_block, vec![vec![0, 2], vec![1]]);
        let skipped: Vec<usize> = got.skipped.iter().map(|(t, _)| *t).collect();
        assert_eq!(skipped, vec![3, 4, 5]);
        assert!(got.skipped[2].1.contains("no gene"), "{:?}", got.skipped);

        let all = assign_traits(&blocks, &chromosomes, &positions, &names, None);
        assert_eq!(all.per_block, vec![vec![0, 1, 2, 3, 4, 5]; 2]);
        assert!(all.skipped.is_empty());
    }

    #[test]
    fn estimation_rejects_empty_settings() {
        let g = DMatrix::<f32>::from_fn(20, 30, |i, j| ((i * 7 + j * 3) % 3) as f32);
        let positions: Vec<u64> = (0..30).map(|j| 100 * (j as u64 + 1)).collect();
        let chromosomes: Vec<Box<str>> = vec!["1".into(); 30];
        let params = LdBlockParams {
            num_landmarks: 10,
            num_components: 3,
            min_block_snps: None,
            max_block_snps: None,
            seed: 1,
        };
        assert!(estimate_ld_blocks(&g, &positions, &chromosomes, &params).is_ok());
        for bad in [
            LdBlockParams {
                num_landmarks: 0,
                ..params.clone()
            },
            LdBlockParams {
                num_components: 0,
                ..params.clone()
            },
            LdBlockParams {
                max_block_snps: Some(0),
                ..params.clone()
            },
        ] {
            assert!(estimate_ld_blocks(&g, &positions, &chromosomes, &bad).is_err());
        }
    }

    #[test]
    fn test_compute_uniform_ld_blocks() {
        let positions: Vec<u64> = (0..100).map(|i| i * 1000).collect();
        let chromosomes: Vec<Box<str>> = vec![Box::from("chr1"); 100];
        let blocks = compute_uniform_ld_blocks(100, 25, &positions, &chromosomes);

        assert_eq!(blocks.len(), 4);
        assert_eq!(blocks[0].snp_start, 0);
        assert_eq!(blocks[0].snp_end, 25);
        assert_eq!(blocks[3].snp_start, 75);
        assert_eq!(blocks[3].snp_end, 100);
    }

    #[test]
    fn test_uniform_blocks_chromosome_boundary() {
        let positions: Vec<u64> = (0..100).map(|i| i * 1000).collect();
        let mut chromosomes: Vec<Box<str>> = vec![Box::from("chr1"); 60];
        chromosomes.extend(vec![Box::from("chr2"); 40]);

        let blocks = compute_uniform_ld_blocks(100, 50, &positions, &chromosomes);

        // Should not span chromosomes
        for block in &blocks {
            let chr_start = &chromosomes[block.snp_start];
            let chr_end = &chromosomes[block.snp_end - 1];
            assert_eq!(
                chr_start, chr_end,
                "Block {} spans chromosomes",
                block.block_idx
            );
        }
    }

    #[test]
    fn test_smooth_moving_average() {
        let values = vec![1.0, 2.0, 10.0, 2.0, 1.0];
        let smoothed = smooth_moving_average(&values, 3);
        // Middle value (10.0) should be dampened
        assert!(smoothed[2] < 10.0);
        assert!(smoothed[2] > 2.0);
    }

    #[test]
    fn missing_calls_estimate_as_their_mean_fill() {
        // blocks from genotypes with missing calls equal those from the same
        // genotypes with each missing call filled by its variant's mean
        let (n, m) = (120, 240);
        let mut g =
            DMatrix::<f32>::from_fn(n, m, |i, j| ((i * 13 + j * 7 + (j / 40) * i) % 3) as f32);
        for (i, j) in [(3, 0), (50, 17), (51, 17), (99, 200), (7, 239)] {
            g[(i, j)] = f32::NAN;
        }
        let masked = Masked::<DMatrix<f32>>::from_nan(&g).unwrap();
        let filled = masked
            .fill_columns(&masked.column_means().unwrap())
            .unwrap();
        let positions: Vec<u64> = (0..m as u64).map(|i| i * 1000).collect();
        let chromosomes: Vec<Box<str>> = vec![Box::from("chr1"); m];
        let params = LdBlockParams {
            num_landmarks: 60,
            num_components: 8,
            min_block_snps: Some(20),
            max_block_snps: Some(100),
            seed: 7,
        };
        let with_nan = estimate_ld_blocks(&g, &positions, &chromosomes, &params).unwrap();
        let with_fill = estimate_ld_blocks(&filled, &positions, &chromosomes, &params).unwrap();
        let ends = |b: &[LdBlock]| b.iter().map(|b| b.snp_end).collect::<Vec<_>>();
        assert_eq!(ends(&with_nan), ends(&with_fill));
    }

    #[test]
    fn test_estimate_ld_blocks_synthetic() {
        let n = 100;
        let m = 200;
        let genotypes = DMatrix::<f32>::rnorm(n, m);
        let positions: Vec<u64> = (0..m as u64).map(|i| i * 1000).collect();
        let chromosomes: Vec<Box<str>> = vec![Box::from("chr1"); m];

        let blocks = estimate_ld_blocks(
            &genotypes,
            &positions,
            &chromosomes,
            &LdBlockParams {
                num_landmarks: 50,
                num_components: 10,
                min_block_snps: Some(20),
                max_block_snps: Some(100),
                seed: 42,
            },
        )
        .unwrap();

        // Should produce at least one block covering all SNPs
        assert!(!blocks.is_empty());
        assert_eq!(blocks[0].snp_start, 0);
        assert_eq!(blocks.last().unwrap().snp_end, m);

        // Blocks should be contiguous
        for w in blocks.windows(2) {
            assert_eq!(w[0].snp_end, w[1].snp_start);
        }
    }

    #[test]
    fn a_block_with_missing_calls_is_standardized_on_observed_rows() {
        let mut g = DMatrix::<f32>::from_fn(9, 3, |i, j| ((i + 2 * j) % 3) as f32);
        let complete = block_genotypes(&test_genotypes(g.clone()), &test_block(0, 0, 3));
        assert_eq!(complete, g.scale_columns());
        g[(4, 1)] = f32::NAN;
        g[(7, 1)] = f32::NAN;
        let x = block_genotypes(&test_genotypes(g.clone()), &test_block(0, 0, 3));
        // column 1: centred and scaled on its 7 observed calls, 0 where missing
        let obs: Vec<f32> = (0..9)
            .filter(|&i| i != 4 && i != 7)
            .map(|i| g[(i, 1)])
            .collect();
        let mu = obs.iter().sum::<f32>() / 7.0;
        let sd = (obs.iter().map(|v| (v - mu).powi(2)).sum::<f32>() / 7.0).sqrt();
        for i in 0..9 {
            let want = if i == 4 || i == 7 {
                0.0
            } else {
                (g[(i, 1)] - mu) / sd
            };
            assert!((x[(i, 1)] - want).abs() < 1e-6, "row {i}");
        }
        assert!((x.column(0) - complete.column(0)).amax() < 1e-6);
    }
}
