//! Cached LD eigen bases: each LD block's [`RssEigenBasis`] (`D` and `V` of
//! its standardized reference genotypes), computed once by `fqtl ld-svd` and
//! read by `fit-susie-rss --ld-svd` instead of repeating the randomized SVD.
//!
//! One safetensors file holds every block: tensors `b{block}.d` (K) and
//! `b{block}.vt` (K × p: V stored column by column) in f32. Its metadata names
//! the reference individuals (a key of their ids, in order), the rank, and per
//! block its place and a key of its variants (chromosome, position, id and
//! alleles, in order), so a basis is only used for the very variants and
//! individuals it was computed on. A fit maps the file and decodes only the
//! blocks it fits.

use super::ld_block::block_genotypes;
use super::ld_block::LdBlock;
use super::rss::RssEigenBasis;
use crate::io::genotype::GenotypeMatrix;
use crate::io::parquet::Staged;
use crate::io::results::compute_fnv_key;
use crate::progress::Progress;
use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use rustc_hash::FxHashMap as HashMap;
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use serde::{Deserialize, Serialize};
use std::iter::once;

/// The file name after the output prefix.
pub const LD_SVD_FILE: &str = "ld_svd.safetensors";

/// The metadata entry holding [`LdSvdInfo`].
const METADATA_KEY: &str = "fqtl_ld_svd";

/// What the file's metadata says of one block. The place (chromosome and
/// base pairs) is for people reading the file; a fit goes by `key`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LdSvdBlockInfo {
    pub block: usize,
    pub chromosome: Box<str>,
    pub bp_start: u64,
    pub bp_end: u64,
    pub num_snps: usize,
    /// `compute_variant_key` of the block's variants.
    pub key: String,
}

/// The file's metadata: the reference individuals, the rank, and the blocks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LdSvdInfo {
    pub num_individuals: usize,
    /// `compute_individual_key` of the reference individuals.
    pub individuals_key: String,
    /// The rank of the SVDs: [`effective_rank`].
    pub rank: usize,
    pub blocks: Vec<LdSvdBlockInfo>,
}

/// The rank of a randomized SVD at `max_rank` of `n` individuals: at most n.
pub fn effective_rank(max_rank: usize, n: usize) -> usize {
    max_rank.min(n)
}

/// A mapped `ld-svd` file: its metadata, read; its bases, decoded on demand.
pub struct LdSvdCache {
    path: String,
    pub info: LdSvdInfo,
    mmap: Mmap,
}

/// The bytes of `fields`, each ended by a 0 byte.
fn field_bytes<'a>(
    fields: impl IntoIterator<Item = &'a str> + 'a,
) -> impl Iterator<Item = u8> + 'a {
    fields.into_iter().flat_map(|f| f.bytes().chain(once(0)))
}

/// A key naming `block`'s variants in order: chromosome, position, id and
/// alleles of each.
fn compute_variant_key(geno: &GenotypeMatrix, block: &LdBlock) -> String {
    compute_fnv_key((block.snp_start..block.snp_end).flat_map(|j| {
        field_bytes([
            &*geno.chromosomes[j],
            &*geno.snp_ids[j],
            &*geno.allele1[j],
            &*geno.allele2[j],
        ])
        .chain(geno.positions[j].to_le_bytes())
    }))
}

/// A key naming individuals `ids` in order.
fn compute_individual_key(ids: &[Box<str>]) -> String {
    compute_fnv_key(field_bytes(ids.iter().map(|id| &**id)))
}

fn tensor_name(block: usize, part: &str) -> String {
    format!("b{block}.{part}")
}

impl LdSvdCache {
    /// Check the cache against a fit's reference panel `geno` and its
    /// `max_rank`: the same individuals, in order, and the same rank.
    pub fn check(&self, geno: &GenotypeMatrix, max_rank: usize) -> Result<()> {
        ensure!(
            self.info.individuals_key == compute_individual_key(&geno.individual_ids),
            "the LD SVD was computed on other reference individuals ({}) than the fit's ({}): \
             run ld-svd with the same panel and --keep/--remove/--max-individuals",
            self.info.num_individuals,
            geno.num_individuals()
        );
        let rank = effective_rank(max_rank, geno.num_individuals());
        ensure!(
            self.info.rank == rank,
            "the LD SVD has rank {}, the fit {rank}: use the same --ld-svd-rank",
            self.info.rank
        );
        Ok(())
    }

    /// Match the cache to a fit's `blocks` of `geno`, by their variants.
    pub fn match_blocks(self, geno: &GenotypeMatrix, blocks: &[LdBlock]) -> LdSvdBlocks {
        let by_key: HashMap<&str, usize> = self
            .info
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.key.as_str(), i))
            .collect();
        let of_block = blocks
            .iter()
            .map(|b| by_key.get(compute_variant_key(geno, b).as_str()).copied())
            .collect();
        LdSvdBlocks {
            cache: self,
            of_block,
        }
    }

    fn tensors(&self) -> Result<SafeTensors<'_>> {
        SafeTensors::deserialize(&self.mmap).with_context(|| format!("reading {}", self.path))
    }

    /// Decode the basis of the file's `i`-th block.
    pub fn read_block(&self, i: usize) -> Result<RssEigenBasis> {
        let b = &self.info.blocks[i];
        let tensors = self.tensors()?;
        let values = |part: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let name = tensor_name(b.block, part);
            let t = tensors
                .tensor(&name)
                .with_context(|| format!("{}: no tensor {name}", self.path))?;
            ensure!(t.dtype() == Dtype::F32, "{}: {name} is not f32", self.path);
            let v = t
                .data()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok((t.shape().to_vec(), v))
        };
        let (_, d) = values("d")?;
        let (shape, vt) = values("vt")?;
        ensure!(
            shape == [d.len(), b.num_snps],
            "{}: block {} has V' of shape {shape:?} for {} values and {} variants",
            self.path,
            b.block,
            d.len(),
            b.num_snps
        );
        // V' row by row is V column by column
        RssEigenBasis::from_parts(
            DVector::from_vec(d),
            DMatrix::from_vec(b.num_snps, shape[0], vt),
        )
    }
}

/// A cache matched to a fit's blocks.
pub struct LdSvdBlocks {
    cache: LdSvdCache,
    /// For each of the fit's blocks, its place in the cache, if there.
    of_block: Vec<Option<usize>>,
}

impl LdSvdBlocks {
    /// How many of the fit's blocks the cache lacks.
    pub fn num_missing(&self) -> usize {
        self.of_block.iter().filter(|i| i.is_none()).count()
    }

    /// The basis of the fit's block `block_idx`, if the cache has it.
    pub fn read_block(&self, block_idx: usize) -> Result<Option<RssEigenBasis>> {
        self.of_block[block_idx]
            .map(|i| self.cache.read_block(i))
            .transpose()
    }
}

/// The bases of the blocks `selected` (indices into `blocks`) of `geno`, as
/// `fit-susie-rss` computes them ([`block_genotypes`]), in parallel, with
/// their metadata. A block whose SVD fails is left out, with a warning: a
/// fit computes (or fails) it itself.
pub fn compute_ld_svd(
    geno: &GenotypeMatrix,
    blocks: &[LdBlock],
    selected: &[usize],
    max_rank: usize,
) -> (LdSvdInfo, Vec<RssEigenBasis>) {
    let progress = Progress::new("decomposed", selected.len(), "blocks");
    let computed: Vec<(usize, RssEigenBasis)> = selected
        .par_iter()
        .filter_map(|&b| {
            let x = block_genotypes(geno, &blocks[b]);
            let basis = RssEigenBasis::from_genotypes(&x, max_rank);
            progress.tick();
            match basis {
                Ok(basis) => Some((b, basis)),
                Err(e) => {
                    log::warn!("block {b}: no LD SVD ({e:#}); left out");
                    None
                }
            }
        })
        .collect();
    let info = LdSvdInfo {
        num_individuals: geno.num_individuals(),
        individuals_key: compute_individual_key(&geno.individual_ids),
        rank: effective_rank(max_rank, geno.num_individuals()),
        blocks: computed
            .iter()
            .map(|&(b, _)| {
                let block = &blocks[b];
                LdSvdBlockInfo {
                    block: b,
                    chromosome: block.chr.clone(),
                    bp_start: block.bp_start,
                    bp_end: block.bp_end,
                    num_snps: block.num_snps(),
                    key: compute_variant_key(geno, block),
                }
            })
            .collect(),
    };
    (info, computed.into_iter().map(|(_, basis)| basis).collect())
}

/// Write `tensors` with `info` as metadata to `path`, staged: nothing is at
/// `path` until the whole file is.
fn write_tensors<'a>(
    path: &str,
    info: &LdSvdInfo,
    tensors: Vec<(String, TensorView<'a>)>,
) -> Result<()> {
    let metadata =
        std::collections::HashMap::from([(METADATA_KEY.to_owned(), serde_json::to_string(info)?)]);
    let (staged, file) = Staged::create(path)?;
    drop(file);
    safetensors::serialize_to_file(tensors, Some(metadata), std::path::Path::new(staged.tmp()))
        .with_context(|| format!("writing {path}"))?;
    staged.commit()?;
    log::info!("wrote {} LD bases to {path}", info.blocks.len());
    Ok(())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Write `bases` (one per block of `info`, in its order) to `path`.
pub fn write_ld_svd(path: &str, info: &LdSvdInfo, bases: &[RssEigenBasis]) -> Result<()> {
    ensure!(
        info.blocks.len() == bases.len(),
        "{} blocks but {} bases",
        info.blocks.len(),
        bases.len()
    );
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = info
        .blocks
        .iter()
        .zip(bases)
        .flat_map(|(b, basis)| {
            let (d, v) = (basis.singular_values(), basis.v());
            [
                (
                    tensor_name(b.block, "d"),
                    vec![d.len()],
                    f32_bytes(d.as_slice()),
                ),
                // V column by column: V' row by row
                (
                    tensor_name(b.block, "vt"),
                    vec![v.ncols(), v.nrows()],
                    f32_bytes(v.as_slice()),
                ),
            ]
        })
        .collect();
    let tensors = bytes
        .iter()
        .map(|(name, shape, data)| {
            Ok((
                name.clone(),
                TensorView::new(Dtype::F32, shape.clone(), data)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    write_tensors(path, info, tensors)
}

/// Map a file [`write_ld_svd`] wrote, reading its metadata.
pub fn read_ld_svd(path: &str) -> Result<LdSvdCache> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {path}"))?;
    // SAFETY: the file is only read; `fqtl` writes its outputs staged and
    // never in place, so a mapped file is not changed under us
    let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {path}"))?;
    let (_, metadata) =
        SafeTensors::read_metadata(&mmap).with_context(|| format!("{path}: not safetensors"))?;
    let text = metadata
        .metadata()
        .as_ref()
        .and_then(|m| m.get(METADATA_KEY))
        .with_context(|| format!("{path} is not an `fqtl ld-svd` file"))?;
    let info: LdSvdInfo = serde_json::from_str(text).with_context(|| format!("parsing {path}"))?;
    log::info!("{path}: {} LD bases", info.blocks.len());
    Ok(LdSvdCache {
        path: path.to_owned(),
        info,
        mmap,
    })
}

/// Join the files of shards of one `ld-svd` run into `output`: the union of
/// their blocks, in block order, their tensors copied as they are.
pub fn merge_ld_svd(inputs: &[String], output: &str) -> Result<()> {
    let caches = inputs
        .iter()
        .map(|p| read_ld_svd(p))
        .collect::<Result<Vec<_>>>()?;
    let first = caches.first().context("no LD SVD files to merge")?;
    for cache in &caches {
        ensure!(
            cache.info.individuals_key == first.info.individuals_key
                && cache.info.rank == first.info.rank,
            "{} is of other reference individuals or another rank than {}",
            cache.path,
            first.path
        );
    }
    let tensors = caches
        .iter()
        .map(LdSvdCache::tensors)
        .collect::<Result<Vec<_>>>()?;
    let mut blocks: Vec<(&LdSvdBlockInfo, &SafeTensors)> = caches
        .iter()
        .zip(&tensors)
        .flat_map(|(cache, t)| cache.info.blocks.iter().map(move |b| (b, t)))
        .collect();
    blocks.sort_by_key(|(b, _)| b.block);
    if let Some(w) = blocks.windows(2).find(|w| w[0].0.block == w[1].0.block) {
        anyhow::bail!("block {} is in more than one shard", w[0].0.block);
    }
    let mut views = Vec::with_capacity(2 * blocks.len());
    for (b, t) in &blocks {
        for part in ["d", "vt"] {
            let name = tensor_name(b.block, part);
            let view = t
                .tensor(&name)
                .with_context(|| format!("no tensor {name}"))?;
            views.push((name, view));
        }
    }
    let info = LdSvdInfo {
        blocks: blocks.iter().map(|(b, _)| (*b).clone()).collect(),
        ..first.info.clone()
    };
    write_tensors(output, &info, views)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geno(n: usize, p: usize) -> GenotypeMatrix {
        let mut state = 7u64;
        let genotypes = DMatrix::from_fn(n, p, |_, _| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % 3) as f32
        });
        GenotypeMatrix {
            genotypes,
            individual_ids: (0..n).map(|i| format!("i{i}").into()).collect(),
            snp_ids: (0..p).map(|j| format!("s{j}").into()).collect(),
            chromosomes: vec!["1".into(); p],
            positions: (1..=p as u64).map(|j| j * 100).collect(),
            allele1: vec!["A".into(); p],
            allele2: vec!["G".into(); p],
        }
    }

    fn blocks(p: usize, size: usize) -> Vec<LdBlock> {
        (0..p.div_ceil(size))
            .map(|b| LdBlock {
                block_idx: b,
                snp_start: b * size,
                snp_end: ((b + 1) * size).min(p),
                chr: "1".into(),
                bp_start: (b * size * 100) as u64,
                bp_end: (((b + 1) * size).min(p) * 100) as u64,
            })
            .collect()
    }

    #[test]
    fn a_written_basis_reads_back_exactly_and_by_its_variants() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir
            .path()
            .join("x.safetensors")
            .to_str()
            .unwrap()
            .to_owned();
        let (g, bl) = (geno(40, 30), blocks(30, 12));
        let (info, bases) = compute_ld_svd(&g, &bl, &[0, 1, 2], 8);
        write_ld_svd(&path, &info, &bases).unwrap();
        let cache = read_ld_svd(&path).unwrap();
        assert_eq!(cache.info, info);
        // the same individuals and rank (a rank above n is n)
        cache.check(&g, 8).unwrap();
        assert!(cache.check(&g, 9).is_err());
        let mut others = g.clone();
        others.individual_ids[0] = "someone".into();
        assert!(cache.check(&others, 8).is_err());
        let matched = read_ld_svd(&path).unwrap().match_blocks(&g, &bl);
        assert_eq!(matched.num_missing(), 0);
        for (b, basis) in bases.iter().enumerate() {
            assert_eq!(matched.read_block(b).unwrap().as_ref(), Some(basis));
            // the same as the fit computes it
            let direct = RssEigenBasis::from_genotypes(&block_genotypes(&g, &bl[b]), 8).unwrap();
            assert_eq!(&direct, basis);
        }
        // other variants, or the same ids with swapped alleles: no basis
        let shifted = LdBlock {
            snp_start: 1,
            snp_end: 13,
            ..bl[0].clone()
        };
        let mut swapped = g.clone();
        swapped.allele1[3] = "G".into();
        swapped.allele2[3] = "A".into();
        let shifted = read_ld_svd(&path).unwrap().match_blocks(&g, &[shifted]);
        let swapped = read_ld_svd(&path).unwrap().match_blocks(&swapped, &bl[..1]);
        assert!(shifted.read_block(0).unwrap().is_none());
        assert!(swapped.read_block(0).unwrap().is_none());
        let (info, _) = compute_ld_svd(&geno(6, 30), &bl, &[0], 100);
        assert_eq!(info.rank, 6);
    }

    #[test]
    fn shards_merge_into_the_whole() {
        let dir = tempfile::tempdir().unwrap();
        let p = |f: &str| dir.path().join(f).to_str().unwrap().to_owned();
        let (g, bl) = (geno(40, 30), blocks(30, 12));
        let write = |path: &str, selected: &[usize]| {
            let (info, bases) = compute_ld_svd(&g, &bl, selected, 8);
            write_ld_svd(path, &info, &bases).unwrap();
        };
        write(&p("whole"), &[0, 1, 2]);
        write(&p("s2"), &[2]);
        write(&p("s1"), &[0, 1]);
        merge_ld_svd(&[p("s2"), p("s1")], &p("merged")).unwrap();
        assert_eq!(
            std::fs::read(p("whole")).unwrap(),
            std::fs::read(p("merged")).unwrap()
        );
        assert!(merge_ld_svd(&[p("s1"), p("s1")], &p("twice")).is_err());
    }
}
