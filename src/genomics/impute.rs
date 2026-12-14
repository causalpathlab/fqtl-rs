//! Missing genotype calls filled from linkage disequilibrium: within an LD
//! block, each variant with missing calls is regressed (ridge) on its most
//! correlated neighbours over the individuals where it is called, and a
//! missing call becomes the predicted dosage's nearest genotype when the
//! prediction is that close to one; otherwise it stays missing.
//!
//! Only informed calls are made: the regression must explain at least
//! `min_r2` of the variant's variance, and the individual must be called at
//! neighbours carrying at least half of the regression's weight. Else the
//! prediction is (mostly) the variant's mean, which says nothing of the call.
//!
//! Correlations are over the individuals called at both variants; a
//! neighbour's own missing calls count as its mean in the regression.

use crate::linalg::masked::{Masked, MaskedMatOps};
use crate::progress::Progress;
use anyhow::Result;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

/// Individuals called at both variants needed to count them neighbours.
const MIN_OVERLAP: f32 = 10.0;

/// Variants with missing calls whose correlations are computed at once.
const CHUNK: usize = 256;

/// The share of the regression's weight (Σ|β|) an individual must be called
/// at for its call to be made.
const MIN_CALLED_WEIGHT: f64 = 0.5;

/// Settings of [`impute_ld`].
#[derive(Debug, Clone, Copy)]
pub struct LdImputeParams {
    /// Neighbours each variant is predicted from: its most correlated in the
    /// block.
    pub num_neighbours: usize,
    /// Ridge on the neighbours' standardized coefficients, per called
    /// individual: `(Z'Z + ridge · n I) β = Z'y`; above 0.
    pub ridge: f64,
    /// A prediction within this of 0, 1 or 2 becomes that call.
    pub max_distance: f64,
    /// The variance of a variant's calls its regression must explain for any
    /// of its missing calls to be made.
    pub min_r2: f64,
}

impl Default for LdImputeParams {
    fn default() -> Self {
        Self {
            num_neighbours: 20,
            ridge: 0.1,
            max_distance: 0.25,
            min_r2: 0.5,
        }
    }
}

/// A filled call: (individual, variant, genotype).
pub type Call = (usize, usize, f32);

/// The calls [`impute_ld`] fills in `x` (individuals × variants of one LD
/// block, NaN = missing), without changing `x`.
pub fn impute_ld(x: &DMatrix<f32>, params: &LdImputeParams) -> Result<Vec<Call>> {
    let missing: Vec<usize> = (0..x.ncols())
        .filter(|&j| x.column(j).iter().any(|v| v.is_nan()))
        .collect();
    if missing.is_empty() {
        return Ok(Vec::new());
    }
    let (means, z) = {
        let masked = Masked::<DMatrix<f32>>::from_nan(x)?;
        (masked.column_means()?, masked.center_scale_columns()?)
    };
    let z2 = z.values.map(|v| v * v);
    // chunks in parallel: each one's products run on one core
    let chunks: Vec<&[usize]> = missing.chunks(CHUNK).collect();
    let calls = chunks
        .par_iter()
        .map(|chunk| {
            // correlations of the chunk's variants with every variant, over
            // the individuals called at both: Σ z_j z_k / √(Σ z_j² Σ z_k²) there
            let mask_c = z.mask.select_columns(chunk.iter());
            let sums = z.values.select_columns(chunk.iter()).tr_mul(&z.values);
            let counts = mask_c.tr_mul(&z.mask);
            let ss_chunk = z2.select_columns(chunk.iter()).tr_mul(&z.mask);
            let ss_other = mask_c.tr_mul(&z2);
            chunk
                .iter()
                .enumerate()
                .flat_map(|(r, &j)| {
                    let corr: Vec<(usize, f64)> = (0..x.ncols())
                        .filter(|&k| k != j && counts[(r, k)] >= MIN_OVERLAP)
                        .filter_map(|k| {
                            let denom = (ss_chunk[(r, k)] * ss_other[(r, k)]).sqrt();
                            let c = f64::from((sums[(r, k)] / denom).abs());
                            (c.is_finite() && c > 0.0).then_some((k, c))
                        })
                        .collect();
                    let neighbours = top_neighbours(corr, params.num_neighbours);
                    predict_variant(x, &z, f64::from(means[j]), j, &neighbours, params)
                })
                .collect::<Vec<_>>()
        })
        .flatten()
        .collect();
    Ok(calls)
}

/// Missing calls in the blocks [`impute_ld_blocks`] imputed, and how many
/// it filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImputeCounts {
    pub missing: usize,
    pub filled: usize,
}

/// Fill the missing calls of each block (a range of columns of `x`) by
/// [`impute_ld`], one block at a time.
pub fn impute_ld_blocks(
    x: &mut DMatrix<f32>,
    blocks: &[std::ops::Range<usize>],
    params: &LdImputeParams,
) -> Result<ImputeCounts> {
    let mut counts = ImputeCounts {
        missing: 0,
        filled: 0,
    };
    let progress = Progress::new("imputed", blocks.len(), "blocks");
    for cols in blocks {
        let block = x.columns(cols.start, cols.len()).clone_owned();
        counts.missing += block.iter().filter(|v| v.is_nan()).count();
        for (i, j, c) in impute_ld(&block, params)? {
            x[(i, cols.start + j)] = c;
            counts.filled += 1;
        }
        progress.tick();
    }
    Ok(counts)
}

/// The `k` variants of highest correlation, in order of index.
fn top_neighbours(mut corr: Vec<(usize, f64)>, k: usize) -> Vec<usize> {
    corr.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut top: Vec<usize> = corr.into_iter().take(k).map(|(k, _)| k).collect();
    top.sort_unstable();
    top
}

/// Fill variant `j`'s missing calls from a ridge regression of its calls on
/// the standardized `neighbours` (a missing value at 0, the mean), if the
/// regression explains at least `min_r2` of its calls' variance and the
/// individual is called at enough of the neighbours' weight.
fn predict_variant(
    x: &DMatrix<f32>,
    z: &Masked<DMatrix<f32>>,
    mean: f64,
    j: usize,
    neighbours: &[usize],
    params: &LdImputeParams,
) -> Vec<Call> {
    let k = neighbours.len();
    let (called, uncalled): (Vec<usize>, Vec<usize>) =
        (0..x.nrows()).partition(|&i| z.mask[(i, j)] > 0.0);
    if k == 0 || called.is_empty() {
        return Vec::new();
    }
    let design = |rows: &[usize]| {
        DMatrix::from_fn(rows.len(), k, |a, b| {
            f64::from(z.values[(rows[a], neighbours[b])])
        })
    };
    let zo = design(&called);
    let y = DVector::from_iterator(
        called.len(),
        called.iter().map(|&i| f64::from(x[(i, j)]) - mean),
    );
    let mut a = zo.tr_mul(&zo);
    for d in 0..k {
        a[(d, d)] += params.ridge * called.len() as f64;
    }
    let Some(chol) = a.cholesky() else {
        log::debug!("variant {j}: singular ridge system; its calls stay missing");
        return Vec::new();
    };
    let beta = chol.solve(&zo.tr_mul(&y));
    let r2 = 1.0 - (&y - &zo * &beta).norm_squared() / y.norm_squared();
    // a NaN R² (no variance in the calls) is not enough either
    if r2.is_nan() || r2 < params.min_r2 {
        return Vec::new();
    }
    let weight: f64 = beta.iter().map(|b| b.abs()).sum();
    let predicted = design(&uncalled) * &beta;
    uncalled
        .iter()
        .zip(predicted.iter())
        .filter_map(|(&i, &p)| {
            let called_weight: f64 = neighbours
                .iter()
                .zip(beta.iter())
                .filter(|&(&n, _)| z.mask[(i, n)] > 0.0)
                .map(|(_, b)| b.abs())
                .sum();
            let dosage = mean + p;
            let call = dosage.round();
            (called_weight >= MIN_CALLED_WEIGHT * weight
                && (0.0..=2.0).contains(&call)
                && (dosage - call).abs() <= params.max_distance)
                .then_some((i, j, call as f32))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    /// Genotypes in strong LD: two haplotypes per individual, each copied
    /// from one of a few founder haplotypes.
    fn genotypes(n: usize, p: usize, rng: &mut StdRng) -> DMatrix<f32> {
        let founders: Vec<Vec<u8>> = (0..6)
            .map(|_| (0..p).map(|_| u8::from(rng.random_bool(0.4))).collect())
            .collect();
        let mut x = DMatrix::zeros(n, p);
        for i in 0..n {
            for _ in 0..2 {
                let f = &founders[rng.random_range(0..founders.len())];
                for j in 0..p {
                    x[(i, j)] += f32::from(f[j]);
                }
            }
        }
        x
    }

    #[test]
    fn ld_fills_hidden_calls_better_than_the_mean_and_leaves_the_rest() {
        let mut rng = StdRng::seed_from_u64(3);
        let truth = genotypes(400, 30, &mut rng);
        let mut x = truth.clone();
        let mut hidden = Vec::new();
        for i in 0..400 {
            for j in 0..30 {
                if rng.random_bool(0.05) {
                    x[(i, j)] = f32::NAN;
                    hidden.push((i, j));
                }
            }
        }
        let calls = impute_ld(&x, &LdImputeParams::default()).unwrap();
        // only missing entries are filled, each once, with a genotype
        let mut filled = std::collections::HashSet::new();
        for &(i, j, c) in &calls {
            assert!(x[(i, j)].is_nan());
            assert!([0.0, 1.0, 2.0].contains(&c));
            assert!(filled.insert((i, j)));
        }
        let right = calls
            .iter()
            .filter(|&&(i, j, c)| truth[(i, j)] == c)
            .count();
        let concordance = right as f64 / calls.len() as f64;
        // the mean, rounded: the call a fit without LD would make
        let mean_right = hidden
            .iter()
            .filter(|&&(i, j)| {
                let col = x.column(j);
                let obs: Vec<f32> = col.iter().copied().filter(|v| !v.is_nan()).collect();
                let mean = obs.iter().sum::<f32>() / obs.len() as f32;
                truth[(i, j)] == mean.round()
            })
            .count() as f64
            / hidden.len() as f64;
        assert!(
            calls.len() > hidden.len() / 2,
            "{} of {}",
            calls.len(),
            hidden.len()
        );
        assert!(concordance > 0.95, "LD concordance {concordance}");
        assert!(
            concordance > mean_right + 0.2,
            "{concordance} vs mean {mean_right}"
        );
    }

    #[test]
    fn a_call_ld_does_not_inform_stays_missing() {
        let mut rng = StdRng::seed_from_u64(5);
        let ld = genotypes(400, 20, &mut rng);
        // a rare variant in no LD with the rest: its mean is near 0, but its
        // neighbours say nothing of its carriers
        let rare = DMatrix::from_fn(400, 1, |_, _| {
            f32::from(u8::from(rng.random_bool(0.03)) + u8::from(rng.random_bool(0.03)))
        });
        let mut x = DMatrix::from_fn(
            400,
            21,
            |i, j| if j < 20 { ld[(i, j)] } else { rare[(i, 0)] },
        );
        for i in (0..400).step_by(10) {
            x[(i, 20)] = f32::NAN;
            x[(i + 1, 3)] = f32::NAN;
        }
        // individual 5 is called nowhere
        x.row_mut(5).fill(f32::NAN);
        let calls = impute_ld(&x, &LdImputeParams::default()).unwrap();
        assert!(
            calls.iter().all(|&(_, j, _)| j != 20),
            "a call of the rare variant"
        );
        assert!(
            calls.iter().all(|&(i, _, _)| i != 5),
            "a call of an individual called nowhere"
        );
        assert!(calls.iter().any(|&(_, j, _)| j == 3));
    }

    #[test]
    fn nothing_missing_nothing_filled_and_an_unclear_call_stays_missing() {
        let mut rng = StdRng::seed_from_u64(4);
        let x = genotypes(100, 10, &mut rng);
        assert!(impute_ld(&x, &LdImputeParams::default())
            .unwrap()
            .is_empty());
        // independent variants: no neighbour helps, and a mean far from any
        // call fills nothing
        let mut y = DMatrix::from_fn(100, 3, |i, j| {
            ((i + j) % 2) as f32 + if i % 3 == 0 { 1.0 } else { 0.0 }
        });
        y[(5, 1)] = f32::NAN;
        let strict = LdImputeParams {
            max_distance: 0.01,
            ..LdImputeParams::default()
        };
        assert!(impute_ld(&y, &strict).unwrap().is_empty());
    }
}
