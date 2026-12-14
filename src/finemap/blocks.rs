//! Fitting LD blocks one by one (in parallel), and splitting them into
//! shards of about equal cost.

use crate::finemap::result::BlockFitResult;
use crate::progress::Progress;
use crate::summary_stats::ld_block::LdBlock;
use anyhow::Result;
use log::debug;
use rayon::prelude::*;

/// Split blocks into `num_shards` runs of consecutive blocks of about equal
/// cost (`costs`, any non-negative scale): block `b` goes to the shard its
/// cost midpoint falls in, `⌊N · (C_b + c_b / 2) / C⌋`, with `C_b` the cost of
/// the blocks before it and `C` the total. Each shard covers one stretch of
/// the genome. Returns each block's shard, `0..num_shards`, in order; the same
/// costs give the same shards on any machine. With no cost at all, blocks
/// are split by count.
pub fn compute_block_shards(costs: &[f64], num_shards: usize) -> Vec<usize> {
    let n = num_shards.max(1);
    let total: f64 = costs.iter().sum();
    let (costs, total) = if total > 0.0 {
        (costs.to_vec(), total)
    } else {
        (vec![1.0; costs.len()], costs.len() as f64)
    };
    let mut before = 0.0;
    costs
        .iter()
        .map(|&c| {
            let mid = before + c / 2.0;
            before += c;
            ((n as f64 * mid / total) as usize).min(n - 1)
        })
        .collect()
}

/// Fit the LD blocks `selected` (indices into `blocks`, in order) with `fit`
/// and return `(block index, result)` in block order.
///
/// Blocks with fewer than 10 variants are skipped (all-zero result, ELBO 0); a block
/// whose fit fails is logged and gets an all-zero result with ELBO `-inf`. Runs
/// `num_jobs` blocks at a time.
pub fn fit_blocks<F>(
    blocks: &[LdBlock],
    selected: &[usize],
    num_traits: usize,
    num_jobs: usize,
    fit: F,
) -> Result<Vec<(usize, BlockFitResult)>>
where
    F: Fn(usize, &LdBlock) -> Result<BlockFitResult> + Sync,
{
    let zeros = |_: usize, block: &LdBlock, avg_elbo: f32| {
        BlockFitResult::zeros(block.num_snps(), num_traits, avg_elbo)
    };
    fit_blocks_with(blocks, selected, num_jobs, zeros, |r| r.avg_elbo, fit)
}

/// [`fit_blocks`] for any per-block result type: `zeros(block index, block, elbo)`
/// builds the result of a skipped or failed block, and `elbo` reads the value to log.
pub fn fit_blocks_with<R, F, Z, E>(
    blocks: &[LdBlock],
    selected: &[usize],
    num_jobs: usize,
    zeros: Z,
    elbo: E,
    fit: F,
) -> Result<Vec<(usize, R)>>
where
    R: Send,
    F: Fn(usize, &LdBlock) -> Result<R> + Sync,
    Z: Fn(usize, &LdBlock, f32) -> R + Sync,
    E: Fn(&R) -> f32 + Sync,
{
    let num_blocks = blocks.len();
    let progress = Progress::new("fitted", selected.len(), "blocks");
    let fit_block_fn = |(block_idx, block): (usize, &LdBlock)| -> (usize, R) {
        let block_m = block.num_snps();
        if block_m < 10 {
            return (block_idx, zeros(block_idx, block, 0.0));
        }
        let result = fit(block_idx, block).unwrap_or_else(|e| {
            log::warn!("Block {} failed: {}, using zeros", block_idx, e);
            zeros(block_idx, block, f32::NEG_INFINITY)
        });
        debug!(
            "Block {}/{}: {} SNPs, avg_elbo={:.2}",
            block_idx + 1,
            num_blocks,
            block_m,
            elbo(&result),
        );
        (block_idx, result)
    };

    let mut block_results: Vec<(usize, R)> = if num_jobs <= 1 {
        selected
            .iter()
            .map(|&b| fit_block_fn((b, &blocks[b])))
            .inspect(|_| progress.tick())
            .collect()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_jobs)
            .build()?;
        pool.install(|| {
            selected
                .par_iter()
                .map(|&b| fit_block_fn((b, &blocks[b])))
                .inspect(|_| progress.tick())
                .collect()
        })
    };
    block_results.sort_by_key(|(idx, _)| *idx);
    Ok(block_results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_are_consecutive_blocks_of_about_equal_cost() {
        // total 30, three shards of about 10: midpoints 0.5, 5.5, 12, 17.5,
        // 23.5, 27.5, 29.5 → ⌊3 · mid / 30⌋
        let costs = [1.0, 9.0, 4.0, 7.0, 5.0, 3.0, 1.0];
        assert_eq!(compute_block_shards(&costs, 3), [0, 0, 1, 1, 2, 2, 2]);
        // one shard takes all; more shards than blocks leaves some empty
        assert_eq!(compute_block_shards(&costs, 1), [0; 7]);
        assert_eq!(compute_block_shards(&[2.0, 1.0], 4), [1, 3]);
        // no cost anywhere: split by count
        assert_eq!(compute_block_shards(&[0.0; 4], 2), [0, 0, 1, 1]);
    }
}
