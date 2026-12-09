//! Dense linear algebra helpers: matrix traits, nalgebra extensions, randomized SVD, random matrices.
pub mod dmatrix;
pub mod masked;
pub mod rand;
pub mod rsvd;
pub mod traits;

/// Pick a per-job row block size given the feature count.
/// Target ≈ `MIN_BLOCK_SIZE × 10 000` rows×features of work per job;
/// clamped to `[MIN_BLOCK_SIZE, MAX_BLOCK_SIZE]`.
pub fn default_block_size(num_features: usize) -> usize {
    const MIN_BLOCK_SIZE: usize = 100;
    const MAX_BLOCK_SIZE: usize = 10_000;
    const TARGET_WORK: usize = MIN_BLOCK_SIZE * 10_000;
    if num_features == 0 {
        return MIN_BLOCK_SIZE;
    }
    (TARGET_WORK / num_features).clamp(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE)
}
