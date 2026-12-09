/// Median of a slice (sorts a copy). Returns `0.0` for an empty slice and
/// is NaN-tolerant (NaNs compare as equal rather than panicking).
pub fn median(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Pick a per-job cell block size given the feature count.
/// Target ≈ `MIN_BLOCK_SIZE × 10 000` cells×features of work per job;
/// clamped to `[MIN_BLOCK_SIZE, MAX_BLOCK_SIZE]`.
/// `None` passed to `generate_minibatch_intervals` / `create_jobs` resolves through this.
///
/// This bounds READ work per job. It is **not** a bound on what a job
/// allocates, and it cannot be: it never sees the caller's accumulator.
///
/// So if a job's accumulator is sized by an OUTPUT axis rather than by the
/// block it reads — `[n_features × k]`, one dense column per group — then
/// collecting one per job with `map().collect()` makes peak memory scale with
/// the JOB COUNT, which this function sets. Note the shape of that hazard: a
/// wide, sparse input drives the block size DOWN to the floor, so the job
/// count goes up exactly when each accumulator is at its largest.
///
/// Accumulate with `try_fold`/`try_reduce` so live accumulators track the
/// worker count instead; and where the accumulator's fixed axis is itself
/// unbounded, key the jobs by the output the job owns and write into it
/// directly, rather than giving every job a copy of the whole thing.
pub fn default_block_size(num_features: usize) -> usize {
    const MIN_BLOCK_SIZE: usize = 100;
    const MAX_BLOCK_SIZE: usize = 10_000;
    const TARGET_WORK: usize = MIN_BLOCK_SIZE * 10_000;
    if num_features == 0 {
        return MIN_BLOCK_SIZE;
    }
    (TARGET_WORK / num_features).clamp(MIN_BLOCK_SIZE, MAX_BLOCK_SIZE)
}
