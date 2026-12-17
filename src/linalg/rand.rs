//! Deterministic, thread-order-independent random sampling.
//!
//! [`collect_seeded`] splits the output range into fixed contiguous chunks,
//! seeds each chunk from `(seed, chunk_index)`, and fills it in order. The
//! chunk boundaries and per-chunk seeds depend on `(seed, n)` alone, never on
//! the thread schedule, so the result is byte-identical across runs, thread
//! counts, and machines (`StdRng` is ChaCha-based and portable), while still
//! parallelizing across chunks.

use num_traits::NumCast;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::Distribution;
use rayon::prelude::*;

/// Elements generated per deterministic chunk. Large enough that per-chunk
/// `StdRng` seeding is negligible, small enough to keep every core busy.
const CHUNK: usize = 8192;

/// SplitMix64 avalanche of `(base, salt)`. Nearby `(seed, index)` pairs map to
/// well-separated 64-bit values, so per-chunk / per-tensor sub-streams derived
/// from a single user seed do not correlate.
#[inline]
pub fn mix_seed(base: u64, salt: u64) -> u64 {
    let mut z = base ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Draw `n` i.i.d. `f32` samples from `dist`, cast to `T`, deterministically
/// given `seed` and independent of the thread schedule.
pub fn collect_seeded<T, D>(n: usize, dist: D, seed: u64) -> Vec<T>
where
    T: NumCast + Send,
    D: Distribution<f32> + Clone + Send + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    let n_chunks = n.div_ceil(CHUNK);
    // `collect` preserves the sequential order (chunk 0, then chunk 1, ...),
    // so the output is fixed regardless of how rayon schedules the chunks.
    (0..n_chunks)
        .into_par_iter()
        .flat_map_iter(move |ci| {
            let start = ci * CHUNK;
            let end = ((ci + 1) * CHUNK).min(n);
            // `+ 1` so chunk 0 never collapses to the bare user seed.
            let mut rng = StdRng::seed_from_u64(mix_seed(seed, ci as u64 + 1));
            let dist = dist.clone();
            (start..end).map(move |_| {
                T::from(dist.sample(&mut rng))
                    .expect("sampled f32 not representable in target type")
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand_distr::StandardNormal;

    #[test]
    fn same_seed_same_output() {
        let a = collect_seeded::<f32, _>(100_000, StandardNormal, 42);
        let b = collect_seeded::<f32, _>(100_000, StandardNormal, 42);
        assert_eq!(a, b, "same seed must reproduce byte-identical output");
    }

    #[test]
    fn different_seed_different_output() {
        let a = collect_seeded::<f32, _>(10_000, StandardNormal, 1);
        let b = collect_seeded::<f32, _>(10_000, StandardNormal, 2);
        assert_ne!(a, b, "distinct seeds must diverge");
    }

    #[test]
    fn independent_of_thread_count() {
        // A 1-thread pool and the global pool must agree: the chunk decomposition
        // is scheduling-independent by construction.
        let reference = collect_seeded::<f32, _>(200_000, StandardNormal, 7);
        let single = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| collect_seeded::<f32, _>(200_000, StandardNormal, 7));
        assert_eq!(reference, single);
    }

    #[test]
    fn mix_seed_avalanche() {
        // Adjacent salts must not produce adjacent (correlated) seeds.
        assert_ne!(mix_seed(42, 1), mix_seed(42, 2));
        assert_ne!(mix_seed(0, 0), mix_seed(0, 1));
    }
}
