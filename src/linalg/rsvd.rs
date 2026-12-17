//! Randomized singular value decomposition.

use crate::linalg::rand::collect_seeded;
use nalgebra::{DMatrix, DVector};
use num_traits::Float;
use rand_distr::Uniform;

/// Fixed start-vector seed for the randomized-SVD subspace iteration. The
/// iteration converges onto the dominant subspace, so pinning the start makes
/// [`rsvd`] reproducible without altering the subspace it recovers.
const RSVD_SUBSPACE_SEED: u64 = 0x5253_5644_5342_5350; // "RSVDSBSP"

/// Passes of the subspace iteration: five should be enough.
const NUM_ITERATIONS: usize = 5;

/// `(U, D, V)` of the `n × d` matrix `xx` at its `k` largest singular values:
/// `n × k`, `k` and `d × k`, with `k` at most `max_rank` (0 = no limit).
pub fn rsvd<T>(
    xx: &DMatrix<T>,
    max_rank: usize,
) -> anyhow::Result<(DMatrix<T>, DVector<T>, DMatrix<T>)>
where
    T: nalgebra::RealField + Float,
{
    let (nr, nc) = xx.shape();
    let full = nr.min(nc);
    anyhow::ensure!(full > 0, "no SVD of an empty {nr} × {nc} matrix");
    let (rank, oversample) = if max_rank > 0 && full > max_rank {
        (max_rank, 5)
    } else {
        (full, 0)
    };

    // blocked products with the transpose: `tr_mul` is one dot product per
    // entry, slower at the hundreds of columns an LD block's basis keeps
    let xt = xx.transpose();

    let uniform = Uniform::<f32>::new(0., 1.).expect("a uniform distribution");
    let start = collect_seeded(nc * (rank + oversample), uniform, RSVD_SUBSPACE_SEED);
    let mut qq = DMatrix::<T>::from_vec(nc, rank + oversample, start);
    let half = T::from(0.5).expect("no half found");
    qq.iter_mut().for_each(|x| *x -= half);

    // Each half-step re-orthonormalises the iterate with a thin QR. The
    // basis must span exactly the range of the product it came from: a
    // pivoted LU factor does not (its permutation is lost), and iterating on
    // a row-permuted range does not converge onto the dominant subspace.
    for _ in 0..NUM_ITERATIONS {
        let ll = (xx * &qq).qr().q();
        qq = (&xt * &ll).qr().q();
    }

    // Keep the oversampled basis through the projection: its columns are
    // not ordered by singular value, so truncating here would discard part
    // of the dominant subspace. The rank is applied to the small SVD below.
    let basis = (xx * &qq).qr().q();
    let svd = (&xt * &basis).transpose().svd(true, true);
    let (Some(u), Some(vt)) = (svd.u, svd.v_t) else {
        anyhow::bail!("randomized SVD failed");
    };
    Ok((
        basis * u.columns(0, rank),
        svd.singular_values.rows(0, rank).into_owned(),
        vt.rows(0, rank).transpose(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_matrix_has_no_svd() {
        assert!(rsvd(&DMatrix::<f32>::zeros(5, 0), 3).is_err());
        assert!(rsvd(&DMatrix::<f32>::zeros(0, 5), 3).is_err());
    }
}
