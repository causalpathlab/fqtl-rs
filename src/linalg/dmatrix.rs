//! Standardized columns, random matrices and candle tensors of a [`DMatrix`].

use crate::linalg::rand::collect_seeded;
use candle_core::{Device, Tensor};
use nalgebra::DMatrix;
use num_traits::Float;
use rand_distr::StandardNormal;

/// As a candle tensor of the same shape.
pub fn to_tensor<T>(x: &DMatrix<T>, dev: &Device) -> anyhow::Result<Tensor>
where
    T: nalgebra::RealField + candle_core::WithDType,
{
    // column-major values are the transpose's row-major ones
    let (nrow, ncol) = x.shape();
    Ok(Tensor::from_slice(x.as_slice(), (ncol, nrow), dev)?.transpose(0, 1)?)
}

/// Centre each column and scale it to unit (population) variance, in place; a
/// constant column is only centred.
pub fn scale_columns_inplace<T: nalgebra::RealField>(x: &mut DMatrix<T>) {
    for mut xx_j in x.column_iter_mut() {
        let mu = xx_j.mean();
        let sig = xx_j.variance().sqrt();
        xx_j.add_scalar_mut(-mu);
        if sig > T::zero() {
            xx_j /= sig;
        }
    }
}

/// [`scale_columns_inplace`] of a copy.
pub fn scale_columns<T: nalgebra::RealField>(x: &DMatrix<T>) -> DMatrix<T> {
    let mut ret = x.clone();
    scale_columns_inplace(&mut ret);
    ret
}

/// Independent `N(0, 1)` entries, the same for the same `seed` on any number
/// of threads (see [`crate::linalg::rand`]).
pub fn rnorm_seeded<T>(nrow: usize, ncol: usize, seed: u64) -> DMatrix<T>
where
    T: nalgebra::RealField + Float,
{
    DMatrix::from_vec(
        nrow,
        ncol,
        collect_seeded(nrow * ncol, StandardNormal, seed),
    )
}
