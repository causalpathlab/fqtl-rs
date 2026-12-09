use nalgebra::{DMatrix, Matrix};
use nalgebra_sparse::csc::CscMatrix;

use crate::matrix_util::rand_util::{collect_seeded, entropy_seed};
use num_traits::Float;
use rand_distr::{StandardNormal, Uniform};

use crate::matrix_util::traits::*;

pub fn subset_columns<T, D, S, I>(
    matrix: &Matrix<T, nalgebra::Dyn, D, S>,
    indices: I,
) -> anyhow::Result<DMatrix<T>>
where
    T: nalgebra::RealField,
    D: nalgebra::Dim,
    S: nalgebra::RawStorage<T, nalgebra::Dyn, D>,
    I: IntoIterator<Item = usize>,
{
    let cols = indices
        .into_iter()
        .map(|j| matrix.column(j))
        .collect::<Vec<_>>();

    concatenate_horizontal(&cols)
}

pub fn subset_rows<T, D, S, I>(
    matrix: &Matrix<T, D, nalgebra::Dyn, S>,
    indices: I,
) -> anyhow::Result<DMatrix<T>>
where
    T: nalgebra::RealField,
    D: nalgebra::Dim,
    S: nalgebra::RawStorage<T, D, nalgebra::Dyn>,
    I: IntoIterator<Item = usize>,
{
    let rows = indices
        .into_iter()
        .map(|j| matrix.row(j))
        .collect::<Vec<_>>();

    concatenate_vertical(&rows)
}

/// concatenate matrices or row vectors vertically
pub fn concatenate_vertical<T, D, S>(
    matrices: &[Matrix<T, D, nalgebra::Dyn, S>],
) -> anyhow::Result<DMatrix<T>>
where
    T: nalgebra::RealField,
    D: nalgebra::Dim,
    S: nalgebra::RawStorage<T, D, nalgebra::Dyn>,
{
    if matrices.is_empty() {
        anyhow::bail!("empty in concatenate_vertical");
    }

    let ncols = matrices[0].ncols();
    assert!(
        matrices.iter().all(|m| m.ncols() == ncols),
        "should have the same number of columns"
    );

    let rows = matrices
        .iter()
        .flat_map(|m| m.row_iter().map(|row| row.into_owned()))
        .collect::<Vec<_>>();

    Ok(DMatrix::from_rows(&rows))
}

/// concatenate matrices or column vectors horizontally
pub fn concatenate_horizontal<T, D, S>(
    matrices: &[Matrix<T, nalgebra::Dyn, D, S>],
) -> anyhow::Result<DMatrix<T>>
where
    T: nalgebra::RealField,
    D: nalgebra::Dim,
    S: nalgebra::RawStorage<T, nalgebra::Dyn, D>,
{
    if matrices.is_empty() {
        anyhow::bail!("empty in concatenate_horizontal");
    }

    let nrows = matrices[0].nrows();
    assert!(
        matrices.iter().all(|m| m.nrows() == nrows),
        "should have the same number of rows"
    );

    let cols = matrices
        .iter()
        .flat_map(|m| m.column_iter().map(|col| col.into_owned()))
        .collect::<Vec<_>>();

    Ok(DMatrix::from_columns(&cols))
}

impl<T> ConvertMatOps for DMatrix<T>
where
    T: nalgebra::RealField + Copy + candle_core::WithDType,
{
    type Mat = Self;
    type Scalar = T;

    fn from_tensor(tensor: &candle_core::Tensor) -> anyhow::Result<Self::Mat> {
        if tensor.dims().len() != 2 {
            return Err(anyhow::anyhow!("expected 2D tensor"));
        }

        let nrows = tensor.dims()[0];
        let ncols = tensor.dims()[1];
        let data: Vec<T> = tensor.flatten_all()?.to_vec1()?;
        Ok(Self::from_row_iterator(nrows, ncols, data.iter().cloned()))
    }

    fn to_tensor(&self, dev: &candle_core::Device) -> anyhow::Result<candle_core::Tensor> {
        use candle_core::Tensor;
        // Note: x.as_slice() will take values in the column-major order
        // However, Tensor::from_slice will take them in the row-major order
        let nrow = self.nrows();
        let ncol = self.ncols();
        Ok(Tensor::from_slice(self.as_slice(), (ncol, nrow), dev)?.transpose(0, 1)?)
    }
}

impl<T> ConvertMatOps for CscMatrix<T>
where
    T: nalgebra::RealField + Copy + candle_core::WithDType,
{
    type Mat = Self;
    type Scalar = T;
    fn from_tensor(tensor: &candle_core::Tensor) -> anyhow::Result<Self::Mat> {
        if tensor.dims().len() != 2 {
            return Err(anyhow::anyhow!("expected 2D tensor"));
        }

        let nrows = tensor.dims()[0];
        let ncols = tensor.dims()[1];
        let data: Vec<T> = tensor.flatten_all()?.to_vec1()?;

        let dense_matrix = DMatrix::from_row_iterator(nrows, ncols, data.iter().cloned());
        let csc_matrix = CscMatrix::from(&dense_matrix);

        Ok(csc_matrix)
    }

    fn to_tensor(&self, dev: &candle_core::Device) -> anyhow::Result<candle_core::Tensor> {
        use candle_core::Tensor;
        let dense_matrix = DMatrix::from(self);
        let nrow = dense_matrix.nrows();
        let ncol = dense_matrix.ncols();
        // Note: x.as_slice() will take values in the column-major order
        // However, Tensor::from_slice will take them in the row-major order
        Ok(Tensor::from_slice(dense_matrix.as_slice(), (ncol, nrow), dev)?.transpose(0, 1)?)
    }
}

impl<T> SampleOps for DMatrix<T>
where
    T: nalgebra::RealField + Float,
{
    type Mat = Self;
    type Scalar = T;

    fn rnorm(nrow: usize, ncol: usize) -> Self::Mat {
        Self::rnorm_seeded(nrow, ncol, entropy_seed())
    }

    fn runif_seeded(nrow: usize, ncol: usize, seed: u64) -> Self::Mat {
        let u01 = Uniform::<f32>::new(0., 1.).expect("failed to create uniform distribution");
        DMatrix::<T>::from_vec(nrow, ncol, collect_seeded(nrow * ncol, u01, seed))
    }

    fn rnorm_seeded(nrow: usize, ncol: usize, seed: u64) -> Self::Mat {
        DMatrix::<T>::from_vec(
            nrow,
            ncol,
            collect_seeded(nrow * ncol, StandardNormal, seed),
        )
    }
}

impl<T> MatOps for CscMatrix<T>
where
    T: nalgebra::RealField + Copy,
{
    type Mat = Self;
    type Scalar = T;

    fn sum_to_one_rows(&self) -> Self::Mat {
        let mut ret = self.clone();
        ret.sum_to_one_rows_inplace();
        ret
    }

    fn sum_to_one_rows_inplace(&mut self) {
        let nrow = self.nrows();
        let mut denom = vec![T::zero(); nrow];

        for col in self.col_iter() {
            col.row_indices()
                .iter()
                .zip(col.values().iter())
                .for_each(|(&i, &x_ij)| {
                    denom[i] += x_ij;
                });
        }

        for mut col in self.col_iter_mut() {
            let (row_indices, values) = col.rows_and_values_mut();
            row_indices.iter().zip(values).for_each(|(&i, x_ij)| {
                *x_ij /= denom[i];
            });
        }
    }

    fn scale_columns_inplace(&mut self) {
        let ncol = self.ncols();

        for j in 0..ncol {
            if let Some(x_j) = self.get_col(j) {
                let mut s0 = T::zero();
                let mut s1 = T::zero();
                let mut s2 = T::zero();

                for &x_ij in x_j.values() {
                    s0 += T::one();
                    s1 += x_ij;
                    s2 += x_ij * x_ij;
                }

                let mu = s1 / s0.max(T::one());
                let sig = (s2 / s0.max(T::one()) - mu * mu).sqrt();

                if let Some(mut x_j) = self.get_col_mut(j) {
                    if sig > T::zero() {
                        for x_ij in x_j.values_mut() {
                            *x_ij = (*x_ij - mu) / sig;
                        }
                    } else {
                        for x_ij in x_j.values_mut() {
                            *x_ij -= mu;
                        }
                    }
                }
            }
        }
    }

    fn scale_columns(&self) -> Self::Mat {
        let mut ret = self.clone();
        ret.scale_columns_inplace();
        ret
    }
}

impl<T> MatOps for DMatrix<T>
where
    T: nalgebra::RealField,
{
    type Mat = Self;
    type Scalar = T;

    fn sum_to_one_rows_inplace(&mut self) {
        self.row_iter_mut().for_each(|mut r| r.unscale_mut(r.sum()));
    }

    fn sum_to_one_rows(&self) -> Self::Mat {
        let mut ret = self.clone();
        ret.sum_to_one_rows_inplace();
        ret
    }

    fn scale_columns_inplace(&mut self) {
        for mut xx_j in self.column_iter_mut() {
            let mu = xx_j.mean();
            let sig = xx_j.variance().sqrt();
            xx_j.add_scalar_mut(-mu);
            if sig > T::zero() {
                xx_j /= sig;
            }
        }
    }

    fn scale_columns(&self) -> Self::Mat {
        let mut ret = self.clone();
        ret.scale_columns_inplace();
        ret
    }
}

////////////////////////////////////////
// Input and output in triplet format //
////////////////////////////////////////
