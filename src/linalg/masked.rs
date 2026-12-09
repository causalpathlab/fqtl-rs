//! Matrices with missing entries, as values plus a 0/1 mask of the same
//! shape, and the sums and products that skip the missing entries: the
//! sufficient statistics of a fit on each column's (or each pair of columns')
//! observed rows. One trait, [`MaskedMatOps`], for `DMatrix` and candle
//! `Tensor` (whose ops stay on its device).
//!
//! A masked entry is stored as 0 in `values`, so a product with `values`
//! leaves it out without a branch: `Xᵀ R` sums over the rows where `X` is
//! observed, and after [`MaskedMatOps::center_scale_columns`] a masked entry
//! is the column's observed mean.

use anyhow::{ensure, Result};
use candle_core::{DType, Tensor};
use nalgebra::{DMatrix, DVector, RealField};

/// Values with masked entries stored as 0, and the mask: 1 where observed, 0
/// where missing.
#[derive(Debug, Clone)]
pub struct Masked<M> {
    pub values: M,
    pub mask: M,
}

/// Column statistics and products over observed entries. Standard deviations
/// divide by the number of observed rows (as [`super::traits::MatOps`]); a
/// column with no observed row has mean 0 and sd 0.
pub trait MaskedMatOps: Sized {
    type Mat;
    type Vec;

    /// NaN (or infinite) entries are missing.
    fn from_nan(m: &Self::Mat) -> Result<Self>;
    /// `mask` 1 where observed, 0 where missing; masked `values` (even NaN)
    /// become 0.
    fn with_mask(values: &Self::Mat, mask: &Self::Mat) -> Result<Self>;
    /// Observed rows per column, `Σ_i M_ij`.
    fn column_counts(&self) -> Result<Self::Vec>;
    /// Mean of each column's observed entries.
    fn column_means(&self) -> Result<Self::Vec>;
    /// Standard deviation of each column's observed entries.
    fn column_sds(&self) -> Result<Self::Vec>;
    /// Whether each column's observed entries are all equal (exactly; true
    /// when none is observed).
    fn constant_columns(&self) -> Result<Vec<bool>>;
    /// Each column centred on its observed entries; masked entries stay 0.
    fn center_columns(&self) -> Result<Self>;
    /// Each column centred and scaled on its observed entries (a constant
    /// column only centred); masked entries stay 0.
    fn center_scale_columns(&self) -> Result<Self>;
    /// Entrywise product; observed where both are.
    fn hadamard(&self, other: &Self) -> Result<Self>;
    /// `(Σ_i a_ij b_ik, #rows observed in both)` over the rows where both
    /// columns are observed.
    fn tr_mul(&self, rhs: &Self) -> Result<(Self::Mat, Self::Mat)>;
    /// `Xᵀ R` over the rows where `X` is observed.
    fn tr_mul_dense(&self, rhs: &Self::Mat) -> Result<Self::Mat>;
    /// `(X∘X)ᵀ M`: each column's sum of squares over the rows observed in
    /// both it and each column of `mask` (n × m).
    fn sq_tr_mul_mask(&self, mask: &Self::Mat) -> Result<Self::Mat>;
    /// `X b`, a masked entry counting as 0.
    fn mul_dense(&self, b: &Self::Mat) -> Result<Self::Mat>;
    /// The values with each column's masked entries set to `v_j`.
    fn fill_columns(&self, v: &Self::Vec) -> Result<Self::Mat>;
    /// One 0/1 column (1 = missing) per column with any missing entry, in
    /// order (n × 0 when nothing is missing).
    fn missing_indicators(&self) -> Result<Self::Mat>;
}

/// Set each missing (non-finite) entry to its column's mean over the finite
/// entries, or 0 in a column with none; returns the number of entries set.
pub fn fill_missing_with_means<T: RealField + Copy>(m: &mut DMatrix<T>) -> usize {
    let mut filled = 0;
    for mut col in m.column_iter_mut() {
        let (mut sum, mut count) = (T::zero(), 0usize);
        for &v in col.iter().filter(|v| v.is_finite()) {
            sum += v;
            count += 1;
        }
        if count == col.len() {
            continue;
        }
        let mean = if count == 0 {
            T::zero()
        } else {
            sum / nalgebra::convert::<f64, T>(count as f64)
        };
        for v in col.iter_mut().filter(|v| !v.is_finite()) {
            *v = mean;
        }
        filled += col.len() - count;
    }
    filled
}

/// Centre and scale each column in place on its finite entries (population
/// sd; a constant column only centred), a missing (non-finite) entry set to 0,
/// the column's mean: as [`MaskedMatOps::center_scale_columns`] of
/// [`MaskedMatOps::from_nan`], without the copies.
pub fn center_scale_observed<T: RealField + Copy>(m: &mut DMatrix<T>) {
    for mut col in m.column_iter_mut() {
        let (mut sum, mut count) = (T::zero(), 0usize);
        for &v in col.iter().filter(|v| v.is_finite()) {
            sum += v;
            count += 1;
        }
        let count = nalgebra::convert::<f64, T>(count.max(1) as f64);
        let mean = sum / count;
        let mut ss = T::zero();
        for &v in col.iter().filter(|v| v.is_finite()) {
            ss += (v - mean) * (v - mean);
        }
        let sd = (ss / count).sqrt();
        let scale = if sd > T::zero() {
            T::one() / sd
        } else {
            T::one()
        };
        for v in col.iter_mut() {
            *v = if v.is_finite() {
                (*v - mean) * scale
            } else {
                T::zero()
            };
        }
    }
}

impl<T> MaskedMatOps for Masked<DMatrix<T>>
where
    T: RealField + Copy,
{
    type Mat = DMatrix<T>;
    type Vec = DVector<T>;

    fn from_nan(m: &DMatrix<T>) -> Result<Self> {
        let mask = m.map(|v| if v.is_finite() { T::one() } else { T::zero() });
        let values = m.map(|v| if v.is_finite() { v } else { T::zero() });
        Ok(Self { values, mask })
    }

    fn with_mask(values: &DMatrix<T>, mask: &DMatrix<T>) -> Result<Self> {
        ensure!(
            values.shape() == mask.shape(),
            "values {:?} and mask {:?} differ in shape",
            values.shape(),
            mask.shape()
        );
        let values = values.zip_map(mask, |v, m| if m == T::zero() { T::zero() } else { v });
        Ok(Self {
            values,
            mask: mask.clone(),
        })
    }

    fn column_counts(&self) -> Result<DVector<T>> {
        Ok(self.mask.row_sum().transpose())
    }

    fn column_means(&self) -> Result<DVector<T>> {
        let counts = self.column_counts()?;
        Ok(self
            .values
            .row_sum()
            .transpose()
            .zip_map(&counts, |s, c| s / c.max(T::one())))
    }

    fn constant_columns(&self) -> Result<Vec<bool>> {
        Ok(self
            .values
            .column_iter()
            .zip(self.mask.column_iter())
            .map(|(x, m)| {
                let mut obs = x.iter().zip(m.iter()).filter(|(_, &m)| m != T::zero());
                obs.next()
                    .is_none_or(|(&first, _)| obs.all(|(&v, _)| v == first))
            })
            .collect())
    }

    fn column_sds(&self) -> Result<DVector<T>> {
        let (counts, means) = (self.column_counts()?, self.column_means()?);
        Ok(DVector::from_iterator(
            self.values.ncols(),
            self.values
                .column_iter()
                .zip(self.mask.column_iter())
                .enumerate()
                .map(|(j, (x, m))| {
                    let ss = x.zip_fold(&m, T::zero(), |acc, xi, mi| {
                        acc + mi * (xi - means[j]) * (xi - means[j])
                    });
                    (ss / counts[j].max(T::one())).sqrt()
                }),
        ))
    }

    fn center_columns(&self) -> Result<Self> {
        let means = self.column_means()?;
        let mut values = self.values.clone();
        for (j, (mut x, m)) in values
            .column_iter_mut()
            .zip(self.mask.column_iter())
            .enumerate()
        {
            for (xi, &mi) in x.iter_mut().zip(m.iter()) {
                *xi = mi * (*xi - means[j]);
            }
        }
        Ok(Self {
            values,
            mask: self.mask.clone(),
        })
    }

    fn center_scale_columns(&self) -> Result<Self> {
        let sds = self.column_sds()?;
        let mut out = self.center_columns()?;
        for (mut x, &s) in out.values.column_iter_mut().zip(sds.iter()) {
            if s > T::zero() {
                x /= s;
            }
        }
        Ok(out)
    }

    fn hadamard(&self, other: &Self) -> Result<Self> {
        ensure!(
            self.values.shape() == other.values.shape(),
            "hadamard of {:?} and {:?}",
            self.values.shape(),
            other.values.shape()
        );
        Ok(Self {
            values: self.values.component_mul(&other.values),
            mask: self.mask.component_mul(&other.mask),
        })
    }

    fn tr_mul(&self, rhs: &Self) -> Result<(DMatrix<T>, DMatrix<T>)> {
        Ok((self.values.tr_mul(&rhs.values), self.mask.tr_mul(&rhs.mask)))
    }

    fn tr_mul_dense(&self, rhs: &DMatrix<T>) -> Result<DMatrix<T>> {
        Ok(self.values.tr_mul(rhs))
    }

    fn sq_tr_mul_mask(&self, mask: &DMatrix<T>) -> Result<DMatrix<T>> {
        Ok(self.values.map(|v| v * v).tr_mul(mask))
    }

    fn mul_dense(&self, b: &DMatrix<T>) -> Result<DMatrix<T>> {
        Ok(&self.values * b)
    }

    fn fill_columns(&self, v: &DVector<T>) -> Result<DMatrix<T>> {
        let mut out = self.values.clone();
        for (j, (mut x, m)) in out
            .column_iter_mut()
            .zip(self.mask.column_iter())
            .enumerate()
        {
            for (xi, &mi) in x.iter_mut().zip(m.iter()) {
                if mi == T::zero() {
                    *xi = v[j];
                }
            }
        }
        Ok(out)
    }

    fn missing_indicators(&self) -> Result<DMatrix<T>> {
        let cols: Vec<DVector<T>> = self
            .mask
            .column_iter()
            .filter(|m| m.iter().any(|&mi| mi == T::zero()))
            .map(|m| m.map(|mi| T::one() - mi))
            .collect();
        Ok(if cols.is_empty() {
            DMatrix::zeros(self.mask.nrows(), 0)
        } else {
            DMatrix::from_columns(&cols)
        })
    }
}

impl MaskedMatOps for Masked<Tensor> {
    type Mat = Tensor;
    type Vec = Tensor;

    fn from_nan(m: &Tensor) -> Result<Self> {
        // false for NaN as well as for infinities
        let observed = m.abs()?.lt(f64::INFINITY)?;
        Ok(Self {
            values: observed.where_cond(m, &m.zeros_like()?)?,
            mask: observed.to_dtype(m.dtype())?,
        })
    }

    fn with_mask(values: &Tensor, mask: &Tensor) -> Result<Self> {
        ensure!(
            values.dims() == mask.dims(),
            "values {:?} and mask {:?} differ in shape",
            values.dims(),
            mask.dims()
        );
        let mask = mask.to_dtype(values.dtype())?;
        Ok(Self {
            values: mask.ne(0.0)?.where_cond(values, &values.zeros_like()?)?,
            mask,
        })
    }

    fn column_counts(&self) -> Result<Tensor> {
        Ok(self.mask.sum(0)?)
    }

    fn column_means(&self) -> Result<Tensor> {
        Ok(self
            .values
            .sum(0)?
            .div(&self.column_counts()?.maximum(1.0)?)?)
    }

    fn constant_columns(&self) -> Result<Vec<bool>> {
        let observed = self.mask.ne(0.0)?;
        let inf = self.values.ones_like()?.affine(0.0, f64::INFINITY)?;
        let max = observed.where_cond(&self.values, &inf.neg()?)?.max(0)?;
        let min = observed.where_cond(&self.values, &inf)?.min(0)?;
        let max: Vec<f64> = max.to_dtype(DType::F64)?.to_vec1()?;
        let min: Vec<f64> = min.to_dtype(DType::F64)?.to_vec1()?;
        Ok(max.iter().zip(&min).map(|(hi, lo)| hi <= lo).collect())
    }

    fn column_sds(&self) -> Result<Tensor> {
        let centred = self
            .values
            .broadcast_sub(&self.column_means()?.unsqueeze(0)?)?
            .mul(&self.mask)?;
        Ok(centred
            .sqr()?
            .sum(0)?
            .div(&self.column_counts()?.maximum(1.0)?)?
            .sqrt()?)
    }

    fn center_columns(&self) -> Result<Self> {
        let values = self
            .values
            .broadcast_sub(&self.column_means()?.unsqueeze(0)?)?
            .mul(&self.mask)?;
        Ok(Self {
            values,
            mask: self.mask.clone(),
        })
    }

    fn center_scale_columns(&self) -> Result<Self> {
        let sds = self.column_sds()?;
        let scale = sds.gt(0.0)?.where_cond(&sds, &sds.ones_like()?)?;
        let mut out = self.center_columns()?;
        out.values = out.values.broadcast_div(&scale.unsqueeze(0)?)?;
        Ok(out)
    }

    fn hadamard(&self, other: &Self) -> Result<Self> {
        Ok(Self {
            values: self.values.mul(&other.values)?,
            mask: self.mask.mul(&other.mask)?,
        })
    }

    fn tr_mul(&self, rhs: &Self) -> Result<(Tensor, Tensor)> {
        Ok((
            self.values.t()?.matmul(&rhs.values)?,
            self.mask.t()?.matmul(&rhs.mask)?,
        ))
    }

    fn tr_mul_dense(&self, rhs: &Tensor) -> Result<Tensor> {
        Ok(self.values.t()?.matmul(rhs)?)
    }

    fn sq_tr_mul_mask(&self, mask: &Tensor) -> Result<Tensor> {
        Ok(self.values.sqr()?.t()?.matmul(mask)?)
    }

    fn mul_dense(&self, b: &Tensor) -> Result<Tensor> {
        Ok(self.values.matmul(b)?)
    }

    fn fill_columns(&self, v: &Tensor) -> Result<Tensor> {
        let missing = self.mask.affine(-1.0, 1.0)?;
        Ok(self.values.add(&missing.broadcast_mul(&v.unsqueeze(0)?)?)?)
    }

    fn missing_indicators(&self) -> Result<Tensor> {
        let missing = self.mask.affine(-1.0, 1.0)?;
        let any: Vec<f64> = missing.sum(0)?.to_dtype(DType::F64)?.to_vec1()?;
        let cols: Vec<u32> = (0..any.len() as u32)
            .filter(|&j| any[j as usize] > 0.0)
            .collect();
        if cols.is_empty() {
            return Ok(Tensor::zeros(
                (self.mask.dim(0)?, 0),
                self.mask.dtype(),
                self.mask.device(),
            )?);
        }
        let idx = Tensor::new(cols.as_slice(), self.mask.device())?;
        Ok(missing.index_select(&idx, 1)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::traits::ConvertMatOps;
    use candle_core::Device;

    /// 7 × 4 with a few NaNs, column 3 complete, column 2 constant where
    /// observed.
    fn with_nans() -> DMatrix<f64> {
        let mut m = DMatrix::from_fn(7, 4, |i, j| ((i * 7 + j * 3) % 11) as f64 * 0.5 - 1.0);
        for (i, j) in [(0, 0), (3, 0), (5, 1), (1, 2), (6, 2)] {
            m[(i, j)] = f64::NAN;
        }
        for i in [0, 2, 3, 4, 5] {
            m[(i, 2)] = 2.5;
        }
        m
    }

    fn observed(m: &DMatrix<f64>, j: usize) -> Vec<f64> {
        m.column(j)
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .collect()
    }

    fn close(a: &DMatrix<f64>, b: &DMatrix<f64>, tol: f64) {
        assert_eq!(a.shape(), b.shape());
        let d = (a - b).amax();
        assert!(d <= tol, "max difference {d:e}\n{a}\n{b}");
    }

    fn tensor(m: &DMatrix<f64>) -> Tensor {
        m.to_tensor(&Device::Cpu).unwrap()
    }

    fn mat(t: &Tensor) -> DMatrix<f64> {
        DMatrix::<f64>::from_tensor(t).unwrap()
    }

    fn row(v: &DVector<f64>) -> DMatrix<f64> {
        DMatrix::from_row_slice(1, v.len(), v.as_slice())
    }

    fn row_t(t: &Tensor) -> DMatrix<f64> {
        mat(&t.unsqueeze(0).unwrap())
    }

    #[test]
    fn constant_columns_are_exact_over_observed_entries() {
        let m = with_nans();
        let want = vec![false, false, true, false];
        let x = Masked::<DMatrix<f64>>::from_nan(&m).unwrap();
        assert_eq!(x.constant_columns().unwrap(), want);
        let t = Masked::<Tensor>::from_nan(&tensor(&m)).unwrap();
        assert_eq!(t.constant_columns().unwrap(), want);
        // a raw-scale f32 column with a small spread is not constant
        let r = DMatrix::<f32>::from_column_slice(4, 1, &[1e4, 1e4 + 2.0, 1e4 - 2.0, 1e4]);
        let r = Masked::<DMatrix<f32>>::from_nan(&r).unwrap();
        assert_eq!(r.constant_columns().unwrap(), vec![false]);
    }

    #[test]
    fn column_statistics_are_over_observed_entries() {
        let m = with_nans();
        let x = Masked::<DMatrix<f64>>::from_nan(&m).unwrap();
        let (counts, means, sds) = (
            x.column_counts().unwrap(),
            x.column_means().unwrap(),
            x.column_sds().unwrap(),
        );
        for j in 0..4 {
            let o = observed(&m, j);
            let mu = o.iter().sum::<f64>() / o.len() as f64;
            let sd = (o.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / o.len() as f64).sqrt();
            assert_eq!(counts[j], o.len() as f64);
            assert!((means[j] - mu).abs() < 1e-12);
            assert!((sds[j] - sd).abs() < 1e-12);
        }
        assert_eq!(sds[2], 0.0);
        assert!(x.values.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn centred_columns_keep_masked_entries_at_zero() {
        let m = with_nans();
        let x = Masked::<DMatrix<f64>>::from_nan(&m)
            .unwrap()
            .center_scale_columns()
            .unwrap();
        for j in 0..4 {
            let o: Vec<f64> = (0..7)
                .filter(|&i| !m[(i, j)].is_nan())
                .map(|i| x.values[(i, j)])
                .collect();
            let mu = o.iter().sum::<f64>() / o.len() as f64;
            assert!(mu.abs() < 1e-12);
            let var = o.iter().map(|v| v * v).sum::<f64>() / o.len() as f64;
            assert!(var.abs() < 1e-12 || (var - 1.0).abs() < 1e-12, "column {j}");
            for i in 0..7 {
                if m[(i, j)].is_nan() {
                    assert_eq!(x.values[(i, j)], 0.0);
                }
            }
        }
    }

    #[test]
    fn products_sum_over_rows_observed_in_both() {
        let m = with_nans();
        let x = Masked::<DMatrix<f64>>::from_nan(&m).unwrap();
        let (s, c) = x.tr_mul(&x).unwrap();
        for j in 0..4 {
            for k in 0..4 {
                let both: Vec<usize> = (0..7)
                    .filter(|&i| !m[(i, j)].is_nan() && !m[(i, k)].is_nan())
                    .collect();
                let want: f64 = both.iter().map(|&i| m[(i, j)] * m[(i, k)]).sum();
                assert!((s[(j, k)] - want).abs() < 1e-12);
                assert_eq!(c[(j, k)], both.len() as f64);
            }
        }
        // (X∘X)ᵀ M and Xᵀ R against the same sums written out
        let r = DMatrix::from_fn(7, 2, |i, k| (i as f64) - 2.0 * k as f64);
        let mk = DMatrix::from_fn(7, 2, |i, k| f64::from((i + k) % 3 != 0));
        let sq = x.sq_tr_mul_mask(&mk).unwrap();
        let xr = x.tr_mul_dense(&r).unwrap();
        for j in 0..4 {
            for k in 0..2 {
                let rows = (0..7).filter(|&i| !m[(i, j)].is_nan());
                let (mut want_sq, mut want_xr) = (0.0, 0.0);
                for i in rows {
                    want_sq += m[(i, j)].powi(2) * mk[(i, k)];
                    want_xr += m[(i, j)] * r[(i, k)];
                }
                assert!((sq[(j, k)] - want_sq).abs() < 1e-12);
                assert!((xr[(j, k)] - want_xr).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn fill_and_indicators_cover_the_missing_entries() {
        let m = with_nans();
        let x = Masked::<DMatrix<f64>>::from_nan(&m).unwrap();
        let means = x.column_means().unwrap();
        let filled = x.fill_columns(&means).unwrap();
        let ind = x.missing_indicators().unwrap();
        assert_eq!(ind.shape(), (7, 3)); // column 3 is complete
        for i in 0..7 {
            for j in 0..4 {
                let want = if m[(i, j)].is_nan() {
                    means[j]
                } else {
                    m[(i, j)]
                };
                assert_eq!(filled[(i, j)], want);
            }
            for (k, j) in [0, 1, 2].into_iter().enumerate() {
                assert_eq!(ind[(i, k)], f64::from(m[(i, j)].is_nan()));
            }
        }
        let complete = Masked::<DMatrix<f64>>::from_nan(&DMatrix::from_element(3, 2, 1.0)).unwrap();
        assert_eq!(complete.missing_indicators().unwrap().shape(), (3, 0));
    }

    #[test]
    fn with_mask_zeroes_masked_values_even_nan() {
        let v = DMatrix::from_row_slice(2, 2, &[1.0, f64::NAN, 3.0, 4.0]);
        let mk = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 1.0, 0.0]);
        let x = Masked::<DMatrix<f64>>::with_mask(&v, &mk).unwrap();
        assert_eq!(
            x.values,
            DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 3.0, 0.0])
        );
        assert!(Masked::<DMatrix<f64>>::with_mask(&v, &DMatrix::zeros(1, 2)).is_err());
        let h = x.hadamard(&x).unwrap();
        assert_eq!(
            h.values,
            DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 9.0, 0.0])
        );
    }

    #[test]
    fn tensor_and_dmatrix_agree_on_every_op() {
        let m = with_nans();
        let r = DMatrix::from_fn(7, 2, |i, k| (i as f64) * 0.3 - k as f64);
        let mk = DMatrix::from_fn(7, 2, |i, k| f64::from((i + 2 * k) % 4 != 0));
        let b = DMatrix::from_fn(4, 2, |j, k| j as f64 - 0.5 * k as f64);
        let d = Masked::<DMatrix<f64>>::from_nan(&m).unwrap();
        let t = Masked::<Tensor>::from_nan(&tensor(&m)).unwrap();
        let tol = 1e-12;
        close(&d.values, &mat(&t.values), tol);
        close(&d.mask, &mat(&t.mask), tol);
        close(
            &row(&d.column_counts().unwrap()),
            &row_t(&t.column_counts().unwrap()),
            tol,
        );
        close(
            &row(&d.column_means().unwrap()),
            &row_t(&t.column_means().unwrap()),
            tol,
        );
        close(
            &row(&d.column_sds().unwrap()),
            &row_t(&t.column_sds().unwrap()),
            tol,
        );
        let (dc, tc) = (
            d.center_scale_columns().unwrap(),
            t.center_scale_columns().unwrap(),
        );
        close(&dc.values, &mat(&tc.values), tol);
        close(&dc.mask, &mat(&tc.mask), tol);
        close(
            &d.center_columns().unwrap().values,
            &mat(&t.center_columns().unwrap().values),
            tol,
        );
        let (dh, th) = (d.hadamard(&dc).unwrap(), t.hadamard(&tc).unwrap());
        close(&dh.values, &mat(&th.values), tol);
        let ((ds, dn), (ts, tn)) = (d.tr_mul(&dc).unwrap(), t.tr_mul(&tc).unwrap());
        close(&ds, &mat(&ts), tol);
        close(&dn, &mat(&tn), tol);
        close(
            &d.tr_mul_dense(&r).unwrap(),
            &mat(&t.tr_mul_dense(&tensor(&r)).unwrap()),
            tol,
        );
        close(
            &d.sq_tr_mul_mask(&mk).unwrap(),
            &mat(&t.sq_tr_mul_mask(&tensor(&mk)).unwrap()),
            tol,
        );
        close(
            &d.mul_dense(&b).unwrap(),
            &mat(&t.mul_dense(&tensor(&b)).unwrap()),
            tol,
        );
        let means = d.column_means().unwrap();
        let tmeans = t.column_means().unwrap();
        close(
            &d.fill_columns(&means).unwrap(),
            &mat(&t.fill_columns(&tmeans).unwrap()),
            tol,
        );
        close(
            &d.missing_indicators().unwrap(),
            &mat(&t.missing_indicators().unwrap()),
            tol,
        );
        let mut complete =
            Masked::<Tensor>::from_nan(&tensor(&DMatrix::from_element(3, 2, 1.0))).unwrap();
        assert_eq!(complete.missing_indicators().unwrap().dims(), &[3, 0]);
        complete.values = complete.values.to_dtype(candle_core::DType::F32).unwrap();
        complete.mask = complete.mask.to_dtype(candle_core::DType::F32).unwrap();
        assert_eq!(
            complete.column_counts().unwrap().to_vec1::<f32>().unwrap(),
            vec![3.0, 3.0]
        );
    }

    #[test]
    fn f32_agrees_with_f64() {
        let m = with_nans();
        let d64 = Masked::<DMatrix<f64>>::from_nan(&m)
            .unwrap()
            .center_scale_columns()
            .unwrap();
        let d32 = Masked::<DMatrix<f32>>::from_nan(&m.map(|v| v as f32))
            .unwrap()
            .center_scale_columns()
            .unwrap();
        close(&d64.values, &d32.values.map(f64::from), 1e-5);
    }
}
