//! A matrix with missing entries, as values plus a 0/1 mask of the same shape,
//! and the sums and products that skip the missing entries: the sufficient
//! statistics of a fit on each column's (or each pair of columns') observed
//! rows.
//!
//! A masked entry is stored as 0 in `values`, so a product with `values`
//! leaves it out without a branch, and after [`Masked::center_columns`] it is
//! the column's observed mean.

use nalgebra::{DMatrix, DVector, DVectorViewMut, RealField};

/// Values with masked entries stored as 0, and the mask: 1 where observed, 0
/// where missing. A column with no observed row has mean 0.
#[derive(Debug, Clone)]
pub struct Masked<T> {
    pub values: DMatrix<T>,
    pub mask: DMatrix<T>,
}

impl<T: RealField + Copy> Masked<T> {
    /// NaN (or infinite) entries are missing.
    pub fn from_nan(m: &DMatrix<T>) -> Self {
        Self {
            values: m.map(|v| if v.is_finite() { v } else { T::zero() }),
            mask: m.map(|v| if v.is_finite() { T::one() } else { T::zero() }),
        }
    }

    /// Observed rows per column, `Σ_i M_ij`.
    pub fn column_counts(&self) -> DVector<T> {
        self.mask.row_sum().transpose()
    }

    /// Mean of each column's observed entries.
    pub fn column_means(&self) -> DVector<T> {
        let sums = self.values.row_sum().transpose();
        sums.zip_map(&self.column_counts(), |s, c| s / c.max(T::one()))
    }

    /// Each column centred on its observed entries; masked entries stay 0.
    pub fn center_columns(mut self) -> Self {
        let means = self.column_means();
        for (j, mut x) in self.values.column_iter_mut().enumerate() {
            for (xi, &mi) in x.iter_mut().zip(self.mask.column(j).iter()) {
                *xi = mi * (*xi - means[j]);
            }
        }
        self
    }

    /// `(Σ_i a_ij b_ik, #rows observed in both)` over the rows where both
    /// columns are observed.
    pub fn tr_mul(&self, rhs: &Self) -> (DMatrix<T>, DMatrix<T>) {
        (self.values.tr_mul(&rhs.values), self.mask.tr_mul(&rhs.mask))
    }

    /// `(X∘X)ᵀ M`: each column's sum of squares over the rows observed in
    /// both it and each column of `mask` (n × m).
    pub fn sq_tr_mul_mask(&self, mask: &DMatrix<T>) -> DMatrix<T> {
        self.values.map(|v| v * v).tr_mul(mask)
    }

    /// One 0/1 column (1 = missing) per column with any missing entry, in
    /// order (n × 0 when nothing is missing).
    pub fn missing_indicators(&self) -> DMatrix<T> {
        let cols: Vec<DVector<T>> = (self.mask.column_iter())
            .filter(|m| m.iter().any(|&mi| mi == T::zero()))
            .map(|m| m.map(|mi| T::one() - mi))
            .collect();
        if cols.is_empty() {
            DMatrix::zeros(self.mask.nrows(), 0)
        } else {
            DMatrix::from_columns(&cols)
        }
    }
}

/// The mean of a column's finite entries (0 with none) and their number.
fn observed_mean<T: RealField + Copy>(col: &DVectorViewMut<T>) -> (T, usize) {
    let (mut sum, mut count) = (T::zero(), 0usize);
    for &v in col.iter().filter(|v| v.is_finite()) {
        sum += v;
        count += 1;
    }
    (sum / nalgebra::convert(count.max(1) as f64), count)
}

/// Set each missing (non-finite) entry to its column's mean over the finite
/// entries, or 0 in a column with none; returns the number of entries set.
pub fn fill_missing_with_means<T: RealField + Copy>(m: &mut DMatrix<T>) -> usize {
    let mut filled = 0;
    for mut col in m.column_iter_mut() {
        let (mean, count) = observed_mean(&col);
        for v in col.iter_mut().filter(|v| !v.is_finite()) {
            *v = mean;
        }
        filled += col.len() - count;
    }
    filled
}

/// Centre and scale each column in place on its finite entries (population
/// sd; a constant column only centred), a missing (non-finite) entry set to 0,
/// the column's mean.
pub fn center_scale_observed<T: RealField + Copy>(m: &mut DMatrix<T>) {
    for mut col in m.column_iter_mut() {
        let (mean, count) = observed_mean(&col);
        let mut ss = T::zero();
        for &v in col.iter().filter(|v| v.is_finite()) {
            ss += (v - mean) * (v - mean);
        }
        let sd = (ss / nalgebra::convert(count.max(1) as f64)).sqrt();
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

#[cfg(test)]
mod tests;
