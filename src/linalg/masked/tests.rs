use super::*;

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

#[test]
fn column_statistics_are_over_observed_entries() {
    let m = with_nans();
    let x = Masked::<f64>::from_nan(&m);
    let (counts, means) = (x.column_counts(), x.column_means());
    for j in 0..4 {
        let o = observed(&m, j);
        let mu = o.iter().sum::<f64>() / o.len() as f64;
        assert_eq!(counts[j], o.len() as f64);
        assert!((means[j] - mu).abs() < 1e-12);
    }
    assert!(x.values.iter().all(|v| v.is_finite()));
}

#[test]
fn scaled_columns_have_unit_variance_and_missing_entries_at_zero() {
    let m = with_nans();
    let mut x = m.clone();
    center_scale_observed(&mut x);
    // centred alone, an entry is the scaled one times the column's sd
    let centred = Masked::from_nan(&m).center_columns().values;
    for j in 0..4 {
        let o: Vec<f64> = (0..7)
            .filter(|&i| !m[(i, j)].is_nan())
            .map(|i| x[(i, j)])
            .collect();
        let mu = o.iter().sum::<f64>() / o.len() as f64;
        assert!(mu.abs() < 1e-12);
        let var = o.iter().map(|v| v * v).sum::<f64>() / o.len() as f64;
        assert!(var.abs() < 1e-12 || (var - 1.0).abs() < 1e-12, "column {j}");
        for i in 0..7 {
            if m[(i, j)].is_nan() {
                assert_eq!((x[(i, j)], centred[(i, j)]), (0.0, 0.0));
            }
        }
        let sd = (centred.column(j).norm_squared() / o.len() as f64).sqrt();
        let scale = if sd > 0.0 { sd } else { 1.0 };
        assert!((x.column(j) * scale - centred.column(j)).amax() < 1e-12);
    }
}

#[test]
fn products_sum_over_rows_observed_in_both() {
    let m = with_nans();
    let x = Masked::<f64>::from_nan(&m);
    let (s, c) = x.tr_mul(&x);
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
    // (X∘X)ᵀ M against the same sum written out
    let mk = DMatrix::from_fn(7, 2, |i, k| f64::from((i + k) % 3 != 0));
    let sq = x.sq_tr_mul_mask(&mk);
    for j in 0..4 {
        for k in 0..2 {
            let rows = (0..7).filter(|&i| !m[(i, j)].is_nan());
            let want_sq: f64 = rows.map(|i| m[(i, j)].powi(2) * mk[(i, k)]).sum();
            assert!((sq[(j, k)] - want_sq).abs() < 1e-12);
        }
    }
}

#[test]
fn indicators_cover_the_missing_entries() {
    let m = with_nans();
    let x = Masked::<f64>::from_nan(&m);
    let ind = x.missing_indicators();
    assert_eq!(ind.shape(), (7, 3)); // column 3 is complete
    for i in 0..7 {
        for (k, j) in [0, 1, 2].into_iter().enumerate() {
            assert_eq!(ind[(i, k)], f64::from(m[(i, j)].is_nan()));
        }
    }
    let complete = Masked::<f64>::from_nan(&DMatrix::from_element(3, 2, 1.0));
    assert_eq!(complete.missing_indicators().shape(), (3, 0));
}

#[test]
fn f32_agrees_with_f64() {
    let m = with_nans();
    let (mut d64, mut d32) = (m.clone(), m.map(|v| v as f32));
    center_scale_observed(&mut d64);
    center_scale_observed(&mut d32);
    assert!((d64 - d32.map(f64::from)).amax() < 1e-5);
}
