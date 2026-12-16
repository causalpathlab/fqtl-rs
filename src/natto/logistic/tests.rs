use super::*;

/// One design on `rows`, its codings learned from the same rows.
fn design(w: &DMatrix<f64>, factors: &[&[f64]], rows: &[usize]) -> Design {
    let dense = Arc::new(DenseCoding::learn(w, rows).build(w, rows));
    let codings: Vec<FactorCoding> = factors
        .iter()
        .map(|f| FactorCoding::learn(rows.iter().map(|&i| f[i])))
        .collect();
    Design::new(dense, &codings, factors, rows)
}

#[test]
fn a_cut_with_no_weight_in_an_arm_is_not_fitted() {
    let n = 60;
    let w = DMatrix::from_fn(n, 1, |i, _| (i % 5) as f64);
    let folds = Folds::new(&(0..n).map(|i| i % 3).collect::<Vec<_>>(), 3);
    let designs = FoldDesigns::new(&w, Arc::new(folds));
    let a: Vec<bool> = (0..n).map(|i| i % 4 == 0).collect();
    let b: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    // every exposed sample of `a` weighted 0
    let weights: Vec<f64> = (0..n).map(|i| f64::from(!a[i])).collect();
    let fits = crossfit_propensities(
        [Some(a.as_slice()), Some(b.as_slice())],
        Some(&weights),
        [None, None],
        &designs,
        &LogitParams::default(),
    );
    let [a_fit, b_fit] = fits.map(Result::unwrap);
    assert!(a_fit.is_none());
    let b_fit = b_fit.unwrap();
    assert!(b_fit.e.iter().all(|v| v.is_finite()));
}

#[test]
fn saturated_factor_matches_group_frequencies() {
    // one 3-level factor: the MLE of Pr(A=1) in each group is its mean
    let groups = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
    let a = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
    let w = DMatrix::<f64>::zeros(12, 0);
    let all: Vec<usize> = (0..12).collect();
    let x = design(&w, &[&groups], &all);
    assert_eq!(x.ncols(), 3);
    let beta = fit_logit(
        &x,
        &a,
        None,
        &LogitParams {
            ridge: 0.0,
            ..LogitParams::default()
        },
        None,
    )
    .unwrap();
    let expect = [0.25, 0.5, 0.75];
    for (i, t) in x.linear_predictor(&beta).iter().enumerate() {
        let e = expect[groups[i] as usize];
        assert!((sigmoid(*t) - e).abs() < 1e-5, "row {i}");
    }
}

#[test]
fn factor_columns_by_level_fit_as_dense_one_hot_columns() {
    // intercept, two covariates and two factors (as two selected effects'
    // predictions enter), with propensities from about 0.03 to 0.9
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal, Uniform};
    let n = 1500;
    let mut rng = rand::rngs::StdRng::seed_from_u64(3);
    let w = DMatrix::from_fn(n, 2, |_, _| StandardNormal.sample(&mut rng));
    let factors = [
        (0..n).map(|i| (i % 4) as f64 * 0.25).collect::<Vec<f64>>(),
        (0..n)
            .map(|i| ((i / 4) % 3) as f64 * -0.1)
            .collect::<Vec<f64>>(),
    ];
    let u = Uniform::new(0.0, 1.0).unwrap();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let t = [-3.5, -1.0, 0.5, 2.2][i % 4] + [0.0, 0.8, -0.6][(i / 4) % 3] + 0.4 * w[(i, 0)]
                - 0.3 * w[(i, 1)];
            f64::from(u.sample(&mut rng) < sigmoid(t))
        })
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let x = design(&w, &[&factors[0], &factors[1]], &all);
    assert_eq!(x.ncols(), 3 + 3 + 2);
    let dense = Design::from(x.to_dense());
    let structured = fit_logit(&x, &y, None, &LogitParams::default(), None).unwrap();
    let reference = fit_logit(&dense, &y, None, &LogitParams::default(), None).unwrap();
    // equal up to the f32 Hessian's rounding
    let e = |b: &DVector<f64>| dense.linear_predictor(b).map(sigmoid);
    let diff = (e(&structured) - e(&reference)).amax();
    assert!(diff < 1e-6, "max |e| difference {diff:e}");
    let eta_diff = (x.linear_predictor(&structured) - x.to_dense() * &structured).amax();
    assert!(eta_diff < 1e-12, "{eta_diff:e}");
}

#[test]
fn a_warm_start_from_a_narrower_design_reaches_the_cold_optimum() {
    // round 1's [1, W] coefficients start a later round's fit, whose
    // factor columns start at 0
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal, Uniform};
    let n = 1200;
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let w = DMatrix::from_fn(n, 3, |_, _| StandardNormal.sample(&mut rng));
    let factor: Vec<f64> = (0..n).map(|i| (i % 5) as f64 * 0.2).collect();
    let u = Uniform::new(0.0, 1.0).unwrap();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let t = [-3.0, -1.5, 0.0, 1.0, 2.5][i % 5] + 0.5 * w[(i, 0)] - 0.4 * w[(i, 2)];
            f64::from(u.sample(&mut rng) < sigmoid(t))
        })
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let narrow = design(&w, &[], &all);
    let wide = design(&w, &[&factor], &all);
    let start = fit_logit(&narrow, &y, None, &LogitParams::default(), None).unwrap();
    let warm = fit_logit(&wide, &y, None, &LogitParams::default(), Some(&start)).unwrap();
    let cold = fit_logit(&wide, &y, None, &LogitParams::default(), None).unwrap();
    let e = |b: &DVector<f64>| wide.linear_predictor(b).map(sigmoid);
    let diff = (e(&warm) - e(&cold)).amax();
    assert!(diff < 1e-6, "max |e| difference {diff:e}");
}

#[test]
fn zero_weight_rows_fit_as_left_out() {
    // a row of weight 0 (a missing genotype call) changes nothing: the fit
    // equals one on the other rows, with the same codings
    use rand::SeedableRng;
    use rand_distr::{Distribution, StandardNormal, Uniform};
    let n = 900;
    let mut rng = rand::rngs::StdRng::seed_from_u64(8);
    let w = DMatrix::from_fn(n, 2, |_, _| StandardNormal.sample(&mut rng));
    let factor: Vec<f64> = (0..n).map(|i| (i % 3) as f64 * 0.5).collect();
    let u = Uniform::new(0.0, 1.0).unwrap();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let t = [-1.0, 0.3, 1.2][i % 3] + 0.6 * w[(i, 0)] - 0.2 * w[(i, 1)];
            f64::from(u.sample(&mut rng) < sigmoid(t))
        })
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let kept: Vec<usize> = (0..n).filter(|i| i % 7 != 3).collect();
    let weights: Vec<f64> = (0..n).map(|i| f64::from(i % 7 != 3)).collect();
    let dense = DenseCoding::learn(&w, &kept);
    let codings = [FactorCoding::learn(kept.iter().map(|&i| factor[i]))];
    let on =
        |rows: &[usize]| Design::new(Arc::new(dense.build(&w, rows)), &codings, &[&factor], rows);
    let y_kept: Vec<f64> = kept.iter().map(|&i| y[i]).collect();
    let params = LogitParams::default();
    let weighted = fit_logit(&on(&all), &y, Some(&weights), &params, None).unwrap();
    let left_out = fit_logit(&on(&kept), &y_kept, None, &params, None).unwrap();
    let x = on(&all);
    let e = |b: &DVector<f64>| x.linear_predictor(b).map(sigmoid);
    let diff = (e(&weighted) - e(&left_out)).amax();
    assert!(diff < 1e-6, "max |e| difference {diff:e}");
}

#[test]
fn unseen_level_maps_to_nearest() {
    let f = FactorCoding::learn([0.0, 1.0, 3.0].into_iter());
    assert_eq!(f.ncols(), 2);
    assert_eq!(f.level(0.4), 0);
    assert_eq!(f.level(0.6), 1);
    assert_eq!(f.level(2.1), 2);
    assert_eq!(f.level(10.0), 2);
}

#[test]
fn folds_partition_samples() {
    let folds = Folds::new(&[0, 1, 2, 0, 1], 3);
    assert_eq!(folds.test[0], vec![0, 3]);
    assert_eq!(folds.train[0], vec![1, 2, 4]);
}

/// A propensity short of its optimum would leave the covariates' confounding
/// in the contrast, and its arms an overlap they do not have.
#[test]
fn a_fit_that_runs_out_of_iterations_gives_no_propensity() {
    let n = 120;
    let w = DMatrix::from_fn(n, 1, |i, _| (i % 5) as f64);
    let folds = Folds::new(&(0..n).map(|i| i % 3).collect::<Vec<_>>(), 3);
    let designs = FoldDesigns::new(&w, Arc::new(folds));
    let a: Vec<bool> = (0..n).map(|i| i % 5 > 1 || i % 7 == 0).collect();
    let fit = |max_iter| {
        let params = LogitParams {
            max_iter,
            ..LogitParams::default()
        };
        let [fit] = crossfit_propensities([Some(a.as_slice())], None, [None], &designs, &params);
        fit
    };
    assert!(fit(1).is_err());
    assert!(fit(100).unwrap().is_some());
}

/// Covariates that are nearly, or exactly, sums of one another: many samples'
/// single-precision sums do not tell them apart, and a step from such a
/// Hessian need not go uphill. Every fit must still reach the optimum, where
/// the penalized likelihood has no slope.
#[test]
fn collinear_covariates_do_not_stop_a_fit_short() {
    use rand::{rngs::StdRng, RngExt, SeedableRng};
    use rand_distr::{Distribution, StandardNormal};
    let (n, q) = (20_000, 4);
    let mut rng = StdRng::seed_from_u64(1);
    let params = LogitParams::default();
    for r in 0..12 {
        let mut normal = |_, _| -> f64 { StandardNormal.sample(&mut rng) };
        let (w, noise) = (
            DMatrix::from_fn(n, q, &mut normal),
            DMatrix::from_fn(n, q, &mut normal),
        );
        let x = DMatrix::from_fn(n, 1 + 2 * q, |i, c| match c {
            0 => 1.0,
            c if c <= q => w[(i, c - 1)],
            c if r % 2 == 0 => (0..c - q).map(|k| 0.5 * w[(i, k)]).sum(),
            c => w[(i, c - q - 1)] + 1e-5 * noise[(i, c - q - 1)],
        });
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(rng.random::<f64>() < sigmoid(2.0 * w[(i, 0)] - 1.0)))
            .collect();
        let design = Design::from(x.clone());
        let beta = fit_logit(&design, &y, None, &params, None).expect("converged");
        // what Newton's step in double precision would still gain
        let (ll, p) = log_lik(&design, &y, None, &beta, params.ridge);
        let xw = DMatrix::from_fn(n, 1 + 2 * q, |i, c| x[(i, c)] * p[i] * (1.0 - p[i]));
        let mut h = x.tr_mul(&xw);
        let mut slope = x.tr_mul(&DVector::from_fn(n, |i, _| y[i] - p[i]));
        for a in 1..=2 * q {
            h[(a, a)] += params.ridge;
            slope[a] -= params.ridge * beta[a];
        }
        let left = 0.5 * slope.dot(&h.cholesky().unwrap().solve(&slope));
        assert!(left < 1e-9 * ll.abs(), "{r}: {left} short of {ll}");
    }
}
