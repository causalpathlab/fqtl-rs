use super::*;
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

fn folds(n: usize, k: usize) -> Folds {
    Folds::new(&(0..n).map(|i| i % k).collect::<Vec<_>>(), k)
}

fn inputs(n: usize, d: usize, seed: u64) -> DMatrix<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    DMatrix::from_fn(n, d, |_, _| StandardNormal.sample(&mut rng))
}

fn truth(x: &DMatrix<f64>) -> Vec<f64> {
    (0..x.nrows())
        .map(|i| (2.0 * x[(i, 0)]).sin() + 0.5 * x[(i, 1)].powi(2))
        .collect()
}

fn corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma).powi(2);
        sbb += (y - mb).powi(2);
    }
    sab / (saa * sbb).sqrt()
}

#[test]
fn recovers_a_nonlinear_mean_out_of_fold() {
    let n = 2000;
    let x = inputs(n, 2, 1);
    let f = truth(&x);
    let mut rng = StdRng::seed_from_u64(2);
    let y: Vec<f64> = f
        .iter()
        .map(|v| {
            let e: f64 = StandardNormal.sample(&mut rng);
            v + 0.5 * e
        })
        .collect();
    let feats = Features::new(x.clone(), 3);
    let rows: Vec<usize> = (0..n).collect();
    let pred = KernelRidge::new(&feats, &rows, &folds(n, 5))
        .predict(&y)
        .unwrap();
    let r = corr(&pred, &f);
    assert!(r > 0.95, "corr with the true mean {r}");
    // a linear fit cannot: sin(2x) and x^2 are nearly orthogonal to x
    let r_linear = corr(&x.column(0).iter().copied().collect::<Vec<_>>(), &f);
    assert!(r_linear.abs() < 0.7, "{r_linear}");
}

#[test]
fn a_prediction_uses_neither_its_own_fold_nor_unfitted_rows() {
    let n = 300;
    let x = inputs(n, 2, 4);
    let y = truth(&x);
    let feats = Features::new(x.clone(), 5);
    let fo = folds(n, 3);
    // fitted on the even samples only
    let rows: Vec<usize> = (0..n).step_by(2).collect();
    let fit = KernelRidge::new(&feats, &rows, &fo);
    let base = fit.predict(&y).unwrap();
    assert!(base.iter().all(|v| v.is_finite()), "every sample predicted");

    // a fitted sample's own value does not move its prediction
    let i = 4;
    let mut y2 = y.clone();
    y2[i] += 100.0;
    let moved = fit.predict(&y2).unwrap();
    // it cancels out of the sums it enters, up to rounding
    assert!(
        (moved[i] - base[i]).abs() < 1e-12,
        "{} vs {}",
        moved[i],
        base[i]
    );
    assert!(moved.iter().zip(&base).any(|(a, b)| a != b), "others move");

    // an unfitted sample's value moves nothing
    let mut y3 = y.clone();
    y3[5] = f64::NAN;
    assert_eq!(fit.predict(&y3).unwrap(), base);
}

#[test]
fn without_inputs_it_predicts_the_training_mean() {
    let n = 40;
    let x = DMatrix::zeros(n, 0);
    let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let feats = Features::new(x.clone(), 1);
    let fo = folds(n, 2);
    let rows: Vec<usize> = (0..n).collect();
    let pred = KernelRidge::new(&feats, &rows, &fo).predict(&y).unwrap();
    for (k, test) in fo.test.iter().enumerate() {
        let tr = &fo.train[k];
        let mean = tr.iter().map(|&i| y[i]).sum::<f64>() / tr.len() as f64;
        for &i in test {
            assert!((pred[i] - mean).abs() < 1e-12);
        }
    }
}

#[test]
fn a_fold_without_training_samples_gives_no_prediction() {
    let n = 200;
    let x = inputs(n, 2, 4);
    let y = truth(&x);
    let feats = Features::new(x, 4);
    let fo = folds(n, 5);
    // every fitted row held out by fold 0: fold 0 has nothing to train on
    let rows = fo.test[0].clone();
    assert!(KernelRidge::fit_predict(&feats, &rows, &fo, &y).is_none());
    assert!(KernelRidge::new(&feats, &rows, &fo).predict(&y).is_none());
}

#[test]
fn one_pass_fit_predict_equals_fit_then_predict() {
    let n = 300;
    let x = inputs(n, 2, 8);
    let y = truth(&x);
    let feats = Features::new(x, 9);
    let fo = folds(n, 3);
    let rows: Vec<usize> = (0..n).filter(|i| i % 4 != 0).collect();
    let a = KernelRidge::new(&feats, &rows, &fo).predict(&y).unwrap();
    let b = KernelRidge::fit_predict(&feats, &rows, &fo, &y).unwrap();
    for (u, v) in a.iter().zip(&b) {
        assert!((u - v).abs() < 1e-12, "{u} vs {v}");
    }
}

#[test]
fn eigen_path_matches_a_direct_ridge_solve_and_gcv() {
    let n = 200;
    let x = inputs(n, 3, 6);
    let y = truth(&x);
    let feats = Features::new(x.clone(), 7);
    let fo = folds(n, 4);
    let rows: Vec<usize> = (0..n).collect();
    let fit = KernelRidge::new(&feats, &rows, &fo);
    let k = 1;
    let tr = &fo.train[k];
    let m = tr.len();
    // direct: centered training features and outcome
    let phi = feats.rows(tr);
    let mean = phi.row_mean();
    let pc = DMatrix::from_fn(m, phi.ncols(), |i, j| phi[(i, j)] - mean[j]);
    let ybar = tr.iter().map(|&i| y[i]).sum::<f64>() / m as f64;
    let yc = DVector::from_iterator(m, tr.iter().map(|&i| y[i] - ybar));
    for &tau in &TAUS {
        let lambda = tau * m as f64;
        let mut a = pc.tr_mul(&pc);
        for d in 0..a.ncols() {
            a[(d, d)] += lambda;
        }
        let chol = a.clone().cholesky().expect("positive definite");
        let beta = chol.solve(&pc.tr_mul(&yc));
        let (coef, gcv) = fit.fold_path(k, &y, lambda);
        assert!(
            (&coef - &beta).amax() < 1e-8 * beta.amax().max(1.0),
            "tau {tau}"
        );
        // GCV with the hat matrix written out (intercept counted)
        let hat = &pc * chol.inverse() * pc.transpose();
        let resid = &yc - &hat * &yc;
        let df = hat.trace() + 1.0;
        let want = resid.norm_squared() / (1.0 - df / m as f64).powi(2);
        assert!(
            (gcv - want).abs() < 1e-8 * want,
            "tau {tau}: {gcv} vs {want}"
        );
    }
}
