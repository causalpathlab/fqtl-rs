use super::*;
use crate::natto::{fit_natto, fit_natto_traits, NattoResult};
use crate::stats::mixture_mean_se;

/// Dosages (n × p, values 0/1/2) and three traits: `y0` driven by variant
/// 3, `y1` by variant 12, `y2` = `y0` with every 4th sample missing.
fn three_traits(n: usize, p: usize) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
    use rand_distr::{Distribution, StandardNormal};
    let mut rng = StdRng::seed_from_u64(7);
    let w = DMatrix::from_fn(n, 2, |_, _| StandardNormal.sample(&mut rng));
    let g = DMatrix::from_fn(n, p, |i, _| {
        let maf = 0.25 + 0.1 * (w[(i, 0)] > 0.0) as u8 as f64;
        (rand::RngExt::random::<f64>(&mut rng) < maf) as u8 as f64
            + (rand::RngExt::random::<f64>(&mut rng) < maf) as u8 as f64
    });
    let mut y = DMatrix::zeros(n, 3);
    for i in 0..n {
        let e0: f64 = StandardNormal.sample(&mut rng);
        let e1: f64 = StandardNormal.sample(&mut rng);
        y[(i, 0)] = 0.5 * g[(i, 3)] + 0.5 * w[(i, 0)] + e0;
        y[(i, 1)] = -0.5 * g[(i, 12)] + 0.5 * w[(i, 1)] + e1;
        y[(i, 2)] = if i % 4 == 0 { f64::NAN } else { y[(i, 0)] };
    }
    (y, g, w)
}

fn params() -> NattoParams {
    NattoParams {
        num_components: 3,
        backfit_sweeps: 1,
        ..Default::default()
    }
}

/// [`params`] with the Hájek contrast, for tests that write it out.
fn hajek() -> NattoParams {
    NattoParams {
        estimator: Estimator::Hajek,
        ..params()
    }
}

fn assert_same(a: &NattoResult, b: &NattoResult) {
    assert_eq!(a.credible_sets, b.credible_sets);
    assert_eq!(a.pip, b.pip);
    assert_eq!(a.history.len(), b.history.len());
    for (x, y) in a.history.iter().zip(&b.history) {
        assert_eq!(x.z_wald, y.z_wald);
        assert_eq!(x.theta, y.theta);
        assert_eq!(x.se, y.se);
    }
}

#[test]
fn posterior_moments_mix_each_effects_selecting_round() {
    let (y, g, w) = three_traits(600, 20);
    let y0: Vec<f64> = y.column(0).iter().copied().collect();
    for backfit_sweeps in [0, 5] {
        let prm = NattoParams {
            backfit_sweeps,
            ..hajek()
        };
        let res = fit_natto(&y0, &g, &w, &prm).unwrap();
        let l = res.alpha.len();
        assert!(l > 0 && res.history.len() == l + 2);
        // effect l is selected in round l + 1
        let rounds = &res.history[1..=l];
        let theta: Vec<&[f64]> = rounds.iter().map(|r| r.theta.as_slice()).collect();
        let se: Vec<&[f64]> = rounds.iter().map(|r| r.se.as_slice()).collect();
        let (m, se) = mixture_mean_se(g.ncols(), &res.alpha, &theta, &se);
        assert_eq!(res.posterior_mean, m);
        assert_eq!(res.posterior_se, se);
    }
}

/// The reported effect of a variant in a credible set is adjusted for the
/// other effects, and of any other variant for all of them; the selected
/// variant has nothing left in the last round.
#[test]
fn the_adjusted_effect_leaves_out_the_variants_own() {
    let (y, g, w) = three_traits(600, 20);
    let y0: Vec<f64> = y.column(0).iter().copied().collect();
    let res = fit_natto(&y0, &g, &w, &params()).unwrap();
    let l = (res.credible_sets.iter())
        .position(|cs| cs[0] == 3)
        .unwrap();
    let last = res.history.last().unwrap();
    assert!(last.se[3].is_infinite());
    assert_eq!(res.theta[3], res.history[l + 1].theta[3]);
    assert!((res.theta[3] - 0.5).abs() < 0.2 && res.theta_se[3] < 0.2);
    let outside = |j: &usize| res.credible_sets.iter().all(|cs| !cs.contains(j));
    for j in (0..20).filter(outside) {
        assert_eq!((res.theta[j], res.theta_se[j]), (last.theta[j], last.se[j]));
    }
}

#[test]
fn aipw_round_one_uses_one_expected_outcome_on_w() {
    let (y, g, w) = three_traits(600, 20);
    let y0: Vec<f64> = y.column(0).iter().copied().collect();
    let res = fit_natto(&y0, &g, &w, &params()).unwrap();
    let prm = params();
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&g, &confounders);
    let all: Vec<usize> = (0..y0.len()).collect();
    let m = KernelRidge::new(&rff_on_w(&w), &all, confounders.base.folds())
        .predict(&y0)
        .unwrap();
    for j in [0, 3, 7] {
        let arms = shared.arms(j, &[]);
        let props = shared.propensities(&arms, None, &confounders.base, &[]);
        for c in 0..NUM_CUTS {
            let (Some(a), Some(p)) = (&arms[c], &props[c]) else {
                continue;
            };
            let want = estimate_aipw(&y0, a, &p.e, Some((&m, &m)));
            assert_eq!(
                res.first().theta_cut[c][j],
                want.theta,
                "variant {j} cut {c}"
            );
        }
    }
}

#[test]
fn aipw_reports_the_selecting_rounds_shared_expected_outcome_effect() {
    let (y, g, w) = three_traits(600, 20);
    let y0: Vec<f64> = y.column(0).iter().copied().collect();
    let prm = NattoParams {
        num_components: 1,
        backfit_sweeps: 0,
        ..params()
    };
    let res = fit_natto(&y0, &g, &w, &prm).unwrap();
    let (alpha, cs) = (&res.alpha[0], &res.credible_sets[0]);
    assert!(cs.contains(&3), "the causal variant is selected: {cs:?}");
    for j in 0..g.ncols() {
        assert_eq!(
            res.posterior_mean[j],
            alpha[j] * res.first().theta[j],
            "variant {j}"
        );
    }
}

#[test]
fn aipw_fits_a_missing_outcomes_expected_outcome_on_its_observed_rows() {
    let (y, g, w) = three_traits(600, 20);
    let res = fit_natto_traits(&y, &g, &w, &params()).unwrap();
    let first = res[2].as_ref().unwrap().first();
    let prm = params();
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&g, &confounders);
    let y_all: Vec<f64> = y.column(2).iter().copied().collect();
    let obs: Vec<usize> = (0..y_all.len()).filter(|&i| !y_all[i].is_nan()).collect();
    let m =
        KernelRidge::fit_predict(&rff_on_w(&w), &obs, confounders.base.folds(), &y_all).unwrap();
    let at = |v: &[f64]| -> Vec<f64> { obs.iter().map(|&i| v[i]).collect() };
    let (y_obs, m_obs) = (at(&y_all), at(&m));
    for j in [0, 3] {
        let arms = shared.arms(j, &[]);
        let props = shared.propensities(&arms, None, &confounders.base, &[]);
        for c in 0..NUM_CUTS {
            let (Some(a), Some(p)) = (&arms[c], &props[c]) else {
                continue;
            };
            let a_obs: Vec<bool> = obs.iter().map(|&i| a[i]).collect();
            let want = estimate_aipw(&y_obs, &a_obs, &at(&p.e), Some((&m_obs, &m_obs)));
            assert_eq!(first.theta_cut[c][j], want.theta, "variant {j} cut {c}");
        }
    }
}

#[test]
fn aipw_falls_back_to_hajek_when_a_fold_has_no_observed_training_sample() {
    let (mut y, g, w) = three_traits(600, 20);
    let prm = params();
    let test0 = Confounders::new(&w, &prm).base.folds().test[0].clone();
    // trait 0 observed only in fold 0's held-out samples
    for i in 0..g.nrows() {
        if !test0.contains(&i) {
            y[(i, 0)] = f64::NAN;
        }
    }
    let aipw = fit_natto_traits(&y, &g, &w, &prm).unwrap();
    let hajek = fit_natto_traits(&y, &g, &w, &hajek()).unwrap();
    let (a, h) = (aipw[0].as_ref().unwrap(), hajek[0].as_ref().unwrap());
    assert!(a.first().theta.iter().all(|t| t.is_finite()));
    assert_eq!(a.first().theta, h.first().theta);
    assert_eq!(a.first().se, h.first().se);
}

/// The expected outcome's features on `W` alone, written out.
fn rff_on_w(w: &DMatrix<f64>) -> Features {
    Features::new(w.scale_columns(), mix_seed(params().seed, RFF_SALT))
}

#[test]
fn the_selected_genotypes_enter_the_expected_outcome_standardized() {
    let (_, g, w) = three_traits(200, 20);
    let prm = params();
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&g, &confounders);
    let f = confounders.features(&shared.cols(&[4, 9]));
    assert_eq!(f.inputs().ncols(), w.ncols() + 2);
    for (c, k) in [(2, 4), (3, 9)] {
        let col: Vec<f64> = f.inputs().column(c).iter().copied().collect();
        let (mean, sd) = mean_sd(&col);
        assert!(mean.abs() < 1e-12 && (sd - 1.0).abs() < 1e-12);
        let (m, s) = mean_sd(dosages(&g, k));
        assert!((col[7] - (g[(7, k)] - m) / s).abs() < 1e-12);
    }
}

#[test]
fn aipw_narrows_the_se_when_w_explains_y() {
    use rand_distr::{Distribution, StandardNormal};
    let (_, g, w) = three_traits(600, 20);
    let mut rng = StdRng::seed_from_u64(11);
    let y: Vec<f64> = (0..g.nrows())
        .map(|i| {
            let e: f64 = StandardNormal.sample(&mut rng);
            0.5 * g[(i, 3)] + 2.0 * (2.0 * w[(i, 0)]).sin() + w[(i, 1)].powi(2) + e
        })
        .collect();
    let se = |prm: &NattoParams| fit_natto(&y, &g, &w, prm).unwrap().first().se[3];
    let (aipw, hajek) = (se(&params()), se(&hajek()));
    assert!(aipw < 0.7 * hajek, "AIPW se {aipw}, Hájek se {hajek}");
}

#[test]
fn traits_fitted_together_equal_each_alone() {
    let (y, g, w) = three_traits(600, 20);
    let together = fit_natto_traits(&y, &g, &w, &params()).unwrap();
    for (t, res) in together.iter().enumerate() {
        let alone = fit_natto_traits(&y.columns(t, 1).into_owned(), &g, &w, &params())
            .unwrap()
            .remove(0);
        assert_same(res.as_ref().unwrap(), alone.as_ref().unwrap());
    }
    // the one-trait entry point is the same computation
    let single = fit_natto(
        &y.column(0).iter().copied().collect::<Vec<f64>>(),
        &g,
        &w,
        &params(),
    )
    .unwrap();
    assert_same(together[0].as_ref().unwrap(), &single);
}

#[test]
fn missing_outcome_uses_observed_rows_with_shared_propensities() {
    let (y, g, w) = three_traits(600, 20);
    let res = fit_natto_traits(&y, &g, &w, &hajek()).unwrap();
    let first = res[2].as_ref().unwrap().first();
    let prm = params();
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&g, &confounders);
    let obs: Vec<usize> = (0..600).filter(|i| i % 4 != 0).collect();
    let y_obs: Vec<f64> = obs.iter().map(|&i| y[(i, 2)]).collect();
    for j in 0..20 {
        let arms = shared.arms(j, &[]);
        let props = shared
            .propensities(&arms, None, &confounders.base, &[])
            .map(|fit| fit.map(|fit| fit.e));
        for c in 0..NUM_CUTS {
            let (Some(a), Some(e)) = (&arms[c], &props[c]) else {
                assert!(first.theta_cut[c][j].is_nan());
                continue;
            };
            let a_obs: Vec<bool> = obs.iter().map(|&i| a[i]).collect();
            let e_obs: Vec<f64> = obs.iter().map(|&i| e[i]).collect();
            match trimmed(&y_obs, &a_obs, &e_obs, &prm) {
                None => assert!(first.theta_cut[c][j].is_nan(), "variant {j} cut {c}"),
                Some((theta, var)) => {
                    assert_eq!(first.theta_cut[c][j], theta, "variant {j} cut {c}");
                    let se = first.se_cut[c][j];
                    assert!((se - var.sqrt()).abs() <= 1e-12 * se, "variant {j} cut {c}");
                }
            }
        }
    }
}

#[test]
fn a_missing_call_leaves_its_sample_out_of_that_variant_only() {
    // trait 2 also misses every 4th outcome, sample 300 among them
    let (y, g, w) = three_traits(600, 20);
    let missing = [5, 77, 300, 301];
    let mut gm = g.clone();
    for &i in &missing {
        gm[(i, 4)] = f64::NAN;
    }
    let prm = hajek();
    let full = fit_natto_traits(&y, &g, &w, &prm).unwrap();
    let masked = fit_natto_traits(&y, &gm, &w, &prm).unwrap();
    let (fa, fm) = (
        full[2].as_ref().unwrap().first(),
        masked[2].as_ref().unwrap().first(),
    );
    // round 1 of the other variants is unchanged
    for j in (0..20).filter(|&j| j != 4) {
        for c in 0..NUM_CUTS {
            assert_eq!(fa.theta_cut[c][j].to_bits(), fm.theta_cut[c][j].to_bits());
        }
    }
    // variant 4: propensities fitted without those samples, its contrast
    // on the samples observed in both the call and the outcome
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&gm, &confounders);
    let arms = shared.arms(4, &missing);
    let kept: Vec<usize> = (0..600)
        .filter(|&i| i % 4 != 0 && !missing.contains(&i))
        .collect();
    let y_k: Vec<f64> = kept.iter().map(|&i| y[(i, 2)]).collect();
    let props = shared
        .propensities(&arms, None, &confounders.base, &missing)
        .map(|fit| fit.map(|fit| fit.e));
    let mut estimated = 0;
    for c in 0..NUM_CUTS {
        let (Some(a), Some(e)) = (&arms[c], &props[c]) else {
            continue;
        };
        let a_k: Vec<bool> = kept.iter().map(|&i| a[i]).collect();
        let e_k: Vec<f64> = kept.iter().map(|&i| e[i]).collect();
        let want = estimate_aipw(&y_k, &a_k, &e_k, None);
        assert_eq!(fm.theta_cut[c][4], want.theta, "cut {c}");
        assert_ne!(fm.theta_cut[c][4], fa.theta_cut[c][4], "cut {c}");
        estimated += 1;
    }
    assert!(estimated > 0);
    // weighted 0 is left out: the propensities equal a fit whose weights
    // drop those samples
    let weights: Vec<f64> = (0..600).map(|i| f64::from(!missing.contains(&i))).collect();
    let direct = crossfit_propensities(
        arms.each_ref().map(|a| a.as_deref()),
        Some(&weights),
        [None, None],
        &confounders.base,
        &confounders.logit,
    );
    for c in 0..NUM_CUTS {
        if let (Some(d), Some(e)) = (&direct[c], &props[c]) {
            assert_eq!(&d.e, e);
        }
    }
}

/// The round-1 Hájek contrast `(theta, IJ variance)` on the samples whose
/// propensity is inside `[trim, 1 - trim]`, written out; `None` when an
/// arm is thinner than `min_arm`.
fn trimmed(y: &[f64], a: &[bool], e: &[f64], prm: &NattoParams) -> Option<(f64, f64)> {
    let kept: Vec<usize> = (0..y.len()).filter(|&i| inside(e[i], prm.trim)).collect();
    let a: Vec<bool> = kept.iter().map(|&i| a[i]).collect();
    let exposed = a.iter().filter(|&&x| x).count();
    if exposed.min(a.len() - exposed) < prm.min_arm.max(1) {
        return None;
    }
    let at = |v: &[f64]| -> Vec<f64> { kept.iter().map(|&i| v[i]).collect() };
    let c = estimate_aipw(&at(y), &a, &at(e), None);
    Some((c.theta, c.ij_var()))
}

/// `props`' cut `c` with its propensities changed by `f`.
fn set_e(props: &mut Propensities, c: usize, f: impl FnOnce(&mut [f64])) {
    f(props[c].as_mut().expect("estimated cut"));
}

/// Variant 3's arms and round-1 propensities, and trait 0's outcome.
fn trim_case() -> (Vec<f64>, Outcome, Exposures) {
    let (y, g, w) = three_traits(600, 20);
    let prm = hajek();
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&g, &confounders);
    let arms = shared.arms(3, &[]);
    let props = shared
        .propensities(&arms, None, &confounders.base, &[])
        .map(|fit| fit.map(|fit| fit.e));
    let ym = Masked::<DMatrix<f64>>::from_nan(&y).unwrap();
    let y0: Vec<f64> = y.column(0).iter().copied().collect();
    let ex = Exposures {
        arms,
        props,
        left_out: vec![],
    };
    (y0, Outcome::new(&ym, 0, &prm).unwrap(), ex)
}

#[test]
fn a_cut_drops_its_samples_with_extreme_propensities() {
    let (
        y,
        out,
        Exposures {
            arms, mut props, ..
        },
    ) = trim_case();
    let n = y.len();
    let m: Vec<f64> = y.iter().map(|v| 0.3 * v).collect();
    // three samples outside [trim, 1 - trim] in cut 0: 0.5% of 600
    let extreme = [5, 77, 400];
    set_e(&mut props, 0, |e| {
        for (k, &i) in extreme.iter().enumerate() {
            e[i] = if k % 2 == 0 { 0.001 } else { 0.9995 };
        }
    });
    let fit = out.fit(&arms, &props, &[], Some(&m));
    let kept: Vec<usize> = (0..n).filter(|i| !extreme.contains(i)).collect();
    let at = |v: &[f64]| -> Vec<f64> { kept.iter().map(|&i| v[i]).collect() };
    let a: Vec<bool> = kept.iter().map(|&i| arms[0].as_ref().unwrap()[i]).collect();
    let mk = at(&m);
    let want = estimate_aipw(
        &at(&y),
        &a,
        &at(props[0].as_ref().unwrap()),
        Some((&mk, &mk)),
    );
    let (theta, var) = fit.cuts[0].expect("cut 0 kept");
    assert_eq!(theta, want.theta);
    assert!(
        (var - want.ij_var()).abs() <= 1e-12 * var,
        "{var} vs {}",
        want.ij_var()
    );
    // cut 1 has no extreme propensity: all samples
    if let (Some(a1), Some(p1)) = (&arms[1], &props[1]) {
        let full = estimate_aipw(&y, a1, p1, Some((&m, &m)));
        assert_eq!(fit.cuts[1].unwrap().0, full.theta);
    }
}

#[test]
fn a_cut_is_tested_by_its_overlap_contrast_on_every_sample() {
    let (
        y,
        out,
        Exposures {
            arms, mut props, ..
        },
    ) = trim_case();
    let m: Vec<f64> = y.iter().map(|v| 0.3 * v).collect();
    // extreme propensities: trimmed from the reported contrast, kept by
    // the overlap test, whose weights stay bounded
    set_e(&mut props, 0, |e| {
        e[5] = 0.001;
        e[77] = 0.9995;
    });
    let fit = out.fit(&arms, &props, &[], Some(&m));
    let tests: Vec<Option<Contrast>> = (0..NUM_CUTS)
        .map(|c| {
            let (a, e) = (arms[c].as_ref()?, props[c].as_ref()?);
            Some(estimate_overlap(&y, a, e, Some(&m)))
        })
        .collect();
    let tests: Vec<_> = (tests.iter()).map(|t| t.as_ref().map(|t| (t, t))).collect();
    let want = aggregate(&tests, 1.0).z_wald.abs();
    let got = fit.agg.z_wald.abs();
    assert!(
        (got - want).abs() <= 1e-9 * want.max(1.0),
        "{got} vs {want}"
    );
    // the reported effect is still the trimmed IPW contrast
    let ipw = estimate_aipw(
        &y,
        arms[0].as_ref().unwrap(),
        props[0].as_ref().unwrap(),
        Some((&m, &m)),
    );
    assert_ne!(
        fit.cuts[0].unwrap().0,
        ipw.theta,
        "IPW drops samples 5 and 77"
    );
}

#[test]
fn a_cut_with_a_thin_effective_arm_is_dropped() {
    let (y, out, ex) = trim_case();
    let ess: Vec<f64> = (0..NUM_CUTS)
        .map(|c| match (&ex.arms[c], &ex.props[c]) {
            (Some(a), Some(e)) => Overlap::new(a, e).ess,
            _ => 0.0,
        })
        .collect();
    assert!(
        ess[1] > 0.0 && ess[1] < ess[0],
        "G>=2 is the thinner: {ess:?}"
    );
    let gated = Outcome {
        min_arm_ess: (ess[0] + ess[1]) / 2.0,
        ..out
    };
    let fit = gated.fit(&ex.arms, &ex.props, &[], None);
    assert!(fit.cuts[1].is_none(), "below the effective size");
    assert!(fit.cuts[0].is_some());
    assert_eq!(fit.agg.weights[1], 0.0);
    // and the test is then the one-cut test of G>=1
    let (a0, e0) = (ex.arms[0].as_ref().unwrap(), ex.props[0].as_ref().unwrap());
    let t1 = estimate_overlap(&y, a0, e0, None);
    let want = t1.z(t1.ij_var()).abs();
    assert!((fit.agg.z_wald.abs() - want).abs() <= 1e-9 * want);
}

/// A split that the covariates nearly decide is not compared, for the tests
/// nor for an effect's shape, however even its tiny weights are.
#[test]
fn a_split_the_covariates_decide_is_not_compared() {
    let (_, out, mut ex) = trim_case();
    let a = ex.arms[0].clone().unwrap();
    set_e(&mut ex.props, 0, |e| {
        for (e, &a) in e.iter_mut().zip(&a) {
            *e = if a { 0.9995 } else { 0.0005 };
        }
    });
    let e = ex.props[0].as_deref().unwrap();
    assert!(Overlap::new(&a, e).ess > out.min_arm_ess);
    assert!(out.fit(&ex.arms, &ex.props, &[], None).cuts[0].is_none());
    let (_, contrasts) = out.contrasts([Some((&a[..], e))].into_iter(), &[], None);
    assert!(contrasts[0].is_none());
}

/// A later round gives every variant the selected genotypes as factors, and
/// leaves out the samples that miss one of their calls.
#[test]
fn a_later_round_adjusts_for_the_selected_genotypes() {
    let (y, g, w) = three_traits(600, 20);
    let s = [10, 11, 250, 599];
    let mut gm = g.clone();
    for &i in &s {
        gm[(i, 3)] = f64::NAN;
    }
    gm[(40, 0)] = f64::NAN;
    let prm = hajek();
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&gm, &confounders);
    let ym = Masked::<DMatrix<f64>>::from_nan(&y).unwrap();
    let out = Outcome::new(&ym, 0, &prm).unwrap();
    let round = |starts, selected: &[usize]| {
        round_fits(
            &RoundInputs::new(&shared, selected),
            starts,
            &[&out],
            &[None],
        )
    };
    let (first, starts) = round(None, &[]);
    let (fits, _) = round(Some(&starts[..]), &[3, 12]);
    assert_eq!(shared.left_out(&[3, 12], Some(0)), [10, 11, 40, 250, 599]);
    // variant 0, written out: cells of the two genotypes as 0/1 columns of W
    let one_hot = DMatrix::from_fn(600, 6, |i, c| match c {
        0 | 1 => w[(i, c)],
        2 | 3 => f64::from(u8::from(shared.col(3)[i] == (c - 1) as f64)),
        _ => f64::from(u8::from(shared.col(12)[i] == (c - 3) as f64)),
    });
    let folds = Arc::new(confounders.base.folds().clone());
    let designs = FoldDesigns::new(&one_hot, folds);
    let left_out = shared.left_out(&[3, 12], Some(0));
    let arms = shared.arms(0, &left_out);
    let props =
        (shared.propensities(&arms, None, &designs, &left_out)).map(|fit| fit.map(|fit| fit.e));
    let want = out.fit(&arms, &props, &left_out, None);
    let mut estimated = 0;
    for c in 0..NUM_CUTS {
        let (Some((a, _)), Some((b, v))) = (fits[0][0].cuts[c], want.cuts[c]) else {
            assert!(fits[0][0].cuts[c].is_none() && want.cuts[c].is_none());
            continue;
        };
        // the columns' scale changes the small ridge
        assert!((a - b).abs() < 0.02 * v.sqrt(), "cut {c}: {a} {b}");
        estimated += 1;
    }
    assert!(estimated > 0);
    // and it is not the first round's
    assert_ne!(
        fits[0][0].cuts[0].unwrap().0,
        first[0][0].cuts[0].unwrap().0
    );
}

#[test]
fn a_cut_thinned_by_left_out_samples_is_not_fitted() {
    let (_, g, w) = three_traits(600, 20);
    let prm = params();
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&g, &confounders);
    let (j, c) = (0..20)
        .flat_map(|j| (0..NUM_CUTS).map(move |c| (j, c)))
        .find(|&(j, c)| shared.cut_ok[j][c])
        .unwrap();
    // leave out all but min_arm - 1 of the exposed samples
    let exposed: Vec<usize> = (0..600).filter(|&i| exposed(g[(i, j)], c)).collect();
    let left_out = &exposed[prm.min_arm - 1..];
    assert!(shared.arms(j, &[])[c].is_some());
    assert!(shared.arms(j, left_out)[c].is_none());
}

#[test]
fn a_cut_with_a_thin_observed_arm_is_left_out() {
    let (mut y, g, w) = three_traits(600, 20);
    // variant 0's usable cut with the fewest exposed samples
    let prm = params();
    let confounders = Confounders::new(&w, &prm);
    let shared = Shared::new(&g, &confounders);
    let c = (0..NUM_CUTS).rev().find(|&c| shared.cut_ok[0][c]).unwrap();
    // trait 2 is missing at every exposed sample of that cut
    for i in 0..600 {
        if exposed(g[(i, 0)], c) {
            y[(i, 2)] = f64::NAN;
        }
    }
    let res = fit_natto_traits(&y, &g, &w, &prm).unwrap();
    let res = res[2].as_ref().unwrap();
    for st in &res.history {
        assert!(st.theta_cut[c][0].is_nan(), "cut {c} kept");
        assert!(st.theta.iter().all(|v| v.is_finite()));
        assert!(st.z_wald.iter().all(|v| v.is_finite()));
    }
    assert!(res.pip.iter().all(|v| v.is_finite()));
}

#[test]
fn unusable_traits_are_skipped_without_stopping_the_others() {
    let (mut y, g, w) = three_traits(600, 20);
    y.column_mut(1).fill(2.5); // constant
    for i in 0..600 {
        if i >= 5 {
            y[(i, 2)] = f64::NAN; // 5 observed
        }
    }
    let res = fit_natto_traits(&y, &g, &w, &params()).unwrap();
    assert!(res[0].is_ok());
    let e1 = res[1].as_ref().unwrap_err().to_string();
    assert!(e1.contains("constant"), "{e1}");
    let e2 = res[2].as_ref().unwrap_err().to_string();
    assert!(e2.contains("observed"), "{e2}");
    let alone = fit_natto(
        &y.column(0).iter().copied().collect::<Vec<f64>>(),
        &g,
        &w,
        &params(),
    )
    .unwrap();
    assert_same(res[0].as_ref().unwrap(), &alone);
}

#[test]
fn rare_homozygote_cut_dropped() {
    let mut g = vec![0.0; 100];
    for v in g.iter_mut().take(40) {
        *v = 1.0;
    }
    g[0] = 2.0;
    let fold: Vec<usize> = (0..100).map(|i| i % 5).collect();
    assert_eq!(
        usable_cuts(&g, &[], &Folds::new(&fold, 5), 10),
        [true, false]
    );
}

/// The residuals a trait leaves: none of a confounder it depends on in any
/// shape, missing values still missing; with the Hájek contrast, the trait.
#[test]
fn residuals_are_free_of_the_confounders() {
    use rand_distr::{Distribution, StandardNormal};
    let mut rng = StdRng::seed_from_u64(21);
    let n = 600;
    let w: DMatrix<f64> = DMatrix::from_fn(n, 1, |_, _| StandardNormal.sample(&mut rng));
    let shape = |i: usize| w[(i, 0)].powi(2);
    let mut y = DMatrix::from_fn(n, 2, |i, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        shape(i) + e
    });
    y[(3, 1)] = f64::NAN;
    let params = NattoParams::default();
    let resid = NattoTraits::new(&y, &w, &params).unwrap().residuals();
    assert!(resid[(3, 1)].is_nan() && resid[(3, 0)].is_finite());
    let correlation = |m: &DMatrix<f64>| {
        let rows: Vec<usize> = (0..n).filter(|&i| i != 3).collect();
        let (a, b) = (
            m.select_rows(&rows),
            DMatrix::from_fn(n - 1, 1, |r, _| shape(rows[r])),
        );
        let centred = |v: nalgebra::DVector<f64>| v.add_scalar(-v.mean()).normalize();
        centred(a.column(0).into_owned()).dot(&centred(b.column(0).into_owned()))
    };
    assert!(correlation(&y) > 0.7, "{}", correlation(&y));
    assert!(correlation(&resid).abs() < 0.12, "{}", correlation(&resid));
    let hajek = NattoParams {
        estimator: Estimator::Hajek,
        ..params
    };
    let same = NattoTraits::new(&y, &w, &hajek).unwrap().residuals();
    assert!(same
        .iter()
        .zip(&y)
        .all(|(a, b)| a == b || (a.is_nan() && b.is_nan())));
}
