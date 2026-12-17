//! fit-mtsusie's block fit: covariates regressed out of the traits and the
//! genotypes, multi-trait SuSiE, and its results per trait.

use fqtl_rs::finemap::result::BlockFitResult;
use fqtl_rs::susie::ibss::IbssParams;
use fqtl_rs::susie::individual::{
    estimate_trait_correlation, fit_block_mt_susie, fit_block_susie, remove_covariate_effects,
    unusable_traits, MtBlockFit,
};
use fqtl_rs::susie::multi_trait::{fit_mt_susie_given_covariates, MtSusieParams};
use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

fn normal(rng: &mut StdRng) -> f64 {
    StandardNormal.sample(rng)
}

/// Two covariates, 20 variants whose allele frequency follows the first one,
/// and four traits moved by both. Variant 6 adds 0.6 per allele to traits 0,
/// 1 and 2; variant 14 takes 0.7 from trait 2.
fn data(n: usize, seed: u64) -> (DMatrix<f32>, DMatrix<f64>, DMatrix<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut rng));
    let x = DMatrix::from_fn(n, 20, |i, _| {
        let f = 1.0 / (1.0 + (-0.8 * w[(i, 0)]).exp());
        f32::from((rng.random::<f64>() < f) as u8 + (rng.random::<f64>() < f) as u8)
    });
    let y = DMatrix::from_fn(n, 4, |i, t| {
        let shared = if t < 3 { 0.6 } else { 0.0 };
        let own = if t == 2 { -0.7 } else { 0.0 };
        shared * f64::from(x[(i, 6)]) + own * f64::from(x[(i, 14)]) + 1.5 * w[(i, 0)]
            - 0.5 * w[(i, 1)]
            + normal(&mut rng)
    });
    (x, y, w)
}

fn fit(x: &DMatrix<f32>, y: &DMatrix<f64>, w: &DMatrix<f64>) -> MtBlockFit {
    fit_block_mt_susie(x, y, w, &MtSusieParams::default()).unwrap()
}

fn assert_close(a: &DMatrix<f32>, b: &DMatrix<f32>, tol: f32, what: &str) {
    assert_eq!(a.shape(), b.shape(), "{what}");
    for (a, b) in a.iter().zip(b.iter()) {
        let same = (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * (1.0 + b.abs());
        assert!(same, "{what}: {a} vs {b}");
    }
}

fn assert_same_fit(a: &BlockFitResult, b: &BlockFitResult, tol: f32) {
    assert_close(&a.pip, &b.pip, tol, "pip");
    assert_close(&a.posterior_mean, &b.posterior_mean, tol, "posterior mean");
    assert_close(&a.posterior_se, &b.posterior_se, tol, "posterior se");
    let members = |f: &BlockFitResult| -> Vec<Vec<(usize, Vec<usize>)>> {
        (f.credible_sets.iter())
            .map(|sets| {
                sets.iter()
                    .map(|s| (s.effect, s.members.iter().map(|m| m.0).collect()))
                    .collect()
            })
            .collect()
    };
    assert_eq!(members(a), members(b), "credible sets");
}

/// With one trait, no prior weight on no effect and a fixed prior variance,
/// the block fit is fit-susie's, also with missing calls and traits.
#[test]
fn one_trait_is_fit_susie() {
    let (mut x, y, w) = data(400, 1);
    let mut y = y.columns(2, 1).into_owned();
    for i in (0..400).step_by(7) {
        x[(i, 6)] = f32::NAN;
        y[((i + 3) % 400, 0)] = f64::NAN;
    }
    let susie = IbssParams {
        num_components: 5,
        estimate_prior_variance: false,
        ..IbssParams::default()
    };
    let (want, want_z) = fit_block_susie(&x, &y, &w, &susie).unwrap();
    let params = MtSusieParams {
        null_prior: 0.0,
        ..MtSusieParams::default()
    };
    let got = fit_block_mt_susie(&x, &y, &w, &params).unwrap();
    assert_same_fit(&got.fit, &want, 1e-5);
    assert_close(&got.z, &want_z, 1e-6, "z");
    let any = DMatrix::from_column_slice(20, 1, &got.pip_any);
    assert_close(&any, &want.pip, 1e-5, "any trait is the trait");
    assert_eq!(want.credible_sets[0].len(), 2, "both variants found");
}

/// Whatever the covariates add, to the traits or to the genotypes, changes
/// nothing: they are regressed out of both.
#[test]
fn covariates_are_regressed_out_of_both_sides() {
    let (x, y, w) = data(400, 2);
    let want = fit(&x, &y, &w);
    let moved_y = &y + &w * DMatrix::from_fn(2, 4, |k, t| 2.0 * k as f64 - t as f64);
    let got = fit(&x, &moved_y, &w);
    assert_same_fit(&got.fit, &want.fit, 1e-4);
    let moved_x = DMatrix::from_fn(400, 20, |i, j| x[(i, j)] + 0.3 * w[(i, 0)] as f32);
    let got = fit(&moved_x, &y, &w);
    assert_same_fit(&got.fit, &want.fit, 1e-3);
}

/// A shared effect is one effect: its set has the same number on every trait
/// it acts on and none on the other; effects are per allele.
#[test]
fn a_shared_effect_is_one_set_on_its_traits() {
    let (x, y, w) = data(600, 3);
    let got = fit(&x, &y, &w);
    let set_of = |t: usize, j: usize| {
        (got.fit.credible_sets[t].iter())
            .find(|s| s.members.iter().any(|m| m.0 == j))
            .map(|s| s.effect)
    };
    let shared = set_of(0, 6).expect("a set on trait 0");
    assert_eq!(set_of(1, 6), Some(shared));
    assert_eq!(set_of(2, 6), Some(shared));
    assert_eq!(set_of(0, 14), None);
    assert!(set_of(2, 14).is_some_and(|l| l != shared));
    assert!(got.fit.credible_sets[3].is_empty(), "trait 3 is unaffected");
    for (t, j, b) in [(0, 6, 0.6), (1, 6, 0.6), (2, 6, 0.6), (2, 14, -0.7)] {
        assert!(got.fit.pip[(j, t)] > 0.95, "trait {t} variant {j}");
        let (mean, se) = (got.fit.posterior_mean[(j, t)], got.fit.posterior_se[(j, t)]);
        assert!((mean - b).abs() < 4.0 * se, "{mean} ({se}) vs {b}");
        assert!((0.03..0.12).contains(&se), "se {se}");
    }
    // the variant acts on some trait at least as surely as on any one
    for t in 0..4 {
        for j in 0..20 {
            assert!(got.pip_any[j] >= got.fit.pip[(j, t)] - 1e-6);
        }
    }
}

/// A trait's credible set is of variables acting on it: none where the
/// probability falls short of the coverage, even in a block of copies of one
/// variant, whose sets are all pure.
#[test]
fn a_null_block_of_one_variants_copies_has_no_set() {
    let (x, _, w) = data(300, 4);
    let mut rng = StdRng::seed_from_u64(5);
    let copies = DMatrix::from_fn(300, 12, |i, _| x[(i, 6)]);
    let y = DMatrix::from_fn(300, 4, |_, _| normal(&mut rng));
    let got = fit(&copies, &y, &w);
    assert!(got.fit.credible_sets.iter().all(Vec::is_empty));
}

/// The typical correlation left between traits: of either sign, free of the
/// covariates' and of sampling noise.
#[test]
fn the_trait_correlation_is_what_the_covariates_leave() {
    let n = 400;
    let mut rng = StdRng::seed_from_u64(6);
    let w = DMatrix::from_fn(n, 2, |_, _| normal(&mut rng));
    let u: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let mut traits = |rho: f64| {
        DMatrix::from_fn(n, 8, |i, t| {
            let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
            let e = rho.sqrt() * sign * u[i] + (1.0 - rho).sqrt() * normal(&mut rng);
            if i % 5 == t % 5 {
                f64::NAN
            } else {
                e + 3.0 * w[(i, 0)]
            }
        })
    };
    let (none, half) = (traits(0.0), traits(0.5));
    let r = estimate_trait_correlation(&none, &w).unwrap().typical;
    assert!(r < 0.07, "independent: {r}");
    let r = estimate_trait_correlation(&half, &w).unwrap().typical;
    assert!((r - 0.5).abs() < 0.06, "alternating signs: {r}");
    let r = estimate_trait_correlation(&none, &DMatrix::zeros(n, 0))
        .unwrap()
        .typical;
    assert!(r > 0.8, "covariate left in: {r}");
    let one = none.columns(0, 1).into_owned();
    assert_eq!(estimate_trait_correlation(&one, &w).unwrap().typical, 0.0);
}

/// An effect on a block of copies of one variant has one set, of them all,
/// though absent effects before it would also list them all.
#[test]
fn a_set_of_every_variant_is_reported() {
    let (x, _, w) = data(400, 7);
    let mut rng = StdRng::seed_from_u64(8);
    let copies = DMatrix::from_fn(400, 10, |i, _| x[(i, 6)]);
    let y = DMatrix::from_fn(400, 3, |i, _| 0.8 * f64::from(x[(i, 6)]) + normal(&mut rng));
    let got = fit(&copies, &y, &w);
    for sets in &got.fit.credible_sets {
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].members.len(), 10);
    }
}

/// A trait that cannot be fitted is an error, not a silent zero.
#[test]
fn an_unusable_trait_is_refused() {
    let (x, y, w) = data(400, 9);
    let mut with = y.insert_column(1, f64::NAN);
    with[(0, 1)] = 1.0;
    with[(1, 1)] = 2.0;
    let err = fit_block_mt_susie(&x, &with, &w, &MtSusieParams::default());
    let err = err.err().expect("refused").to_string();
    assert!(err.contains("trait 1"), "{err}");
}

/// A trait that is constant, or is but for rounding, has no variance to
/// explain: what the covariates leave of it is rounding too. Its scale does
/// not matter.
#[test]
fn a_constant_trait_is_refused() {
    let (_, y, w) = data(400, 9);
    let rounded = DVector::from_fn(400, |i, _| 3.7 * (1.0 + (i % 3) as f64 * f64::EPSILON));
    let columns = [DVector::from_element(400, 3.7), rounded, y.column(0) * 1e-9];
    let skipped = unusable_traits(&DMatrix::from_columns(&columns), &w);
    let which: Vec<usize> = skipped.iter().map(|(t, _)| *t).collect();
    assert_eq!(which, [0, 1], "{skipped:?}");
}

/// Traits observed in different individuals, the covariates driving both
/// them and the genotypes: the shared variant is found on its traits and
/// nothing else is.
#[test]
fn traits_observed_in_different_individuals_are_fitted_together() {
    let (x, mut y, w) = data(600, 10);
    for i in 0..600 {
        for t in 0..4 {
            if (i + t) % 3 == 0 {
                y[(i, t)] = f64::NAN;
            }
        }
    }
    let got = fit(&x, &y, &w);
    for t in 0..4 {
        let causal: &[usize] = [&[6][..], &[6], &[6, 14], &[]][t];
        for j in 0..20 {
            let pip = got.fit.pip[(j, t)];
            assert_eq!(
                pip > 0.9,
                causal.contains(&j),
                "trait {t} variant {j}: {pip}"
            );
        }
    }
}

/// Two effects, each on its own trait, keep their own numbers there.
#[test]
fn effects_of_different_traits_have_different_numbers() {
    let (x, _, w) = data(400, 11);
    let mut rng = StdRng::seed_from_u64(12);
    let y = DMatrix::from_fn(400, 2, |i, t| {
        [1.2, 0.7][t] * f64::from(x[(i, [14, 6][t])]) + normal(&mut rng)
    });
    let sets = fit(&x, &y, &w).fit.credible_sets;
    assert_eq!((sets[0].len(), sets[1].len()), (1, 1));
    assert_ne!(sets[0][0].effect, sets[1][0].effect);
}

/// Traits observed in different individuals, trait 1 in few of them and all
/// on one side of a covariate: each trait's statistics are those of the
/// genotypes with the covariates regressed out in its own individuals.
#[test]
fn each_trait_has_its_own_individuals_covariate_fit() {
    let (n, c) = (300, 12);
    let mut rng = StdRng::seed_from_u64(13);
    let w = DMatrix::from_fn(n, c, |_, _| normal(&mut rng));
    let x = DMatrix::from_fn(n, 8, |i, _| w[(i, 0)] + normal(&mut rng));
    let y = DMatrix::from_fn(n, 2, |i, t| {
        let e = normal(&mut rng);
        if t == 1 && (w[(i, 0)] < 0.5 || i % 2 == 0) {
            f64::NAN
        } else {
            0.8 * x[(i, 3)] + 2.0 * w[(i, 1)] + e
        }
    });
    let params = MtSusieParams {
        num_components: 1,
        max_iter: 1,
        ..MtSusieParams::default()
    };
    let got = fit_mt_susie_given_covariates(&x, &y, &w, &params).unwrap();
    for t in 0..2 {
        let rows: Vec<usize> = (0..n).filter(|&i| !y[(i, t)].is_nan()).collect();
        assert!(t == 0 || (25..70).contains(&rows.len()), "{}", rows.len());
        let own = |m: &DMatrix<f64>| {
            remove_covariate_effects(&m.select_rows(&rows), &w.select_rows(&rows)).unwrap()
        };
        let (xt, yt) = (own(&x), own(&y.select_columns(&[t])));
        let var = yt.norm_squared() / (rows.len() - 1) as f64;
        for j in 0..8 {
            let precision = xt.column(j).norm_squared() / var + 1.0 / (0.2 * var);
            let mean = xt.column(j).dot(&yt.column(0)) / var / precision;
            let (mu, s2) = (got.mu[0][(j, t)], got.s2[0][(j, t)]);
            assert!((mu - mean).abs() < 1e-9, "trait {t} {j}: {mu} vs {mean}");
            assert!((s2 * precision - 1.0).abs() < 1e-9, "trait {t} variant {j}");
        }
    }
}

/// The ELBO never falls, whichever individuals each trait misses: every
/// statistic is of the same per-trait design.
#[test]
fn the_elbo_rises_with_traits_observed_in_different_individuals() {
    let (x, mut y, w) = data(300, 14);
    for i in 0..300 {
        for t in 1..4 {
            if w[(i, 0)] > 0.6 - 0.4 * t as f64 {
                y[(i, t)] = f64::NAN;
            }
        }
    }
    let x = x.map(f64::from);
    let params = MtSusieParams {
        tol: 1e-10,
        ..MtSusieParams::default()
    };
    let got = fit_mt_susie_given_covariates(&x, &y, &w, &params).unwrap();
    assert!(got.elbo_trace.len() > 3);
    for s in got.elbo_trace.windows(2) {
        assert!(s[1] >= s[0] - 1e-8, "{} then {}", s[0], s[1]);
    }
}

/// A few near-copies among many unrelated traits hardly move the typical
/// correlation; the closest pair shows them.
#[test]
fn the_closest_pair_of_traits_is_found() {
    let mut rng = StdRng::seed_from_u64(15);
    let mut y = DMatrix::from_fn(300, 30, |_, _| normal(&mut rng));
    for i in 0..300 {
        y[(i, 20)] = -y[(i, 4)] + 0.3 * normal(&mut rng);
    }
    let r = estimate_trait_correlation(&y, &DMatrix::zeros(300, 0)).unwrap();
    assert!(r.typical < 0.1, "{}", r.typical);
    let (s, t, size) = r.closest.unwrap();
    assert_eq!((s, t), (4, 20));
    assert!((size - 0.96).abs() < 0.03, "{size}");
}
