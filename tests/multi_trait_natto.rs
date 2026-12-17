//! Multi-trait NATTO (`fqtl_rs::natto::fit_mt_natto`): with one trait it is
//! fit-natto, and separates unlinked effects; it tells a shared effect from a trait-specific one,
//! finds shared effects no trait shows alone, and is quiet without effects.

use fqtl_rs::natto::{
    fit_mt_natto, fit_natto, MtNattoParams, MtNattoResult, NattoParams, NattoTraits,
};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// The values to compare exactly, NaN with NaN.
fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|v| v.to_bits()).collect()
}

/// Dosages (n × p) in LD (neighbours share half their alleles' draws), one
/// confounder, and `m` traits with effects `b` (variant, trait, size).
fn data(
    (n, p, m): (usize, usize, usize),
    b: &[(usize, usize, f64)],
    seed: u64,
) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let w: DMatrix<f64> = DMatrix::from_fn(n, 1, |_, _| StandardNormal.sample(&mut rng));
    let mut g = DMatrix::zeros(n, p);
    for i in 0..n {
        for _ in 0..2 {
            let mut u: f64 = rng.random();
            for j in 0..p {
                if rng.random::<f64>() < 0.5 {
                    u = rng.random();
                }
                g[(i, j)] += f64::from(u8::from(u < 0.35 + 0.05 * w[(i, 0)].tanh()));
            }
        }
    }
    let mut y = DMatrix::from_fn(n, m, |i, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        e + 0.4 * w[(i, 0)]
    });
    for &(j, t, size) in b {
        for i in 0..n {
            y[(i, t)] += size * g[(i, j)];
        }
    }
    (y, g, w)
}

fn fit(y: &DMatrix<f64>, g: &DMatrix<f64>, w: &DMatrix<f64>) -> MtNattoResult {
    fit_mt_natto(y, g, w, &MtNattoParams::default()).unwrap()
}

fn top(alpha: &[f64]) -> usize {
    (0..alpha.len())
        .max_by(|&a, &b| alpha[a].total_cmp(&alpha[b]))
        .unwrap()
}

/// With one trait, joint NATTO is fit-natto to the bit: every round, effect and
/// posterior, whatever the trait prior; with effects in LD, missing values,
/// and no effect.
#[test]
fn one_trait_is_fit_natto_exactly() {
    let cases = [
        vec![(6, 0, 0.6), (22, 0, -0.6)],
        vec![(6, 0, 0.5), (8, 0, 0.5)],
        vec![(12, 0, 0.2)],
        vec![],
    ];
    for (seed, b) in cases.iter().enumerate() {
        let (mut y, mut g, w) = data((400, 30, 1), b, 100 + seed as u64);
        for i in (0..400).step_by(50) {
            y[(i, 0)] = f64::NAN;
            g[(i + 1, 6)] = f64::NAN;
        }
        let one = fit_natto(y.as_slice(), &g, &w, &NattoParams::default()).unwrap();
        for trait_prior in [0.1, 0.5, 1.0] {
            let params = MtNattoParams {
                trait_prior,
                ..MtNattoParams::default()
            };
            let mt = fit_mt_natto(&y, &g, &w, &params).unwrap();
            assert_eq!(mt.alpha, one.alpha);
            assert_eq!(mt.credible_sets, one.credible_sets);
            assert_eq!(
                (mt.trait_pip(0), mt.pip_any()),
                (one.pip.clone(), one.pip.clone())
            );
            assert_eq!(mt.adjusted(0), (one.theta.clone(), one.theta_se.clone()));
            assert_eq!(mt.trait_credible_sets(0), one.credible_sets);
            assert!(mt.trait_prob(0).iter().all(|&p| p == 1.0));
            let rounds = (mt.first.iter())
                .chain(mt.selecting.iter().flatten())
                .chain(mt.last.iter().filter(|_| !mt.alpha.is_empty()));
            assert_eq!(rounds.clone().count(), one.history.len());
            for (a, b) in rounds.zip(&one.history) {
                assert_eq!(bits(&a.z), bits(&b.z));
                assert_eq!((&a.theta, &a.se), (&b.theta, &b.se));
            }
        }
    }
}

/// Each of two unlinked variants gets a set of its own, however close their
/// evidence.
#[test]
fn unlinked_effects_are_separated() {
    for seed in 0..5 {
        let (y, g, w) = data((500, 30, 1), &[(6, 0, 0.6), (22, 0, -0.6)], seed);
        let mt = fit(&y, &g, &w);
        for (v, other) in [(6, 22), (22, 6)] {
            let with: Vec<_> = (mt.credible_sets.iter())
                .filter(|cs| cs.contains(&v))
                .collect();
            assert!(
                with.len() == 1 && !with[0].contains(&other),
                "seed {seed}: {:?}",
                mt.credible_sets
            );
        }
        assert!(mt.settled);
    }
}

#[test]
fn a_shared_effect_and_a_trait_specific_one_are_told_apart() {
    let mut b: Vec<_> = (0..4).map(|t| (6, t, 0.5)).collect();
    b.push((22, 2, 0.7));
    let (y, g, w) = data((500, 30, 4), &b, 11);
    let r = fit(&y, &g, &w);
    assert_eq!(r.alpha.len(), 2);
    let on = |v: usize| r.alpha.iter().position(|a| top(a) == v).unwrap();
    let (shared, own) = (on(6), on(22));
    for t in 0..4 {
        assert!(r.gamma[shared][(6, t)] > 0.9, "trait {t}");
        assert_eq!(r.gamma[own][(22, t)] > 0.5, t == 2, "trait {t}");
    }
    let pip = r.trait_pip(2);
    assert!(pip[6] > 0.8 && pip[22] > 0.8);
    // against an even prior, a z near 0 takes a trait to about 0.3
    assert!(r.trait_pip(0)[22] < 0.5);
}

/// Each trait's part of a joint fit: its weights are `alpha gamma`, and it
/// holds an effect's credible set only where the effect acts on it with the
/// coverage's probability; every effect is reported on every trait.
#[test]
fn each_traits_part_of_a_fit() {
    let mut b: Vec<_> = (0..3).map(|t| (6, t, 0.5)).collect();
    b.push((22, 2, 0.7));
    let (y, g, w) = data((600, 30, 4), &b, 11);
    let r = fit(&y, &g, &w);
    let parts = r.clone().into_traits();
    assert_eq!((parts.len(), r.alpha.len()), (4, 2));
    let (mut held, mut empty) = (0, 0);
    for (t, part) in parts.iter().enumerate() {
        assert_eq!(part.alpha, r.trait_weights(t));
        assert_eq!(part.pip, r.trait_pip(t));
        assert_eq!(
            (&part.theta, &part.theta_se),
            (&r.adjusted(t).0, &r.adjusted(t).1)
        );
        // the first round, one per effect, and the last, all this trait's
        let rounds: Vec<_> = std::iter::once(&r.first[t])
            .chain(r.selecting.iter().map(|s| &s[t]))
            .chain([&r.last[t]])
            .collect();
        assert_eq!(part.history.len(), rounds.len());
        for (a, b) in part.history.iter().zip(rounds) {
            assert_eq!(bits(&a.z), bits(&b.z));
        }
        for (l, e) in part.effects.iter().enumerate() {
            let acts = b.iter().any(|&(j, s, _)| (j, s) == (e.variant, t));
            assert_eq!(e.variant, r.credible_sets[l][0]);
            assert_eq!(e.trait_prob > 0.95, acts, "trait {t}, {}", e.variant);
            assert_eq!(e.modes[..3], r.shapes[l].modes[..3]);
            assert_eq!(e.copies.one, r.shapes[l].copies[t].one);
            let there: f64 = r.alpha[l].iter().sum();
            let cs = &part.credible_sets[l];
            let covered: f64 = cs.iter().map(|&j| part.alpha[l][j]).sum();
            if cs.is_empty() {
                assert!(!acts, "trait {t}, {}", e.variant);
                empty += 1;
            } else {
                assert!(acts && covered >= 0.95 * there);
                assert_eq!(cs[0], e.variant);
                held += 1;
            }
        }
    }
    assert_eq!((held, empty), (4, 4));
}

/// An effect too weak for any trait alone, on every trait.
#[test]
fn traits_together_find_what_none_finds_alone() {
    let (n, p, m) = (300, 30, 6);
    let (mut together, mut alone) = (0, 0);
    for seed in 0..10 {
        let b: Vec<_> = (0..m).map(|t| (12, t, 0.3)).collect();
        let (y, g, w) = data((n, p, m), &b, 100 + seed);
        let r = fit(&y, &g, &w);
        together += usize::from(r.credible_sets.iter().any(|cs| cs.contains(&12)));
        for t in 0..m {
            let one = DMatrix::from_column_slice(n, 1, y.column(t).as_slice());
            let r = fit(&one, &g, &w);
            alone += usize::from(r.credible_sets.iter().any(|cs| cs.contains(&12)));
        }
    }
    assert!(together >= 9, "{together} of 10");
    assert!(alone <= 30, "{alone} of 60");
}

/// Without effects, one enters when the joint test of some variant passes by
/// chance: at the cutoff's level over the variants, at most one data set in
/// twenty, however many traits.
#[test]
fn no_effects_no_credible_sets() {
    let mut found = 0;
    for seed in 0..60 {
        let (y, g, w) = data((200, 20, 5), &[], 1000 + seed);
        found += usize::from(!fit(&y, &g, &w).alpha.is_empty());
    }
    // 3 expected at most, and three standard errors
    assert!(found <= 8, "{found} of 60");
}

/// A trait's missing values, and a missing call, leave the other traits'
/// first round alone; a trait that cannot be fitted is an error.
#[test]
fn missing_values_and_unusable_traits() {
    let (mut y, g, w) = data((400, 20, 3), &[(5, 0, 0.6), (5, 1, 0.6)], 5);
    let full = fit(&y, &g, &w);
    for i in (0..400).step_by(3) {
        y[(i, 1)] = f64::NAN;
    }
    let part = fit(&y, &g, &w);
    assert_eq!(full.first[0].z, part.first[0].z);
    assert_ne!(full.first[1].z, part.first[1].z);
    assert_eq!(top(&part.alpha[0]), 5);
    y.column_mut(2).fill(1.0);
    let e = fit_mt_natto(&y, &g, &w, &MtNattoParams::default()).unwrap_err();
    assert!(format!("{e:#}").contains("trait 2"), "{e:#}");
}

/// The same fit for any order of the traits.
#[test]
fn the_order_of_the_traits_does_not_matter() {
    let (y, g, w) = data((400, 20, 3), &[(5, 0, 0.5), (5, 2, 0.5), (14, 1, 0.7)], 8);
    let a = fit(&y, &g, &w);
    let b = fit(&y.select_columns(&[2, 0, 1]), &g, &w);
    assert_eq!(a.alpha.len(), b.alpha.len());
    for (s, t) in [(2, 0), (0, 1), (1, 2)] {
        for (u, v) in a.trait_pip(s).iter().zip(&b.trait_pip(t)) {
            assert!((u - v).abs() < 1e-9);
        }
    }
}

/// Each effect's shape: the effects of one and two copies, confounded and
/// beside another effect, and the split that carries one that has a split.
#[test]
fn an_effects_shape_is_reported() {
    // the effect of 0, 1 and 2 copies, and its split
    let shapes = [
        ([0.0, 0.5, 1.0], None),
        ([0.0, 0.8, 0.8], Some(0)),
        ([0.0, 0.0, 0.8], Some(1)),
        ([0.0, 0.8, 0.0], Some(2)),
    ];
    for (k, (h, split)) in shapes.into_iter().enumerate() {
        // trait 1 is not affected
        let (mut y, g, w) = data(
            (2000, 30, 2),
            &[(22, 0, -0.4), (22, 1, -0.4)],
            40 + k as u64,
        );
        for i in 0..2000 {
            y[(i, 0)] += h[g[(i, 8)] as usize];
        }
        let r = fit(&y, &g, &w);
        let l = r.credible_sets.iter().position(|cs| cs[0] == 8).unwrap();
        let shape = &r.shapes[l];
        for (t, want) in [(0, h), (1, [0.0; 3])] {
            let c = shape.copies[t];
            for ((b, se), want) in [(c.one, want[1]), (c.two, want[2])] {
                assert!(se > 0.0 && se < 0.15, "shape {k}, trait {t}: {c:?}");
                assert!((b - want).abs() < 4.0 * se, "shape {k}, trait {t}: {c:?}");
            }
        }
        let total: f64 = shape.modes[..3].iter().sum();
        assert!((total - 1.0).abs() < 1e-9 && shape.modes[3].is_nan());
        if let Some(s) = split {
            assert!(shape.modes[s] > 0.9, "shape {k}: {:?}", shape.modes);
        } else {
            assert!(shape.modes[2] < 0.1, "{:?}", shape.modes);
        }
    }
}

/// No sample with one copy, as of inbred lines: the effect of two copies is
/// the second cut's, and that of one copy unknown.
#[test]
fn without_heterozygotes_the_effect_of_two_copies_is_known() {
    let mut rng = StdRng::seed_from_u64(9);
    let n = 600;
    let g = DMatrix::from_fn(n, 10, |_, _| {
        2.0 * f64::from(u8::from(rng.random::<f64>() < 0.3))
    });
    let y = DMatrix::from_fn(n, 1, |i, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        e + 0.4 * g[(i, 4)]
    });
    let r = fit(&y, &g, &DMatrix::zeros(n, 0));
    assert_eq!(r.credible_sets[0][0], 4);
    let c = r.shapes[0].copies[0];
    assert!(c.one.0.is_nan() && c.one.1.is_nan(), "{c:?}");
    assert!(
        c.two.1 > 0.0 && (c.two.0 - 0.8).abs() < 4.0 * c.two.1,
        "{c:?}"
    );
}

/// A trait with too few values to test a variant on says nothing of its effect
/// there, which keeps its prior: mean 0, and the prior's variance.
#[test]
fn an_untested_trait_keeps_the_prior_effect() {
    let (mut y, g, w) = data((600, 20, 3), &[(6, 0, 0.6), (6, 1, 0.6)], 21);
    for i in 35..600 {
        y[(i, 2)] = f64::NAN;
    }
    let r = fit(&y, &g, &w);
    assert!(!r.alpha.is_empty());
    let weights = r.trait_weights(2);
    let values = y.view((0, 2), (35, 1));
    let prior_var = NattoParams::default().prior_sd_ratio.powi(2) * values.variance();
    let traits = r.into_traits();
    assert!(traits[2].first().selectable.iter().all(|ok| !ok));
    for j in 0..20 {
        let weight: f64 = weights.iter().map(|w| w[j]).sum();
        let want = (weight * prior_var).sqrt();
        let got = traits[2].posterior_se[j];
        assert!(
            (got - want).abs() <= 1e-9 * want,
            "variant {j}: {got} {want}"
        );
        assert_eq!(traits[2].posterior_mean[j], 0.0);
    }
}

/// Traits made ready once fit every block of variants as they would from
/// scratch, also one with missing calls, and whatever was fitted before.
#[test]
fn every_block_is_fitted_as_if_alone() {
    let (mut y, mut g, w) = data((400, 24, 3), &[(6, 0, 0.6), (18, 1, 0.6)], 31);
    for i in (0..400).step_by(7) {
        y[(i, 1)] = f64::NAN;
    }
    g[(3, 6)] = f64::NAN;
    let params = MtNattoParams::default();
    let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
    for start in [0, 12, 0] {
        let block = g.columns(start, 12).into_owned();
        let got = traits.fit_together(&block, params.trait_prior).unwrap();
        let want = fit_mt_natto(&y, &block, &w, &params).unwrap();
        assert!(!want.alpha.is_empty());
        assert_eq!(got.alpha, want.alpha);
        assert_eq!(got.credible_sets, want.credible_sets);
        for (a, b) in got.last.iter().zip(&want.last) {
            assert_eq!(bits(&a.z), bits(&b.z));
        }
    }
}

/// The effects of copies do not depend on which allele is counted: with the
/// other one, the step from none to one copy is the step from two to one.
#[test]
fn the_effects_of_copies_follow_either_allele() {
    let mut rng = StdRng::seed_from_u64(8);
    let n = 600;
    // too few samples with two copies of the first allele, whose effect is then
    // unknown, not a guess; enough of the second
    for (freq, size) in [(0.06, 1.2), (0.4, 0.6)] {
        let g = DMatrix::from_fn(n, 10, |_, _| {
            let allele = |r: &mut StdRng| f64::from(u8::from(r.random::<f64>() < freq));
            allele(&mut rng) + allele(&mut rng)
        });
        let y = DMatrix::from_fn(n, 1, |i, _| {
            let e: f64 = StandardNormal.sample(&mut rng);
            e + size * g[(i, 4)]
        });
        let w = DMatrix::zeros(n, 0);
        let copies = |g: &DMatrix<f64>| {
            let r = fit(&y, g, &w);
            assert_eq!(r.credible_sets[0][0], 4);
            r.shapes[0].copies[0]
        };
        let (a, b) = (copies(&g), copies(&g.map(|v| 2.0 - v)));
        let opposite = |a: (f64, f64), b: (f64, f64)| {
            (a.0.is_nan() && b.0.is_nan() && a.1.is_nan() && b.1.is_nan())
                || ((a.0 + b.0).abs() < 1e-3 * a.1 && (a.1 / b.1 - 1.0).abs() < 1e-3)
        };
        assert!(opposite(a.one, b.second), "{a:?} {b:?}");
        assert!(opposite(a.second, b.one), "{a:?} {b:?}");
        assert!(opposite(a.two, b.two), "{a:?} {b:?}");
        // and each is the effect simulated
        assert!((a.one.0 - size).abs() < 4.0 * a.one.1, "{a:?}");
        assert!((b.second.0 + size).abs() < 4.0 * b.second.1, "{b:?}");
        assert_eq!(a.two.0.is_nan(), freq < 0.1, "{a:?}");
    }
}

/// A cutoff so high that its p-value is rounded to 0 could not be held to.
#[test]
fn a_cutoff_without_a_p_value_is_refused() {
    let (y, g, w) = data((200, 4, 1), &[], 3);
    let fit = |cutoff| {
        let params = NattoParams {
            cutoff: Some(cutoff),
            ..NattoParams::default()
        };
        NattoTraits::new(&y, &w, &params)?.fit_together(&g, 0.5)
    };
    assert!(fit(30.0).is_ok());
    for cutoff in [50.0, f64::INFINITY] {
        assert!(fit(cutoff).unwrap_err().to_string().contains("too high"));
    }
}
