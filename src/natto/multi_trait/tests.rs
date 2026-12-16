//! Each operation of a multi-trait round on its own.

use super::*;
use crate::natto::Estimator;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// Independent dosages, except that variant 1 counts variant 0's other
/// allele and variant 2 is variant 0 with one in ten calls redrawn; one
/// confounder; `m` traits moved by variants 0 and 7.
fn data(n: usize, p: usize, m: usize, seed: u64) -> (DMatrix<f64>, DMatrix<f64>, DMatrix<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut draw =
        |f: f64| f64::from(u8::from(rng.random::<f64>() < f) + u8::from(rng.random::<f64>() < f));
    let mut g = DMatrix::from_fn(n, p, |_, _| draw(0.4));
    for i in 0..n {
        g[(i, 1)] = 2.0 - g[(i, 0)];
        if i % 10 != 0 {
            g[(i, 2)] = g[(i, 0)];
        }
    }
    let w: DMatrix<f64> = DMatrix::from_fn(n, 1, |_, _| StandardNormal.sample(&mut rng));
    let y = DMatrix::from_fn(n, m, |i, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        e + 0.3 * w[(i, 0)] + 0.5 * g[(i, 0)] - 0.4 * g[(i, 7)]
    });
    (y, g, w)
}

/// Everything a `Fit` borrows.
struct Owned<'a> {
    traits: &'a NattoTraits,
    shared: Shared<'a>,
    first: (Vec<Vec<VariantFit>>, Vec<Starts>),
}

impl<'a> Owned<'a> {
    fn new(traits: &'a NattoTraits, g: &'a DMatrix<f64>) -> Self {
        let shared = Shared::new(g, &traits.confounders);
        let inp = RoundInputs::new(&shared, &[]);
        let first = round_fits(&inp, None, &traits.usable(), &traits.first_mus);
        Self {
            traits,
            shared,
            first,
        }
    }

    fn fit(&'a self, params: &MtNattoParams) -> Fit<'a> {
        let (fits, starts) = &self.first;
        let mus = self.traits.first_mus.clone();
        let outs = self.traits.usable();
        Fit::new(&self.shared, starts, outs, fits, mus, params.trait_prior)
    }

    /// Trait `t` by itself.
    fn alone(&'a self, t: usize) -> Fit<'a> {
        let (fits, starts) = &self.first;
        let mus = vec![self.traits.first_mus[t].clone()];
        let outs = vec![self.traits.usable()[t]];
        Fit::new(&self.shared, starts, outs, &fits[t..=t], mus, 1.0)
    }
}

/// The round without effects.
fn first(fit: &Fit) -> Rc<Round> {
    fit.rounds[&Vec::new()].clone()
}

/// The effect of variant `k`, as a selection would make it.
fn effect(shared: &Shared, k: usize) -> MtEffect {
    let p = shared.g.ncols();
    MtEffect {
        alpha: vec![0.0; p],
        p_value: 0.0,
        cs: vec![k],
        round: Rc::new(Round {
            stats: Vec::new(),
            evidence: Evidence::new(&DMatrix::zeros(p, 1), &DMatrix::zeros(p, 1), 1.0),
            mus: Vec::new(),
        }),
    }
}

/// Equal up to the order their terms were summed in; an unusable variant's
/// infinite se equals itself.
fn same(a: &[f64], b: &[f64]) -> bool {
    a.iter().zip(b).all(|(a, b)| a == b || (a - b).abs() < 1e-9)
}

/// Each trait's part of a round is that of the trait by itself: in the first
/// round, and with one and two effects, whose genotypes accumulate; also
/// for a trait with missing values.
#[test]
fn a_traits_round_is_its_own() {
    let (mut y, mut g, w) = data(300, 10, 3, 1);
    for i in (0..300).step_by(4) {
        y[(i, 1)] = f64::NAN;
    }
    g[(5, 3)] = f64::NAN;
    g[(9, 0)] = f64::NAN;
    let params = MtNattoParams::default();
    let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
    let o = Owned::new(&traits, &g);
    let fit = o.fit(&params);
    let mut z = Vec::new();
    for selected in [vec![], vec![0], vec![0, 7]] {
        let round = fit.round(&selected);
        for (t, joint) in round.stats.iter().enumerate() {
            let own = &o.alone(t).round(&selected).stats[0];
            assert!(same(&joint.z_wald, &own.z_wald), "trait {t}");
            assert!(same(&joint.theta, &own.theta) && same(&joint.se, &own.se));
        }
        z.push(round.stats[0].z_wald.clone());
    }
    // variant 2 only tags variant 0: the first effect takes its signal away;
    // the second keeps the first's adjustment, and takes variant 7's
    assert!(
        z[0][2].abs() > 4.0 && z[1][2].abs() < 2.5 && z[2][2].abs() < 2.5,
        "{z:?}"
    );
    // and the first round is the one fitted for every trait at once
    let first = first(&fit);
    let again = fit.round(&[]);
    for (a, b) in first.stats.iter().zip(&again.stats) {
        for (u, v) in a.z_wald.iter().zip(&b.z_wald) {
            // the propensities start elsewhere
            assert!((u - v).abs() < 1e-3, "{u} {v}");
        }
    }
}

/// The evidence is the sum over every non-empty set of traits, computed one by
/// one; a trait without a usable cut has none either way.
#[test]
fn the_evidence_averages_over_trait_sets() {
    let mut rng = StdRng::seed_from_u64(4);
    let (p, m, q) = (6, 4, 0.3);
    let mut normal = |s: f64| -> f64 {
        let z: f64 = StandardNormal.sample(&mut rng);
        s * z
    };
    let mut log_bf = DMatrix::from_fn(p, m, |_, _| normal(3.0));
    let mut z = DMatrix::from_fn(p, m, |_, _| normal(1.5));
    // none on trait 2 for variant 2; none at all for variant 3
    for v in [&mut log_bf, &mut z] {
        v[(2, 2)] = f64::NAN;
        v.row_mut(3).fill(f64::NAN);
    }
    let ev = Evidence::new(&log_bf, &z, q);
    for j in 0..p {
        if j == 3 {
            assert_eq!(ev.log_bf[j], f64::NEG_INFINITY);
            assert!(ev.p_value[j].is_nan());
            continue;
        }
        let (mut total, mut with) = (0.0, vec![0.0; m]);
        let empty = (1.0 - q).powi(m as i32);
        for set in 1..1usize << m {
            let mut term = 1.0 / (1.0 - empty);
            for t in 0..m {
                let l = log_bf[(j, t)];
                let bf = if l.is_nan() { 1.0 } else { l.exp() };
                term *= if set >> t & 1 == 1 { q * bf } else { 1.0 - q };
            }
            total += term;
            for (t, w) in with.iter_mut().enumerate() {
                *w += if set >> t & 1 == 1 { term } else { 0.0 };
            }
        }
        assert!((ev.log_bf[j] - total.ln()).abs() < 1e-9, "variant {j}");
        for t in 0..m {
            assert!((ev.gamma[(j, t)] - with[t] / total).abs() < 1e-9);
        }
    }
}

/// The joint test of one trait is its own, and of several has uniform
/// p-values without effects.
#[test]
fn the_joint_test_is_calibrated() {
    for z in [0.3, 1.96, 5.5] {
        let two_sided = 2.0 * statrs::distribution::Normal::standard().sf(z);
        let p = joint_p_value([-z, f64::NAN].into_iter());
        assert!((p / two_sided - 1.0).abs() < 1e-6, "{z}");
    }
    assert!(joint_p_value([f64::NAN].into_iter()).is_nan());
    let mut rng = StdRng::seed_from_u64(9);
    let reps = 20_000;
    let below = (0..reps)
        .filter(|_| joint_p_value((0..6).map(|_| StandardNormal.sample(&mut rng))) < 0.05)
        .count();
    // 1000 expected, sd 31
    assert!((880..1120).contains(&below), "{below}");
}

/// An effect adds its top variant's genotype, whatever the other weights.
#[test]
fn an_effect_adds_its_top_variants_genotype() {
    let (y, g, w) = data(300, 10, 2, 2);
    let params = MtNattoParams::default();
    let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
    let o = Owned::new(&traits, &g);
    let mut fit = o.fit(&params);
    let e = fit.select(&first(&fit)).unwrap();
    // two copies of the variant, counted in opposite alleles, in one set
    assert!(e.cs.contains(&0) && e.cs.contains(&1), "{:?}", e.cs);
    assert_eq!(e.top(), e.cs[0]);
    // every variant is then adjusted for that genotype: its own copies at once
    let given = fit.given(std::iter::once(&e));
    let same_round = fit.round(&[e.cs[0]]);
    assert_eq!(given.stats[0].z_wald, same_round.stats[0].z_wald);
    assert!(given.evidence.p_value[..2].iter().all(|p| p.is_nan()));
}

/// Once accumulated, a variant has nothing left to test, nor has its copy, at
/// either cut: whatever the sample size, the allele frequency, the effect, the
/// trimming and the estimator.
#[test]
fn a_selected_variant_has_nothing_left_to_test() {
    let natto = |estimator, trim| NattoParams {
        estimator,
        trim,
        ..NattoParams::default()
    };
    for natto in [
        NattoParams::default(),
        natto(Estimator::Aipw, 0.0),
        natto(Estimator::Hajek, 0.0),
        natto(Estimator::Hajek, 1e-5),
    ] {
        let (mut left, mut tested) = (Vec::new(), 0);
        let params = MtNattoParams {
            natto,
            ..MtNattoParams::default()
        };
        for n in [100, 300, 1200] {
            for freq in [0.05, 0.2, 0.5] {
                for size in [0.5, 4.0] {
                    let mut rng = StdRng::seed_from_u64(n as u64);
                    let mut g = DMatrix::from_fn(n, 6, |_, _| {
                        (0..2)
                            .map(|_| f64::from(u8::from(rng.random::<f64>() < freq)))
                            .sum()
                    });
                    for i in 0..n {
                        g[(i, 1)] = 2.0 - g[(i, 0)];
                    }
                    let w: DMatrix<f64> =
                        DMatrix::from_fn(n, 1, |_, _| StandardNormal.sample(&mut rng));
                    let y = DMatrix::from_fn(n, 2, |i, _| {
                        let e: f64 = StandardNormal.sample(&mut rng);
                        e + size * g[(i, 0)]
                    });
                    let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
                    let o = Owned::new(&traits, &g);
                    let fit = o.fit(&params);
                    tested += u32::from(!first(&fit).evidence.p_value[0].is_nan());
                    let round = fit.round(&[0]);
                    for j in 0..2 {
                        if !round.evidence.p_value[j].is_nan() {
                            left.push((n, freq, size, j, round.stats[0].z_wald[j]));
                        }
                    }
                }
            }
        }
        let trim = params.natto.trim;
        assert!(
            left.is_empty(),
            "trim {trim}: (n, freq, effect, variant, z) {left:?}"
        );
        // before its own effect, all but the rarest variant in the fewest
        // samples
        assert!(tested >= 12, "{tested}");
    }
}

/// A wrong first choice is corrected: started from a tag of the variant that
/// acts, the rounds end on the variant itself, once.
#[test]
fn a_wrong_first_choice_is_undone() {
    let (y, g, w) = data(600, 10, 3, 5);
    let params = MtNattoParams::default();
    let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
    let o = Owned::new(&traits, &g);
    let mut fit = o.fit(&params);
    let mut round = Round::clone(&first(&fit));
    // variant 2 tags variant 0: make it the first choice
    round.evidence.log_bf[2] = 1e3;
    let mut effects = vec![fit.select(&Rc::new(round)).unwrap()];
    assert_eq!(tops(effects.iter()), vec![2]);
    fit.sweep(&mut effects);
    let found = tops(effects.iter());
    // the tag is gone, and the variant is found once, as itself or its copy;
    // a null variant past the cutoff by chance is not this test's matter
    assert!(!found.contains(&2) && found.contains(&7), "{found:?}");
    assert_eq!(found.iter().filter(|&&j| j < 2).count(), 1, "{found:?}");
}

/// A variant between two that act can be the best alone, standing in for
/// both. Where each of the two passes beside the other, the sweeps end on
/// them in most data.
#[test]
fn a_variant_standing_in_for_two_gives_way_to_them() {
    let (n, p) = (500, 12);
    let params = MtNattoParams::default();
    let mut found = Vec::new();
    for seed in 0..60 {
        let mut rng = StdRng::seed_from_u64(seed);
        // variants 3 to 9 in LD, a little less at each step; the rest unlinked
        let mut g = DMatrix::zeros(n, p);
        for i in 0..n {
            for _ in 0..2 {
                let mut u: f64 = rng.random();
                for j in 0..p {
                    if !(4..10).contains(&j) || rng.random::<f64>() < 0.07 {
                        u = rng.random();
                    }
                    g[(i, j)] += f64::from(u8::from(u < 0.4));
                }
            }
        }
        let y = DMatrix::from_fn(n, 1, |i, _| {
            let e: f64 = StandardNormal.sample(&mut rng);
            e + 0.5 * (g[(i, 3)] + g[(i, 9)])
        });
        let w = DMatrix::zeros(n, 0);
        let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
        let o = Owned::new(&traits, &g);
        let fit = o.fit(&params);
        let alone = first(&fit);
        let beside = |k: usize, j: usize| fit.round(&[k]).evidence.p_value[j] <= fit.level;
        let between = (4..9).contains(&fit.select(&alone).unwrap().cs[0]);
        if between && beside(3, 9) && beside(9, 3) {
            let r = fit_mt_natto(&y, &g, &w, &params).unwrap();
            let has = |j: usize| r.credible_sets.iter().any(|cs| cs.contains(&j));
            found.push(has(3) && has(9) && r.credible_sets.len() == 2);
        }
    }
    let right = found.iter().filter(|&&f| f).count();
    assert!(found.len() >= 10, "{}", found.len());
    assert!(3 * right >= 2 * found.len(), "{right} of {}", found.len());
}

/// Two variants on either side of the one that acts give way to it, though it
/// has less overlap left beside either of them than they have.
#[test]
fn two_variants_standing_in_for_one_give_way_to_it() {
    let (n, p) = (300, 12);
    let params = MtNattoParams::default();
    let mut found = Vec::new();
    for seed in 0..12 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut g = DMatrix::zeros(n, p);
        for i in 0..n {
            for _ in 0..2 {
                let mut u: f64 = rng.random();
                for j in 0..p {
                    if !(4..10).contains(&j) || rng.random::<f64>() < 0.06 {
                        u = rng.random();
                    }
                    g[(i, j)] += f64::from(u8::from(u < 0.4));
                }
            }
        }
        let y = DMatrix::from_fn(n, 3, |i, _| {
            let e: f64 = StandardNormal.sample(&mut rng);
            e + 0.6 * g[(i, 6)]
        });
        let w = DMatrix::zeros(n, 0);
        let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
        let o = Owned::new(&traits, &g);
        let mut fit = o.fit(&params);
        let mut effects = vec![effect(&o.shared, 5), effect(&o.shared, 8)];
        fit.sweep(&mut effects);
        found.push(tops(effects.iter()));
    }
    let right = found.iter().filter(|t| t.contains(&6)).count();
    assert!(right >= 11, "{found:?}");
}

/// After an effect, its top variant is not selected again, its copies and
/// tags have no signal left, and a variant that tied with it is found. A round
/// without a variant past the cutoff selects nothing.
#[test]
fn a_selected_signal_is_not_selected_again() {
    let (y, g, w) = data(400, 10, 2, 3);
    let params = MtNattoParams::default();
    let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
    let o = Owned::new(&traits, &g);
    let fit = o.fit(&params);
    let mut round = Round::clone(&first(&fit));
    // variant 0 and the unlinked variant 7 tie far above the rest
    round.evidence.log_bf = vec![0.0; 10];
    (round.evidence.log_bf[0], round.evidence.log_bf[7]) = (40.0, 39.9);
    round.evidence.p_value = vec![1e-12; 10];
    let e = fit.select(&Rc::new(round.clone())).unwrap();
    assert_eq!(e.cs, vec![0, 7]);

    let given = fit.round(&[e.top()]);
    let next = fit.select(&Rc::new(given)).unwrap();
    assert_eq!(next.cs, vec![7]);
    let after = fit.round(&[e.top(), next.top()]);
    let p = after.evidence.p_value.clone();
    assert!(!fit.passes(&fit.select(&Rc::new(after)).unwrap()), "{p:?}");

    round.evidence.p_value = vec![0.5; 10];
    assert!(!fit.passes(&fit.select(&Rc::new(round)).unwrap()));
}

/// The joint test's inflation under a shared factor, against draws of it.
#[test]
fn correlated_traits_inflate_the_joint_test() {
    let mut rng = StdRng::seed_from_u64(3);
    let mut normal = || -> f64 { StandardNormal.sample(&mut rng) };
    let cutoff = 2.5758; // 1%
    let reps = 200_000;
    for (m, r) in [(2, 0.5), (5, 0.2), (20, 0.1), (20, 0.3)] {
        let level = 0.01;
        let q = ChiSquared::new(m as f64).unwrap().inverse_cdf(1.0 - level);
        let (shared, own) = (f64::sqrt(r), f64::sqrt(1.0 - r));
        let passed = (0..reps)
            .filter(|_| {
                let u = normal();
                let sum: f64 = (0..m).map(|_| (shared * u + own * normal()).powi(2)).sum();
                sum > q
            })
            .count();
        let drawn = passed as f64 / f64::from(reps) / level;
        let se = (drawn / level / f64::from(reps)).sqrt();
        let got = joint_test_inflation(m, r, cutoff);
        assert!(
            (got - drawn).abs() < 4.0 * se,
            "{m} {r}: {got} vs {drawn} ({se})"
        );
    }
    assert_eq!(joint_test_inflation(1, 0.9, cutoff), 1.0);
    // at strict cutoffs too, where 1 - level rounds to 1
    let strict = [5.0, 8.0, 9.0, 20.0].map(|cutoff| joint_test_inflation(5, 0.5, cutoff));
    assert!(strict.is_sorted() && strict[3].is_finite(), "{strict:?}");
    assert!((joint_test_inflation(20, 1e-9, cutoff) - 1.0).abs() < 1e-3);
    // copies of one trait: its z beyond sqrt(q / m)
    let copies = joint_test_inflation(4, 1.0, cutoff);
    let q = ChiSquared::new(4.0).unwrap().inverse_cdf(0.99);
    assert!((copies - joint_p_value(std::iter::once((q / 4.0).sqrt())) / 0.01).abs() < 0.05);
}

/// Without evidence the posterior is the prior: no effect with probability
/// `null_prior`, and the rest shared equally by the variants that can be
/// tested.
#[test]
fn without_evidence_the_posterior_is_the_prior() {
    let (p, m) = (5, 3);
    let lbf = DMatrix::zeros(p, m);
    let mut z = DMatrix::zeros(p, m);
    z.row_mut(2).fill(f64::NAN);
    let ev = Evidence::new(&lbf, &z, 0.5);
    for null_prior in [0.0, 0.5, 0.8] {
        let alpha = ev.posterior(null_prior).unwrap();
        for j in 0..p {
            let want = if j == 2 {
                0.0
            } else {
                (1.0 - null_prior) / 4.0
            };
            assert!((alpha[j] - want).abs() < 1e-12, "{alpha:?}");
        }
    }
    let none = Evidence::new(&lbf, &DMatrix::from_element(p, m, f64::NAN), 0.5);
    assert!(none.posterior(0.5).is_none());
}

/// A round depends on which variants are selected, not on their order, and is
/// fitted once: a sweep that changes no effect fits nothing new.
#[test]
fn a_round_is_fitted_once() {
    let (y, g, w) = data(400, 10, 2, 3);
    let params = MtNattoParams::default();
    let traits = NattoTraits::new(&y, &w, &params.natto).unwrap();
    let o = Owned::new(&traits, &g);
    let mut fit = o.fit(&params);
    let mut effects = Vec::new();
    fit.add(&mut effects);
    fit.sweep(&mut effects);
    let (found, rounds) = (tops(effects.iter()), fit.rounds.len());
    assert_eq!(found.len(), 2, "{found:?}");
    fit.sweep(&mut effects);
    assert_eq!(tops(effects.iter()), found);
    assert_eq!(fit.rounds.len(), rounds);
    let round = fit.given(effects.iter());
    assert!(Rc::ptr_eq(&round, &fit.given(effects.iter().rev())));
}

/// An effect no variant can stand for given the others, here as the other's
/// missing calls leave too few samples, does not stay on what it was before
/// them: settled effects all pass given the others.
#[test]
fn an_effect_that_cannot_be_tested_given_the_others_is_not_kept() {
    let n = 600;
    let mut rng = StdRng::seed_from_u64(17);
    let (rare, other) = (0, 1);
    let mut g = DMatrix::from_fn(n, 2, |_, j| {
        let f = if j == rare { 0.04 } else { 0.5 };
        f64::from(u8::from(rng.random::<f64>() < f) + u8::from(rng.random::<f64>() < f))
    });
    let y = DMatrix::from_fn(n, 1, |i, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        e + 2.0 * g[(i, rare)] + 1.2 * g[(i, other)]
    });
    for i in 100..n {
        g[(i, other)] = f64::NAN;
    }
    let mut params = MtNattoParams::default();
    params.natto.backfit_sweeps = 5;
    let traits = NattoTraits::new(&y, &DMatrix::zeros(n, 0), &params.natto).unwrap();
    let o = Owned::new(&traits, &g);
    let mut fit = o.fit(&params);
    let with = |k| [effect(&o.shared, k)];
    let untestable = fit.given(with(other).iter());
    assert!(fit.select(&untestable).is_none());
    let testable = fit.given(with(rare).iter());
    assert!(fit.passes(&fit.select(&testable).unwrap()));

    let mut effects = vec![effect(&o.shared, rare), effect(&o.shared, other)];
    fit.keep_passing(&mut effects);
    assert_eq!(effects.len(), 1);
    let out = fit.run();
    assert!(!out.settled || out.alpha.len() == 1, "{}", out.alpha.len());
}
