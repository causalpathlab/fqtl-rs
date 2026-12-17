use super::*;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// `[1, w]` and the selected variants as factors.
fn design(w: &[f64], selected: &[&[f64]]) -> Design {
    let rows: Vec<usize> = (0..w.len()).collect();
    let w = DMatrix::from_column_slice(w.len(), 1, w);
    Design::coded(&w, selected, &rows, &rows)
}

const MIN_ARM: usize = 10;

/// With the prior sd `tau` of `b` for a trait of sd 1.
fn given(x: Design, y: &[f64], tau: f64) -> GenotypeGivenTrait {
    let seen: Vec<f64> = y.iter().copied().filter(|v| !v.is_nan()).collect();
    GenotypeGivenTrait {
        tau: tau * crate::stats::mean_sd(&seen).1,
        ..GenotypeGivenTrait::new(x, y, 1.0, MIN_ARM, LogitParams::default())
    }
}

/// The Bayes factors with both cuts usable.
fn log_bfs(x: &GenotypeGivenTrait, g: &[f64], left_out: &[usize]) -> [f64; NUM_MODES] {
    x.log_bfs(g, left_out, [true; NUM_CUTS]).unwrap()
}

/// The log of the modes' mean Bayes factor.
fn mean(log_bf: &[f64; NUM_MODES]) -> f64 {
    crate::stats::log_sum_exp(log_bf) - (NUM_MODES as f64).ln()
}

fn standardized(y: &[f64]) -> Vec<f64> {
    let mut y = y.to_vec();
    crate::stats::standardize(&mut y);
    y
}

/// A covariate, a variant that follows it, and a trait that follows both, the
/// variant by the scores `s`; no random numbers, so that the reference values
/// can be made elsewhere.
fn fixed(s: [f64; 3]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let w: Vec<f64> = (0..150).map(|i| f64::from(i).sin()).collect();
    let g: Vec<f64> = (0..150)
        .map(|i| {
            let (u, w) = (f64::from(i * 37 % 101) / 101.0, w[i as usize]);
            f64::from(u8::from(u > 0.45 - 0.15 * w) + u8::from(u > 0.82 - 0.1 * w))
        })
        .collect();
    let y: Vec<f64> = (0..150)
        .map(|i| (3.0 * i as f64).cos() + 0.5 * w[i] + 0.5 * s[g[i] as usize])
        .collect();
    (w, g, standardized(&y))
}

/// The modes as they are named, apart from the code's own table.
const COPIES: [[f64; 3]; 4] = [
    [0.0, 1.0, 1.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 2.0],
];

#[test]
fn the_bayes_factors_are_the_integrals_over_the_effect() {
    // numpy: the likelihood over b's prior on a grid, the covariates'
    // coefficients at their best for each b
    let want = [
        [1.21079, 1.34837, -0.55435, 2.45594],
        [-0.46465, 3.90710, 4.17507, 0.07389],
        [-0.26813, -0.23916, 0.33964, -0.89314],
        [3.25487, 7.55514, -0.39762, 9.71990],
    ];
    for (s, want) in COPIES.into_iter().zip(want) {
        let (w, g, y) = fixed(s);
        let got = log_bfs(&given(design(&w, &[]), &y, 0.3), &g, &[]);
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 0.005, "{got} vs {want}");
        }
    }
}

#[test]
fn counting_the_other_allele_changes_nothing() {
    let (w, g, y) = fixed(COPIES[0]);
    let flipped: Vec<f64> = g.iter().map(|g| 2.0 - g).collect();
    let x = given(design(&w, &[]), &y, 0.3);
    let (a, b) = (log_bfs(&x, &g, &[]), log_bfs(&x, &flipped, &[]));
    // one copy of either allele is the same; one or two of one, two of the other
    for (m, k) in [(0, 1), (1, 0), (2, 2), (3, 3)] {
        assert!((a[m] - b[k]).abs() < 1e-5, "{a:?} {b:?}");
    }
}

/// The prior is of the effect in the trait's own units, so the samples that
/// set the trait's scale make no difference.
#[test]
fn a_sample_left_out_or_missing_is_as_if_absent() {
    let (w, g, y) = fixed(COPIES[3]);
    let out = [3, 50, 51, 149];
    let kept: Vec<usize> = (0..150).filter(|i| !out.contains(i)).collect();
    let at = |v: &[f64]| kept.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let absent = given(design(&at(&w), &[]), &at(&y), 0.3);
    let want = log_bfs(&absent, &at(&g), &[]);
    let left_out = log_bfs(&given(design(&w, &[]), &y, 0.3), &g, &out);
    let mut seen = y.clone();
    for i in out {
        seen[i] = f64::NAN;
    }
    let missing = log_bfs(&given(design(&w, &[]), &seen, 0.3), &g, &[]);
    for (m, want) in want.iter().enumerate() {
        for got in [left_out[m], missing[m]] {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }
    let all = log_bfs(&given(design(&w, &[]), &y, 0.3), &g, &[]);
    assert!((all[3] - want[3]).abs() > 0.01, "the samples matter");
}

#[test]
fn a_genotype_nobody_has_leaves_the_modes_it_would_split_alike() {
    let (w, g, y) = fixed(COPIES[0]);
    let g: Vec<f64> = g.iter().map(|g| g.min(1.0)).collect();
    let x = given(design(&w, &[]), &y, 0.3);
    let [first, second, one, additive] = log_bfs(&x, &g, &[]);
    assert_eq!(second, 0.0);
    assert!(
        first > 0.5 && first == one && first == additive,
        "{first} {one} {additive}"
    );
    assert_eq!(log_bfs(&x, &vec![2.0; 150], &[]), [0.0; 4]);
}

struct Sim {
    rng: StdRng,
}

impl Sim {
    fn normal(&mut self) -> f64 {
        StandardNormal.sample(&mut self.rng)
    }
    /// A covariate, and a variant whose frequency follows it.
    fn people(&mut self, n: usize) -> (Vec<f64>, Vec<f64>) {
        let w: Vec<f64> = (0..n).map(|_| self.normal()).collect();
        let g = (w.iter())
            .map(|w| {
                let f = crate::stats::sigmoid(0.6 * w - 0.4);
                f64::from(
                    (0..2)
                        .map(|_| u8::from(self.rng.random::<f64>() < f))
                        .sum::<u8>(),
                )
            })
            .collect();
        (w, g)
    }
}

#[test]
fn without_an_effect_the_bayes_factor_averages_one_at_most() {
    let mut sim = Sim {
        rng: StdRng::seed_from_u64(5),
    };
    let mut bf = Vec::new();
    for _ in 0..600 {
        let (w, g) = sim.people(400);
        let y: Vec<f64> = w.iter().map(|w| w + sim.normal()).collect();
        let x = given(design(&w, &[]), &standardized(&y), 0.3);
        bf.push(mean(&log_bfs(&x, &g, &[])).exp());
    }
    let (mean, sd) = crate::stats::mean_sd(&bf);
    assert!(mean < 1.0 + 4.0 * sd / 600f64.sqrt(), "{mean} (sd {sd})");
    let often = bf.iter().filter(|&&b| b >= 19.0).count();
    assert!(often <= 30, "{often} of 600 at 19 or more");
}

#[test]
fn each_mode_of_action_is_told() {
    let mut sim = Sim {
        rng: StdRng::seed_from_u64(6),
    };
    for (m, s) in COPIES.iter().enumerate() {
        let (w, g) = sim.people(2000);
        let y: Vec<f64> = (0..2000)
            .map(|i| w[i] + 0.5 * s[g[i] as usize] + sim.normal())
            .collect();
        let x = given(design(&w, &[]), &standardized(&y), 0.3);
        let l = log_bfs(&x, &g, &[]);
        for k in (0..4).filter(|&k| k != m) {
            assert!(l[m] > l[k] + 3.0, "mode {m}: {l:?}");
        }
    }
}

#[test]
fn a_selected_variant_has_no_evidence_left() {
    let mut sim = Sim {
        rng: StdRng::seed_from_u64(7),
    };
    let (w, g) = sim.people(800);
    let y: Vec<f64> = (0..800).map(|i| w[i] + g[i] + sim.normal()).collect();
    let y = standardized(&y);
    let before = log_bfs(&given(design(&w, &[]), &y, 0.3), &g, &[]);
    assert!(mean(&before) > 50.0);
    let after = log_bfs(&given(design(&w, &[&g]), &y, 0.3), &g, &[]);
    assert!(mean(&after).abs() < 0.1, "{after:?}");
}

/// A genotype that no usable cut sets apart is too rare to be judged by itself:
/// it counts as one copy, and the mode that rests on it has no evidence.
#[test]
fn a_rare_genotype_counts_as_one_copy() {
    let (w, g, y) = fixed(COPIES[1]);
    let x = given(design(&w, &[]), &y, 0.3);
    assert!(log_bfs(&x, &g, &[])[1] > 3.0);
    let at_most_one: Vec<f64> = g.iter().map(|g| g.min(1.0)).collect();
    let got = x.log_bfs(&g, &[], [true, false]).unwrap();
    assert_eq!(got, log_bfs(&x, &at_most_one, &[]));
    assert_eq!(got[1], 0.0);
    let at_least_one: Vec<f64> = g.iter().map(|g| g.max(1.0)).collect();
    let got = x.log_bfs(&g, &[], [false, true]).unwrap();
    assert_eq!(got, log_bfs(&x, &at_least_one, &[]));
    assert_eq!(got[0], 0.0);
}

/// Nor is one copy judged by itself when few samples have it, however far
/// their trait is.
#[test]
fn a_rare_single_copy_has_no_mode_of_its_own() {
    let (w, g, mut y) = fixed(COPIES[0]);
    let few = |have: usize| {
        let mut seen = 0;
        let keep = |&g: &f64| {
            seen += usize::from(g == 1.0);
            if g == 1.0 && seen > have {
                2.0
            } else {
                g
            }
        };
        g.iter().map(keep).collect::<Vec<f64>>()
    };
    let rare = few(MIN_ARM - 1);
    for (y, g) in y.iter_mut().zip(&rare) {
        *y += if *g == 1.0 { 5.0 } else { 0.0 };
    }
    let x = given(design(&w, &[]), &y, 0.3);
    assert_eq!(log_bfs(&x, &rare, &[])[2], 0.0);
    assert!(log_bfs(&x, &few(MIN_ARM), &[])[2] > 3.0);
}

/// `b` is the effect over the variance the covariates leave in the trait, so
/// the more they explain, the wider its prior; whatever the trait's units.
#[test]
fn the_prior_is_on_what_the_covariates_leave() {
    let mut sim = Sim {
        rng: StdRng::seed_from_u64(8),
    };
    let (w, g) = sim.people(1000);
    let noise: Vec<f64> = (0..1000).map(|_| sim.normal()).collect();
    for (slope, unit) in [(0.0, 1.0), (3.0, 1.0), (3.0, 40.0)] {
        let y: Vec<f64> = (0..1000)
            .map(|i| unit * (slope * w[i] + 0.4 * g[i] + noise[i]))
            .collect();
        let tau = |x: Design| {
            GenotypeGivenTrait::new(x, &y, 0.2 * unit, MIN_ARM, LogitParams::default()).tau
        };
        // an effect of 0.2 units on a residual variance of one, `b` per sd
        let (_, sd) = crate::stats::mean_sd(&y);
        let want = 0.2 * sd / unit;
        let got = tau(design(&w, &[&g]));
        assert!((got / want - 1.0).abs() < 0.1, "{got} vs {want}");
    }
}

/// Covariates that span the same space are the same covariates, however close
/// to each other: single precision must not show in the Bayes factor.
#[test]
fn nearly_collinear_covariates_change_nothing() {
    let mut sim = Sim {
        rng: StdRng::seed_from_u64(9),
    };
    let n = 20_000;
    let (w, g) = sim.people(n);
    let e: Vec<f64> = (0..n).map(|_| sim.normal()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 8.0 * w[i] + 8.0 * e[i] + 0.05 * g[i] + sim.normal())
        .collect();
    let y = standardized(&y);
    let logit = LogitParams {
        ridge: 0.0,
        ..LogitParams::default()
    };
    let with = |second: &dyn Fn(usize) -> f64| {
        let w = DMatrix::from_fn(n, 2, |i, c| if c == 0 { w[i] } else { second(i) });
        let rows: Vec<usize> = (0..n).collect();
        let x = Design::coded(&w, &[], &rows, &rows);
        log_bfs(
            &GenotypeGivenTrait::new(x, &y, 0.02, MIN_ARM, logit),
            &g,
            &[],
        )
    };
    let (apart, close) = (with(&|i| e[i]), with(&|i| w[i] + 0.1 * e[i]));
    for (a, b) in apart.iter().zip(close) {
        assert!((a - b).abs() < 1e-5, "{apart:?} {close:?}");
    }
}
