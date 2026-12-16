//! The multi-trait single-effect step (`fqtl_rs::stats::multi_trait`)
//! against enumeration of every (variable, trait set).

use fqtl_rs::stats::log_sum_exp;
use fqtl_rs::stats::multi_trait::{single_effect, SingleEffect};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// The posterior by enumeration of every (variable, trait set): each
/// set's log prior plus the sum of its traits' log Bayes factors.
fn enumerate(lbf: &DMatrix<f64>, q: f64, pi0: f64, log_pi: &[f64]) -> SingleEffect {
    let (p, m) = lbf.shape();
    let norm = (1.0 - (1.0 - q).powi(m as i32)).ln();
    let mut log_bf = vec![0.0; p];
    let mut gamma = DMatrix::zeros(p, m);
    for j in 0..p {
        let mut sets = Vec::new();
        for mask in 1u32..(1 << m) {
            let k = mask.count_ones() as f64;
            let rest = if k == m as f64 {
                0.0
            } else {
                (m as f64 - k) * (1.0 - q).ln()
            };
            let mut w = k * q.ln() + rest - norm;
            for t in 0..m {
                if mask >> t & 1 == 1 {
                    w += lbf[(j, t)];
                }
            }
            sets.push((mask, w));
        }
        let all: Vec<f64> = sets.iter().map(|s| s.1).collect();
        log_bf[j] = log_sum_exp(&all);
        for t in 0..m {
            let with: Vec<f64> = (sets.iter())
                .filter(|s| s.0 >> t & 1 == 1)
                .map(|s| s.1)
                .collect();
            gamma[(j, t)] = (log_sum_exp(&with) - log_bf[j]).exp();
        }
    }
    let mut terms: Vec<f64> = log_pi.iter().zip(&log_bf).map(|(a, b)| a + b).collect();
    terms.push(pi0.ln());
    let log_marginal = log_sum_exp(&terms);
    SingleEffect {
        alpha: terms[..p]
            .iter()
            .map(|v| (v - log_marginal).exp())
            .collect(),
        log_bf,
        gamma,
        log_marginal,
    }
}

fn assert_matches(a: &SingleEffect, b: &SingleEffect, tol: f64) {
    let close = |u: f64, v: f64, what: &str| {
        assert!((u - v).abs() <= tol * (1.0 + v.abs()), "{what}: {u} vs {v}");
    };
    for j in 0..a.log_bf.len() {
        close(a.log_bf[j], b.log_bf[j], "log BF");
        close(a.alpha[j], b.alpha[j], "alpha");
    }
    for (u, v) in a.gamma.iter().zip(b.gamma.iter()) {
        close(*u, *v, "gamma");
    }
    close(a.log_marginal, b.log_marginal, "log marginal");
}

fn uniform(p: usize, pi0: f64) -> Vec<f64> {
    vec![((1.0 - pi0) / p as f64).ln(); p]
}

#[test]
fn closed_form_equals_enumeration_over_trait_sets() {
    let mut rng = StdRng::seed_from_u64(1);
    for m in 1..=7 {
        for q in [0.05, 0.3, 0.5, 0.9, 1.0] {
            let p = 6;
            // evidence from none to strong, either sign
            let lbf = DMatrix::from_fn(p, m, |_, _| rng.random_range(-6.0..12.0));
            let pi0 = 0.4;
            let log_pi = uniform(p, pi0);
            let got = single_effect(&lbf, q, pi0, &log_pi);
            assert_matches(&got, &enumerate(&lbf, q, pi0, &log_pi), 1e-10);
        }
    }
}

#[test]
fn one_trait_is_the_single_trait_bayes_factor() {
    let lbf = DMatrix::from_column_slice(4, 1, &[-3.0, 0.0, 2.5, 40.0]);
    for q in [0.1, 0.5, 0.9, 1.0] {
        let got = single_effect(&lbf, q, 0.5, &uniform(4, 0.5));
        for j in 0..4 {
            assert!((got.log_bf[j] - lbf[(j, 0)]).abs() < 1e-12, "q {q}");
            assert!((got.gamma[(j, 0)] - 1.0).abs() < 1e-12);
        }
    }
}

/// Variables with no evidence on any trait, down to where `d_j`
/// underflows, keep finite Bayes factors in the right order, and the
/// step stays exact across the switch at `d_j = 1e-4`.
#[test]
fn a_variable_without_evidence_keeps_a_finite_ordered_bayes_factor() {
    let rows: [&[f64]; 6] = [
        &[-800.0, -900.0, -850.0],
        &[-790.0, -900.0, -850.0],
        &[-40.0, -50.0, -45.0],
        // d just above and below the switch (logit 0.5 = 0)
        &[(1.01e-4f64 / 3.0).ln(); 3],
        &[(0.99e-4f64 / 3.0).ln(); 3],
        &[-9.0, -1.0, 3.0],
    ];
    let lbf = DMatrix::from_fn(6, 3, |j, t| rows[j][t]);
    let log_pi = uniform(6, 0.2);
    let got = single_effect(&lbf, 0.5, 0.2, &log_pi);
    assert!(got.log_bf.iter().all(|v| v.is_finite()));
    assert!(got.log_bf[1] > got.log_bf[0]);
    assert_matches(&got, &enumerate(&lbf, 0.5, 0.2, &log_pi), 1e-12);
}

/// As `q` reaches 1 the step reaches the product of the traits' Bayes
/// factors with every trait affected, continuously.
#[test]
fn q_near_one_approaches_every_trait_affected() {
    let lbf = DMatrix::from_fn(3, 4, |j, t| (j as f64 - 1.0) * 3.0 + t as f64);
    let log_pi = uniform(3, 0.3);
    let one = single_effect(&lbf, 1.0, 0.3, &log_pi);
    let near = single_effect(&lbf, 1.0 - 1e-9, 0.3, &log_pi);
    for j in 0..3 {
        assert_eq!(one.log_bf[j], lbf.row(j).sum());
        assert!((near.log_bf[j] - one.log_bf[j]).abs() < 1e-6);
        assert!((near.alpha[j] - one.alpha[j]).abs() < 1e-6);
    }
    assert!(near.gamma.iter().all(|&g| (g - 1.0).abs() < 1e-6));
}

#[test]
fn a_variable_that_cannot_be_selected_gets_no_weight() {
    let lbf = DMatrix::from_fn(3, 2, |j, _| j as f64 * 5.0);
    let mut log_pi = uniform(3, 0.1);
    log_pi[2] = f64::NEG_INFINITY;
    let got = single_effect(&lbf, 0.5, 0.1, &log_pi);
    assert_eq!(got.alpha[2], 0.0);
    assert_matches(&got, &enumerate(&lbf, 0.5, 0.1, &log_pi), 1e-12);
}
