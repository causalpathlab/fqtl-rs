use super::*;
use crate::summary_stats::ld_block::compute_uniform_ld_blocks;
use rand::SeedableRng;

fn blocks(p: usize, size: usize) -> Vec<LdBlock> {
    let pos: Vec<u64> = (1..=p as u64).collect();
    compute_uniform_ld_blocks(p, size, &pos, &vec!["1".into(); p])
}

#[test]
fn shared_and_own_variants_per_block() {
    let prm = CausalParams {
        num_traits: 3,
        num_causal_blocks: 2,
        num_shared_causal: 2,
        num_independent_causal: 1,
        ..Default::default()
    };
    let bl = blocks(100, 20);
    let sites = sample_sites(&bl, &prm, &mut StdRng::seed_from_u64(1)).unwrap();
    let shared: Vec<&CausalSite> = sites.iter().filter(|s| s.shared).collect();
    assert_eq!(shared.len(), 4);
    for tt in 0..3 {
        let own = sites.iter().filter(|s| !s.shared && s.traits.contains(&tt));
        assert_eq!(own.count(), 2, "trait {tt}");
    }
    // the causal variants sit in exactly two blocks, in genome order,
    // with the modes cycled along them
    let used: std::collections::BTreeSet<usize> = sites.iter().map(|s| s.snp / 20).collect();
    assert_eq!(used.len(), 2);
    assert!(sites.windows(2).all(|w| w[0].snp < w[1].snp));
    let modes: Vec<EffectMode> = sites.iter().map(|s| s.mode).collect();
    for (c, m) in modes.iter().enumerate() {
        assert_eq!(*m, prm.modes[c % 3]);
    }
}

#[test]
fn too_few_blocks_is_an_error() {
    let prm = CausalParams {
        num_causal_blocks: 6,
        ..Default::default()
    };
    assert!(sample_sites(&blocks(50, 10), &prm, &mut StdRng::seed_from_u64(1)).is_err());
}

#[test]
fn uniform_sizes_are_not_small() {
    let prm = CausalParams {
        num_traits: 2,
        num_causal_blocks: 5,
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(2);
    let sites = sample_sites(&blocks(100, 10), &prm, &mut rng).unwrap();
    let b = sample_effect_sizes(&sites, &prm, &mut rng).unwrap();
    assert!(b.iter().all(|x| (0.5..1.0).contains(&x.abs())));
}

/// Shared loci with independent per-trait effects give no genetic
/// correlation; a genome-wide Λ does.
#[test]
fn genetic_factors_correlate_traits() {
    let mean_abs_r = |h: usize| {
        let prm = CausalParams {
            num_traits: 8,
            num_causal_blocks: 40,
            num_shared_causal: 5,
            num_genetic_factors: h,
            effect_sizes: EffectSizes::Normal,
            ..Default::default()
        };
        let mut rng = StdRng::seed_from_u64(3);
        let sites = sample_sites(&blocks(2000, 50), &prm, &mut rng).unwrap();
        let cov = genetic_covariance(&sample_effect_sizes(&sites, &prm, &mut rng).unwrap());
        let mut s = 0.0;
        for i in 0..8 {
            for j in (i + 1)..8 {
                s += (cov[(i, j)] / (cov[(i, i)] * cov[(j, j)]).sqrt()).abs();
            }
        }
        s / 28.0
    };
    let (none, one) = (mean_abs_r(0), mean_abs_r(1));
    assert!(none < 0.15, "independent effects: mean |r_g| {none}");
    assert!(one > 0.9, "one factor: mean |r_g| {one}");
}

#[test]
fn genetic_values_follow_the_modes() {
    let geno = DMatrix::from_row_slice(3, 1, &[0f32, 1.0, 2.0]);
    let b = DMatrix::from_element(1, 1, 2.0);
    let site = |mode| CausalSite {
        snp: 0,
        mode,
        shared: true,
        traits: vec![0],
    };
    let g = |mode| {
        genetic_values(&geno, &[site(mode)], &b)
            .column(0)
            .iter()
            .copied()
            .collect::<Vec<f64>>()
    };
    assert_eq!(g(EffectMode::Additive), vec![0.0, 2.0, 4.0]);
    assert_eq!(g(EffectMode::Dominant), vec![0.0, 2.0, 2.0]);
    assert_eq!(g(EffectMode::Recessive), vec![0.0, 0.0, 2.0]);
    assert_eq!(g(EffectMode::Heterozygous), vec![0.0, 2.0, 0.0]);
}

/// With `share_prob = q < 1`, a shared variant acts on each trait with
/// probability `q`, conditioned on at least one: about
/// `m q / (1 - (1 - q)^m)` traits on average, never none, and no effect
/// on the traits it spares (also under genetic factors).
#[test]
fn partial_sharing_draws_a_nonempty_subset() {
    let (m, q) = (6, 0.3);
    let prm = CausalParams {
        num_traits: m,
        num_causal_blocks: 400,
        num_shared_causal: 1,
        share_prob: q,
        effect_sizes: EffectSizes::Normal,
        num_genetic_factors: 2,
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(3);
    let sites = sample_sites(&blocks(4000, 10), &prm, &mut rng).unwrap();
    let b = sample_effect_sizes(&sites, &prm, &mut rng).unwrap();
    assert!(sites.iter().all(|s| s.shared && !s.traits.is_empty()));
    let mean = sites.iter().map(|s| s.traits.len()).sum::<usize>() as f64 / sites.len() as f64;
    let want = m as f64 * q / (1.0 - (1.0 - q).powi(m as i32));
    assert!((mean - want).abs() < 0.15, "mean {mean} vs {want}");
    assert!(sites.iter().any(|s| s.traits.len() < m));
    for (c, s) in sites.iter().enumerate() {
        for tt in 0..m {
            assert_eq!(
                b[(c, tt)] != 0.0,
                s.traits.contains(&tt),
                "site {c} trait {tt}"
            );
        }
    }
}

/// `share_prob = 1` (the default) is every trait, with no extra draws.
#[test]
fn full_sharing_is_unchanged() {
    let prm = CausalParams {
        num_traits: 4,
        num_causal_blocks: 3,
        num_independent_causal: 1,
        ..Default::default()
    };
    let draw = |q: f64| {
        let prm = CausalParams {
            share_prob: q,
            ..prm.clone()
        };
        let mut rng = StdRng::seed_from_u64(9);
        let sites = sample_sites(&blocks(100, 10), &prm, &mut rng).unwrap();
        (sites, rng.random::<u64>())
    };
    let (sites, next) = draw(1.0);
    let got: Vec<(usize, bool, Vec<usize>)> = sites
        .into_iter()
        .map(|s| (s.snp, s.shared, s.traits))
        .collect();
    // drawn before partial sharing existed
    let all = || vec![0, 1, 2, 3];
    let want = vec![
        (30, true, all()),
        (33, false, vec![0]),
        (34, false, vec![2]),
        (36, false, vec![1]),
        (39, false, vec![3]),
        (80, false, vec![0]),
        (83, false, vec![1]),
        (84, true, all()),
        (85, false, vec![3]),
        (88, false, vec![2]),
        (92, true, all()),
        (93, false, vec![3]),
        (95, false, vec![0, 1]),
        (97, false, vec![2]),
    ];
    assert_eq!(got, want);
    assert_eq!(next, 3276511763784250893);
}

/// However small `q`, a subset is drawn at once: then one trait, any of them
/// alike.
#[test]
fn a_subset_of_rarely_affected_traits_is_drawn_directly() {
    let mut rng = StdRng::seed_from_u64(5);
    let (t, reps) = (4, 8000);
    let mut count = vec![0; t];
    for _ in 0..reps {
        let traits = share_subset(t, 1e-12, &mut rng);
        assert_eq!(traits.len(), 1);
        count[traits[0]] += 1;
    }
    let (want, sd) = (2000.0, (8000.0f64 * 0.25 * 0.75).sqrt());
    assert!(
        count
            .iter()
            .all(|&c| (f64::from(c) - want).abs() < 4.0 * sd),
        "{count:?}"
    );
}
