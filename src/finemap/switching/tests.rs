use super::*;

/// Posterior weights of a trait's single effect from its Bayes factors.
fn weights(bf: &[f64]) -> Vec<(usize, f64)> {
    let total: f64 = bf.iter().sum();
    bf.iter().map(|b| b / total).enumerate().collect()
}

fn set(trait_idx: usize, members: &[(usize, f64)]) -> TraitSet {
    let members = members.iter().map(|&(v, weight)| (Some(v), weight));
    TraitSet::new(trait_idx, 1, members.collect())
}

/// [`compare_sets`] with the same `p` variants tested for every trait.
fn compare(sets: &[TraitSet], p: usize) -> Vec<SetPair> {
    let num_traits = sets.iter().map(|s| s.trait_idx + 1).max().unwrap_or(0);
    compare_sets(sets, vec![(0..p).collect(); num_traits])
}

/// The evidence for one shared causal variant over that for two distinct
/// ones, averaged over every configuration of the variants tested for each
/// trait, each equally likely: the same variants, some in common, and one
/// trait's among the other's.
#[test]
fn the_bayes_factor_is_the_enumerated_one() {
    let a = [0.3, 25.0, 4.0, 0.01, 7.5, 2.0, 0.8];
    let b = [1.2, 9.0, 0.2, 6.0, 0.4, 3.0, 11.0];
    for (of_a, of_b) in [(0..7, 0..7), (0..5, 3..7), (1..3, 0..7)] {
        let mut evidence = [vec![], vec![]];
        for j in of_a.clone() {
            for k in of_b.clone() {
                evidence[usize::from(j != k)].push(a[j] * b[k]);
            }
        }
        let [shared, distinct] = evidence.map(|e| e.iter().sum::<f64>() / e.len() as f64);
        let of = |t, bf: &[f64], tested: std::ops::Range<usize>| {
            let members = weights(&bf[tested.clone()]).into_iter();
            set(
                t,
                &members
                    .map(|(i, w)| (i + tested.start, w))
                    .collect::<Vec<_>>(),
            )
        };
        let sets = [of(0, &a, of_a.clone()), of(1, &b, of_b.clone())];
        let pairs = compare_sets(&sets, vec![of_a.collect(), of_b.collect()]);
        assert_eq!(pairs.len(), 1);
        assert!((pairs[0].log_bf - (shared / distinct).ln()).abs() < 1e-12);
    }
}

/// Variants tested only for a third trait say nothing of two others.
#[test]
fn another_traits_variants_do_not_favour_sharing() {
    // S = 0.02 over 40 variants, and one more set of a trait tested at 100
    let sets = [
        set(0, &[(0, 0.2), (1, 0.75)]),
        set(1, &[(0, 0.1), (2, 0.85)]),
        set(2, &[(90, 0.95)]),
    ];
    let tested = |counts: [usize; 3]| counts.map(|p| (0..p).collect()).to_vec();
    let log_bf = compare_sets(&sets, tested([40, 40, 100]))[0].log_bf;
    assert!((log_bf - (39.0f64 * 0.02 / 0.98).ln()).abs() < 1e-12);
    assert!(log_bf < 0.0 && compare_sets(&sets, tested([100; 3]))[0].log_bf > 0.0);
}

#[test]
fn sets_are_compared_by_their_own_weights_between_traits_only() {
    // 95% sets: weights short of 1, and only some of the 100 variants
    let sets = [
        set(0, &[(3, 0.6), (4, 0.36)]),
        set(0, &[(3, 0.5), (9, 0.5)]),
        set(1, &[(4, 0.48), (3, 0.48)]),
        set(2, &[(70, 0.96)]),
    ];
    let pairs = compare(&sets, 100);
    // sets of one trait aren't compared, nor those with no variant in common
    let compared: Vec<_> = pairs.iter().map(|p| p.sets).collect();
    assert_eq!(compared, [(0, 2), (1, 2)]);
    let s: f64 = 0.6 * 0.48 + 0.36 * 0.48;
    assert!((pairs[0].log_bf - (99.0 * s / (1.0 - s)).ln()).abs() < 1e-12);
    // the same variant for certain: no room for two distinct ones
    let one = [set(0, &[(5, 1.0)]), set(1, &[(5, 1.0)])];
    assert_eq!(compare(&one, 100)[0].log_bf, f64::INFINITY);
    // nor where no other variant is tested, whatever the weights
    let only = [set(0, &[(0, 0.97)]), set(1, &[(0, 0.96)])];
    assert_eq!(compare(&only, 1)[0].log_bf, f64::INFINITY);
}

/// Twenty identical variants say nothing of sharing (BF = 1 with all the
/// weights), and the 95% sets of 19 of them must not say that it is likelier.
#[test]
fn cutting_the_weights_to_a_set_never_favours_sharing() {
    let cut: Vec<(usize, f64)> = (0..19).map(|j| (j, 0.05)).collect();
    let all: Vec<(usize, f64)> = (0..20).map(|j| (j, 0.05)).collect();
    let log_bf = |m: &[(usize, f64)]| compare(&[set(0, m), set(1, m)], 20)[0].log_bf;
    assert!(log_bf(&all).abs() < 1e-12);
    assert!(log_bf(&cut) < 0.0);
}

/// A variant that cannot be told from another of its name is in common with
/// none.
#[test]
fn a_member_of_unknown_identity_is_in_common_with_none() {
    let of = |trait_idx| TraitSet::new(trait_idx, 1, vec![(Some(3), 0.48), (None, 0.48)]);
    let pairs = compare(&[of(0), of(1)], 100);
    assert!((pairs[0].log_bf - (99.0f64 * 0.2304 / 0.7696).ln()).abs() < 1e-12);
    let unknown = |trait_idx| TraitSet::new(trait_idx, 1, vec![(None, 0.96)]);
    assert!(compare(&[unknown(0), unknown(1)], 100).is_empty());
}

#[test]
fn a_block_counts_the_variants_tested_and_tells_apart_those_named_alike() {
    let names = ["a", "a", ".", ".", ".", ".", "b", "b", "c", "c"];
    let z = [
        1.0,
        0.5,
        2.0,
        1.0,
        0.1,
        0.2,
        f32::NAN,
        f32::NAN,
        f32::NAN,
        3.0,
    ];
    let rows = names.len();
    let group: Table = vec![
        ("block".into(), ColumnData::I32(vec![4; rows])),
        (
            "trait".into(),
            ColumnData::Str((0..rows).map(|i| format!("t{}", i % 2).into()).collect()),
        ),
        (
            "snp_id".into(),
            ColumnData::Str(names.iter().map(|&n| n.into()).collect()),
        ),
        ("z_marginal".into(), ColumnData::F32(z.to_vec())),
    ];
    let block = Block::new(&group).unwrap();
    assert_eq!((block.number, &block.traits[..]), (4, &["t0", "t1"][..]));
    // "b" is tested for neither trait, "c" for one
    let tested = [vec![0, 1, 2], vec![0, 1, 2, 4]];
    assert_eq!(block.tested, tested.map(Tested::from_iter));
    assert_eq!(block.variants["a"], Some(0));
    assert_eq!(block.variants["."], None);
    assert_eq!(block.variants["c"], Some(4));
}

#[test]
fn a_trait_takes_the_multi_trait_fit_when_it_shares() {
    use Fit::{MultiTrait as M, SingleTrait as S};
    let at = |trait_idx, variant| set(trait_idx, &[(variant, 0.5), (variant + 1, 0.5)]);
    let fits = |sets: &[TraitSet]| choose_fits(sets, &compare(sets, 1000), 4);
    // traits 0 and 1 share, trait 2 has a set of its own, trait 3 has none
    assert_eq!(fits(&[at(0, 10), at(1, 10), at(2, 500)]), [M, M, S, M]);
    // one shared set among a trait's sets is enough
    assert_eq!(
        fits(&[at(0, 10), at(0, 90), at(1, 90), at(2, 500)]),
        [M, M, S, M]
    );
    // nobody shares: every trait keeps its own fit, sets or not
    assert_eq!(fits(&[at(0, 10), at(1, 90)]), [S; 4]);
    assert_eq!(fits(&[]), [S; 4]);
    // a common variant with little weight is evidence against sharing
    let weak = [
        set(0, &[(1, 0.9999), (2, 0.0001)]),
        set(1, &[(3, 0.9999), (2, 0.0001)]),
    ];
    assert!(compare(&weak, 1000)[0].log_bf < 0.0);
    assert_eq!(fits(&weak), [S; 4]);
}
