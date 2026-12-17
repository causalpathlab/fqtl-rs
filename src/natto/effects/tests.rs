use super::*;

#[test]
fn the_mode_is_the_heaviest_if_there_is_one() {
    assert_eq!(mode(&[0.5, 0.3, 0.2, f64::NAN]), "0|12");
    assert_eq!(mode(&[0.1, 0.2, 0.2, 0.5]), "additive");
    // a genotype too rare to be told from its neighbour leaves modes alike
    assert_eq!(mode(&[0.3, 0.1, 0.3, 0.3]), "");
    assert_eq!(mode(&[0.2, 0.4, 0.2, 0.2]), "01|2");
    assert_eq!(mode(&[f64::NAN; NUM_MODES]), "");
}
