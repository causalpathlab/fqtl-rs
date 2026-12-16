//! NATTO's selection z where a variant moves only the spread of a trait.

use fqtl_rs::natto::{fit_natto_traits, NattoParams};
use nalgebra::DMatrix;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

/// Homozygotes of variant 0, few of the samples, have twice the others' sd
/// and the same mean: its z is still standard normal. A variance pooled over
/// the genotypes would make it about 1.7 times too wide.
#[test]
fn a_variant_of_the_variance_alone_has_a_standard_z() {
    let (n, traits) = (2000, 120);
    let mut rng = StdRng::seed_from_u64(1);
    let g = DMatrix::from_fn(n, 3, |_, j| {
        let f = [0.15, 0.3, 0.4][j];
        f64::from(u8::from(rng.random::<f64>() < f) + u8::from(rng.random::<f64>() < f))
    });
    let y = DMatrix::from_fn(n, traits, |i, _| {
        let e: f64 = StandardNormal.sample(&mut rng);
        if g[(i, 0)] == 2.0 {
            2.0 * e
        } else {
            e
        }
    });
    let params = NattoParams {
        num_components: 1,
        backfit_sweeps: 0,
        ..NattoParams::default()
    };
    let fits = fit_natto_traits(&y, &g, &DMatrix::zeros(n, 0), &params).unwrap();
    let z2: f64 = fits
        .iter()
        .map(|f| f.as_ref().unwrap().first().z_wald[0].powi(2))
        .sum();
    let rms = (z2 / traits as f64).sqrt();
    // 1 +- 3 standard errors
    assert!((0.8..1.2).contains(&rms), "{rms}");
}
