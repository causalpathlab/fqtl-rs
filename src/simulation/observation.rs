//! How a trait is observed. The simulation composes a continuous liability
//! (genetic, confounder and noise terms); a trait is that liability itself,
//! a case/control status cut from it, or a count whose log rate it shifts.
//! Effects in the ground truth stay on the liability scale.

use crate::stats::mean_sd;
use anyhow::{ensure, Result};
use rand::rngs::StdRng;
use rand_distr::{Distribution, Gamma, Poisson};

/// The distribution of an observed trait, given its liability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TraitType {
    /// The liability itself.
    Continuous,
    /// 1 for the `prevalence` of individuals with the highest liability, else 0.
    Binary { prevalence: f64 },
    /// Poisson with rate `mean · exp(z − 1/2)`, `z` the liability
    /// standardized on the sample (mean rate about `mean`).
    Poisson { mean: f64 },
    /// Negative binomial with the Poisson's rate and variance
    /// `rate + dispersion · rate²` (a gamma–Poisson mixture).
    NegativeBinomial { mean: f64, dispersion: f64 },
}

impl TraitType {
    pub fn name(self) -> &'static str {
        match self {
            TraitType::Continuous => "continuous",
            TraitType::Binary { .. } => "binary",
            TraitType::Poisson { .. } => "poisson",
            TraitType::NegativeBinomial { .. } => "negbin",
        }
    }

    /// Check the parameters.
    pub fn check(self) -> Result<()> {
        match self {
            TraitType::Continuous => {}
            TraitType::Binary { prevalence } => ensure!(
                prevalence > 0.0 && prevalence < 1.0,
                "the prevalence of a binary trait must be in (0, 1); got {prevalence}"
            ),
            TraitType::Poisson { mean } => {
                ensure!(mean > 0.0, "the mean count must be positive; got {mean}")
            }
            TraitType::NegativeBinomial { mean, dispersion } => ensure!(
                mean > 0.0 && dispersion > 0.0,
                "the mean count and dispersion must be positive; got {mean} and {dispersion}"
            ),
        }
        Ok(())
    }
}

/// The trait observed from `liability` (one value per individual).
pub fn observe(liability: &[f64], kind: TraitType, rng: &mut StdRng) -> Result<Vec<f64>> {
    kind.check()?;
    let n = liability.len();
    Ok(match kind {
        TraitType::Continuous => liability.to_vec(),
        TraitType::Binary { prevalence } => {
            let cases = (prevalence * n as f64).round() as usize;
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| liability[b].total_cmp(&liability[a]));
            let mut y = vec![0.0; n];
            for &i in &order[..cases.min(n)] {
                y[i] = 1.0;
            }
            y
        }
        TraitType::Poisson { mean } => (rates(liability, mean).iter())
            .map(|&r| Ok(Poisson::new(r)?.sample(rng)))
            .collect::<Result<_>>()?,
        TraitType::NegativeBinomial { mean, dispersion } => (rates(liability, mean).iter())
            .map(|&r| {
                let r = Gamma::new(1.0 / dispersion, r * dispersion)?.sample(rng);
                // a gamma draw can underflow to 0, which Poisson refuses
                Ok(if r > 0.0 {
                    Poisson::new(r)?.sample(rng)
                } else {
                    0.0
                })
            })
            .collect::<Result<_>>()?,
    })
}

/// `mean · exp(z − 1/2)`, `z` the liability standardized on the sample.
fn rates(liability: &[f64], mean: f64) -> Vec<f64> {
    let (m, sd) = mean_sd(liability);
    let sd = if sd > 0.0 { sd } else { 1.0 };
    liability
        .iter()
        .map(|&l| mean * ((l - m) / sd - 0.5).exp())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_distr::StandardNormal;

    fn liability(n: usize) -> Vec<f64> {
        let mut rng = StdRng::seed_from_u64(7);
        (0..n).map(|_| StandardNormal.sample(&mut rng)).collect()
    }

    fn mean_var(v: &[f64]) -> (f64, f64) {
        let (m, sd) = mean_sd(v);
        (m, sd * sd)
    }

    #[test]
    fn continuous_is_the_liability() {
        let l = liability(100);
        let y = observe(&l, TraitType::Continuous, &mut StdRng::seed_from_u64(1)).unwrap();
        assert_eq!(y, l);
    }

    #[test]
    fn cases_are_the_highest_liabilities() {
        let l = liability(1000);
        let kind = TraitType::Binary { prevalence: 0.1 };
        let y = observe(&l, kind, &mut StdRng::seed_from_u64(1)).unwrap();
        assert_eq!(y.iter().filter(|&&v| v == 1.0).count(), 100);
        assert!(y.iter().all(|&v| v == 0.0 || v == 1.0));
        let lowest_case = (0..1000).filter(|&i| y[i] == 1.0).map(|i| l[i]);
        let highest_control = (0..1000).filter(|&i| y[i] == 0.0).map(|i| l[i]);
        assert!(
            lowest_case.fold(f64::INFINITY, f64::min) > highest_control.fold(f64::MIN, f64::max)
        );
    }

    #[test]
    fn counts_have_the_mean_and_follow_the_liability() {
        let l = liability(20_000);
        let mut rng = StdRng::seed_from_u64(1);
        let p = observe(&l, TraitType::Poisson { mean: 5.0 }, &mut rng).unwrap();
        let kind = TraitType::NegativeBinomial {
            mean: 5.0,
            dispersion: 0.5,
        };
        let nb = observe(&l, kind, &mut rng).unwrap();
        for y in [&p, &nb] {
            assert!(y.iter().all(|&v| v >= 0.0 && v.fract() == 0.0));
            let (m, _) = mean_var(y);
            assert!((m - 5.0).abs() < 0.3, "mean {m}");
            // more liability, more counts
            let (lo, hi): (Vec<f64>, Vec<f64>) = (0..l.len()).map(|i| (l[i], y[i])).fold(
                (Vec::new(), Vec::new()),
                |(mut lo, mut hi), (li, yi)| {
                    if li < 0.0 {
                        lo.push(yi)
                    } else {
                        hi.push(yi)
                    }
                    (lo, hi)
                },
            );
            assert!(mean_var(&hi).0 > 2.0 * mean_var(&lo).0);
        }
        // the dispersion adds variance beyond the Poisson's
        assert!(mean_var(&nb).1 > 1.5 * mean_var(&p).1);
    }

    #[test]
    fn bad_parameters_are_refused() {
        let l = liability(10);
        let mut rng = StdRng::seed_from_u64(1);
        for kind in [
            TraitType::Binary { prevalence: 0.0 },
            TraitType::Binary { prevalence: 1.0 },
            TraitType::Poisson { mean: 0.0 },
            TraitType::NegativeBinomial {
                mean: 1.0,
                dispersion: 0.0,
            },
        ] {
            assert!(observe(&l, kind, &mut rng).is_err(), "{kind:?}");
        }
    }
}
