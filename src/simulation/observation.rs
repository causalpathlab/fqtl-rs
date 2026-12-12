//! How a trait is observed. The simulation composes a continuous liability
//! (genetic, confounder and noise terms); a trait is that liability itself,
//! a case/control status cut from it, or a count whose log rate it shifts.
//! Effects in the ground truth stay on the liability scale.

use crate::stats::{is_degenerate, log_sum_exp, mean_sd};
use anyhow::{ensure, Result};
use rand::rngs::StdRng;
use rand_distr::{Distribution, Gamma, Poisson};
use serde::Serialize;

/// The distribution of an observed trait, given its liability.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum TraitType {
    /// The liability itself.
    Continuous,
    /// 1 for the `prevalence` of individuals with the highest liability, else 0.
    Binary { prevalence: f64 },
    /// Poisson with rate `mean · exp(z) / mean(exp(z))`, `z` the liability
    /// standardized on the sample (so the rates average `mean`).
    Poisson { mean: f64 },
    /// Negative binomial with the Poisson's rate and variance
    /// `rate + dispersion · rate²` (a gamma–Poisson mixture).
    #[serde(rename = "negbin")]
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

/// Default fraction of cases of a binary trait.
pub const DEFAULT_PREVALENCE: f64 = 0.1;
/// Default mean count of a count trait.
pub const DEFAULT_MEAN_COUNT: f64 = 5.0;
/// Default overdispersion of a negative binomial trait.
pub const DEFAULT_DISPERSION: f64 = 0.5;

/// How one trait is observed from its liability on this sample.
#[derive(Debug, Clone, Copy)]
pub struct Observer {
    kind: TraitType,
    scale: Scale,
}

/// The trait's expected value as a function of the liability `l`.
#[derive(Debug, Clone, Copy)]
enum Scale {
    /// `l` itself.
    Liability,
    /// A case when `l` is at or above the threshold.
    Threshold(f64),
    /// The count rate `mean · exp((l − offset) / sd)`, whose sample mean is
    /// `mean` whatever the liability's shape.
    LogRate { mean: f64, offset: f64, sd: f64 },
}

impl Observer {
    pub fn new(liability: &[f64], kind: TraitType) -> Result<Self> {
        kind.check()?;
        let n = liability.len();
        ensure!(n > 0, "no individuals to observe a trait on");
        let scale = match kind {
            TraitType::Continuous => Scale::Liability,
            TraitType::Binary { prevalence } => {
                let cases = (prevalence * n as f64).round() as usize;
                ensure!(
                    cases >= 1 && cases < n,
                    "a prevalence of {prevalence} leaves {cases} cases among {n} individuals; \
                     a binary trait needs cases and controls"
                );
                let mut l = liability.to_vec();
                let (_, &mut t, _) = l.select_nth_unstable_by(cases - 1, |a, b| b.total_cmp(a));
                Scale::Threshold(t)
            }
            TraitType::Poisson { mean } | TraitType::NegativeBinomial { mean, .. } => {
                let (center, sd) = mean_sd(liability);
                let sd = if is_degenerate(center, sd) { 1.0 } else { sd };
                let z: Vec<f64> = liability.iter().map(|&l| (l - center) / sd).collect();
                // ln mean(exp(z)), so the rates average `mean`
                let log_norm = log_sum_exp(&z) - (n as f64).ln();
                Scale::LogRate {
                    mean,
                    offset: center + sd * log_norm,
                    sd,
                }
            }
        };
        Ok(Self { kind, scale })
    }

    /// Whether the trait is the liability itself.
    pub fn is_liability(&self) -> bool {
        matches!(self.scale, Scale::Liability)
    }

    /// The trait's expected value for an individual of liability `l`: `l`,
    /// whether `l` reaches the case threshold, or the count rate.
    pub fn expected(&self, l: f64) -> f64 {
        match self.scale {
            Scale::Liability => l,
            Scale::Threshold(t) => f64::from(u8::from(l >= t)),
            Scale::LogRate { mean, offset, sd } => mean * ((l - offset) / sd).exp(),
        }
    }

    /// Observe the trait in place: `y` holds each individual's liability and
    /// gets the observed trait. A binary trait is its expected value (cases
    /// are the `prevalence` of highest liabilities, barring ties); counts are
    /// drawn at their rates.
    pub fn observe(&self, y: &mut [f64], rng: &mut StdRng) -> Result<()> {
        match self.kind {
            TraitType::Continuous => {}
            TraitType::Binary { .. } => y.iter_mut().for_each(|v| *v = self.expected(*v)),
            TraitType::Poisson { .. } => {
                for v in y {
                    *v = Poisson::new(self.expected(*v))?.sample(rng);
                }
            }
            TraitType::NegativeBinomial { dispersion, .. } => {
                // the rate times a gamma of mean 1 and variance `dispersion`
                let gamma = Gamma::new(1.0 / dispersion, dispersion)?;
                for v in y {
                    let r = self.expected(*v) * gamma.sample(rng);
                    // a gamma draw can underflow to 0, which Poisson refuses
                    *v = if r > 0.0 {
                        Poisson::new(r)?.sample(rng)
                    } else {
                        0.0
                    };
                }
            }
        }
        Ok(())
    }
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

    fn observe(liability: &[f64], kind: TraitType, rng: &mut StdRng) -> Result<Vec<f64>> {
        let mut y = liability.to_vec();
        Observer::new(liability, kind)?.observe(&mut y, rng)?;
        Ok(y)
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
            let mean_where = |keep: fn(f64) -> bool| {
                let v: Vec<f64> = (0..l.len()).filter(|&i| keep(l[i])).map(|i| y[i]).collect();
                mean_var(&v).0
            };
            assert!(mean_where(|li| li >= 0.0) > 2.0 * mean_where(|li| li < 0.0));
        }
        // the dispersion adds variance beyond the Poisson's
        assert!(mean_var(&nb).1 > 1.5 * mean_var(&p).1);
    }

    #[test]
    fn heavy_tailed_liabilities_keep_the_mean_count() {
        // t-like tails: a few liabilities far out
        let mut l = liability(5000);
        l[0] = 40.0;
        l[1] = -30.0;
        let kind = TraitType::Poisson { mean: 5.0 };
        let obs = Observer::new(&l, kind).unwrap();
        let mean_rate = l.iter().map(|&v| obs.expected(v)).sum::<f64>() / l.len() as f64;
        assert!((mean_rate - 5.0).abs() < 1e-9, "mean rate {mean_rate}");
        assert!(observe(&l, kind, &mut StdRng::seed_from_u64(1)).is_ok());
    }

    #[test]
    fn a_binary_trait_needs_cases_and_controls() {
        let l = liability(4);
        let mut rng = StdRng::seed_from_u64(1);
        for prevalence in [0.1, 0.9] {
            assert!(observe(&l, TraitType::Binary { prevalence }, &mut rng).is_err());
        }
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
