//! How a trait is observed. The simulation composes a continuous liability
//! (genetic, confounder and noise terms); a trait is that liability itself,
//! a case/control status cut from it, or a count whose log rate it shifts.
//! Effects in the ground truth stay on the liability scale.

use crate::stats::mean_sd;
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

/// How one trait is observed from its liability on this sample: the case
/// threshold, or the standardization and normalization of the count rates.
#[derive(Debug, Clone)]
pub struct Observer {
    kind: TraitType,
    /// Binary: the number of cases, and the lowest case liability.
    cases: usize,
    threshold: f64,
    /// Counts: the liability's sample mean and sd, and the sample mean of
    /// `exp(z)`, so the rates average `mean` whatever the liability's shape.
    center: f64,
    scale: f64,
    norm: f64,
}

impl Observer {
    pub fn new(liability: &[f64], kind: TraitType) -> Result<Self> {
        kind.check()?;
        let n = liability.len();
        let (center, sd) = mean_sd(liability);
        let scale = if sd > 0.0 { sd } else { 1.0 };
        let mut obs = Self {
            kind,
            cases: 0,
            threshold: f64::NEG_INFINITY,
            center,
            scale,
            norm: 1.0,
        };
        match kind {
            TraitType::Continuous => {}
            TraitType::Binary { prevalence } => {
                let cases = (prevalence * n as f64).round() as usize;
                ensure!(
                    cases >= 1 && cases < n,
                    "a prevalence of {prevalence} leaves {cases} cases among {n} individuals; \
                     a binary trait needs cases and controls"
                );
                let mut sorted = liability.to_vec();
                sorted.sort_by(|a, b| b.total_cmp(a));
                obs.cases = cases;
                obs.threshold = sorted[cases - 1];
            }
            TraitType::Poisson { .. } | TraitType::NegativeBinomial { .. } => {
                let z = liability.iter().map(|&l| ((l - center) / scale).exp());
                obs.norm = z.sum::<f64>() / n.max(1) as f64;
            }
        }
        Ok(obs)
    }

    /// The trait's expected value for an individual of liability `l`: `l`,
    /// whether `l` reaches the case threshold, or the count rate.
    pub fn expected(&self, l: f64) -> f64 {
        match self.kind {
            TraitType::Continuous => l,
            TraitType::Binary { .. } => (l >= self.threshold) as u8 as f64,
            TraitType::Poisson { mean } | TraitType::NegativeBinomial { mean, .. } => {
                mean * ((l - self.center) / self.scale).exp() / self.norm
            }
        }
    }

    /// The trait observed from `liability` (the one this observer was built
    /// on): binary cases by rank (exactly `prevalence · n`), counts drawn at
    /// their rates.
    pub fn observe(&self, liability: &[f64], rng: &mut StdRng) -> Result<Vec<f64>> {
        let n = liability.len();
        Ok(match self.kind {
            TraitType::Continuous => liability.to_vec(),
            TraitType::Binary { .. } => {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| liability[b].total_cmp(&liability[a]));
                let mut y = vec![0.0; n];
                for &i in &order[..self.cases] {
                    y[i] = 1.0;
                }
                y
            }
            TraitType::Poisson { .. } => (liability.iter())
                .map(|&l| Ok(Poisson::new(self.expected(l))?.sample(rng)))
                .collect::<Result<_>>()?,
            TraitType::NegativeBinomial { dispersion, .. } => (liability.iter())
                .map(|&l| {
                    let r = self.expected(l);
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
}

/// The trait observed from `liability` (one value per individual).
pub fn observe(liability: &[f64], kind: TraitType, rng: &mut StdRng) -> Result<Vec<f64>> {
    Observer::new(liability, kind)?.observe(liability, rng)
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
