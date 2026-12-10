//! SuSiE fit by Gibbs sampling.
//!
//! [`fit_sparse_regression_mcmc`] samples `y = sum_l x_{g_l} b_l + eps`, as
//! SuSiE's model with each effect on one variable `g_l` or off, from `X'X`
//! and `X'y`. A sweep draws each effect's variable (or none) with its size
//! integrated out, then the size; then the share of effects off and the
//! effect variance.

mod regression;

pub use regression::fit_sparse_regression_mcmc;

/// One posterior sample.
pub struct SparseSample {
    /// The variable each effect picked, `None` for an effect that is off.
    pub selected: Vec<Option<usize>>,
    /// Each effect's size (0 when off).
    pub betas: Vec<f32>,
}

/// Result of MCMC sparse regression.
pub struct SparseResult {
    pub samples: Vec<SparseSample>,
    /// Posterior inclusion probabilities: the share of samples in which some
    /// effect picked the variable. Length p.
    pub pip: Vec<f32>,
    /// Posterior mean of the effect `theta_j = sum_{l: g_l = j} b_l`, length p.
    pub posterior_mean_beta: Vec<f32>,
    /// Posterior standard deviation of `theta_j`, length p.
    pub posterior_std_beta: Vec<f32>,
}

/// PIP and the posterior mean and standard deviation of each variable's
/// effect, from the samples.
pub(crate) fn summarize_samples(samples: Vec<SparseSample>, p: usize) -> SparseResult {
    let t = samples.len() as f32;
    let (mut pip, mut sum, mut sum_sq) = (vec![0.0f32; p], vec![0.0f32; p], vec![0.0f32; p]);
    let mut theta = vec![0.0f32; p];
    for s in &samples {
        for (j, &b) in s.selected.iter().zip(&s.betas) {
            if let Some(j) = *j {
                theta[j] += b;
            }
        }
        for (i, &j) in s.selected.iter().enumerate() {
            // a variable picked by several effects counts once
            let Some(j) = j else { continue };
            if s.selected[..i].contains(&Some(j)) {
                continue;
            }
            pip[j] += 1.0;
            sum[j] += theta[j];
            sum_sq[j] += theta[j] * theta[j];
        }
        for &j in s.selected.iter().flatten() {
            theta[j] = 0.0;
        }
    }
    let posterior_mean_beta: Vec<f32> = sum.iter().map(|&m| m / t).collect();
    let posterior_std_beta = posterior_mean_beta
        .iter()
        .zip(&sum_sq)
        .map(|(&mu, &m2)| (m2 / t - mu * mu).max(0.0).sqrt())
        .collect();
    for v in &mut pip {
        *v /= t;
    }
    SparseResult {
        samples,
        pip,
        posterior_mean_beta,
        posterior_std_beta,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_counts_a_variable_once_per_sample() {
        let samples = vec![
            // two effects on variable 1; one off
            SparseSample {
                selected: vec![Some(1), Some(1), None],
                betas: vec![1.0, 2.0, 0.0],
            },
            SparseSample {
                selected: vec![Some(0), Some(1), None],
                betas: vec![4.0, 1.0, 0.0],
            },
        ];
        let r = summarize_samples(samples, 3);
        assert_eq!(r.pip, vec![0.5, 1.0, 0.0]);
        // theta_1 is 3 then 1; theta_0 is 0 then 4
        assert_eq!(r.posterior_mean_beta, vec![2.0, 2.0, 0.0]);
        assert_eq!(r.posterior_std_beta, vec![2.0, 1.0, 0.0]);
    }
}
