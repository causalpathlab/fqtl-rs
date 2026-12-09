use candle_core::{Result, Tensor};

/// KL(softmax(logits, dim=1) || Uniform(d)) summed over all distributions.
///
/// For logits shape (L, d, ...), computes `Σ_l Σ_i q[l,i,...] * (log q[l,i,...] - log(α/d))`
/// where `q = softmax(logits, dim=1)` and `α = prior_alpha`.
///
/// Shared across SusieVar and BiSusieVar categorical KL computations.
pub fn kl_categorical_uniform(logits: &Tensor, prior_alpha: f64) -> Result<Tensor> {
    let log_sm = candle_nn::ops::log_softmax(logits, 1)?;
    let sm = log_sm.exp()?;
    let d = sm.dim(1)? as f64;
    let log_prior = (prior_alpha / d).ln();
    let neg_entropy = sm.broadcast_mul(&log_sm)?.sum_all()?;
    let total_distributions = sm.elem_count() as f64 / d;
    neg_entropy - log_prior * total_distributions
}

/// [`kl_categorical_uniform`] of each output column: logits (L, p, k) give (k).
pub fn kl_categorical_uniform_columns(logits: &Tensor, prior_alpha: f64) -> Result<Tensor> {
    let log_sm = candle_nn::ops::log_softmax(logits, 1)?;
    let sm = log_sm.exp()?;
    let d = sm.dim(1)? as f64;
    let log_prior = (prior_alpha / d).ln();
    let neg_entropy = sm.broadcast_mul(&log_sm)?.sum(1)?.sum(0)?;
    neg_entropy - log_prior * sm.dim(0)? as f64
}

/// Compute posterior inclusion probability from per component selection weights.
///
/// PIP_j = 1 - prod_l (1 - alpha_{l,j})
///
/// Computed in log space for numerical stability.
/// Shared across SuSiE-like variational distributions and the multilevel model.
///
/// alpha shape (L, p, k), returns (p, k).
pub fn pip_from_alpha(alpha: &Tensor) -> Result<Tensor> {
    let one_minus = (1.0 - alpha)?.clamp(1e-10, 1.0)?;
    let log_one_minus = one_minus.log()?;
    let sum_log = log_one_minus.sum(0)?;
    1.0 - sum_log.exp()?
}

/// Affine-smoothed sigmoid: ε + (1 - 2ε) · σ(x).
///
/// Maps logits to (ε, 1-ε), ensuring gradients never fully vanish.
/// At x=0, returns 0.5 regardless of ε.
pub fn smoothed_sigmoid(logits: &Tensor, epsilon: f64) -> Result<Tensor> {
    let scale = 1.0 - 2.0 * epsilon;
    (candle_nn::ops::sigmoid(logits)? * scale)? + epsilon
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_smoothed_sigmoid_bounds() -> Result<()> {
        let device = Device::Cpu;
        // Test at extreme logits
        let logits = Tensor::from_vec(vec![-100.0f64, -10.0, 0.0, 10.0, 100.0], (5,), &device)?;
        let eps = 0.01;
        let pi = smoothed_sigmoid(&logits, eps)?;
        let vals: Vec<f64> = pi.to_vec1()?;

        for &v in &vals {
            assert!(v >= eps, "π should be >= ε={}, got {}", eps, v);
            assert!(
                v <= 1.0 - eps,
                "π should be <= 1-ε={}, got {}",
                1.0 - eps,
                v
            );
        }
        // At logit=0, sigmoid=0.5, so π = ε + (1-2ε)*0.5 = 0.5
        assert!(
            (vals[2] - 0.5).abs() < 1e-10,
            "π at logit=0 should be 0.5, got {}",
            vals[2]
        );

        Ok(())
    }
}
