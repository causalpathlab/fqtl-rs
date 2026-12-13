mod gaussian;
mod negbinom;
mod poisson;

pub use gaussian::GaussianLikelihood;
pub use negbinom::NegativeBinomialLikelihood;
pub use poisson::PoissonLikelihood;

use candle_core::{Result, Tensor};

/// Log-scales (log-variance, log-mean, log-dispersion) are clamped to
/// [−MAX_LOG_SCALE, MAX_LOG_SCALE].
const MAX_LOG_SCALE: f32 = 10.0;

/// Each output's mean and variance, (1, k) each, of `y` (n, k).
fn mean_var(y: &Tensor) -> Result<(Tensor, Tensor)> {
    let mean = y.mean_keepdim(0)?;
    let var = y.broadcast_sub(&mean)?.sqr()?.mean_keepdim(0)?;
    Ok((mean, var))
}

/// log `v` within the clamp of a log-scale (log 0 at its lower end).
fn clamped_log(v: &Tensor) -> Result<Tensor> {
    super::ops::clamp(&v.log()?, -MAX_LOG_SCALE, MAX_LOG_SCALE)
}

/// A log-scale clamped, with the factor of the clamp's gradient.
fn clamp_log_scale(v: f32) -> (f32, f32) {
    (
        v.clamp(-MAX_LOG_SCALE, MAX_LOG_SCALE),
        super::ops::clamp_factor(v, -MAX_LOG_SCALE, MAX_LOG_SCALE),
    )
}
