mod gaussian;
mod negbinom;
mod poisson;

pub use gaussian::GaussianLikelihood;
pub use negbinom::NegativeBinomialLikelihood;
pub use poisson::PoissonLikelihood;

/// Log-scales (log-variance, log-mean, log-dispersion) are clamped to
/// [−MAX_LOG_SCALE, MAX_LOG_SCALE].
const MAX_LOG_SCALE: f32 = 10.0;

/// A log-scale clamped, with the factor of the clamp's gradient.
fn clamp_log_scale(v: f32) -> (f32, f32) {
    (
        v.clamp(-MAX_LOG_SCALE, MAX_LOG_SCALE),
        super::ops::clamp_factor(v, -MAX_LOG_SCALE, MAX_LOG_SCALE),
    )
}
