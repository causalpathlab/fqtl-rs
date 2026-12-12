//! The operations of every training step, with backward passes that skip
//! work candle's would do. Candle differentiates both operands of a matrix
//! product, so `X.matmul(θ)` also forms the n × p gradient of the constant
//! design; its clamp, a maximum then a minimum, differentiates the
//! broadcast bounds too; and a likelihood or a draw of η built from a dozen
//! elementwise ops takes a single-threaded backward pass for each. On the
//! CPU in f32 these run as custom ops, each one parallel pass forward and
//! one back, with gradients in closed form; elsewhere they fall back to
//! candle's ops, with the same values and gradients.

use candle_core::cpu_backend::unary_map;
use candle_core::{
    CpuStorage, CustomOp1, CustomOp2, DType, Device, Layout, Result, Shape, Storage, Tensor,
};
use rayon::prelude::*;

/// A constant design X, (n, p), and X ⊙ X, multiplied into coefficients;
/// no gradient reaches them.
pub struct Design {
    x: Tensor,
    x_sq: Tensor,
}

impl Design {
    pub fn new(x: Tensor) -> Result<Self> {
        debug_assert!(!x.is_variable(), "a design is constant");
        Ok(Self { x_sq: x.sqr()?, x })
    }

    /// X θ for θ (p, m)
    pub fn mul(&self, theta: &Tensor) -> Result<Tensor> {
        fixed_matmul(&self.x, theta)
    }

    /// (X ⊙ X) θ for θ (p, m)
    pub fn mul_sq(&self, theta: &Tensor) -> Result<Tensor> {
        fixed_matmul(&self.x_sq, theta)
    }
}

fn fixed_matmul(x: &Tensor, theta: &Tensor) -> Result<Tensor> {
    if fast(x) && fast(theta) {
        theta.contiguous()?.apply_op1(FixedMatmul { x: x.clone() })
    } else {
        x.matmul(theta)
    }
}

/// `t` clamped to [lo, hi], with candle's gradient: 1 inside, 0 outside,
/// and ½ at a bound.
pub fn clamp(t: &Tensor, lo: f32, hi: f32) -> Result<Tensor> {
    if lo.partial_cmp(&hi).is_none_or(|o| o.is_gt()) {
        candle_core::bail!("clamp to [{lo}, {hi}]: no such interval");
    }
    if fast(t) {
        t.apply_op1(Clamp { lo, hi })
    } else {
        t.clamp(lo, hi)
    }
}

/// Paul Mineiro's fast lgamma, for x > 0:
/// −2.081061466 − x + 0.0833333/(x+3) − log(x(1+x)(2+x)) + (2.5+x) log(x+3).
/// The fused likelihoods use it value by value ([`lgamma_value`]).
pub fn lgamma(x: &Tensor) -> Result<Tensor> {
    let xp3 = (x + 3.0)?;
    let logterm = ((x * (x + 1.0)?)? * (x + 2.0)?)?.log()?;
    let mult_term = ((x + 2.5)? * xp3.log()?)?;
    ((((xp3.recip()? * f64::from(LGAMMA_C1))? - f64::from(LGAMMA_C0))? - x)? - logterm)? + mult_term
}

const LGAMMA_C0: f32 = 2.081_061_5;
const LGAMMA_C1: f32 = 0.083_333_3;

/// Draws η = mean + std ⊙ ε of the noise `eps` (S, n, k), for `mean` and
/// `std` (n, k).
pub fn reparam(mean: &Tensor, std: &Tensor, eps: &Tensor) -> Result<Tensor> {
    let fits = std.dims() == mean.dims() && eps.rank() == 3 && eps.dims()[1..] == *mean.dims();
    if fast(mean) && fast(std) && fast(eps) && fits && mean.elem_count() > 0 {
        let op = Reparam {
            eps: eps.contiguous()?,
        };
        mean.contiguous()?.apply_op2(&std.contiguous()?, op)
    } else {
        mean.unsqueeze(0)?
            .broadcast_add(&eps.broadcast_mul(&std.unsqueeze(0)?)?)
    }
}

/// One element's term of a log-likelihood, log p(y | a, b), given the
/// linear predictors a and b (b = 0 where there is one), and its partial
/// derivatives in a and b.
pub trait Term: Send + Sync + 'static {
    fn value(&self, y: f32, a: f32, b: f32) -> f32;
    fn grad(&self, y: f32, a: f32, b: f32) -> [f32; 2];
}

/// Σ over (n, k) of `term` for each of S draws of the linear predictors
/// `etas` (one or two, each (S, n, k)) given `y` (n, k): (S,). One fused op
/// on the CPU in f32; elsewhere `candle_ops`, the same sum in candle's ops.
pub fn fused_log_likelihood(
    term: impl Term,
    y: &Tensor,
    etas: &[&Tensor],
    candle_ops: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    let fits = |eta: &Tensor| fast(eta) && eta.rank() == 3 && eta.dims()[1..] == *y.dims();
    if !(fast(y) && y.elem_count() > 0 && etas.iter().all(|eta| fits(eta))) {
        return candle_ops();
    }
    let op = Fused {
        term,
        y: y.contiguous()?,
    };
    match etas {
        [a] => a.contiguous()?.apply_op1(op),
        [a, b] => a.contiguous()?.apply_op2(&b.contiguous()?, op),
        _ => candle_ops(),
    }
}

/// The factor of candle's clamp gradient at `v`: 1 inside [lo, hi], 0
/// outside, halved at each bound it ties.
pub fn clamp_factor(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo || v > hi {
        return 0.0;
    }
    let mut factor = 1.0;
    if v == lo {
        factor *= 0.5;
    }
    if v == hi {
        factor *= 0.5;
    }
    factor
}

/// Mineiro's lgamma approximation of one value (see [`lgamma`]).
pub fn lgamma_value(x: f32) -> f32 {
    -LGAMMA_C0 - x + LGAMMA_C1 / (x + 3.0) - (x * (1.0 + x) * (2.0 + x)).ln()
        + (2.5 + x) * (x + 3.0).ln()
}

/// The derivative of [`lgamma_value`]:
/// −1 − 0.0833333/(x+3)² − 1/x − 1/(1+x) − 1/(2+x) + log(x+3) + (2.5+x)/(x+3).
pub fn lgamma_deriv(x: f32) -> f32 {
    let xp3 = x + 3.0;
    -1.0 - LGAMMA_C1 / (xp3 * xp3) - 1.0 / x - 1.0 / (1.0 + x) - 1.0 / (2.0 + x)
        + xp3.ln()
        + (2.5 + x) / xp3
}

fn fast(t: &Tensor) -> bool {
    t.device().is_cpu() && t.dtype() == DType::F32
}

/// `f` of each element of an f32 tensor's storage, in its layout's order.
fn map_f32(
    storage: &CpuStorage,
    layout: &Layout,
    f: impl FnMut(f32) -> f32,
) -> Result<(CpuStorage, Shape)> {
    let out = unary_map(storage.as_slice::<f32>()?, layout, f);
    Ok((CpuStorage::F32(out), layout.shape().clone()))
}

/// The gradient `f(arg, grad)` of an elementwise op, element by element.
fn map_grad(arg: &Tensor, grad: &Tensor, f: impl Fn(f32, f32) -> f32) -> Result<Tensor> {
    let arg_values: Vec<f32> = arg.flatten_all()?.to_vec1()?;
    let grad_values: Vec<f32> = grad.flatten_all()?.to_vec1()?;
    let out: Vec<f32> = arg_values
        .into_iter()
        .zip(grad_values)
        .map(|(v, g)| f(v, g))
        .collect();
    Tensor::from_vec(out, arg.shape(), arg.device())
}

/// θ ↦ X θ: backward gives Xᵀ g, and nothing for X.
struct FixedMatmul {
    x: Tensor,
}

impl CustomOp1 for FixedMatmul {
    fn name(&self) -> &'static str {
        "fixed-design-matmul"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let theta = contiguous_f32(storage, layout)?;
        let y = self
            .x
            .matmul(&Tensor::from_slice(theta, layout.shape(), &Device::Cpu)?)?;
        let shape = y.shape().clone();
        Ok((CpuStorage::F32(y.flatten_all()?.to_vec1()?), shape))
    }

    fn bwd(&self, _theta: &Tensor, _y: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        Ok(Some(self.x.t()?.matmul(&grad.contiguous()?)?))
    }
}

struct Clamp {
    lo: f32,
    hi: f32,
}

impl CustomOp1 for Clamp {
    fn name(&self) -> &'static str {
        "clamp"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        map_f32(storage, layout, |v| v.max(self.lo).min(self.hi))
    }

    /// As candle's maximum then minimum: a tie with a bound halves the
    /// gradient.
    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let (lo, hi) = (self.lo, self.hi);
        Ok(Some(map_grad(arg, grad, |v, g| {
            g * clamp_factor(v, lo, hi)
        })?))
    }
}

/// The values of a contiguous f32 storage.
fn contiguous_f32<'a>(storage: &'a CpuStorage, layout: &Layout) -> Result<&'a [f32]> {
    match layout.contiguous_offsets() {
        Some((start, end)) => Ok(&storage.as_slice::<f32>()?[start..end]),
        None => candle_core::bail!("a fused op needs contiguous inputs"),
    }
}

/// `f` of the values of a contiguous f32 tensor on the CPU, read in place.
fn with_f32<R>(t: &Tensor, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
    let (storage, layout) = t.storage_and_layout();
    match &*storage {
        Storage::Cpu(cpu) => Ok(f(contiguous_f32(cpu, layout)?)),
        _ => candle_core::bail!("a fused op runs on the CPU"),
    }
}

/// Rows of this many elements or more are split across threads.
const MIN_PAR_LEN: usize = 4096;

/// η = mean + std ⊙ ε for the constant noise ε (S, n, k).
struct Reparam {
    eps: Tensor,
}

impl CustomOp2 for Reparam {
    fn name(&self) -> &'static str {
        "reparam"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (mean, std) = (contiguous_f32(s1, l1)?, contiguous_f32(s2, l2)?);
        let nk = mean.len();
        let out = with_f32(&self.eps, |eps| {
            eps.par_iter()
                .with_min_len(MIN_PAR_LEN)
                .enumerate()
                .map(|(j, e)| mean[j % nk] + std[j % nk] * e)
                .collect()
        })?;
        Ok((CpuStorage::F32(out), self.eps.shape().clone()))
    }

    /// ∂/∂mean = Σ_s g, ∂/∂std = Σ_s g ε
    fn bwd(
        &self,
        mean: &Tensor,
        _std: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let nk = mean.elem_count();
        let (d_mean, d_std): (Vec<f32>, Vec<f32>) = with_f32(&grad.contiguous()?, |g| {
            with_f32(&self.eps, |eps| {
                (0..nk)
                    .into_par_iter()
                    .with_min_len(MIN_PAR_LEN)
                    .map(|i| {
                        (i..g.len())
                            .step_by(nk)
                            .fold((0f32, 0f32), |(m, s), j| (m + g[j], s + g[j] * eps[j]))
                    })
                    .unzip()
            })
        })??;
        Ok((
            Some(Tensor::from_vec(d_mean, mean.shape(), mean.device())?),
            Some(Tensor::from_vec(d_std, mean.shape(), mean.device())?),
        ))
    }
}

/// A log-likelihood of one or two linear predictors, fused: forward sums
/// the terms of each draw, backward gives each element's gradient.
struct Fused<T> {
    term: T,
    /// contiguous, f32, on the CPU
    y: Tensor,
}

impl<T: Term> Fused<T> {
    /// Each draw's sum, from partial sums over chunks of each draw, all
    /// chunks of all draws in parallel, added in a fixed order so the sum
    /// does not depend on the threads.
    fn forward(&self, a: &[f32], b: Option<&[f32]>) -> Result<(CpuStorage, Shape)> {
        let draws: Vec<f32> = with_f32(&self.y, |y| {
            let nk = y.len();
            let chunks_per_draw = nk.div_ceil(MIN_PAR_LEN);
            let partial: Vec<f64> = (0..a.len() / nk * chunks_per_draw)
                .into_par_iter()
                .map(|c| {
                    let (s, start) = (c / chunks_per_draw, c % chunks_per_draw * MIN_PAR_LEN);
                    (start..nk.min(start + MIN_PAR_LEN))
                        .map(|i| {
                            let j = s * nk + i;
                            let b = b.map_or(0.0, |b| b[j]);
                            f64::from(self.term.value(y[i], a[j], b))
                        })
                        .sum()
                })
                .collect();
            partial
                .chunks(chunks_per_draw)
                .map(|draw| draw.iter().sum::<f64>() as f32)
                .collect()
        })?;
        let num_draws = draws.len();
        Ok((CpuStorage::F32(draws), Shape::from(num_draws)))
    }

    /// The gradients in a and, given b, in b.
    fn backward(
        &self,
        a: &Tensor,
        b: Option<&Tensor>,
        grad: &Tensor,
    ) -> Result<[Option<Tensor>; 2]> {
        let g: Vec<f32> = grad.to_vec1()?;
        let (d_a, d_b) = with_f32(&self.y, |y| {
            with_f32(a, |a_values| {
                let nk = y.len();
                let grad_at = |j: usize, b: f32| {
                    let [d_a, d_b] = self.term.grad(y[j % nk], a_values[j], b);
                    (g[j / nk] * d_a, g[j / nk] * d_b)
                };
                let indices = (0..a_values.len())
                    .into_par_iter()
                    .with_min_len(MIN_PAR_LEN);
                match b {
                    None => Ok((indices.map(|j| grad_at(j, 0.0).0).collect(), None)),
                    Some(b) => with_f32(b, |b_values| {
                        let (d_a, d_b): (Vec<f32>, Vec<f32>) =
                            indices.map(|j| grad_at(j, b_values[j])).unzip();
                        (d_a, Some(d_b))
                    }),
                }
            })
        })???;
        let tensor = |d: Vec<f32>| Tensor::from_vec(d, a.shape(), a.device());
        Ok([Some(tensor(d_a)?), d_b.map(tensor).transpose()?])
    }
}

impl<T: Term> CustomOp1 for Fused<T> {
    fn name(&self) -> &'static str {
        "fused-log-likelihood"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        self.forward(contiguous_f32(storage, layout)?, None)
    }

    fn bwd(&self, a: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let [d_a, _] = self.backward(a, None, grad)?;
        Ok(d_a)
    }
}

impl<T: Term> CustomOp2 for Fused<T> {
    fn name(&self) -> &'static str {
        "fused-log-likelihood"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        self.forward(contiguous_f32(s1, l1)?, Some(contiguous_f32(s2, l2)?))
    }

    fn bwd(
        &self,
        a: &Tensor,
        b: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let [d_a, d_b] = self.backward(a, Some(b), grad)?;
        Ok((d_a, d_b))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use candle_core::Var;

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
        (a - b)?.abs()?.max_all()?.to_dtype(DType::F64)?.to_scalar()
    }

    /// Values and gradients in each of `vars` of `f` and `g` agree, through
    /// a nonlinear loss.
    pub(in crate::regression::sgvb) fn agree_all(
        vars: &[&Var],
        f: impl Fn(&[&Tensor]) -> Result<Tensor>,
        g: impl Fn(&[&Tensor]) -> Result<Tensor>,
        tol: f64,
    ) -> Result<()> {
        let inputs: Vec<&Tensor> = vars.iter().map(|v| v.as_tensor()).collect();
        let (a, b) = (f(&inputs)?, g(&inputs)?);
        let scale = |t: &Tensor| -> Result<f64> {
            Ok(t.abs()?
                .max_all()?
                .to_dtype(DType::F64)?
                .to_scalar::<f64>()?
                .max(1.0))
        };
        assert!(max_diff(&a, &b)? <= tol * scale(&a)?, "values differ");
        let (ga, gb) = (
            a.sqr()?.sum_all()?.backward()?,
            b.sqr()?.sum_all()?.backward()?,
        );
        for v in vars {
            let (ga, gb) = (ga.get(v).unwrap(), gb.get(v).unwrap());
            assert!(max_diff(ga, gb)? <= tol * scale(ga)?, "gradients differ");
        }
        Ok(())
    }

    /// [`agree_all`] for one variable.
    fn agree(
        v: &Var,
        f: impl Fn(&Tensor) -> Result<Tensor>,
        g: impl Fn(&Tensor) -> Result<Tensor>,
        tol: f64,
    ) -> Result<()> {
        agree_all(&[v], |t| f(t[0]), |t| g(t[0]), tol)
    }

    #[test]
    fn the_design_products_match_matmul() -> Result<()> {
        let x = Tensor::randn(0f32, 1., (40, 7), &Device::Cpu)?;
        let design = Design::new(x.clone())?;
        let theta = Var::from_tensor(&Tensor::randn(0f32, 1., (7, 3), &Device::Cpu)?)?;
        agree(&theta, |t| design.mul(t), |t| x.matmul(t), 1e-5)?;
        agree(&theta, |t| design.mul_sq(t), |t| x.sqr()?.matmul(t), 1e-5)?;
        // a transposed (non-contiguous) θ
        let theta_t = Var::from_tensor(&Tensor::randn(0f32, 1., (3, 7), &Device::Cpu)?)?;
        agree(
            &theta_t,
            |t| design.mul(&t.t()?),
            |t| x.matmul(&t.t()?),
            1e-5,
        )
    }

    #[test]
    fn clamp_matches_candles_at_and_between_its_bounds() -> Result<()> {
        let mut values: Vec<f32> = Tensor::randn(0f32, 3., 100, &Device::Cpu)?.to_vec1()?;
        values.extend([-1.0, 2.0, 0.0]);
        let v = Var::from_tensor(&Tensor::new(values, &Device::Cpu)?)?;
        agree(&v, |t| clamp(t, -1.0, 2.0), |t| t.clamp(-1f32, 2f32), 0.0)?;
        agree(
            &v,
            |t| clamp(t, 0.0, f32::INFINITY),
            |t| t.clamp(0f32, f32::INFINITY),
            0.0,
        )?;
        // a transposed input
        let m = Var::from_tensor(&Tensor::randn(0f32, 3., (4, 6), &Device::Cpu)?)?;
        agree(
            &m,
            |t| clamp(&t.t()?, -1.0, 2.0),
            |t| t.t()?.clamp(-1f32, 2f32),
            0.0,
        )?;
        assert!(clamp(v.as_tensor(), 1.0, 0.0).is_err());
        Ok(())
    }

    #[test]
    fn lgamma_is_close() -> Result<()> {
        let x = Tensor::new(&[1f32, 2., 5., 10.], &Device::Cpu)?;
        for x in [x.clone(), x.to_dtype(DType::F64)?] {
            let vals: Vec<f64> = lgamma(&x)?.to_dtype(DType::F64)?.to_vec1()?;
            for (v, exact) in vals.iter().zip([0.0, 0.0, 3.178_054, 12.801_827]) {
                assert!((v - exact).abs() < 1e-3, "{v} vs {exact}");
            }
        }
        for (x, exact) in [(1f32, 0f32), (2., 0.), (5., 3.178_054), (10., 12.801_827)] {
            assert!((lgamma_value(x) - exact).abs() < 1e-3);
            // a central difference
            let h = 1e-2;
            let numeric = (lgamma_value(x + h) - lgamma_value(x - h)) / (2.0 * h);
            assert!((lgamma_deriv(x) - numeric).abs() < 1e-3, "{x}");
        }
        Ok(())
    }

    /// In f64 every op falls back to candle's, with the same values.
    #[test]
    fn f64_falls_back_with_the_same_values() -> Result<()> {
        let x = Tensor::randn(0f32, 1., (6, 3), &Device::Cpu)?;
        let theta = Tensor::randn(0f32, 1., (3, 2), &Device::Cpu)?;
        let t = Tensor::randn(0f32, 3., 50, &Device::Cpu)?;
        let f64 = |t: &Tensor| t.to_dtype(DType::F64);
        let pairs = [
            (
                Design::new(x.clone())?.mul(&theta)?,
                Design::new(f64(&x)?)?.mul(&f64(&theta)?)?,
            ),
            (clamp(&t, -1.0, 2.0)?, clamp(&f64(&t)?, -1.0, 2.0)?),
        ];
        for (a, b) in pairs {
            assert!(max_diff(&a.to_dtype(DType::F64)?, &b)? < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn reparam_matches_candles() -> Result<()> {
        let dev = Device::Cpu;
        let mean = Var::from_tensor(&Tensor::randn(0f32, 1., (30, 2), &dev)?)?;
        let std = Var::from_tensor(&Tensor::rand(0.1f32, 2., (30, 2), &dev)?)?;
        let eps = Tensor::randn(0f32, 1., (5, 30, 2), &dev)?;
        let candle = |t: &[&Tensor]| {
            t[0].unsqueeze(0)?
                .broadcast_add(&eps.broadcast_mul(&t[1].unsqueeze(0)?)?)
        };
        agree_all(&[&mean, &std], |t| reparam(t[0], t[1], &eps), candle, 1e-5)?;
        // a std of the wrong shape is candle's error, not a panic
        assert!(reparam(
            mean.as_tensor(),
            &Tensor::ones((30, 1), DType::F32, &dev)?.t()?,
            &eps
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn empty_data_takes_candles_ops() -> Result<()> {
        let dev = Device::Cpu;
        let mean = Tensor::zeros((0, 2), DType::F32, &dev)?;
        let eps = Tensor::zeros((3, 0, 2), DType::F32, &dev)?;
        assert_eq!(reparam(&mean, &mean, &eps)?.dims(), &[3, 0, 2]);
        Ok(())
    }
}
