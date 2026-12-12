//! Three operations of every training step, with backward passes that skip
//! work candle's would do. Candle differentiates both operands of a matrix
//! product, so `X.matmul(θ)` also forms the n × p gradient of the constant
//! design; its clamp, a maximum then a minimum, differentiates the
//! broadcast bounds too; and lgamma, a dozen elementwise ops, takes a
//! backward pass for each. On the CPU in f32 these run as custom ops, each
//! one pass forward and one back; elsewhere they fall back to candle's ops,
//! with the same values and gradients.

use candle_core::cpu_backend::unary_map;
use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, Result, Shape, Tensor};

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
pub fn lgamma(x: &Tensor) -> Result<Tensor> {
    if fast(x) {
        x.apply_op1(Lgamma)
    } else {
        lgamma_composite(x)
    }
}

fn lgamma_composite(x: &Tensor) -> Result<Tensor> {
    let xp3 = (x + 3.0)?;
    let logterm = ((x * (x + 1.0)?)? * (x + 2.0)?)?.log()?;
    let mult_term = ((x + 2.5)? * xp3.log()?)?;
    ((((xp3.recip()? * 0.0833333)? - 2.081061466)? - x)? - logterm)? + mult_term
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
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("the design product needs contiguous coefficients");
        };
        let theta = &storage.as_slice::<f32>()?[start..end];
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
        let grad = map_grad(arg, grad, |v, g| {
            if v < lo || v > hi {
                return 0.0;
            }
            let mut g = g;
            if v == lo {
                g *= 0.5;
            }
            if v == hi {
                g *= 0.5;
            }
            g
        })?;
        Ok(Some(grad))
    }
}

/// [`lgamma`], with derivative
/// −1 − 0.0833333/(x+3)² − 1/x − 1/(1+x) − 1/(2+x) + log(x+3) + (2.5+x)/(x+3).
struct Lgamma;

impl CustomOp1 for Lgamma {
    fn name(&self) -> &'static str {
        "lgamma-approx"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        map_f32(storage, layout, |x| {
            -2.081_061_5 - x + 0.083_333_3 / (x + 3.0) - (x * (1.0 + x) * (2.0 + x)).ln()
                + (2.5 + x) * (x + 3.0).ln()
        })
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let grad = map_grad(arg, grad, |x, g| {
            let xp3 = x + 3.0;
            let d = -1.0 - 0.083_333_3 / (xp3 * xp3) - 1.0 / x - 1.0 / (1.0 + x) - 1.0 / (2.0 + x)
                + xp3.ln()
                + (2.5 + x) / xp3;
            g * d
        })?;
        Ok(Some(grad))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Var;

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f64> {
        (a - b)?.abs()?.max_all()?.to_dtype(DType::F64)?.to_scalar()
    }

    /// Values and gradients of `f(v)` and `g(v)` agree, through a
    /// nonlinear loss.
    fn agree(
        v: &Var,
        f: impl Fn(&Tensor) -> Result<Tensor>,
        g: impl Fn(&Tensor) -> Result<Tensor>,
        tol: f64,
    ) -> Result<()> {
        let (a, b) = (f(v.as_tensor())?, g(v.as_tensor())?);
        assert!(max_diff(&a, &b)? <= tol, "values differ");
        let grad = |t: Tensor| -> Result<Tensor> {
            Ok(t.sqr()?.sum_all()?.backward()?.get(v).unwrap().clone())
        };
        let (ga, gb) = (grad(a)?, grad(b)?);
        let scale: f64 = ga.abs()?.max_all()?.to_dtype(DType::F64)?.to_scalar()?;
        assert!(
            max_diff(&ga, &gb)? <= tol * scale.max(1.0),
            "gradients differ"
        );
        Ok(())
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
    fn lgamma_matches_its_composite() -> Result<()> {
        let v = Var::from_tensor(&(Tensor::rand(0f32, 20., (3, 40, 1), &Device::Cpu)? + 1e-4)?)?;
        agree(&v, lgamma, lgamma_composite, 1e-4)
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
}
