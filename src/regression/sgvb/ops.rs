//! Two operations of every training step, with backward passes that skip
//! work candle's would do. Candle differentiates both operands of a matrix
//! product, so `X.matmul(θ)` also forms the n × p gradient of the constant
//! design; and its clamp, a maximum then a minimum, differentiates the
//! broadcast bounds too. On the CPU in f32 these run as custom ops instead;
//! elsewhere they fall back to candle's.

use std::sync::Arc;

use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, Result, Shape, Tensor};

/// A constant design X, (n, p), multiplied into coefficients.
pub struct Design {
    x: Tensor,
    op: Option<Arc<Box<dyn CustomOp1 + Send + Sync>>>,
}

impl Design {
    pub fn new(x: Tensor) -> Self {
        let op: Option<Arc<Box<dyn CustomOp1 + Send + Sync>>> = fast(&x).then(|| {
            let op: Box<dyn CustomOp1 + Send + Sync> = Box::new(FixedMatmul { x: x.clone() });
            Arc::new(op)
        });
        Self { x, op }
    }

    /// X θ for θ (p, m); the gradient flows to θ only.
    pub fn mul(&self, theta: &Tensor) -> Result<Tensor> {
        match &self.op {
            Some(op) if fast(theta) => theta.contiguous()?.apply_op1_arc(op.clone()),
            _ => self.x.matmul(theta),
        }
    }

    pub fn dim(&self, d: usize) -> Result<usize> {
        self.x.dim(d)
    }
}

/// `t` clamped to [lo, hi], with gradient 1 inside and 0 outside.
pub fn clamp(t: &Tensor, lo: f32, hi: f32) -> Result<Tensor> {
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

fn f32_slice<'a>(storage: &'a CpuStorage, layout: &Layout) -> Result<&'a [f32]> {
    match layout.contiguous_offsets() {
        Some((start, end)) => Ok(&storage.as_slice::<f32>()?[start..end]),
        None => candle_core::bail!("a custom op needs a contiguous input"),
    }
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
        let theta = Tensor::from_slice(f32_slice(storage, layout)?, layout.shape(), &Device::Cpu)?;
        let y = self.x.matmul(&theta)?;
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
        let values = f32_slice(storage, layout)?;
        let out = values.iter().map(|v| v.clamp(self.lo, self.hi)).collect();
        Ok((CpuStorage::F32(out), layout.shape().clone()))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let arg_values: Vec<f32> = arg.flatten_all()?.to_vec1()?;
        let grad_values: Vec<f32> = grad.flatten_all()?.to_vec1()?;
        let out: Vec<f32> = arg_values
            .iter()
            .zip(grad_values)
            .map(|(v, g)| {
                if (self.lo..=self.hi).contains(v) {
                    g
                } else {
                    0.0
                }
            })
            .collect();
        Ok(Some(Tensor::from_vec(out, arg.shape(), arg.device())?))
    }
}

/// [`lgamma`] in one pass, and its derivative in one more:
/// −1 − 0.0833333/(x+3)² − 1/x − 1/(1+x) − 1/(2+x) + log(x+3) + (2.5+x)/(x+3).
struct Lgamma;

impl CustomOp1 for Lgamma {
    fn name(&self) -> &'static str {
        "lgamma-approx"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let out = f32_slice(storage, layout)?
            .iter()
            .map(|&x| {
                -2.081_061_5 - x + 0.083_333_3 / (x + 3.0) - (x * (1.0 + x) * (2.0 + x)).ln()
                    + (2.5 + x) * (x + 3.0).ln()
            })
            .collect();
        Ok((CpuStorage::F32(out), layout.shape().clone()))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let arg_values: Vec<f32> = arg.flatten_all()?.to_vec1()?;
        let grad_values: Vec<f32> = grad.flatten_all()?.to_vec1()?;
        let out: Vec<f32> = arg_values
            .iter()
            .zip(grad_values)
            .map(|(&x, g)| {
                let xp3 = x + 3.0;
                let d =
                    -1.0 - 0.083_333_3 / (xp3 * xp3) - 1.0 / x - 1.0 / (1.0 + x) - 1.0 / (2.0 + x)
                        + xp3.ln()
                        + (2.5 + x) / xp3;
                g * d
            })
            .collect();
        Ok(Some(Tensor::from_vec(out, arg.shape(), arg.device())?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Var;

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a - b)?.abs()?.max_all()?.to_scalar()
    }

    /// Values and gradients of `f(v)` and `g(v)` agree, through a
    /// nonlinear loss.
    fn agree(
        v: &Var,
        f: impl Fn(&Tensor) -> Result<Tensor>,
        g: impl Fn(&Tensor) -> Result<Tensor>,
        tol: f32,
    ) -> Result<()> {
        let (a, b) = (f(v.as_tensor())?, g(v.as_tensor())?);
        assert!(max_diff(&a, &b)? <= tol, "values differ");
        let grad = |t: Tensor| -> Result<Tensor> {
            Ok(t.sqr()?.sum_all()?.backward()?.get(v).unwrap().clone())
        };
        let (ga, gb) = (grad(a)?, grad(b)?);
        let scale: f32 = ga.abs()?.max_all()?.to_scalar()?;
        assert!(
            max_diff(&ga, &gb)? <= tol * scale.max(1.0),
            "gradients differ"
        );
        Ok(())
    }

    #[test]
    fn the_design_product_matches_matmul() -> Result<()> {
        let x = Tensor::randn(0f32, 1., (40, 7), &Device::Cpu)?;
        let theta = Var::from_tensor(&Tensor::randn(0f32, 1., (7, 3), &Device::Cpu)?)?;
        let design = Design::new(x.clone());
        assert!(design.op.is_some());
        agree(&theta, |t| design.mul(t), |t| x.matmul(t), 1e-5)?;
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
    fn clamp_matches_candles() -> Result<()> {
        let v = Var::from_tensor(&Tensor::randn(0f32, 3., (2, 50, 1), &Device::Cpu)?)?;
        agree(&v, |t| clamp(t, -1.0, 2.0), |t| t.clamp(-1f32, 2f32), 0.0)?;
        agree(
            &v,
            |t| clamp(t, 0.0, f32::INFINITY),
            |t| t.clamp(0f32, f32::INFINITY),
            0.0,
        )
    }

    #[test]
    fn f64_falls_back_to_candle() -> Result<()> {
        let x = Tensor::randn(0f64, 1., (5, 2), &Device::Cpu)?;
        assert!(Design::new(x).op.is_none());
        Ok(())
    }

    #[test]
    fn lgamma_matches_its_composite() -> Result<()> {
        let v = Var::from_tensor(&(Tensor::rand(0f32, 20., (3, 40, 1), &Device::Cpu)? + 1e-4)?)?;
        agree(&v, lgamma, lgamma_composite, 1e-4)
    }

    #[test]
    fn lgamma_approx_is_close() -> Result<()> {
        let x = Tensor::new(&[1f32, 2., 5., 10.], &Device::Cpu)?;
        let vals: Vec<f32> = lgamma(&x)?.to_vec1()?;
        for (v, exact) in vals.iter().zip([0.0, 0.0, 3.178_054, 12.801_827]) {
            assert!((v - exact).abs() < 1e-3, "{v} vs {exact}");
        }
        Ok(())
    }
}
