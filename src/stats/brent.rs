//! One-dimensional minimization by Brent's method, as R's `optimize` (and
//! `optim(method = "Brent")`), so fits that call it match R's step for step.

/// The minimizer of `f` on `[lower, upper]`, and `f` there, by Brent's golden-section and
/// parabolic-interpolation search, to tolerance `tol`: a port of R's
/// `Brent_fmin` (`src/library/stats/src/optimize.c`, after Brent 1973). R's
/// `optim(method = "Brent")` calls it with `tol = sqrt(.Machine$double.eps)`.
pub fn brent_fmin(lower: f64, upper: f64, tol: f64, mut f: impl FnMut(f64) -> f64) -> (f64, f64) {
    // the squared inverse of the golden ratio
    let c = (3.0 - 5f64.sqrt()) * 0.5;
    let eps = f64::EPSILON.sqrt();

    let (mut a, mut b) = (lower, upper);
    let mut v = a + c * (b - a);
    let (mut w, mut x) = (v, v);
    let (mut d, mut e) = (0.0f64, 0.0f64);
    let mut fx = f(x);
    let (mut fv, mut fw) = (fx, fx);
    let tol3 = tol / 3.0;

    loop {
        let xm = (a + b) * 0.5;
        let tol1 = eps * x.abs() + tol3;
        let t2 = tol1 * 2.0;
        if (x - xm).abs() <= t2 - (b - a) * 0.5 {
            break;
        }
        let (mut p, mut q, mut r) = (0.0f64, 0.0f64, 0.0f64);
        if e.abs() > tol1 {
            // fit a parabola
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = (q - r) * 2.0;
            if q > 0.0 {
                p = -p;
            } else {
                q = -q;
            }
            r = e;
            e = d;
        }
        if p.abs() >= (q * 0.5 * r).abs() || p <= q * (a - x) || p >= q * (b - x) {
            // a golden-section step
            e = if x < xm { b - x } else { a - x };
            d = c * e;
        } else {
            // a parabolic-interpolation step, not too close to the ends
            d = p / q;
            let u = x + d;
            if u - a < t2 || b - u < t2 {
                d = if x >= xm { -tol1 } else { tol1 };
            }
        }
        // not too close to x
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u);
        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            (v, w, x) = (w, x, u);
            (fv, fw, fx) = (fw, fx, fu);
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                (v, fv) = (w, fw);
                (w, fw) = (u, fu);
            } else if fu <= fv || v == x || v == w {
                (v, fv) = (u, fu);
            }
        }
    }
    (x, fx)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `optimize(f, c(-30, 15), tol = sqrt(.Machine$double.eps))$minimum`
    /// in R 4.
    #[test]
    fn matches_r_optimize() {
        let check = |f: &dyn Fn(f64) -> f64, expected: f64| {
            let (got, f_got) = brent_fmin(-30.0, 15.0, f64::EPSILON.sqrt(), f);
            assert_eq!(f_got, f(got));
            assert!(
                (got - expected).abs() <= 1e-15 * expected.abs().max(1.0),
                "{got} vs {expected}"
            );
        };
        check(&|x| (x - 1.0 / 3.0).powi(2), 0.33333333333333304);
        check(&|x| (3.0 * x).sin() + 0.1 * x * x, -0.512214028340163);
        // a flat optimum, where only R's extended-precision sum gives R's path
        check(
            &|x| {
                let terms = [0.3, 1.2, -0.5].map(|b: f64| (b * x - 0.5 * x * x).exp());
                -crate::stats::sum_extended(terms).ln()
            },
            0.6259481676880876,
        );
        check(&|x| (x - 2.71).abs(), 2.7099999785026347);
    }
}
