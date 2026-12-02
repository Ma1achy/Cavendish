//! One number type for the kernels: plain `f64` for the read, a [`Jet`] for `g` and `T`.
//!
//! Every kernel in this module is a program of `+ − × ÷ √` and comparisons of values. Written once
//! for any [`Real`], the same code gives the potential (`f64`) and, run on a second-order
//! forward-mode [`Jet`], the potential's gradient and Hessian: no new formula per body
//! (`docs/research/s29-analytic-bodies.md` §2). A comparison or a stopping rule looks only at the
//! value, so a jet follows its value's branch.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// `√(a² + b²)` by one square root: the same bits on every platform, unlike a `hypot` of the
/// platform's maths library (`docs/slices/S29.md`: no platform transcendental in a read).
#[must_use]
pub fn norm2(a: f64, b: f64) -> f64 {
    (a * a + b * b).sqrt()
}

/// A number the kernels may be written over: `f64` or a [`Jet`].
pub trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    /// The plain value, for comparisons and stopping rules.
    fn value(self) -> f64;
    /// The square root (correctly rounded on every platform, for `f64`).
    fn root(self) -> Self;
    /// A constant of this type (derivatives zero).
    fn constant(c: f64) -> Self;
}

impl Real for f64 {
    fn value(self) -> f64 {
        self
    }
    fn root(self) -> Self {
        self.sqrt()
    }
    fn constant(c: f64) -> Self {
        c
    }
}

/// `v + g·dx + ½ dx·h·dx` to second order in `N` variables: a value, its gradient and its Hessian.
///
/// The product rule is `(fg)'' = f''g + f'g'ᵀ + g'f'ᵀ + fg''` and the square root's is
/// `s' = f'/(2s)`, `s'' = f''/(2s) − f'f'ᵀ/(4s³)`. `N` is 3 for a field point's `x, y, z`, and 2
/// for the `(ρ, z)` of an axisymmetric body, whose axis is then an ordinary point (no `√(x²+y²)`
/// to differentiate there).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet<const N: usize> {
    /// The value.
    pub v: f64,
    /// The gradient.
    pub g: [f64; N],
    /// The Hessian (symmetric).
    pub h: [[f64; N]; N],
}

impl<const N: usize> Jet<N> {
    /// A constant: derivatives zero.
    #[must_use]
    pub const fn new(v: f64) -> Self {
        Self { v, g: [0.0; N], h: [[0.0; N]; N] }
    }

    /// The `i`th variable, at value `v`: gradient the `i`th unit vector, Hessian zero.
    #[must_use]
    pub fn variable(v: f64, i: usize) -> Self {
        let mut g = [0.0; N];
        g[i] = 1.0;
        Self { v, g, h: [[0.0; N]; N] }
    }

    fn scale(self, c: f64) -> Self {
        let mut out = self;
        out.v *= c;
        out.g.iter_mut().for_each(|x| *x *= c);
        out.h.iter_mut().flatten().for_each(|x| *x *= c);
        out
    }

    /// `1/f`: first `−f'/f²`, second `−f''/f² + 2f'f'ᵀ/f³`.
    fn recip(self) -> Self {
        let v = self.v;
        let (i1, i2, i3) = (1.0 / v, 1.0 / (v * v), 2.0 / (v * v * v));
        let mut out = Self::new(i1);
        for i in 0..N {
            out.g[i] = -self.g[i] * i2;
            for j in 0..N {
                out.h[i][j] = -self.h[i][j] * i2 + self.g[i] * self.g[j] * i3;
            }
        }
        out
    }
}

impl<const N: usize> Add for Jet<N> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        let mut out = self;
        out.v += o.v;
        for i in 0..N {
            out.g[i] += o.g[i];
            for j in 0..N {
                out.h[i][j] += o.h[i][j];
            }
        }
        out
    }
}

impl<const N: usize> Neg for Jet<N> {
    type Output = Self;
    fn neg(self) -> Self {
        self.scale(-1.0)
    }
}

impl<const N: usize> Sub for Jet<N> {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self + (-o)
    }
}

impl<const N: usize> Mul for Jet<N> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let (f, g) = (self, o);
        let mut out = Self::new(f.v * g.v);
        for i in 0..N {
            out.g[i] = f.g[i] * g.v + f.v * g.g[i];
            for j in 0..N {
                out.h[i][j] = f.h[i][j] * g.v + f.g[i] * g.g[j] + g.g[i] * f.g[j] + f.v * g.h[i][j];
            }
        }
        out
    }
}

impl<const N: usize> Div for Jet<N> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)] // f / g = f · (1/g)
    fn div(self, o: Self) -> Self {
        self * o.recip()
    }
}

impl<const N: usize> Add<f64> for Jet<N> {
    type Output = Self;
    fn add(self, c: f64) -> Self {
        let mut out = self;
        out.v += c;
        out
    }
}

impl<const N: usize> Sub<f64> for Jet<N> {
    type Output = Self;
    fn sub(self, c: f64) -> Self {
        let mut out = self;
        out.v -= c;
        out
    }
}

impl<const N: usize> Mul<f64> for Jet<N> {
    type Output = Self;
    fn mul(self, c: f64) -> Self {
        self.scale(c)
    }
}

impl<const N: usize> Div<f64> for Jet<N> {
    type Output = Self;
    fn div(self, c: f64) -> Self {
        self.scale(1.0 / c)
    }
}

impl<const N: usize> Real for Jet<N> {
    fn value(self) -> f64 {
        self.v
    }

    fn root(self) -> Self {
        // The square root of a constant zero (the zero argument of the complete integrals) is a
        // constant zero: its derivative is not needed, and `0 · ∞` would make it NaN.
        if self.v == 0.0 && self.g.iter().all(|x| *x == 0.0) {
            return Self::new(0.0);
        }
        let s = self.v.sqrt();
        let (a, b) = (0.5 / s, 0.25 / (s * s * s));
        let mut out = Self::new(s);
        for i in 0..N {
            out.g[i] = self.g[i] * a;
            for j in 0..N {
                out.h[i][j] = self.h[i][j] * a - self.g[i] * self.g[j] * b;
            }
        }
        out
    }

    fn constant(c: f64) -> Self {
        Self::new(c)
    }
}
