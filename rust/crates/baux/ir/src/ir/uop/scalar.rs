//! Scalar element types, symbolic dimensions, tensor shapes, and kernel
//! parameter descriptors for `baux::ir::uop`.

use alloc::format;
use alloc::string::String;

pub(super) use super::{Access, BufParam, DType, Dim, ScalarParam, Shape};

impl Dim {
    pub fn expr(self) -> String {
        match self {
            Self::Lit(n) => format!("{n}u"),
            Self::Sym(s) => format!("arg.{s}"),
            Self::Var(i) => format!("arg_var{i}"),
        }
    }

    /// Dims-aware form of [`Dim::expr`]: `Var(i)` renders as
    /// `arg.<dims[i]>` (the arg-struct field name), falling back to the
    /// bare `arg_var<i>` spelling when out of range. `expr()` alone
    /// cannot render `Var` correctly without the owning spec's dims.
    pub fn expr_in(self, dims: &[&str]) -> String {
        match self {
            Self::Lit(n) => format!("{n}u"),
            Self::Sym(s) => format!("arg.{s}"),
            Self::Var(i) => match dims.get(i as usize) {
                Some(name) => format!("arg.{name}"),
                None => format!("arg_var{i}"),
            },
        }
    }

    pub fn resolve(self, env: &[(&str, u32)]) -> Result<u32, String> {
        self.resolve_in(&[], env)
    }

    /// Resolve against `dims` (the owning spec's declared dim names):
    /// `Var(i)` looks up `dims[i]` by name in `env`, so env entry order is
    /// irrelevant. Falls back to positional `env[i]` when `dims` is empty
    /// (legacy callers).
    pub fn resolve_in(self, dims: &[&str], env: &[(&str, u32)]) -> Result<u32, String> {
        match self {
            Self::Lit(n) => Ok(n),
            Self::Sym(name) => env
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| *v)
                .ok_or_else(|| format!("unresolved symbolic dim '{name}'")),
            Self::Var(i) => {
                if let Some(name) = dims.get(i as usize) {
                    env.iter()
                        .find(|(k, _)| k == name)
                        .map(|(_, v)| *v)
                        .ok_or_else(|| format!("unresolved symbolic dim '{name}'"))
                } else {
                    env.get(i as usize)
                        .map(|(_, v)| *v)
                        .ok_or_else(|| format!("dim var {i} out of env range"))
                }
            }
        }
    }

    /// Declared name of this dim under `dims`: `Sym` is its own name,
    /// `Var(i)` is `dims[i]`, `Lit` has none. Total for non-`Lit` dims
    /// in any `validate()`-passing spec.
    pub fn name_in<'a>(self, dims: &[&'a str]) -> Option<&'a str> {
        match self {
            Self::Sym(s) => Some(s),
            Self::Var(i) => dims.get(i as usize).copied(),
            Self::Lit(_) => None,
        }
    }

    /// Representation-invariant dim identity within one spec (`dims` is
    /// the spec's declared names): literals compare by value, all other
    /// dims by declared name, so `Sym("m")` and `Var(0)` (for
    /// `dims[0] == "m"`) are the same dim. Use at every site comparing a
    /// pattern dim against a buffer-shape dim; raw `==` is only sound
    /// when both sides share one construction representation.
    pub fn same_in(self, other: Self, dims: &[&str]) -> bool {
        match (self, other) {
            (Self::Lit(a), Self::Lit(b)) => a == b,
            _ => match (self.name_in(dims), other.name_in(dims)) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            },
        }
    }
}

impl Shape {
    pub fn elems(self, env: &[(&str, u32)]) -> Result<usize, String> {
        self.elems_in(&[], env)
    }

    pub fn elems_in(self, dims: &[&str], env: &[(&str, u32)]) -> Result<usize, String> {
        Ok(match self {
            Self::Scalar => 1,
            Self::Vec(n) => n.resolve_in(dims, env)? as usize,
            Self::Mat(m, n) => {
                m.resolve_in(dims, env)? as usize * n.resolve_in(dims, env)? as usize
            }
            Self::BatchedMat(b, m, n) => {
                b.resolve_in(dims, env)? as usize
                    * m.resolve_in(dims, env)? as usize
                    * n.resolve_in(dims, env)? as usize
            }
        })
    }

    pub fn hlo_type(self, dtype: DType, env: &[(&str, u32)]) -> Result<String, String> {
        self.hlo_in(dtype, &[], env)
    }

    pub fn hlo_in(
        self,
        dtype: DType,
        dims: &[&str],
        env: &[(&str, u32)],
    ) -> Result<String, String> {
        let dt = dtype.hlo();
        Ok(match self {
            Self::Scalar => format!("tensor<{dt}>"),
            Self::Vec(n) => format!("tensor<{}x{dt}>", n.resolve_in(dims, env)?),
            Self::Mat(m, n) => format!(
                "tensor<{}x{}x{dt}>",
                m.resolve_in(dims, env)?,
                n.resolve_in(dims, env)?
            ),
            Self::BatchedMat(b, m, n) => format!(
                "tensor<{}x{}x{}x{dt}>",
                b.resolve_in(dims, env)?,
                m.resolve_in(dims, env)?,
                n.resolve_in(dims, env)?
            ),
        })
    }
}
