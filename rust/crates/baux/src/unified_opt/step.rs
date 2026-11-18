//! Execution transitions (`ask`, `tell`, `import`, `restart`, `complete`,
//! `cancel`, FP16 halves) for `UnifiedEngine`.

use ndarray::{Array2, ArrayView1, ArrayView2};

use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::EvaluationId;

use super::UnifiedEngine;
use super::codec::{decode_halves, encode_half};

impl UnifiedEngine {
    /// Propose `num_arms` candidates in unit `[0, 1]^D` coordinates.
    pub fn ask(self, num_arms: usize, rng: Prng) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, u, rng) = opt.ask(num_arms, rng)?;
                Ok((Self::Cpu(next), u, rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next, u, rng) = inner.ask(num_arms, rng)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    u,
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next, u, rng) = inner.ask(num_arms, rng)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag: None,
                    },
                    u,
                    rng,
                ))
            }
        }
    }

    /// Ingest observations in unit `[0, 1]^D` coordinates.
    pub fn tell(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, rng) = opt.tell(x, y, yvar, rng)?;
                Ok((Self::Cpu(next), rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next, rng) = inner.tell(x, y, yvar, rng)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next, rng) = inner.tell(x, y, yvar, rng)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
        }
    }

    /// Propose `num_arms` candidates in natural domain coordinates.
    pub fn ask_natural(
        self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Array2<f64>, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, nat, rng) = opt.ask_natural(num_arms, rng)?;
                Ok((Self::Cpu(next), nat, rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next, nat, rng) = inner.ask_natural(num_arms, rng)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    nat,
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next, nat, rng) = inner.ask_natural(num_arms, rng)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag: None,
                    },
                    nat,
                    rng,
                ))
            }
        }
    }

    /// Ingest observations in natural domain coordinates.
    pub fn tell_natural(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, rng) = opt.tell_natural(x, y, yvar, rng)?;
                Ok((Self::Cpu(next), rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next, rng) = inner.tell_natural(x, y, yvar, rng)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next, rng) = inner.tell_natural(x, y, yvar, rng)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
        }
    }

    /// Import externally evaluated natural-coordinate observations without
    /// resolving pending proposals.
    pub fn import_natural(
        self,
        x: &ArrayView2<f64>,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, rng) = opt.import_natural(x, y, yvar, rng)?;
                Ok((Self::Cpu(next), rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, ticket_tag } => {
                let (next, rng) = inner.import_natural(x, y, yvar, rng)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag,
                    },
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, ticket_tag } => {
                let (next, rng) = inner.import_natural(x, y, yvar, rng)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag,
                    },
                    rng,
                ))
            }
        }
    }

    /// Restart a regional slot at `center` in natural coordinates.
    pub fn restart_natural(
        self,
        slot: usize,
        center: &ArrayView1<f64>,
        rng: Prng,
    ) -> Result<(Self, Vec<EvaluationId>, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, abandoned, rng) = opt.restart_natural(slot, center, rng)?;
                Ok((Self::Cpu(next), abandoned, rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, ticket_tag } => {
                let (next, abandoned, rng) = inner.restart_natural(slot, center, rng)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag,
                    },
                    abandoned,
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, ticket_tag } => {
                let (next, abandoned, rng) = inner.restart_natural(slot, center, rng)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag,
                    },
                    abandoned,
                    rng,
                ))
            }
        }
    }

    /// Complete a subset of pending evaluations by identity.
    pub fn complete_ids(
        self,
        ids: &[EvaluationId],
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, rng) = opt.complete_ids(ids, y, yvar, rng)?;
                Ok((Self::Cpu(next), rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next, rng) = inner.complete_ids(ids, y, yvar, rng)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next, rng) = inner.complete_ids(ids, y, yvar, rng)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
        }
    }

    /// Retire unevaluated pending rows without controller penalty.
    pub fn cancel_ids(self, ids: &[EvaluationId], rng: Prng) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, rng) = opt.cancel_ids(ids, rng)?;
                Ok((Self::Cpu(next), rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next, rng) = inner.cancel_ids(ids, rng)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next, rng) = inner.cancel_ids(ids, rng)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
        }
    }

    /// Propose `num_arms` candidates as IEEE FP16 `[0, 1]^D` `u16` rows for
    /// zero-copy `eval_half` / `eval_halves` workers.
    pub fn ask_halves(
        self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(Self, Vec<Vec<u16>>, Prng), ENNError> {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        if let Self::Metal { inner, .. } = self {
            let (next, rows, rng) = inner.ask_halves(num_arms, rng)?;
            return Ok((
                Self::Metal {
                    inner: next,
                    ticket_tag: None,
                },
                rows,
                rng,
            ));
        }
        let (next, unit, rng) = self.ask(num_arms, rng)?;
        let rows = (0..unit.nrows())
            .map(|r| {
                unit.row(r)
                    .iter()
                    .map(|&u| encode_half((u as f32).clamp(0.0, 1.0)))
                    .collect()
            })
            .collect();
        Ok((next, rows, rng))
    }

    /// Commit observations evaluated on IEEE FP16 `[0, 1]^D` `u16` rows.
    pub fn tell_halves(
        self,
        rows: &[Vec<u16>],
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        if let Self::Metal { inner, .. } = self {
            let (next, rng) = inner.tell_halves(rows, y, yvar, rng)?;
            return Ok((
                Self::Metal {
                    inner: next,
                    ticket_tag: None,
                },
                rng,
            ));
        }
        let d = self.num_dim();
        if rows.len() != y.nrows() || rows.iter().any(|r| r.len() != d) {
            return Err(ENNError::InvalidShape {
                expected: vec![rows.len(), d],
                got: vec![y.nrows(), d],
            });
        }
        let unit = decode_halves(rows, d);
        self.tell(&unit.view(), y, yvar, rng)
    }

    /// Return the incumbent row encoded as IEEE FP16 `[0, 1]^D` `u16` words.
    pub fn best_halves(&self) -> Option<Vec<u16>> {
        #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
        if let Self::Metal { inner, .. } = self {
            return inner.best_halves();
        }
        self.unit_incumbent().map(|u| {
            u.iter()
                .map(|&v| encode_half((v as f32).clamp(0.0, 1.0)))
                .collect()
        })
    }
}
