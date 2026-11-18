//! Affine ticket operations and freeze/thaw checkpointing for `UnifiedEngine`.

use ndarray::ArrayView2;

use crate::error::ENNError;
use crate::hash::Prng;
use crate::optimizer::HostCursor;
use crate::ticket::ProposalTicket;

use super::UnifiedEngine;
#[cfg(any(
    all(any(target_os = "macos", target_os = "ios"), feature = "metal"),
    all(target_os = "linux", target_arch = "x86_64", feature = "cuda")
))]
use super::codec::{check_origin, ticket_hash};

impl UnifiedEngine {
    /// Issue an affine [`ProposalTicket`] in natural domain coordinates.
    pub fn ask_ticket(
        self,
        num_arms: usize,
        rng: Prng,
    ) -> Result<(ProposalTicket, Self, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (ticket, next, rng) = opt.ask_ticket(num_arms, rng)?;
                Ok((ticket, Self::Cpu(next), rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next_inner, natural, rng) = inner.ask_natural(num_arms, rng)?;
                let n = natural.nrows();
                let ids = next_inner
                    .all_pending()
                    .map(|all| all[all.len().saturating_sub(n)..].to_vec());
                let next_self = Self::Metal {
                    inner: next_inner,
                    ticket_tag: Some(ticket_hash(&natural)),
                };
                let origin = Some(next_self.digest());
                Ok((
                    ProposalTicket::new_ticket(natural, ids, origin),
                    next_self,
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next_inner, natural, rng) = inner.ask_natural(num_arms, rng)?;
                let n = natural.nrows();
                let ids = next_inner
                    .all_pending()
                    .map(|all| all[all.len().saturating_sub(n)..].to_vec());
                let next_self = Self::Cuda {
                    inner: next_inner,
                    ticket_tag: Some(ticket_hash(&natural)),
                };
                let origin = Some(next_self.digest());
                Ok((
                    ProposalTicket::new_ticket(natural, ids, origin),
                    next_self,
                    rng,
                ))
            }
        }
    }

    /// Consume an affine [`ProposalTicket`] by value and record its outcomes.
    pub fn tell_ticket(
        self,
        ticket: ProposalTicket,
        y: &ArrayView2<f64>,
        yvar: Option<&ArrayView2<f64>>,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, rng) = opt.tell_ticket(ticket, y, yvar, rng)?;
                Ok((Self::Cpu(next), rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { .. } => {
                let (x, ids, origin) = ticket.into_parts();
                check_origin(self.digest(), origin)?;
                let Self::Metal { inner, .. } = self else {
                    unreachable!()
                };
                let (next, rng) = match ids {
                    Some(eval_ids) => inner.complete_ids(&eval_ids, y, yvar, rng)?,
                    None => inner.tell_natural(&x.as_array().view(), y, yvar, rng)?,
                };
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { .. } => {
                let (x, ids, origin) = ticket.into_parts();
                check_origin(self.digest(), origin)?;
                let Self::Cuda { inner, .. } = self else {
                    unreachable!()
                };
                let (next, rng) = match ids {
                    Some(eval_ids) => inner.complete_ids(&eval_ids, y, yvar, rng)?,
                    None => inner.tell_natural(&x.as_array().view(), y, yvar, rng)?,
                };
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

    /// Consume an affine [`ProposalTicket`] by value and retire its pending
    /// evaluations without controller penalty.
    pub fn cancel_ticket(
        self,
        ticket: ProposalTicket,
        rng: Prng,
    ) -> Result<(Self, Prng), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, rng) = opt.cancel_ticket(ticket, rng)?;
                Ok((Self::Cpu(next), rng))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { .. } => {
                let (_x, ids, origin) = ticket.into_parts();
                check_origin(self.digest(), origin)?;
                let Self::Metal { inner, .. } = self else {
                    unreachable!()
                };
                let (next, rng) = match ids {
                    Some(eval_ids) => inner.cancel_ids(&eval_ids, rng)?,
                    None => (inner, rng),
                };
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    rng,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { .. } => {
                let (_x, ids, origin) = ticket.into_parts();
                check_origin(self.digest(), origin)?;
                let Self::Cuda { inner, .. } = self else {
                    unreachable!()
                };
                let (next, rng) = match ids {
                    Some(eval_ids) => inner.cancel_ids(&eval_ids, rng)?,
                    None => (inner, rng),
                };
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

    /// Serialize canonical optimizer state with a BLAKE3 integrity tag.
    pub fn freeze(&self) -> Result<Vec<u8>, ENNError> {
        match self {
            Self::Cpu(opt) => opt.freeze(),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.freeze_full(None),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.freeze_full(None),
        }
    }

    /// Serialize canonical optimizer state plus host cursor metadata.
    pub fn freeze_host(&self, host: &HostCursor) -> Result<Vec<u8>, ENNError> {
        match self {
            Self::Cpu(opt) => opt.freeze_host(host),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => inner.freeze_full(Some(host)),
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => inner.freeze_full(Some(host)),
        }
    }

    /// Restore an equivalent optimizer state from a BLAKE3-verified checkpoint.
    pub fn thaw(&self, bytes: &[u8]) -> Result<Self, ENNError> {
        match self {
            Self::Cpu(opt) => Ok(Self::Cpu(opt.thaw(bytes)?)),
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next, _) = inner.thaw_full(bytes)?;
                Ok(Self::Metal {
                    inner: next,
                    ticket_tag: None,
                })
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next, _) = inner.thaw_full(bytes)?;
                Ok(Self::Cuda {
                    inner: next,
                    ticket_tag: None,
                })
            }
        }
    }

    /// Restore optimizer state and optional host cursor metadata.
    pub fn thaw_host(&self, bytes: &[u8]) -> Result<(Self, Option<HostCursor>), ENNError> {
        match self {
            Self::Cpu(opt) => {
                let (next, host) = opt.thaw_host(bytes)?;
                Ok((Self::Cpu(next), host))
            }
            #[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
            Self::Metal { inner, .. } => {
                let (next, host) = inner.thaw_full(bytes)?;
                Ok((
                    Self::Metal {
                        inner: next,
                        ticket_tag: None,
                    },
                    host,
                ))
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "cuda"))]
            Self::Cuda { inner, .. } => {
                let (next, host) = inner.thaw_full(bytes)?;
                Ok((
                    Self::Cuda {
                        inner: next,
                        ticket_tag: None,
                    },
                    host,
                ))
            }
        }
    }
}
