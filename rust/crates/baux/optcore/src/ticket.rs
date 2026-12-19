//! Affine proposal ticket for compile-time single-resolution enforcement.

use ndarray::Array2;

use crate::coord_space::{Coords, DomainSpace, OwnedCoords};

/// Identity of one generated evaluation, distinct from its region generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EvaluationId(pub u64);

/// Affine proposal token representing an in-flight batch of candidate arms.
///
/// Intentionally neither `Copy` nor `Clone`: the Rust compiler enforces at
/// compile time that each issued ticket is resolved at most once via
/// `BayesOptimizer::tell_ticket` or `BayesOptimizer::cancel_ticket`.
#[must_use = "an issued ProposalTicket must be consumed by tell_ticket or cancel_ticket"]
#[derive(Debug)]
pub struct ProposalTicket {
    x: OwnedCoords<DomainSpace>,
    ids: Option<Vec<EvaluationId>>,
    origin_digest: Option<[u8; 32]>,
}

impl ProposalTicket {
    #[inline(always)]
    pub fn new_ticket(
        x: Array2<f64>,
        ids: Option<Vec<EvaluationId>>,
        origin_digest: Option<[u8; 32]>,
    ) -> Self {
        Self {
            x: OwnedCoords::new(x),
            ids,
            origin_digest,
        }
    }

    #[inline(always)]
    pub fn into_parts(
        self,
    ) -> (
        OwnedCoords<DomainSpace>,
        Option<Vec<EvaluationId>>,
        Option<[u8; 32]>,
    ) {
        (self.x, self.ids, self.origin_digest)
    }

    #[inline(always)]
    pub fn coords(&self) -> Coords<'_, DomainSpace> {
        self.x.borrow()
    }

    #[inline(always)]
    pub fn as_array(&self) -> &Array2<f64> {
        self.x.as_array()
    }

    #[inline(always)]
    pub fn ids(&self) -> Option<&[EvaluationId]> {
        self.ids.as_deref()
    }

    #[inline(always)]
    pub fn num_arms(&self) -> usize {
        self.x.as_array().nrows()
    }

    #[inline(always)]
    pub fn origin_digest(&self) -> Option<[u8; 32]> {
        self.origin_digest
    }
}
