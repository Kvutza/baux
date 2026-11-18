//! Regional identity, ticket, slot state, and error types.

use core::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionId {
    pub slot: usize,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionTicket {
    pub(super) owner: u64,
    pub(super) sequence: u64,
    pub region: RegionId,
}

impl RegionTicket {
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    pub fn from_parts(owner: u64, sequence: u64, slot: usize, generation: u64) -> Self {
        Self {
            owner,
            sequence,
            region: RegionId { slot, generation },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionSlotState {
    pub generation: u64,
    pub pending_seq: Option<u64>,
    pub trials: u64,
    pub mean: f64,
    pub m2: f64,
    pub best: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionalError {
    CounterExhausted,
    InvalidAllocation,
    InvalidOutcome,
    InvalidRegion,
    NoAvailableRegion,
    RegionBusy,
    StaleTicket,
}

impl fmt::Display for RegionalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::CounterExhausted => "regional identity or trial counter exhausted",
            Self::InvalidAllocation => "regional allocation inputs are invalid",
            Self::InvalidOutcome => "regional outcomes must be finite",
            Self::InvalidRegion => "unknown region",
            Self::NoAvailableRegion => "all regional slots have outstanding evaluations",
            Self::RegionBusy => "region already has an outstanding group",
            Self::StaleTicket => "foreign, stale, or completed regional ticket",
        };
        formatter.write_str(message)
    }
}

impl core::error::Error for RegionalError {}
