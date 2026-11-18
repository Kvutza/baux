//! Binary freeze/thaw and state hashing for `TrustRegionState`.

use crate::error::ENNError;
use crate::snapshot_io::{WireReader, bad_state};

use super::TrustRegionState;

impl TrustRegionState {
    pub(crate) fn freeze_regions(&self, buf: &mut Vec<u8>) {
        match self {
            TrustRegionState::Turbo(t) => {
                buf.push(0);
                t.freeze_turbo(buf);
            }
            TrustRegionState::Morbo(m) => {
                buf.push(1);
                m.freeze_morbo(buf);
            }
            TrustRegionState::Multi { state, pending } => {
                buf.push(2);
                state.freeze_multi(pending.as_ref(), buf);
            }
        }
    }

    pub(crate) fn thaw_regions(self, reader: &mut WireReader<'_>) -> Result<Self, ENNError> {
        let tag = reader.read_byte()?;
        match (tag, self) {
            (0, TrustRegionState::Turbo(t)) => {
                let next_t = t.thaw_turbo(reader)?;
                Ok(TrustRegionState::Turbo(next_t))
            }
            (1, TrustRegionState::Morbo(m)) => {
                let next_m = (*m).thaw_morbo(reader)?;
                Ok(TrustRegionState::Morbo(Box::new(next_m)))
            }
            (2, TrustRegionState::Multi { state, .. }) => {
                let (next_state, pending) = state.thaw_multi(reader)?;
                Ok(TrustRegionState::Multi {
                    state: next_state,
                    pending,
                })
            }
            _ => Err(bad_state(
                "frozen trust-region variant does not match template optimizer",
            )),
        }
    }

    pub(crate) fn hash_state(&self, buf: &mut Vec<u8>) {
        match self {
            TrustRegionState::Turbo(t) => {
                buf.push(0);
                t.hash_turbo(buf);
            }
            TrustRegionState::Morbo(m) => {
                buf.push(1);
                m.hash_morbo(buf);
            }
            TrustRegionState::Multi { state, pending } => {
                buf.push(2);
                state.hash_multi(pending.as_ref(), buf);
            }
        }
    }
}
