use alloc::vec;
use alloc::vec::Vec;

use super::tlsf::solve_lane;
use super::view::ARENA_ALIGN;
use baux::semantics::memory::{overlaps, span_end};

/// Half-open execution lane tag isolating async copy-engine and collective
/// communication buffers from compute-only scratch arenas (Tinygrad
/// `codegen/memory.py:35-36`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArenaLane {
    #[default]
    Compute,
    Copy,
    Collective,
}

/// Liveness interval `[first, last]` for one scratch buffer in a linearized
/// execution schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveSpan {
    pub id: u32,
    pub bytes: u64,
    pub first: u32,
    pub last: u32,
    pub lane: ArenaLane,
}

impl LiveSpan {
    pub const fn new(id: u32, bytes: u64, first: u32, last: u32) -> Self {
        Self {
            id,
            bytes,
            first,
            last,
            lane: ArenaLane::Compute,
        }
    }

    pub const fn copy(id: u32, bytes: u64, first: u32, last: u32) -> Self {
        Self {
            id,
            bytes,
            first,
            last,
            lane: ArenaLane::Copy,
        }
    }

    pub const fn collective(id: u32, bytes: u64, first: u32, last: u32) -> Self {
        Self {
            id,
            bytes,
            first,
            last,
            lane: ArenaLane::Collective,
        }
    }

    /// Exact `u64` exclusive release step (never saturates at `u32::MAX`).
    pub const fn close_u64(self) -> u64 {
        let base = (self.last as u64) + 1;
        match self.lane {
            ArenaLane::Compute => base,
            ArenaLane::Copy | ArenaLane::Collective => {
                let hold = (self.last.saturating_sub(self.first) as u64) + 1;
                base + hold
            }
        }
    }

    /// Effective exclusive release step: `last + 1` for compute buffers, and
    /// `last + 1 + (last - first + 1)` holdback for async copy and collective
    /// lane buffers.
    pub const fn close_step(self) -> u32 {
        let v = self.close_u64();
        if v > u32::MAX as u64 {
            u32::MAX
        } else {
            v as u32
        }
    }

    /// True iff two spans in the same lane have overlapping live intervals.
    pub const fn live_overlap(self, other: Self) -> bool {
        self.bytes > 0
            && other.bytes > 0
            && self.lane as u8 == other.lane as u8
            && (self.first as u64) < other.close_u64()
            && (other.first as u64) < self.close_u64()
    }
}

/// Assigned byte placement for one [`LiveSpan`] inside an [`ArenaPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaSlot {
    pub id: u32,
    pub lane: ArenaLane,
    pub offset: u64,
    pub bytes: u64,
}

/// Deterministic static FBIP arena layout computed by sweep-line + `O(1)`
/// bitmap-TLSF suballocation (`0` runtime allocation, `0` live overlap).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArenaPlan {
    pub align: u64,
    pub compute_peak: u64,
    pub copy_peak: u64,
    pub collective_peak: u64,
    pub peak_bytes: u64,
    pub raw_bytes: u64,
    pub slots: Vec<ArenaSlot>,
}

impl ArenaPlan {
    /// Solve static non-overlapping byte offsets across compute, copy, and
    /// collective lanes using sweep-line + `O(1)` bitmap-TLSF.
    pub fn solve(spans: &[LiveSpan], align: u64) -> Self {
        let align = align.max(1);
        let raw_bytes = spans
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.bytes));
        let lanes = [ArenaLane::Compute, ArenaLane::Copy, ArenaLane::Collective];
        let mut peaks = [0u64; 3];
        let mut offsets = vec![0u64; spans.len()];
        for (lane_idx, lane) in lanes.into_iter().enumerate() {
            let (lane_off, lane_peak) = solve_lane(spans, lane, align);
            peaks[lane_idx] = lane_peak;
            for (i, off) in lane_off.into_iter().enumerate() {
                if let Some(o) = off {
                    offsets[i] = o;
                }
            }
        }
        let compute_peak = peaks[0];
        let copy_peak = peaks[1];
        let collective_peak = peaks[2];
        let peak_bytes = compute_peak
            .saturating_add(copy_peak)
            .saturating_add(collective_peak);
        let slots = spans
            .iter()
            .enumerate()
            .map(|(i, s)| ArenaSlot {
                id: s.id,
                lane: s.lane,
                offset: offsets[i],
                bytes: s.bytes,
            })
            .collect();
        Self {
            align,
            compute_peak,
            copy_peak,
            collective_peak,
            peak_bytes,
            raw_bytes,
            slots,
        }
    }

    /// Solve static non-overlapping byte offsets via sweep-line + `O(1)`
    /// bitmap-TLSF across `[Compute, Copy, Collective]`.
    pub fn solve_tlsf(spans: &[LiveSpan], align: u64) -> Self {
        Self::solve(spans, align)
    }

    /// Barrier-gated shared-memory (`tg_arena`) packer matching
    /// `Arena.lean::sharedReuseLegal`: barrier `k` executes before step `k`, so
    /// a tile released at `last` can only be reused at `b.first >= k` for the
    /// earliest barrier `k > last`.
    pub fn solve_shared(spans: &[LiveSpan], barriers: &[u32], align: u64) -> Self {
        let gated: Vec<LiveSpan> = spans
            .iter()
            .map(|&s| {
                let synced_last = barriers
                    .iter()
                    .copied()
                    .filter(|&b| b > s.last)
                    .min()
                    .map_or(u32::MAX, |k| k - 1);
                LiveSpan {
                    last: synced_last,
                    lane: ArenaLane::Compute,
                    ..s
                }
            })
            .collect();
        Self::solve(&gated, align)
    }

    /// Aligned `(copy_base, collective_base, total_bytes)` packing all three
    /// isolated lanes into one flat backing buffer.
    pub fn lane_bases(&self) -> (u64, u64, u64) {
        let align = self.align.max(ARENA_ALIGN);
        let copy_base = if self.copy_peak == 0 {
            self.compute_peak
        } else {
            self.compute_peak.next_multiple_of(align)
        };
        let after_copy = copy_base.saturating_add(self.copy_peak);
        let coll_base = if self.collective_peak == 0 {
            after_copy
        } else {
            after_copy.next_multiple_of(align)
        };
        let total = coll_base
            .saturating_add(self.collective_peak)
            .max(self.total_peak())
            .max(ARENA_ALIGN);
        (copy_base, coll_base, total)
    }

    /// Flat single-buffer byte offset for `id` across `Compute`, `Copy`, and
    /// `Collective` lanes.
    pub fn flat_offset(&self, id: u32) -> Option<u64> {
        let slot = self.slot_of(id)?;
        let (copy_base, coll_base, _) = self.lane_bases();
        match slot.lane {
            ArenaLane::Compute => Some(slot.offset),
            ArenaLane::Copy => copy_base.checked_add(slot.offset),
            ArenaLane::Collective => coll_base.checked_add(slot.offset),
        }
    }

    /// Combined peak bytes across compute, copy, and collective arenas.
    pub const fn total_peak(&self) -> u64 {
        self.compute_peak
            .saturating_add(self.copy_peak)
            .saturating_add(self.collective_peak)
    }

    /// Byte offset assigned to `id`, if present.
    pub fn offset_of(&self, id: u32) -> Option<u64> {
        self.slots.iter().find(|s| s.id == id).map(|s| s.offset)
    }

    /// Full [`ArenaSlot`] placement assigned to `id`, if present.
    pub fn slot_of(&self, id: u32) -> Option<ArenaSlot> {
        self.slots.iter().copied().find(|s| s.id == id)
    }

    /// Reuse compression ratio `raw_bytes / total_peak` (`1.0` if empty).
    pub fn reuse_ratio(&self) -> f64 {
        let peak = self.total_peak();
        if peak == 0 {
            1.0
        } else {
            self.raw_bytes as f64 / peak as f64
        }
    }

    /// Independent soundness check: alignment, bounds, and zero byte overlap
    /// across every simultaneously live pair in the same lane.
    pub fn verify(&self, spans: &[LiveSpan]) -> bool {
        if self.slots.len() != spans.len()
            || self.align == 0
            || self.peak_bytes != self.total_peak()
        {
            return false;
        }
        for (slot, span) in self.slots.iter().zip(spans) {
            if slot.id != span.id || slot.bytes != span.bytes || slot.lane != span.lane {
                return false;
            }
            if slot.bytes > 0 {
                if slot.offset % self.align != 0 {
                    return false;
                }
                let peak = match slot.lane {
                    ArenaLane::Compute => self.compute_peak,
                    ArenaLane::Copy => self.copy_peak,
                    ArenaLane::Collective => self.collective_peak,
                };
                if span_end(peak, slot.offset, slot.bytes).is_none() {
                    return false;
                }
            }
        }
        for i in 0..spans.len() {
            for j in (i + 1)..spans.len() {
                if spans[i].live_overlap(spans[j]) {
                    let a = self.slots[i];
                    let b = self.slots[j];
                    if overlaps(a.offset, a.offset + a.bytes, b.offset, b.offset + b.bytes) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Alias for [`Self::verify`] checking disjointness across every live pair.
    pub fn verify_disjoint(&self, spans: &[LiveSpan]) -> bool {
        self.verify(spans)
    }
}
