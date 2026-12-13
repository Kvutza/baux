use baux_opt::semantics::arena::{ARENA_ALIGN, ArenaLane, ArenaPlan};
use cuda_core::{CudaStream, DeviceBuffer};

use crate::capture::{CudaResult, cuda_error};

fn lane_layout(plan: &ArenaPlan) -> (u64, u64, u64) {
    let align = plan.align.max(ARENA_ALIGN);
    let copy_base = if plan.copy_peak == 0 {
        plan.compute_peak
    } else {
        plan.compute_peak.next_multiple_of(align)
    };
    let after_copy = copy_base.saturating_add(plan.copy_peak);
    let coll_base = if plan.collective_peak == 0 {
        after_copy
    } else {
        after_copy.next_multiple_of(align)
    };
    let total = coll_base
        .saturating_add(plan.collective_peak)
        .max(plan.total_peak())
        .max(ARENA_ALIGN);
    (copy_base, coll_base, total)
}

fn plan_offset(
    plan: &ArenaPlan,
    copy_base: u64,
    coll_base: u64,
    total: u64,
    id: u32,
) -> Option<(u64, u64)> {
    let slot = plan.slot_of(id)?;
    let off = match slot.lane {
        ArenaLane::Compute => slot.offset,
        ArenaLane::Copy => copy_base.checked_add(slot.offset)?,
        ArenaLane::Collective => coll_base.checked_add(slot.offset)?,
    };
    let end = off.checked_add(slot.bytes)?;
    (end <= total).then_some((off, slot.bytes))
}

/// Single-allocation FBIP NVIDIA CUDA scratch arena mirroring `MetalArena`.
///
/// Allocates ONE contiguous zeroed `DeviceBuffer<u8>` partitioned across
/// `Compute`, `Copy`, and `Collective` lanes planned by
/// [`ArenaPlan::solve_tlsf`].
pub struct CudaArena {
    plan: ArenaPlan,
    buf: DeviceBuffer<u8>,
    copy_base: u64,
    coll_base: u64,
}

impl CudaArena {
    /// Allocate ONE zero-initialized device buffer covering `plan`
    /// (`>= ARENA_ALIGN` bytes) with compute, copy, and collective lanes
    /// isolated at `>= ARENA_ALIGN` boundaries.
    pub fn allocate(stream: &CudaStream, plan: ArenaPlan) -> CudaResult<Self> {
        let (copy_base, coll_base, bytes) = lane_layout(&plan);
        let len = usize::try_from(bytes)
            .map_err(|_| format!("CUDA arena size {bytes} B exceeds host usize"))?;
        let buf = DeviceBuffer::<u8>::zeroed(stream, len).map_err(cuda_error)?;
        Ok(Self {
            plan,
            buf,
            copy_base,
            coll_base,
        })
    }

    /// Borrow the static [`ArenaPlan`] backing this arena.
    pub const fn plan(&self) -> &ArenaPlan {
        &self.plan
    }

    /// Borrow the single underlying device buffer.
    pub const fn buffer(&self) -> &DeviceBuffer<u8> {
        &self.buf
    }

    /// Return `(byte_offset, byte_len)` for arena slot `id` across `Compute`,
    /// `Copy` (`copy_base + offset`), and `Collective` (`coll_base + offset`).
    pub fn slot_offset(&self, id: u32) -> Option<(u64, u64)> {
        plan_offset(
            &self.plan,
            self.copy_base,
            self.coll_base,
            self.total_bytes(),
            id,
        )
    }

    /// Return the raw device pointer `base_ptr + byte_offset` for slot `id`.
    pub fn slot_ptr(&self, id: u32) -> Option<u64> {
        let (off, _) = self.slot_offset(id)?;
        let base: u64 = self.buf.cu_deviceptr();
        base.checked_add(off)
    }

    /// Total allocated device byte capacity of the arena buffer.
    pub fn total_bytes(&self) -> u64 {
        self.buf.num_bytes() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baux_opt::semantics::arena::LiveSpan;

    #[test]
    fn test_arena() {
        let spans = [
            LiveSpan::new(0, 1024, 0, 1),
            LiveSpan::new(1, 512, 2, 3),
            LiveSpan::copy(2, 2048, 0, 1),
            LiveSpan::collective(3, 4096, 0, 1),
        ];
        let plan = ArenaPlan::solve_tlsf(&spans, ARENA_ALIGN);
        assert!(plan.verify_disjoint(&spans));
        let (copy_base, coll_base, total) = lane_layout(&plan);
        assert_eq!(copy_base, 1024);
        assert_eq!(coll_base, 1024 + 2048);
        assert_eq!(total, 1024 + 2048 + 4096);
        assert_eq!(
            plan_offset(&plan, copy_base, coll_base, total, 0),
            Some((0, 1024))
        );
        assert_eq!(
            plan_offset(&plan, copy_base, coll_base, total, 1),
            Some((0, 512))
        );
        assert_eq!(
            plan_offset(&plan, copy_base, coll_base, total, 2),
            Some((copy_base, 2048))
        );
        assert_eq!(
            plan_offset(&plan, copy_base, coll_base, total, 3),
            Some((coll_base, 4096))
        );
        assert_eq!(plan_offset(&plan, copy_base, coll_base, total, 99), None);

        let empty = ArenaPlan::solve_tlsf(&[], ARENA_ALIGN);
        let (_, _, min_total) = lane_layout(&empty);
        assert_eq!(min_total, ARENA_ALIGN);
    }
}
