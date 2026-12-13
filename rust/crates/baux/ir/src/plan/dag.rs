use alloc::vec::Vec;
use baux_semantics::arena::ArenaLane;

/// Logical sharding tag across a device mesh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sharding {
    Replicated,
    Shard(u8),
}

/// Collective communication primitive executed on [`ArenaLane::Collective`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CollectiveOp {
    AllReduce,
    ReduceScatter,
    AllGather,
    AllToAll,
    RingSwap,
}

pub(crate) struct Liveness {
    pub(crate) written_at: Vec<Option<u32>>,
    pub(crate) consumed_at: Vec<Option<u32>>,
    pub(crate) first_use: Vec<Option<u32>>,
    pub(crate) last_use: Vec<Option<u32>>,
}

/// Distinct synthetic buffer identifier for each isolated scratch arena lane.
///
/// Persistent root IDs are `u32` values (`<= u32::MAX as u64`), so `u64::MAX`,
/// `u64::MAX - 1`, and `u64::MAX - 2` can never collide with persistent roots.
pub(crate) const fn scratch_buffer(lane: ArenaLane) -> u64 {
    match lane {
        ArenaLane::Compute => u64::MAX,
        ArenaLane::Copy => u64::MAX - 1,
        ArenaLane::Collective => u64::MAX - 2,
    }
}
