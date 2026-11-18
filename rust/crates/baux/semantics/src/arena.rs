//! Pure functional FBIP strided views, disjoint partitions, sweep-line bitmap
//! TLSF arena planning, barrier-gated shared-memory packing, and shape anchors
//! (`#![no_std]`, `#![forbid(unsafe_code)]`).
//!
//! Synthesizes four verified mechanisms:
//! - Sweep-line `(close < open)` event ordering, `256 B` alignment, copy-lane
//!   hazard isolation + holdback, and two-level segregated fit (TLSF) upgraded
//!   to `u64` L1/L2 bitmaps for strict `O(1)` alloc/free (Tinygrad
//!   `codegen/memory.py`, `runtime/support/memory.py`).
//! - Barrier-gated shared-memory liveness aliasing so threadgroup tiles only
//!   reuse storage after a workgroup barrier separates `last_use` from
//!   `next_def` (CubeCL `cubecl-opt/src/analyses/liveness.rs`).
//! - Extent-free `SpecializationBits` (`stride_one` + power-of-2 divisibility
//!   clamped to 16) and disjoint CTA partitions (`cutile-rs`).
//! - Exact integer-exponent `Anchor` shape bucketing avoiding `ln(2^k)/ln(2)`
//!   floating-point overshoot (CubeCL `tune/key/anchor.rs`).

use alloc::vec;
use alloc::vec::Vec;

use baux::semantics::memory::{overlaps, span_end, view_bytes};

/// Maximum tensor rank supported by zero-copy strided views.
pub const MAX_RANK: usize = 4;

/// Default device arena alignment in bytes (matches Apple Metal & NVIDIA TMA).
pub const ARENA_ALIGN: u64 = 256;

/// Extent-free specialization signature for kernel cache deduplication.
///
/// Captures only unit-stride flags and power-of-2 divisibility clamped to `16`
/// so `[1024, 1024]` and `[4096, 4096]` share one compiled binary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SpecBits {
    pub stride_one_mask: u8,
    pub dim_div_log2: [u8; MAX_RANK],
    pub offset_div_log2: u8,
}

impl SpecBits {
    /// Compute extent-free specialization bits from `view` (`max_div_log2 <=
    /// 4`, i.e. alignment up to 16 elements).
    pub fn from_view(view: &ViewSpec, max_div_log2: u8) -> Self {
        let cap = max_div_log2.min(4);
        let mut stride_one_mask = 0u8;
        let mut dim_div_log2 = [0u8; MAX_RANK];
        for i in 0..usize::from(view.rank).min(MAX_RANK) {
            if view.strides[i] == 1 {
                stride_one_mask |= 1u8 << i;
            }
            let tz = if view.dims[i] == 0 {
                cap
            } else {
                (view.dims[i].trailing_zeros() as u8).min(cap)
            };
            dim_div_log2[i] = tz;
        }
        let offset_div_log2 = if view.offset == 0 {
            cap
        } else {
            (view.offset.trailing_zeros() as u8).min(cap)
        };
        Self {
            stride_one_mask,
            dim_div_log2,
            offset_div_log2,
        }
    }
}

/// Zero-copy strided tensor view with `i128` overflow-free stride checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewSpec {
    pub rank: u8,
    pub dims: [u64; MAX_RANK],
    pub strides: [u64; MAX_RANK],
    pub offset: u64,
    pub elem_bytes: u64,
}

impl ViewSpec {
    /// Construct a contiguous row-major view from `dims` and element byte
    /// width.
    pub fn contiguous(dims: &[u64], elem_bytes: u64) -> Option<Self> {
        if dims.is_empty() || dims.len() > MAX_RANK || elem_bytes == 0 {
            return None;
        }
        let mut d = [1u64; MAX_RANK];
        let mut s = [0u64; MAX_RANK];
        let r = dims.len();
        for (i, &extent) in dims.iter().enumerate() {
            d[i] = extent;
        }
        let mut stride = 1u64;
        for i in (0..r).rev() {
            s[i] = stride;
            stride = stride.checked_mul(d[i].max(1))?;
        }
        Some(Self {
            rank: r as u8,
            dims: d,
            strides: s,
            offset: 0,
            elem_bytes,
        })
    }

    /// Total logical element count (checked for overflow).
    pub fn numel(&self) -> Option<u64> {
        let mut n = 1u64;
        for &dim in self.dims.iter().take(usize::from(self.rank)) {
            n = n.checked_mul(dim)?;
        }
        Some(n)
    }

    /// True iff elements occupy one dense row-major region with no gaps.
    pub fn is_contiguous(&self) -> bool {
        let r = usize::from(self.rank);
        if r > MAX_RANK {
            return false;
        }
        let mut want = 1u64;
        for i in (0..r).rev() {
            if self.dims[i] > 1 && self.strides[i] != want {
                return false;
            }
            let Some(next) = want.checked_mul(self.dims[i].max(1)) else {
                return false;
            };
            want = next;
        }
        true
    }

    /// True iff every addressed index fits in `i32` (Tinygrad `weakint` late
    /// index-width lowering: inner tile indices stay `i32`, `1M * D` strides
    /// promote to `i64`).
    pub fn fits_i32(&self) -> bool {
        let Some((_, end_bytes)) = self.byte_span() else {
            return false;
        };
        let end_elems = end_bytes / self.elem_bytes.max(1);
        end_elems <= i32::MAX as u64
    }

    /// Zero-copy axis swap (pure by-value FBIP).
    #[must_use]
    pub fn transpose(mut self, a: usize, b: usize) -> Option<Self> {
        let r = usize::from(self.rank);
        if a >= r || b >= r {
            return None;
        }
        self.dims.swap(a, b);
        self.strides.swap(a, b);
        Some(self)
    }

    /// Zero-copy half-open slice `start..start + len` along `axis`.
    #[must_use]
    pub fn slice(mut self, axis: usize, start: u64, len: u64) -> Option<Self> {
        if axis >= usize::from(self.rank) {
            return None;
        }
        let end = start.checked_add(len)?;
        if end > self.dims[axis] {
            return None;
        }
        let delta = start.checked_mul(self.strides[axis])?;
        self.offset = self.offset.checked_add(delta)?;
        self.dims[axis] = len;
        Some(self)
    }

    /// Zero-copy contiguous reshape preserving total element count.
    #[must_use]
    pub fn reshape(self, dims: &[u64]) -> Option<Self> {
        if !self.is_contiguous() {
            return None;
        }
        let old_n = self.numel()?;
        let mut next = Self::contiguous(dims, self.elem_bytes)?;
        if next.numel()? != old_n {
            return None;
        }
        next.offset = self.offset;
        Some(next)
    }

    /// Zero-copy broadcast of a size-1 axis to `extent` (`stride = 0`).
    #[must_use]
    pub fn expand(mut self, axis: usize, extent: u64) -> Option<Self> {
        if axis >= usize::from(self.rank) || self.dims[axis] != 1 {
            return None;
        }
        self.dims[axis] = extent;
        self.strides[axis] = 0;
        Some(self)
    }

    /// Element index in the backing buffer for `coords`.
    pub fn elem_offset(&self, coords: &[u64]) -> Option<u64> {
        let r = usize::from(self.rank);
        if r > MAX_RANK || coords.len() != r {
            return None;
        }
        let mut pos = i128::from(self.offset);
        for (i, &c) in coords.iter().enumerate() {
            if c >= self.dims[i] {
                return None;
            }
            pos = pos.checked_add(i128::from(c) * i128::from(self.strides[i]))?;
        }
        u64::try_from(pos).ok()
    }

    /// Conservative half-open physical byte span `[start, end)` touched by
    /// view.
    pub fn byte_span(&self) -> Option<(u64, u64)> {
        let r = usize::from(self.rank);
        if r > MAX_RANK {
            return None;
        }
        let start = self.offset.checked_mul(self.elem_bytes)?;
        let n = self.numel()?;
        if n == 0 {
            return Some((start, start));
        }
        let mut max_rel = 0i128;
        for i in 0..r {
            let last = i128::from(self.dims[i].saturating_sub(1));
            max_rel = max_rel.checked_add(last * i128::from(self.strides[i]))?;
        }
        let end_elem = i128::from(self.offset)
            .checked_add(max_rel)?
            .checked_add(1)?;
        let end = u64::try_from(end_elem.checked_mul(i128::from(self.elem_bytes))?).ok()?;
        Some((start, end))
    }

    /// Verify that this view fits inside a buffer of `capacity` bytes.
    pub fn fits_in(&self, capacity: u64) -> bool {
        let Some((start, end)) = self.byte_span() else {
            return false;
        };
        span_end(capacity, start, end - start).is_some()
    }
}

/// Disjoint tile partition along axis 0 proving `0` cross-CTA write aliasing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisjointSplit {
    pub base: ViewSpec,
    pub tile_rows: u64,
    pub tiles: u64,
}

impl DisjointSplit {
    /// Partition `base` along axis 0 into non-overlapping strips of
    /// `tile_rows`.
    pub fn rows(base: ViewSpec, tile_rows: u64) -> Option<Self> {
        if base.rank == 0 || tile_rows == 0 || base.strides[0] == 0 {
            return None;
        }
        let mut inner_max = 0u64;
        for i in 1..usize::from(base.rank) {
            let last = base.dims[i].saturating_sub(1);
            inner_max = inner_max.checked_add(last.checked_mul(base.strides[i])?)?;
        }
        if inner_max >= base.strides[0] {
            return None;
        }
        let tiles = base.dims[0].div_ceil(tile_rows);
        Some(Self {
            base,
            tile_rows,
            tiles,
        })
    }

    /// Exclusive view owned by tile `idx` (`0..self.tiles`).
    pub fn tile(&self, idx: u64) -> Option<ViewSpec> {
        if idx >= self.tiles {
            return None;
        }
        let start = idx.checked_mul(self.tile_rows)?;
        let len = (self.base.dims[0] - start).min(self.tile_rows);
        self.base.slice(0, start, len)
    }

    /// True iff two distinct tiles write strictly disjoint byte spans.
    pub fn disjoint(&self, a: u64, b: u64) -> bool {
        if a == b {
            return false;
        }
        let (Some(va), Some(vb)) = (self.tile(a), self.tile(b)) else {
            return false;
        };
        let (Some((as_, ae)), Some((bs, be))) = (va.byte_span(), vb.byte_span()) else {
            return false;
        };
        !overlaps(as_, ae, bs, be)
    }
}

/// Exact integer-exponent shape anchor (CubeCL `tune/key/anchor.rs`) avoiding
/// `ln(2^k)/ln(2)` overshoot on exact powers of two.
pub fn anchor_size(size: u64, min_bucket: u64, max_bucket: u64) -> u64 {
    let lo = min_bucket.max(1);
    let hi = max_bucket.max(lo);
    if size <= lo {
        return lo;
    }
    if size >= hi {
        return hi;
    }
    size.next_power_of_two().clamp(lo, hi)
}

/// Block-scaled low-bit storage layout covering unscaled (`F32`, `F16`, `FP8`)
/// and microscaled (`MXFP4`, `NVFP4`) tensor buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockLayout {
    /// Payload bits per logical element (`4`, `8`, `16`, or `32`).
    pub elem_bits: u8,
    /// Elements sharing one block scale (`0` = unscaled scalar).
    pub group_size: u16,
    /// Scale factor bytes per group (`0` when unscaled, `1` for E8M0/FP8, `2`
    /// for F16).
    pub scale_bytes: u8,
}

impl BlockLayout {
    /// Unscaled 32-bit IEEE-754 floating-point layout.
    pub const fn f32() -> Self {
        Self {
            elem_bits: 32,
            group_size: 0,
            scale_bytes: 0,
        }
    }

    /// Unscaled 16-bit floating-point layout (`FP16` / `BF16`).
    pub const fn f16() -> Self {
        Self {
            elem_bits: 16,
            group_size: 0,
            scale_bytes: 0,
        }
    }

    /// Unscaled 8-bit floating-point layout (`E4M3` / `E5M2`).
    pub const fn fp8() -> Self {
        Self {
            elem_bits: 8,
            group_size: 0,
            scale_bytes: 0,
        }
    }

    /// OCP MXFP4 (`E2M1` 4-bit payload, 32-element blocks, 1-byte `E8M0`
    /// exponent scale).
    pub const fn mx_fp4() -> Self {
        Self {
            elem_bits: 4,
            group_size: 32,
            scale_bytes: 1,
        }
    }

    /// NVIDIA NVFP4 (`E2M1` 4-bit payload, 16-element blocks, 1-byte `E4M3`
    /// block scale).
    pub const fn nv_fp4() -> Self {
        Self {
            elem_bits: 4,
            group_size: 16,
            scale_bytes: 1,
        }
    }

    /// Checked packed payload bytes `ceil(numel * elem_bits / 8)`.
    pub fn data_bytes(self, numel: u64) -> Option<u64> {
        if self.elem_bits == 0 {
            return None;
        }
        let bits = u128::from(numel).checked_mul(u128::from(self.elem_bits))?;
        u64::try_from(bits.div_ceil(8)).ok()
    }

    /// Checked block-scale metadata bytes (`0` when `group_size == 0`, else
    /// `ceil(numel / group_size) * scale_bytes`).
    pub fn scale_bytes(self, numel: u64) -> Option<u64> {
        if self.group_size == 0 {
            return Some(0);
        }
        let groups = numel.div_ceil(u64::from(self.group_size));
        groups.checked_mul(u64::from(self.scale_bytes))
    }

    /// Checked total storage bytes (`data_bytes + scale_bytes`).
    pub fn total_bytes(self, numel: u64) -> Option<u64> {
        self.data_bytes(numel)?
            .checked_add(self.scale_bytes(numel)?)
    }
}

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

const fn align_up(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    let rem = v % align;
    if rem == 0 {
        v
    } else {
        match v.checked_add(align - rem) {
            Some(out) => out,
            None => u64::MAX,
        }
    }
}

// =========================================================================
// O(1) Two-Level Segregated Fit (TLSF) with u64 L1/L2 Bitmaps
// =========================================================================

const SL_BITS: u32 = 5; // 32 linear subdivisions per power-of-2 class
const SL_COUNT: usize = 1 << SL_BITS;
const FL_COUNT: usize = 64;
const NONE_IDX: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
struct BlockNode {
    start: u64,
    size: u64,
    prev_phys: u32,
    next_phys: u32,
    prev_free: u32,
    next_free: u32,
    is_free: bool,
}

/// Pure `#![no_std]` `O(1)` TLSF suballocator (Tinygrad algorithm with bitmap
/// dispatch and intrusive slab freelists).
struct TlsfPool {
    block_size: u64,
    fl_bitmap: u64,
    sl_bitmap: [u32; FL_COUNT],
    heads: Vec<u32>, // FL_COUNT * SL_COUNT
    nodes: Vec<BlockNode>,
    recycled: Vec<u32>,
}

impl TlsfPool {
    fn new(capacity: u64, block_size: u64) -> Self {
        let block_size = block_size.max(1);
        let cap = align_up(capacity.max(block_size), block_size);
        let mut pool = Self {
            block_size,
            fl_bitmap: 0,
            sl_bitmap: [0u32; FL_COUNT],
            heads: vec![NONE_IDX; FL_COUNT * SL_COUNT],
            nodes: Vec::with_capacity(64),
            recycled: Vec::new(),
        };
        let root = tlsf_push(
            &mut pool,
            BlockNode {
                start: 0,
                size: cap,
                prev_phys: NONE_IDX,
                next_phys: NONE_IDX,
                prev_free: NONE_IDX,
                next_free: NONE_IDX,
                is_free: false,
            },
        );
        tlsf_insert(&mut pool, root);
        pool
    }

    fn bin(size: u64) -> (usize, usize) {
        let s = size.max(1);
        let fl = 63 - s.leading_zeros() as usize;
        let sl = if fl >= SL_BITS as usize {
            ((s >> (fl - SL_BITS as usize)) ^ (1u64 << SL_BITS)) as usize
        } else {
            0
        };
        (fl.min(FL_COUNT - 1), sl.min(SL_COUNT - 1))
    }

    /// Good-fit round-up to next L2 bin boundary so any block in the first
    /// non-empty bin `>= (fl, sl)` satisfies `size` in `O(1)` without scanning.
    fn round_search(size: u64) -> u64 {
        let s = size.max(1);
        let fl = 63 - s.leading_zeros();
        if fl >= SL_BITS {
            let step = 1u64 << (fl - SL_BITS);
            align_up(s, step)
        } else {
            s
        }
    }

    fn find_suitable(&self, req: u64) -> Option<u32> {
        let (fl0, sl0) = Self::bin(Self::round_search(req));
        let sl_map = self.sl_bitmap[fl0] & (!0u32 << sl0);
        let (fl, sl) = if sl_map != 0 {
            (fl0, sl_map.trailing_zeros() as usize)
        } else {
            if fl0 + 1 >= FL_COUNT {
                return None;
            }
            let fl_map = self.fl_bitmap & (!0u64 << (fl0 + 1));
            if fl_map == 0 {
                return None;
            }
            let fl = fl_map.trailing_zeros() as usize;
            let sl = self.sl_bitmap[fl].trailing_zeros() as usize;
            (fl, sl)
        };
        let head = self.heads[fl * SL_COUNT + sl];
        (head != NONE_IDX).then_some(head)
    }
}

fn tlsf_push(pool: &mut TlsfPool, node: BlockNode) -> u32 {
    if let Some(id) = pool.recycled.pop() {
        pool.nodes[id as usize] = node;
        id
    } else {
        let id = pool.nodes.len() as u32;
        pool.nodes.push(node);
        id
    }
}

fn tlsf_insert(pool: &mut TlsfPool, idx: u32) {
    let (fl, sl) = TlsfPool::bin(pool.nodes[idx as usize].size);
    let slot = fl * SL_COUNT + sl;
    let old_head = pool.heads[slot];
    pool.nodes[idx as usize].is_free = true;
    pool.nodes[idx as usize].prev_free = NONE_IDX;
    pool.nodes[idx as usize].next_free = old_head;
    if old_head != NONE_IDX {
        pool.nodes[old_head as usize].prev_free = idx;
    }
    pool.heads[slot] = idx;
    pool.sl_bitmap[fl] |= 1u32 << sl;
    pool.fl_bitmap |= 1u64 << fl;
}

fn tlsf_remove(pool: &mut TlsfPool, idx: u32) {
    let node = pool.nodes[idx as usize];
    let (fl, sl) = TlsfPool::bin(node.size);
    let slot = fl * SL_COUNT + sl;
    if node.prev_free != NONE_IDX {
        pool.nodes[node.prev_free as usize].next_free = node.next_free;
    } else {
        pool.heads[slot] = node.next_free;
    }
    if node.next_free != NONE_IDX {
        pool.nodes[node.next_free as usize].prev_free = node.prev_free;
    }
    pool.nodes[idx as usize].is_free = false;
    pool.nodes[idx as usize].prev_free = NONE_IDX;
    pool.nodes[idx as usize].next_free = NONE_IDX;
    if pool.heads[slot] == NONE_IDX {
        pool.sl_bitmap[fl] &= !(1u32 << sl);
        if pool.sl_bitmap[fl] == 0 {
            pool.fl_bitmap &= !(1u64 << fl);
        }
    }
}

fn tlsf_split(pool: &mut TlsfPool, idx: u32, keep: u64) {
    let node = pool.nodes[idx as usize];
    if node.size <= keep {
        return;
    }
    let rem_size = node.size - keep;
    let rem_start = node.start + keep;
    let next = node.next_phys;
    let tail = tlsf_push(
        pool,
        BlockNode {
            start: rem_start,
            size: rem_size,
            prev_phys: idx,
            next_phys: next,
            prev_free: NONE_IDX,
            next_free: NONE_IDX,
            is_free: false,
        },
    );
    pool.nodes[idx as usize].size = keep;
    pool.nodes[idx as usize].next_phys = tail;
    if next != NONE_IDX {
        pool.nodes[next as usize].prev_phys = tail;
    }
    tlsf_insert(pool, tail);
}

fn tlsf_alloc(pool: &mut TlsfPool, req_bytes: u64) -> Option<(u32, u64)> {
    let size = align_up(req_bytes.max(pool.block_size), pool.block_size);
    let idx = pool.find_suitable(size)?;
    tlsf_remove(pool, idx);
    tlsf_split(pool, idx, size);
    Some((idx, pool.nodes[idx as usize].start))
}

fn tlsf_free(pool: &mut TlsfPool, mut idx: u32) {
    let right = pool.nodes[idx as usize].next_phys;
    if right != NONE_IDX && pool.nodes[right as usize].is_free {
        tlsf_remove(pool, right);
        let rnext = pool.nodes[right as usize].next_phys;
        pool.nodes[idx as usize].size += pool.nodes[right as usize].size;
        pool.nodes[idx as usize].next_phys = rnext;
        if rnext != NONE_IDX {
            pool.nodes[rnext as usize].prev_phys = idx;
        }
        pool.recycled.push(right);
    }
    let left = pool.nodes[idx as usize].prev_phys;
    if left != NONE_IDX && pool.nodes[left as usize].is_free {
        tlsf_remove(pool, left);
        let next = pool.nodes[idx as usize].next_phys;
        pool.nodes[left as usize].size += pool.nodes[idx as usize].size;
        pool.nodes[left as usize].next_phys = next;
        if next != NONE_IDX {
            pool.nodes[next as usize].prev_phys = left;
        }
        pool.recycled.push(idx);
        idx = left;
    }
    tlsf_insert(pool, idx);
}

fn solve_lane(spans: &[LiveSpan], lane: ArenaLane, align: u64) -> (Vec<Option<u64>>, u64) {
    let n = spans.len();
    let mut offsets = vec![None; n];
    let mut total = 0u64;
    let mut events: Vec<(u64, bool, usize)> = Vec::new();
    for (i, &sp) in spans.iter().enumerate() {
        if sp.lane != lane {
            continue;
        }
        if sp.bytes == 0 {
            offsets[i] = Some(0);
            continue;
        }
        let rounded = align_up(sp.bytes, align);
        total = total.saturating_add(rounded);
        // Critical Tinygrad invariant: False (close) < True (open) at identical
        // step timestamps so adjacent kernels hand off memory with zero gap and
        // zero same-kernel input/output aliasing.
        events.push((u64::from(sp.first), true, i));
        events.push((sp.close_u64(), false, i));
    }
    if events.is_empty() {
        return (offsets, 0);
    }
    events.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut tlsf = TlsfPool::new(total.saturating_mul(2).max(align), align);
    let mut handles = vec![NONE_IDX; n];
    let mut peak = 0u64;

    for &(_, is_open, idx) in &events {
        if is_open {
            let (h, off) = tlsf_alloc(&mut tlsf, spans[idx].bytes)
                .expect("TLSF 2x arena capacity is guaranteed sufficient");
            handles[idx] = h;
            offsets[idx] = Some(off);
            peak = peak.max(align_up(off.saturating_add(spans[idx].bytes), align));
        } else if handles[idx] != NONE_IDX {
            tlsf_free(&mut tlsf, handles[idx]);
            handles[idx] = NONE_IDX;
        }
    }
    (offsets, peak)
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

/// Checked byte size for 2D matrix buffers.
pub fn matrix_bytes(rows: u64, cols: u64, elem_bytes: u64) -> Option<u64> {
    view_bytes(rows, cols, elem_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strided_views() {
        let v = ViewSpec::contiguous(&[8, 16, 4], 2).unwrap();
        assert!(v.is_contiguous());
        assert!(v.fits_i32());
        assert_eq!(v.byte_span(), Some((0, 8 * 16 * 4 * 2)));
        assert_eq!(v.elem_offset(&[2, 3, 1]), Some(2 * 64 + 3 * 4 + 1));

        let t = v.transpose(0, 1).unwrap();
        assert!(!t.is_contiguous());
        assert_eq!(t.elem_offset(&[3, 2, 1]), Some(2 * 64 + 3 * 4 + 1));

        let s = v.slice(0, 2, 3).unwrap();
        let r = s.reshape(&[3, 64]).unwrap();
        assert_eq!(r.elem_offset(&[1, 5]), Some(128 + 69));
        assert!(r.fits_in(8 * 16 * 4 * 2));

        // 1M context x 4096 exceeds i32 index -> late i64 promotion detected.
        let big = ViewSpec::contiguous(&[1_048_576, 4096], 2).unwrap();
        assert!(!big.fits_i32());
        assert_eq!(
            SpecBits::from_view(&ViewSpec::contiguous(&[1024, 1024], 2).unwrap(), 4),
            SpecBits::from_view(&ViewSpec::contiguous(&[4096, 4096], 2).unwrap(), 4),
        );
    }

    #[test]
    fn disjoint_split() {
        let v = ViewSpec::contiguous(&[100, 64], 2).unwrap();
        let split = DisjointSplit::rows(v, 32).unwrap();
        assert_eq!(split.tiles, 4);
        assert_eq!(split.tile(3).unwrap().dims[0], 4);
        for a in 0..split.tiles {
            for b in 0..split.tiles {
                assert_eq!(split.disjoint(a, b), a != b);
            }
        }
        let bcast = ViewSpec::contiguous(&[1, 64], 2)
            .unwrap()
            .expand(0, 16)
            .unwrap();
        assert!(DisjointSplit::rows(bcast, 4).is_none());
    }

    #[test]
    fn anchor_exact() {
        assert_eq!(anchor_size(1 << 29, 64, 1 << 30), 1 << 29);
        assert_eq!(anchor_size((1 << 29) + 1, 64, 1 << 30), 1 << 30);
        assert_eq!(anchor_size(17, 64, 4096), 64);
        assert_eq!(anchor_size(4096, 64, 1 << 20), 4096);
    }

    #[test]
    fn barrier_arena() {
        // boep_em_q tiles: tg_q(4KB, 0..1), tg_k(4KB, 1..2), tg_v(6KB, 2..3),
        // tg_dq(6KB, 3..4) with workgroup barriers at steps 2 and 3.
        let spans = [
            LiveSpan::new(0, 4096, 0, 1),
            LiveSpan::new(1, 4096, 1, 2),
            LiveSpan::new(2, 6144, 2, 3),
            LiveSpan::new(3, 6144, 3, 4),
        ];
        // With barriers at steps 2 and 3, tg_q & tg_k are freed before tg_dq ->
        // fits strictly under Apple M4's 16 KB 2x-occupancy cliff!
        let plan = ArenaPlan::solve_shared(&spans, &[2, 3], 16);
        assert!(plan.verify(&spans));
        assert!(plan.compute_peak <= 16_384, "peak={}", plan.compute_peak);
        assert!(plan.reuse_ratio() > 1.25);

        // Without any barrier, CubeCL soundness forbids aliasing!
        let no_bar = ArenaPlan::solve_shared(&spans, &[], 16);
        assert_eq!(no_bar.compute_peak, 20_480);
    }

    #[test]
    fn tlsf_copy() {
        let mb = 1024u64 * 1024;
        let spans = [
            LiveSpan::copy(0, 8 * mb, 0, 1),
            LiveSpan::new(1, 4 * mb, 1, 2),
            LiveSpan::new(2, 5 * mb, 2, 3),
            LiveSpan::new(3, 4 * mb, 3, 4),
            LiveSpan::new(4, 24 * mb, 4, 6),
            LiveSpan::new(5, 24 * mb, 5, 7),
            LiveSpan::new(6, 32 * mb, 7, 9),
            LiveSpan::new(7, 8 * mb, 8, 10),
        ];
        let plan = ArenaPlan::solve(&spans, ARENA_ALIGN);
        assert!(plan.verify(&spans));
        assert_eq!(plan.copy_peak, 8 * mb);
        assert!(
            plan.compute_peak < plan.raw_bytes - 8 * mb,
            "peak={}MB raw={}MB",
            plan.compute_peak / mb,
            plan.raw_bytes / mb
        );
        assert!(plan.reuse_ratio() > 1.15);

        // Sequential handoff (span 6 starts at step 8 right after span 5
        // closes):
        let seq = [
            LiveSpan::new(1, 4 * mb, 1, 2),
            LiveSpan::new(2, 5 * mb, 2, 3),
            LiveSpan::new(3, 4 * mb, 3, 4),
            LiveSpan::new(4, 24 * mb, 4, 6),
            LiveSpan::new(5, 24 * mb, 5, 7),
            LiveSpan::new(6, 32 * mb, 8, 9),
            LiveSpan::new(7, 8 * mb, 8, 10),
        ];
        let seq_plan = ArenaPlan::solve(&seq, ARENA_ALIGN);
        assert!(seq_plan.verify(&seq));
        assert!(
            seq_plan.compute_peak <= 52 * mb,
            "seq peak={}MB",
            seq_plan.compute_peak / mb
        );
        assert!(seq_plan.reuse_ratio() > 1.9);
    }

    #[test]
    fn collective_lane() {
        let mb = 1024u64 * 1024;
        let c0 = LiveSpan::collective(0, 4 * mb, 0, 1);
        assert_eq!(c0.close_step(), 4);
        let spans = [
            c0,
            LiveSpan::collective(1, 4 * mb, 2, 3),
            LiveSpan::collective(2, 4 * mb, 4, 5),
            LiveSpan::copy(3, 2 * mb, 0, 1),
            LiveSpan::new(4, 3 * mb, 0, 1),
        ];
        let plan = ArenaPlan::solve_tlsf(&spans, ARENA_ALIGN);
        assert!(plan.verify_disjoint(&spans));
        assert_eq!(plan.collective_peak, 8 * mb);
        assert_eq!(plan.copy_peak, 2 * mb);
        assert_eq!(plan.compute_peak, 3 * mb);
        assert_eq!(plan.peak_bytes, 13 * mb);
        assert_eq!(plan.total_peak(), 13 * mb);
        assert_eq!(plan.slot_of(0).unwrap().lane, ArenaLane::Collective);
        assert_eq!(plan.offset_of(2), Some(0));
    }

    #[test]
    fn block_layout() {
        let mib = 1024u64 * 1024;
        let numel = 3u64 * 1_048_576 * 64 * 2;
        assert_eq!(numel, 402_653_184);

        assert_eq!(BlockLayout::f32().total_bytes(numel), Some(1536 * mib));
        assert_eq!(BlockLayout::f16().total_bytes(numel), Some(768 * mib));
        assert_eq!(BlockLayout::fp8().total_bytes(numel), Some(384 * mib));

        let mx = BlockLayout::mx_fp4();
        assert_eq!(mx.data_bytes(numel), Some(192 * mib));
        assert_eq!(mx.scale_bytes(numel), Some(12 * mib));
        let mx_total = mx.total_bytes(numel).unwrap();
        assert_eq!(mx_total, 204 * mib);
        assert!(mx_total < 210 * mib);

        let nv = BlockLayout::nv_fp4();
        assert_eq!(nv.data_bytes(numel), Some(192 * mib));
        assert_eq!(nv.scale_bytes(numel), Some(24 * mib));
        assert_eq!(nv.total_bytes(numel), Some(216 * mib));

        assert_eq!(mx.data_bytes(33), Some(17));
        assert_eq!(mx.scale_bytes(33), Some(2));
        assert_eq!(mx.total_bytes(33), Some(19));
        assert_eq!(mx.total_bytes(0), Some(0));

        let zero_bits = BlockLayout {
            elem_bits: 0,
            group_size: 0,
            scale_bytes: 0,
        };
        assert_eq!(zero_bits.total_bytes(16), None);
        assert_eq!(BlockLayout::f32().total_bytes(u64::MAX), None);
    }
}
