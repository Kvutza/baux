use alloc::vec;
use alloc::vec::Vec;

use super::plan::{ArenaLane, LiveSpan};

pub(super) const fn align_up(v: u64, align: u64) -> u64 {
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

pub(super) fn solve_lane(
    spans: &[LiveSpan],
    lane: ArenaLane,
    align: u64,
) -> (Vec<Option<u64>>, u64) {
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
