//! Zero-atomic stable MoE expert histogram, prefix scan, and vectorized `u128`
//! token packing (`match.any.sync.b32`, `0` atomics, `0 B` spills).

use cuda_device::{DisjointSlice, SharedArray, thread};

use super::ptx;

/// Deterministic zero-atomic block histogram + intra-block stable rank using
/// `match.any.sync.b32` (`ceil(assignments/256)` blocks of 256 threads).
#[inline(always)]
pub(crate) fn run_hist(
    experts: &[u32],
    prefixes: &mut DisjointSlice<u32>,
    mapping: &mut DisjointSlice<u32>,
    assignments: u32,
) {
    static mut WCNT: SharedArray<u16, 512> = SharedArray::UNINIT;
    let (blk, tid) = (thread::blockIdx_x(), thread::threadIdx_x());
    let (warp, lane, blocks) = (tid >> 5, tid & 31, assignments.div_ceil(256));
    let wcnt = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WCNT) };
    unsafe {
        wcnt.add(tid as usize).write(0);
        wcnt.add((tid + 256) as usize).write(0);
    }
    thread::sync_threads();
    let idx = blk * 256 + tid;
    let expert = if idx < assignments {
        experts[idx as usize]
    } else {
        64 + tid
    };
    let mask = ptx::match_any(expert);
    let intra = (mask & (1u32 << lane).wrapping_sub(1)).count_ones();
    if expert < 64 && intra == 0 {
        unsafe {
            wcnt.add((warp * 64 + expert) as usize)
                .write(mask.count_ones() as u16)
        };
    }
    thread::sync_threads();
    if tid < 64 {
        let mut sum = 0u32;
        for w in 0..8u32 {
            let p = (w * 64 + tid) as usize;
            let c = unsafe { u32::from(wcnt.add(p).read()) };
            unsafe { wcnt.add(p).write(sum as u16) };
            sum += c;
        }
        unsafe { *prefixes.get_unchecked_mut((tid * blocks + blk) as usize) = sum };
    }
    thread::sync_threads();
    if idx < assignments && expert < 64 {
        let off = unsafe { u32::from(wcnt.add((warp * 64 + expert) as usize).read()) };
        unsafe { *mapping.get_unchecked_mut(idx as usize) = off + intra };
    }
}

/// Exclusive scan over per-block expert histograms into `prefixes` + totals in
/// `counts`.
#[inline(always)]
pub(crate) fn run_counts(
    _experts: &[u32],
    counts: &mut DisjointSlice<u32>,
    prefixes: &mut DisjointSlice<u32>,
    assignments: u32,
) {
    static mut SCAN: SharedArray<u32, 256> = SharedArray::UNINIT;
    let (expert, tid, blocks) = (
        thread::blockIdx_x(),
        thread::threadIdx_x(),
        assignments.div_ceil(256),
    );
    let scan = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCAN) };
    let (mut total, mut base) = (0u32, 0u32);
    while base < blocks {
        let idx = base + tid;
        let val = if idx < blocks {
            unsafe { *prefixes.as_mut_ptr().add((expert * blocks + idx) as usize) }
        } else {
            0
        };
        unsafe { scan.add(tid as usize).write(val) };
        thread::sync_threads();
        let mut off = 1u32;
        while off < 256 {
            let add = if tid >= off {
                unsafe { scan.add((tid - off) as usize).read() }
            } else {
                0
            };
            thread::sync_threads();
            if tid >= off {
                unsafe {
                    scan.add(tid as usize)
                        .write(scan.add(tid as usize).read() + add)
                };
            }
            thread::sync_threads();
            off <<= 1;
        }
        let excl = if tid == 0 {
            0
        } else {
            unsafe { scan.add((tid - 1) as usize).read() }
        };
        if idx < blocks {
            unsafe { *prefixes.get_unchecked_mut((expert * blocks + idx) as usize) = total + excl };
        }
        total += unsafe { scan.add(255).read() };
        thread::sync_threads();
        base += 256;
    }
    if tid == 0 {
        unsafe { *counts.get_unchecked_mut(expert as usize) = total };
    }
}

/// O(1) rank lookup + coalesced 128-bit (`float4`) stable expert packing
/// (`ceil(assignments/2)` blocks of 256 threads, 2 assignments per CTA).
#[inline(always)]
pub(crate) fn run_pack(
    input: &[f32],
    experts: &[u32],
    offsets: &[u32],
    prefixes: &[u32],
    mapping: &mut DisjointSlice<u32>,
    packed: &mut DisjointSlice<f32>,
    assignments: u32,
) {
    static mut TGT: SharedArray<u32, 2> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let (sub, lane) = (tid >> 7, tid & 127);
    let assignment = thread::blockIdx_x() * 2 + sub;
    let tgt = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TGT) };
    if lane == 0 && assignment < assignments {
        let expert = experts[assignment as usize];
        let blocks = assignments.div_ceil(256);
        let rank = unsafe { *mapping.as_mut_ptr().add(assignment as usize) };
        let target = offsets[expert as usize]
            + prefixes[(expert * blocks + (assignment >> 8)) as usize]
            + rank;
        unsafe {
            *mapping.get_unchecked_mut(assignment as usize) = target;
            tgt.add(sub as usize).write(target);
        }
    }
    thread::sync_threads();
    if assignment < assignments {
        let target = unsafe { tgt.add(sub as usize).read() };
        unsafe {
            let val = input
                .as_ptr()
                .add((assignment / 3 * 512 + lane * 4) as usize)
                .cast::<u128>()
                .read();
            packed
                .as_mut_ptr()
                .add((target * 512 + lane * 4) as usize)
                .cast::<u128>()
                .write(val);
        }
    }
}
