use baux::semantics::muon::{MEQ_FLOOR, Shape};
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::ptx::{block_sum, half};

#[inline(always)]
pub(super) fn row_rms(x: &[u16], row_rms: &mut DisjointSlice<f32>, wide: Shape) {
    let blocks_per_mat = wide.rows.div_ceil(8);
    let group = thread::blockIdx_x();
    let batch = group / blocks_per_mat;
    if batch >= wide.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let wid = tid >> 5;
    let lane = tid & 31;
    let row = (group % blocks_per_mat) * 8 + wid;
    if row >= wide.rows {
        return;
    }
    let row_base =
        ((batch as usize) * (wide.rows as usize) + (row as usize)) * (wide.cols as usize);
    let mut acc = 0.0_f32;
    let mut j = lane;
    while j < wide.cols {
        let v = half(x[row_base + j as usize]);
        acc = v.mul_add(v, acc);
        j += 32;
    }
    let total = warp::reduce_sum_f32(acc);
    if lane == 0 {
        let out_idx = (batch as usize) * (wide.rows as usize) + (row as usize);
        unsafe {
            *row_rms.get_unchecked_mut(out_idx) = (total / (wide.cols as f32)).sqrt();
        }
    }
}

#[inline(always)]
pub(super) fn col_rms(x: &[u16], col_rms: &mut DisjointSlice<f32>, wide: Shape) {
    let blocks_per_mat = wide.cols.div_ceil(256);
    let group = thread::blockIdx_x();
    let batch = group / blocks_per_mat;
    if batch >= wide.batch {
        return;
    }
    let col = (group % blocks_per_mat) * 256 + thread::threadIdx_x();
    if col >= wide.cols {
        return;
    }
    let mat_base = (batch as usize) * (wide.rows as usize) * (wide.cols as usize);
    let mut acc = 0.0_f32;
    let mut r = 0u32;
    while r < wide.rows {
        let v = half(x[mat_base + (r as usize) * (wide.cols as usize) + (col as usize)]);
        acc = v.mul_add(v, acc);
        r += 1;
    }
    let out_idx = (batch as usize) * (wide.cols as usize) + (col as usize);
    unsafe {
        *col_rms.get_unchecked_mut(out_idx) = (acc / (wide.rows as f32)).sqrt();
    }
}

#[inline(always)]
unsafe fn axis_mean(
    ptr: *const f32,
    len: u32,
    tid: u32,
    sums: *mut f32,
    meta: *mut f32,
) -> (f32, f32, f32) {
    let mut s_val = 0.0_f32;
    let mut s_sq = 0.0_f32;
    let mut s_cnt = 0.0_f32;
    let mut i = tid;
    while i < len {
        let v = ptr.add(i as usize).read();
        s_sq = v.mul_add(v, s_sq);
        if v > MEQ_FLOOR {
            s_val += v;
            s_cnt += 1.0;
        }
        i += 256;
    }
    let tot_s = block_sum(sums, tid, s_val);
    thread::sync_threads();
    let tot_sq = block_sum(sums, tid, s_sq);
    thread::sync_threads();
    let tot_c = block_sum(sums, tid, s_cnt);
    if tid == 0 {
        meta.add(0).write(tot_c);
        meta.add(1)
            .write(if tot_c > 0.0 { tot_s / tot_c } else { 0.0 });
    }
    thread::sync_threads();
    (meta.add(0).read(), meta.add(1).read(), tot_sq)
}

#[inline(always)]
unsafe fn axis_cv(ptr: *const f32, len: u32, tid: u32, sums: *mut f32, cnt: f32, mean: f32) -> f32 {
    let mut var = 0.0_f32;
    if cnt > 0.0 {
        let mut i = tid;
        while i < len {
            let v = ptr.add(i as usize).read();
            if v > MEQ_FLOOR {
                let d = v - mean;
                var = d.mul_add(d, var);
            }
            i += 256;
        }
    }
    let tot_v = block_sum(sums, tid, var);
    if cnt > 0.0 {
        (tot_v / cnt).max(0.0).sqrt() / mean
    } else {
        0.0
    }
}

#[inline(always)]
unsafe fn write_inv(ptr: *mut f32, len: u32, tid: u32, gate: f32) {
    let mut i = tid;
    while i < len {
        let v = ptr.add(i as usize).read();
        ptr.add(i as usize)
            .write(if v > MEQ_FLOOR { gate / v } else { 0.0 });
        i += 256;
    }
}

#[inline(always)]
pub(super) fn decide(
    row_rms: &mut DisjointSlice<f32>,
    col_rms: &mut DisjointSlice<f32>,
    axis_flags: &mut DisjointSlice<u32>,
    orig: Shape,
) {
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    static mut META: SharedArray<f32, 4> = SharedArray::UNINIT;
    let batch = thread::blockIdx_x();
    if batch >= orig.batch {
        return;
    }
    let tid = thread::threadIdx_x();
    let wm = orig.rows.min(orig.cols);
    let wn = orig.rows.max(orig.cols);
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let meta = unsafe { SharedArray::as_raw_mut_ptr(&raw mut META) };
    let r_ptr = unsafe { row_rms.as_mut_ptr().add((batch as usize) * (wm as usize)) };
    let c_ptr = unsafe { col_rms.as_mut_ptr().add((batch as usize) * (wn as usize)) };

    unsafe {
        let (r_cnt, r_mean, r_sq) = axis_mean(r_ptr, wm, tid, sums, meta);
        if tid == 0 {
            meta.add(3)
                .write((2.0_f32 * ((wn as f32) * r_sq).sqrt()).min(1.0_f32));
        }
        thread::sync_threads();
        let gate = meta.add(3).read();
        let cv_r = axis_cv(r_ptr, wm, tid, sums, r_cnt, r_mean);
        if tid == 0 {
            meta.add(2).write(cv_r);
        }
        thread::sync_threads();
        write_inv(r_ptr, wm, tid, gate);

        let (c_cnt, c_mean, _) = axis_mean(c_ptr, wn, tid, sums, meta);
        let cv_c = axis_cv(c_ptr, wn, tid, sums, c_cnt, c_mean);
        if tid == 0 {
            let saved_r = meta.add(2).read();
            let use_wide_row = if orig.rows > orig.cols {
                saved_r > cv_c
            } else {
                saved_r >= cv_c
            };
            *axis_flags.get_unchecked_mut(batch as usize) = u32::from(use_wide_row);
        }
        thread::sync_threads();
        write_inv(c_ptr, wn, tid, gate);
    }
}
