//! EM posterior router target kernel (`em_router_tgt`) for routed MoE BO-EP.

use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::fbt_math::half;

#[inline(always)]
unsafe fn dot_routed(r_out: &[u16], p_row: usize, d: [f32; 4], tid: usize) -> f32 {
    let p_base = p_row * 512 + tid;
    let acc = half(*r_out.get_unchecked(p_base)).mul_add(
        d[0],
        half(*r_out.get_unchecked(p_base + 128)).mul_add(
            d[1],
            half(*r_out.get_unchecked(p_base + 256))
                .mul_add(d[2], half(*r_out.get_unchecked(p_base + 384)) * d[3]),
        ),
    );
    warp::reduce_sum_f32(acc)
}

#[inline(always)]
unsafe fn stage_em_scale(part: *const f32, wts: *const f32, scale_p: *mut f32) {
    let r0 = part.read() + part.add(1).read() + part.add(2).read() + part.add(3).read();
    let r1 = part.add(4).read() + part.add(5).read() + part.add(6).read() + part.add(7).read();
    let r2 = part.add(8).read() + part.add(9).read() + part.add(10).read() + part.add(11).read();
    let (w0, w1, w2) = (wts.read(), wts.add(1).read(), wts.add(2).read());
    let r_bar = w0.mul_add(r0, w1.mul_add(r1, w2 * r2));
    scale_p.write(w0 * (r0 - r_bar).abs() + w1 * (r1 - r_bar).abs() + w2 * (r2 - r_bar).abs());
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn write_load_bal(
    r_load: &[u32],
    r_scores: &[f32],
    rt_tgt: &mut DisjointSlice<f32>,
    em_sc: f32,
    row_out: usize,
    arg: GemmArg,
    e: usize,
) {
    let bal = if arg.aux != 0 {
        let p = crate::fbt_math::sigmoid(*r_scores.get_unchecked(row_out + e));
        let target = (arg.rows as f32) * (3.0 / 64.0);
        let err = (*r_load.get_unchecked(e) as f32 / target - 1.0).clamp(-1.0, 4.0);
        -((arg.aux as f32) * 1.0e-3) * em_sc * p * (1.0 - p) * err
    } else {
        0.0
    };
    *rt_tgt.get_unchecked_mut(row_out + e) = bal;
}

#[inline(always)]
unsafe fn add_targets(
    part: *const f32,
    exps: *const u32,
    wts: *const f32,
    r_scores: &[f32],
    rt_tgt: &mut DisjointSlice<f32>,
    row_out: usize,
) {
    let r0 = part.read() + part.add(1).read() + part.add(2).read() + part.add(3).read();
    let r1 = part.add(4).read() + part.add(5).read() + part.add(6).read() + part.add(7).read();
    let r2 = part.add(8).read() + part.add(9).read() + part.add(10).read() + part.add(11).read();
    let (w0, w1, w2) = (wts.read(), wts.add(1).read(), wts.add(2).read());
    let (e0, e1, e2) = (
        exps.read() as usize,
        exps.add(1).read() as usize,
        exps.add(2).read() as usize,
    );
    let r_bar = w0.mul_add(r0, w1.mul_add(r1, w2 * r2));
    let (g0, g1, g2) = (
        1.0 - crate::fbt_math::sigmoid(r_scores[row_out + e0]),
        1.0 - crate::fbt_math::sigmoid(r_scores[row_out + e1]),
        1.0 - crate::fbt_math::sigmoid(r_scores[row_out + e2]),
    );
    *rt_tgt.get_unchecked_mut(row_out + e0) += w0 * g0 * (r0 - r_bar);
    *rt_tgt.get_unchecked_mut(row_out + e1) += w1 * g1 * (r1 - r_bar);
    *rt_tgt.get_unchecked_mut(row_out + e2) += w2 * g2 * (r2 - r_bar);
}

#[inline(always)]
unsafe fn accum_routed_dots(
    r_out: &[u16],
    delta: &[f32],
    rows: *const u32,
    part: *mut f32,
    t: u32,
    tid: u32,
) {
    let d_base = (t as usize) * 512 + tid as usize;
    let d = [
        *delta.get_unchecked(d_base),
        *delta.get_unchecked(d_base + 128),
        *delta.get_unchecked(d_base + 256),
        *delta.get_unchecked(d_base + 384),
    ];
    let (sg, lane) = (tid >> 5, tid & 31);
    let mut k = 0usize;
    while k < 3 {
        let s = dot_routed(r_out, rows.add(k).read() as usize, d, tid as usize);
        if lane == 0 {
            part.add(k * 4 + sg as usize).write(s);
        }
        k += 1;
    }
}

/// EM posterior router target with `[FZS22]` uniform-prior EP load balancing:
/// `rt_tgt[t, e] = bal_{t,e} + 1[e in top3(t)] * w_k * (1 - sigm(s_{t,e})) *
/// (r_k - r_bar)`. Launch: `rows` blocks of 128 threads.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_em_router_tgt(
    r_out: &[u16],
    r_rows: &[u32],
    r_exp: &[u32],
    r_rwt: &[u16],
    r_scores: &[f32],
    r_load: &[u32],
    delta: &[f32],
    rt_tgt: &mut DisjointSlice<f32>,
    arg: GemmArg,
) {
    static mut PART: SharedArray<f32, 12> = SharedArray::UNINIT;
    static mut EXPS: SharedArray<u32, 3> = SharedArray::UNINIT;
    static mut WTS: SharedArray<f32, 3> = SharedArray::UNINIT;
    static mut ROWS: SharedArray<u32, 3> = SharedArray::UNINIT;
    static mut SCALE: SharedArray<f32, 1> = SharedArray::UNINIT;

    let t = thread::blockIdx_x();
    if t >= arg.rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
    let exps = unsafe { SharedArray::as_raw_mut_ptr(&raw mut EXPS) };
    let wts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WTS) };
    let rows = unsafe { SharedArray::as_raw_mut_ptr(&raw mut ROWS) };
    let scale_p = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCALE) };
    if tid < 3 {
        let a = (t * 3 + tid) as usize;
        unsafe {
            exps.add(tid as usize).write(*r_exp.get_unchecked(a));
            wts.add(tid as usize).write(half(*r_rwt.get_unchecked(a)));
            rows.add(tid as usize).write(*r_rows.get_unchecked(a));
        }
    }
    thread::sync_threads();
    unsafe { accum_routed_dots(r_out, delta, rows, part, t, tid) };
    thread::sync_threads();
    if tid == 0 {
        unsafe { stage_em_scale(part, wts, scale_p) };
    }
    thread::sync_threads();
    let row_out = (t as usize) * 64;
    if tid < 64 {
        unsafe {
            write_load_bal(
                r_load,
                r_scores,
                rt_tgt,
                scale_p.read(),
                row_out,
                arg,
                tid as usize,
            )
        };
    }
    thread::sync_threads();
    if tid == 0 {
        unsafe { add_targets(part, exps, wts, r_scores, rt_tgt, row_out) };
    }
}
