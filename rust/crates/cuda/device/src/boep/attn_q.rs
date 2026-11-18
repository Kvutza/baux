//! Pass 1 of PISA-aligned causal EM attention (`boep_em_q`), accelerated with
//! `sm_80` Tensor Core MMA (`mma.m16n8k16` FP16 for `Q @ K^T`, `mma.m16n8k8`
//! TF32 for `dO @ V^T`, `W @ K`, and `WR @ K`, `0 B` spills).

use baux::semantics::abi::EmArg;
use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use crate::fbt_math::half;
use crate::ptx::{self, MmaTile};

const F16_LD: usize = 72; // 64 + 8 u16 = 144 B (16 B aligned for ldmatrix)
const TF_LD: usize = 68; // 64 + 4 u32 (0 bank conflicts)
const W_LD: usize = 36; // 32 + 4 u32

struct QTileSmem {
    q: *mut u16,
    q_base: u32,
    do_tf: *mut u32,
    k: *mut u16,
    k_base: u32,
    v_tf: *mut u32,
    s: *mut f32,
    r: *mut f32,
    w: *mut u32,
    wr: *mut u32,
    fac: *mut f32,
}

#[inline(always)]
unsafe fn scatter_query_blocks(
    sel_blks: *const u32,
    blk_cnt: &mut DisjointSlice<u32>,
    blk_qs: &mut DisjointSlice<u32>,
    arg: EmArg,
    t: u32,
    ltid: u32,
) {
    if arg.scatter_kv == 0 || ltid >= 8 {
        return;
    }
    let blk = sel_blks.add(ltid as usize).read();
    let abs_t = arg.row_start + t;
    let first_lb = arg.row_start >> 6;
    if blk == u32::MAX
        || blk < first_lb
        || blk >= first_lb + (arg.chunk_rows >> 6)
        || (blk << 6) > abs_t
    {
        return;
    }
    let mut p = 0u32;
    while p < ltid {
        if sel_blks.add(p as usize).read() == blk {
            return;
        }
        p += 1;
    }
    let lb = blk - first_lb;
    let slot = ptx::atomic_add_u32(blk_cnt.get_unchecked_mut(lb as usize) as *mut u32, 1);
    *blk_qs.get_unchecked_mut((lb as usize) * (arg.chunk_rows as usize) + (slot as usize)) = t;
}

#[inline(always)]
unsafe fn load_qdo(y_qkv: &[u16], delta_o: &[f32], sm: &QTileSmem, t: u32, ltid: u32) {
    let (q_row, o_row) = ((t as usize) * 640, (t as usize) * 512);
    let mut e = ltid as usize;
    while e < 512 {
        let (h, d) = (e >> 6, e & 63);
        sm.q.add(h * F16_LD + d)
            .write(*y_qkv.get_unchecked(q_row + e));
        sm.do_tf
            .add(h * TF_LD + d)
            .write(ptx::cvt_tf32(*delta_o.get_unchecked(o_row + e)));
        e += 256;
    }
}

#[inline(always)]
unsafe fn load_kv_tile(
    kv_buf: &[u16],
    sm: &QTileSmem,
    s_base: u32,
    tile_len: u32,
    arg: EmArg,
    ltid: u32,
) {
    let mut e = ltid;
    while e < 2048 {
        let (tk, d) = (e >> 6, (e & 63) as usize);
        let (k_dst, v_dst) = ((tk as usize) * F16_LD + d, (tk as usize) * TF_LD + d);
        if tk < tile_len {
            let base =
                ((s_base + tk) as usize) * (arg.kv_stride as usize) + (arg.kv_col_offset as usize);
            sm.k.add(k_dst).write(*kv_buf.get_unchecked(base + d));
            sm.v_tf
                .add(v_dst)
                .write(ptx::cvt_tf32(half(*kv_buf.get_unchecked(base + 64 + d))));
        } else {
            sm.k.add(k_dst).write(0);
            sm.v_tf.add(v_dst).write(0);
        }
        e += 256;
    }
}

#[inline(always)]
unsafe fn score_tile(sm: &QTileSmem, warp: u32, lane: u32) {
    let (group, t4) = ((lane >> 2) as usize, (lane & 3) as usize);
    if warp < 4 {
        let k_blk = (warp * 8) as usize;
        let (a_r, a_c) = ((lane & 7) as usize, ((lane >> 4) << 3) as usize);
        let (b_r, b_c) = (
            k_blk + (lane & 7) as usize,
            (((lane >> 3) & 1) << 3) as usize,
        );
        let (mut st, mut kk) = (MmaTile::zero(), 0usize);
        while kk < 64 {
            let a = ptx::ldmatrix_x4(sm.q_base + ((a_r * F16_LD + kk + a_c) * 2) as u32);
            let b = ptx::ldmatrix_x2(sm.k_base + ((b_r * F16_LD + kk + b_c) * 2) as u32);
            st = st.mma_f16(a, b);
            kk += 16;
        }
        let [d0, d1, _, _] = st.into_regs();
        let off = group * 32 + k_blk + (t4 << 1);
        sm.s.add(off).write(0.125 * d0);
        sm.s.add(off + 1).write(0.125 * d1);
    } else {
        let k_blk = ((warp - 4) * 8) as usize;
        let (mut rt, mut kk) = (MmaTile::zero(), 0usize);
        while kk < 64 {
            let k0 = kk + t4;
            let a0 = sm.do_tf.add(group * TF_LD + k0).read();
            let a2 = sm.do_tf.add(group * TF_LD + k0 + 4).read();
            let b0 = sm.v_tf.add((k_blk + group) * TF_LD + k0).read();
            let b1 = sm.v_tf.add((k_blk + group) * TF_LD + k0 + 4).read();
            rt = rt.mma_tf32([a0, a0, a2, a2], [b0, b1]);
            kk += 8;
        }
        let [r0, r1, _, _] = rt.into_regs();
        let off = group * 32 + k_blk + (t4 << 1);
        sm.r.add(off).write(r0);
        sm.r.add(off + 1).write(r1);
    }
}

#[inline(always)]
unsafe fn accum_kv(
    sm: &QTileSmem,
    wk: MmaTile,
    wrk: MmaTile,
    warp: u32,
    lane: u32,
) -> (MmaTile, MmaTile) {
    let (group, t4, d_blk) = (
        (lane >> 2) as usize,
        (lane & 3) as usize,
        (warp * 8) as usize,
    );
    let fac = sm.fac.add(group).read();
    let (mut wk_t, mut wrk_t) = (wk.epilogue(|v| v * fac), wrk.epilogue(|v| v * fac));
    let (col_d, mut kk) = (d_blk + group, 0usize);
    while kk < 32 {
        let k0 = kk + t4;
        let b0 = ptx::cvt_tf32(half(sm.k.add(k0 * F16_LD + col_d).read()));
        let b1 = ptx::cvt_tf32(half(sm.k.add((k0 + 4) * F16_LD + col_d).read()));
        let w0 = sm.w.add(group * W_LD + k0).read();
        let w2 = sm.w.add(group * W_LD + k0 + 4).read();
        wk_t = wk_t.mma_tf32([w0, w0, w2, w2], [b0, b1]);
        let r0 = sm.wr.add(group * W_LD + k0).read();
        let r2 = sm.wr.add(group * W_LD + k0 + 4).read();
        wrk_t = wrk_t.mma_tf32([r0, r0, r2, r2], [b0, b1]);
        kk += 8;
    }
    (wk_t, wrk_t)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn store_em_q(
    sm_out: *const f32,
    m_h: f32,
    sw_h: f32,
    swr_h: f32,
    phases: &[f32],
    tp_tgt: &mut DisjointSlice<f32>,
    q_stats: &mut DisjointSlice<f32>,
    arg: EmArg,
    t: u32,
    h: u32,
    lane: u32,
    ltid: u32,
) {
    let sw = sw_h.max(1.0e-12);
    let inv_z = 1.0 / sw;
    let r_bar = swr_h * inv_z;
    let base_out = (h as usize) * 64 + lane as usize;
    let (wk0, wk1) = (
        sm_out.add(base_out).read(),
        sm_out.add(base_out + 32).read(),
    );
    let (wrk0, wrk1) = (
        sm_out.add(512 + base_out).read(),
        sm_out.add(544 + base_out).read(),
    );
    let dqr0 = 0.125 * (wrk0 - r_bar * wk0) * inv_z;
    let dqr1 = 0.125 * (wrk1 - r_bar * wk1) * inv_z;
    let ph_off = (((arg.row_start + t) as usize) * 32 + lane as usize) * 2;
    let (ph_cos, ph_sin) = (
        *phases.get_unchecked(ph_off),
        *phases.get_unchecked(ph_off + 1),
    );
    let q_row = (t as usize) * 640;
    *tp_tgt.get_unchecked_mut(q_row + base_out) = dqr1.mul_add(ph_sin, dqr0 * ph_cos);
    *tp_tgt.get_unchecked_mut(q_row + base_out + 32) = (-dqr0).mul_add(ph_sin, dqr1 * ph_cos);
    if arg.scatter_kv != 0 && lane == 0 {
        let st_off = ((t as usize) * 8 + h as usize) * 2;
        *q_stats.get_unchecked_mut(st_off) = m_h + sw.ln();
        *q_stats.get_unchecked_mut(st_off + 1) = r_bar;
    }
    if arg.scatter_kv == 0 && ltid < 128 {
        *tp_tgt.get_unchecked_mut(q_row + 512 + ltid as usize) = 0.0;
    }
}

#[inline(always)]
unsafe fn em_qstep(
    sm: &QTileSmem,
    tile_len: u32,
    state: &mut (f32, f32, f32),
    warp: u32,
    lane: u32,
) {
    let (h_idx, k_idx) = (warp as usize, lane as usize);
    let my_s = if lane < tile_len {
        sm.s.add(h_idx * 32 + k_idx).read()
    } else {
        -1.0e30
    };
    let my_r = if lane < tile_len {
        sm.r.add(h_idx * 32 + k_idx).read()
    } else {
        0.0
    };
    let new_m = state.0.max(warp::reduce_max_f32(my_s));
    let fac = if state.1 > 0.0 {
        ptx::exp_approx(state.0 - new_m)
    } else {
        0.0
    };
    let my_w = if lane < tile_len {
        ptx::exp_approx(my_s - new_m)
    } else {
        0.0
    };
    let my_wr = my_w * my_r;
    state.0 = new_m;
    state.1 = state.1.mul_add(fac, warp::reduce_sum_f32(my_w));
    state.2 = state.2.mul_add(fac, warp::reduce_sum_f32(my_wr));
    sm.w.add(h_idx * W_LD + k_idx).write(ptx::cvt_tf32(my_w));
    sm.wr.add(h_idx * W_LD + k_idx).write(ptx::cvt_tf32(my_wr));
    if lane == 0 {
        sm.fac.add(h_idx).write(fac);
    }
}

#[inline(always)]
unsafe fn em_qloop(
    kv_buf: &[u16],
    sel_blks: *const u32,
    sm: &QTileSmem,
    arg: EmArg,
    t: u32,
    ltid: u32,
) -> (f32, f32, f32, MmaTile, MmaTile) {
    let (warp, lane) = (ltid >> 5, ltid & 31);
    let mut state = (-1.0e30f32, 0.0f32, 0.0f32);
    let (mut wk_t, mut wrk_t) = (MmaTile::zero(), MmaTile::zero());
    let (abs_t, mut b) = (arg.row_start + t, 0usize);
    while b < 8 {
        let blk = sel_blks.add(b).read();
        if blk != u32::MAX && blk * 64 <= abs_t {
            let (tok_end, mut s_base) = ((blk * 64 + 64).min(abs_t + 1), blk * 64);
            while s_base < tok_end {
                let tile_len = (tok_end - s_base).min(32);
                load_kv_tile(kv_buf, sm, s_base, tile_len, arg, ltid);
                thread::sync_threads();
                score_tile(sm, warp, lane);
                thread::sync_threads();
                em_qstep(sm, tile_len, &mut state, warp, lane);
                thread::sync_threads();
                (wk_t, wrk_t) = accum_kv(sm, wk_t, wrk_t, warp, lane);
                thread::sync_threads();
                s_base += 32;
            }
        }
        b += 1;
    }
    (state.0, state.1, state.2, wk_t, wrk_t)
}

#[inline(always)]
unsafe fn flush_qsmem(sm_out: *mut f32, wk_t: MmaTile, wrk_t: MmaTile, warp: u32, lane: u32) {
    let ([k0, k1, _, _], [r0, r1, _, _]) = (wk_t.into_regs(), wrk_t.into_regs());
    let off = ((lane >> 2) as usize) * 64 + (warp as usize) * 8 + (((lane & 3) << 1) as usize);
    sm_out.add(off).write(k0);
    sm_out.add(off + 1).write(k1);
    sm_out.add(512 + off).write(r0);
    sm_out.add(513 + off).write(r1);
}

/// Pass 1 of PISA-aligned causal EM attention.
/// Launch: `chunk_rows` blocks of 256 threads (8 warps).
#[inline(always)]
pub(crate) fn run_em_q(
    y_qkv: &[u16],
    kv_buf: &[u16],
    blocks: &[u32],
    delta_o: &[f32],
    phases: &[f32],
    tp_tgt: &mut DisjointSlice<f32>,
    q_stats: &mut DisjointSlice<f32>,
    blk_cnt: &mut DisjointSlice<u32>,
    blk_qs: &mut DisjointSlice<u32>,
    arg: EmArg,
) {
    static mut SEL_BLKS: SharedArray<u32, 8> = SharedArray::UNINIT;
    static mut SM_Q: SharedArray<u16, 576, 16> = SharedArray::UNINIT;
    static mut SM_DO: SharedArray<u32, 544, 16> = SharedArray::UNINIT;
    static mut SM_K: SharedArray<u16, 2304, 16> = SharedArray::UNINIT;
    static mut SM_V: SharedArray<u32, 2176, 16> = SharedArray::UNINIT;
    static mut SM_S: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut SM_R: SharedArray<f32, 256> = SharedArray::UNINIT;
    static mut SM_W: SharedArray<u32, 288> = SharedArray::UNINIT;
    static mut SM_WR: SharedArray<u32, 288> = SharedArray::UNINIT;
    static mut SM_FAC: SharedArray<f32, 8> = SharedArray::UNINIT;

    let t = thread::blockIdx_x();
    if t >= arg.chunk_rows {
        return;
    }
    let ltid = thread::threadIdx_x();
    let sel_blks = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SEL_BLKS) };
    let (q_ptr, k_ptr) = unsafe {
        (
            SharedArray::as_raw_mut_ptr(&raw mut SM_Q),
            SharedArray::as_raw_mut_ptr(&raw mut SM_K),
        )
    };
    let sm = QTileSmem {
        q: q_ptr,
        q_base: unsafe { ptx::shared_addr(q_ptr as *const u8) },
        do_tf: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_DO) },
        k: k_ptr,
        k_base: unsafe { ptx::shared_addr(k_ptr as *const u8) },
        v_tf: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_V) },
        s: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_S) },
        r: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_R) },
        w: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_W) },
        wr: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_WR) },
        fac: unsafe { SharedArray::as_raw_mut_ptr(&raw mut SM_FAC) },
    };
    if ltid < 8 {
        unsafe {
            sel_blks
                .add(ltid as usize)
                .write(*blocks.get_unchecked((t as usize) * 8 + ltid as usize))
        };
    }
    unsafe { load_qdo(y_qkv, delta_o, &sm, t, ltid) };
    thread::sync_threads();
    unsafe { scatter_query_blocks(sel_blks, blk_cnt, blk_qs, arg, t, ltid) };

    let (m_h, sw_h, swr_h, wk_t, wrk_t) = unsafe { em_qloop(kv_buf, sel_blks, &sm, arg, t, ltid) };
    let sm_out = sm.v_tf as *mut f32;
    unsafe { flush_qsmem(sm_out, wk_t, wrk_t, ltid >> 5, ltid & 31) };
    thread::sync_threads();
    unsafe {
        store_em_q(
            sm_out,
            m_h,
            sw_h,
            swr_h,
            phases,
            tp_tgt,
            q_stats,
            arg,
            t,
            ltid >> 5,
            ltid & 31,
            ltid,
        )
    };
}
