use baux::semantics::abi::{self, ArmDecision, SelectHeader};
use baux::semantics::morbo::dominates;
use baux::semantics::optimizer::surrogate::pareto_dom;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::pick_host::{PickCtx, better_arm, make_arm};
use crate::THREADS;

#[derive(Clone, Copy)]
struct PickSh {
    sc: *mut f32,
    hi: *mut u32,
    lo: *mut u32,
    id: *mut u32,
    any: *mut u32,
}

#[derive(Clone, Copy)]
struct PickBuf {
    state: *mut u32,
    sel: *mut u32,
    dec: *mut ArmDecision,
}

#[inline(always)]
unsafe fn reduce_best(sh: PickSh, tid: usize, sc: f32, prio: u64, idx: u32) {
    sh.sc.add(tid).write(sc);
    sh.hi.add(tid).write((prio >> 32) as u32);
    sh.lo.add(tid).write(prio as u32);
    sh.id.add(tid).write(idx);
    thread::sync_threads();
    let mut stride = (THREADS as usize) / 2;
    while stride > 0 {
        if tid < stride {
            let sc_a = sh.sc.add(tid).read();
            let pr_a = (u64::from(sh.hi.add(tid).read()) << 32) | u64::from(sh.lo.add(tid).read());
            let id_a = sh.id.add(tid).read();
            let sc_b = sh.sc.add(tid + stride).read();
            let pr_b = (u64::from(sh.hi.add(tid + stride).read()) << 32)
                | u64::from(sh.lo.add(tid + stride).read());
            let id_b = sh.id.add(tid + stride).read();
            if better_arm(sc_b, pr_b, id_b, sc_a, pr_a, id_a) {
                sh.sc.add(tid).write(sc_b);
                sh.hi.add(tid).write((pr_b >> 32) as u32);
                sh.lo.add(tid).write(pr_b as u32);
                sh.id.add(tid).write(id_b);
            }
        }
        thread::sync_threads();
        stride /= 2;
    }
}

#[inline(always)]
unsafe fn gpu_dominated(
    cand: usize,
    ctx: PickCtx,
    means: &[f32],
    errors: &[f32],
    s_ptr: *const u32,
) -> bool {
    let mut other = 0usize;
    while other < ctx.cands {
        if other != cand && s_ptr.add(other).read() == 0 {
            let d = if ctx.nds_mode {
                dominates::<f32>(
                    &means[other * ctx.m_cnt..(other + 1) * ctx.m_cnt],
                    &means[cand * ctx.m_cnt..(cand + 1) * ctx.m_cnt],
                )
            } else {
                pareto_dom::<f32>(
                    means[other],
                    errors[ctx.cands + other],
                    means[cand],
                    errors[ctx.cands + cand],
                )
            };
            if d {
                return true;
            }
        }
        other += 1;
    }
    false
}

#[inline(always)]
unsafe fn mark_front(
    tid: usize,
    ctx: PickCtx,
    means: &[f32],
    errors: &[f32],
    s_ptr: *mut u32,
    any_sh: *mut u32,
) -> bool {
    if tid == 0 {
        any_sh.write(0);
    }
    thread::sync_threads();
    let mut cand = tid;
    let mut local_any = false;
    while cand < ctx.cands {
        if s_ptr.add(cand).read() != 0 {
            s_ptr.add(ctx.cands + cand).write(0);
        } else {
            let dom = gpu_dominated(cand, ctx, means, errors, s_ptr);
            s_ptr.add(ctx.cands + cand).write(u32::from(!dom));
            local_any |= !dom;
        }
        cand += THREADS as usize;
    }
    if local_any {
        any_sh.write(1);
    }
    thread::sync_threads();
    any_sh.read() != 0
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn drain_front(
    tid: usize,
    ctx: PickCtx,
    sh: PickSh,
    buf: PickBuf,
    scores: &[f32],
    means: &[f32],
    errors: &[f32],
    header: &SelectHeader,
    mut chosen: usize,
) -> usize {
    while chosen < ctx.arms {
        let mut best_prio = 0_u64;
        let mut best_idx = u32::MAX;
        let mut c = tid;
        while c < ctx.cands {
            if buf.state.add(ctx.cands + c).read() != 0 {
                let prio = ctx.acq_key.fold(c as u64).seed();
                if better_arm(0.0, prio, c as u32, 0.0, best_prio, best_idx) {
                    best_prio = prio;
                    best_idx = c as u32;
                }
            }
            c += THREADS as usize;
        }
        reduce_best(sh, tid, 0.0, best_prio, best_idx);
        let winner = sh.id.read();
        if winner == u32::MAX {
            break;
        }
        if tid == 0 {
            let sc = scores.get(winner as usize).copied().unwrap_or(0.0);
            buf.state.add(ctx.cands + winner as usize).write(0);
            buf.sel.add(chosen).write(winner);
            buf.dec.add(chosen).write(make_arm(
                winner,
                chosen as u32,
                sc,
                means,
                errors,
                ctx.mean_cols,
                header,
            ));
        }
        chosen += 1;
        thread::sync_threads();
    }
    chosen
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pick_pareto(
    tid: usize,
    ctx: PickCtx,
    sh: PickSh,
    buf: PickBuf,
    scores: &[f32],
    means: &[f32],
    errors: &[f32],
    header: &SelectHeader,
    mut chosen: usize,
) {
    while chosen < ctx.arms && mark_front(tid, ctx, means, errors, buf.state, sh.any) {
        let front_start = chosen;
        chosen = drain_front(tid, ctx, sh, buf, scores, means, errors, header, chosen);
        let mut slot = front_start + tid;
        while slot < chosen {
            let w = buf.sel.add(slot).read() as usize;
            buf.state.add(w).write(1);
            slot += THREADS as usize;
        }
        thread::sync_threads();
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pick_ranked(
    tid: usize,
    ctx: PickCtx,
    sh: PickSh,
    buf: PickBuf,
    scores: &[f32],
    means: &[f32],
    errors: &[f32],
    header: &SelectHeader,
    mut chosen: usize,
) {
    while chosen < ctx.arms {
        let mut best_sc = f32::NAN;
        let mut best_prio = 0_u64;
        let mut best_idx = u32::MAX;
        let score_off = if header.acquisition == abi::ACQ_THOMPSON {
            chosen * ctx.cands
        } else {
            0
        };
        let mut cand = tid;
        while cand < ctx.cands {
            if buf.state.add(cand).read() == 0 {
                let sc = if header.acquisition == abi::ACQ_RANDOM {
                    0.0
                } else {
                    scores.get(score_off + cand).copied().unwrap_or(f32::NAN)
                };
                let prio = ctx.acq_key.fold(cand as u64).seed();
                if better_arm(sc, prio, cand as u32, best_sc, best_prio, best_idx) {
                    best_sc = sc;
                    best_prio = prio;
                    best_idx = cand as u32;
                }
            }
            cand += THREADS as usize;
        }
        reduce_best(sh, tid, best_sc, best_prio, best_idx);
        let winner = sh.id.read();
        if winner == u32::MAX {
            break;
        }
        if tid == 0 {
            let win_sc = sh.sc.read();
            buf.state.add(winner as usize).write(1);
            buf.sel.add(chosen).write(winner);
            buf.dec.add(chosen).write(make_arm(
                winner,
                chosen as u32,
                win_sc,
                means,
                errors,
                ctx.mean_cols,
                header,
            ));
        }
        chosen += 1;
        thread::sync_threads();
    }
}

#[inline(always)]
pub(crate) fn run_poolpick(
    scores: &[f32],
    means: &[f32],
    errors: &[f32],
    state: &mut DisjointSlice<u32>,
    selected: &mut DisjointSlice<u32>,
    decisions: &mut DisjointSlice<ArmDecision>,
    header: SelectHeader,
) {
    static mut BEST_SC: SharedArray<f32, { THREADS as usize }> = SharedArray::UNINIT;
    static mut BEST_HI: SharedArray<u32, { THREADS as usize }> = SharedArray::UNINIT;
    static mut BEST_LO: SharedArray<u32, { THREADS as usize }> = SharedArray::UNINIT;
    static mut BEST_ID: SharedArray<u32, { THREADS as usize }> = SharedArray::UNINIT;
    static mut FRONT_ANY: SharedArray<u32, 1> = SharedArray::UNINIT;

    let cands = header.num_candidates as usize;
    let arms = (header.num_arms as usize).min(cands);
    if cands == 0 || arms == 0 {
        return;
    }
    let tid = thread::threadIdx_x() as usize;
    let sh = PickSh {
        sc: unsafe { SharedArray::as_raw_mut_ptr(&raw mut BEST_SC) },
        hi: unsafe { SharedArray::as_raw_mut_ptr(&raw mut BEST_HI) },
        lo: unsafe { SharedArray::as_raw_mut_ptr(&raw mut BEST_LO) },
        id: unsafe { SharedArray::as_raw_mut_ptr(&raw mut BEST_ID) },
        any: unsafe { SharedArray::as_raw_mut_ptr(&raw mut FRONT_ANY) },
    };
    let buf = PickBuf {
        state: state.as_mut_ptr(),
        sel: selected.as_mut_ptr(),
        dec: decisions.as_mut_ptr(),
    };
    let mut idx = tid;
    while idx < 2 * cands {
        unsafe { buf.state.add(idx).write(0) };
        idx += THREADS as usize;
    }
    thread::sync_threads();

    let ctx = PickCtx::from_header(&header, arms);
    let mut chosen = 0usize;
    if header.forced_candidate != abi::NO_FORCED && (header.forced_candidate as usize) < cands {
        if tid == 0 {
            let w = header.forced_candidate;
            let sc = scores.get(w as usize).copied().unwrap_or(0.0);
            unsafe {
                buf.state.add(w as usize).write(1);
                buf.sel.write(w);
                buf.dec
                    .write(make_arm(w, 0, sc, means, errors, ctx.mean_cols, &header));
            }
        }
        chosen = 1;
        thread::sync_threads();
    }

    unsafe {
        if header.acquisition == abi::ACQ_PARETO {
            pick_pareto(tid, ctx, sh, buf, scores, means, errors, &header, chosen);
        } else {
            pick_ranked(tid, ctx, sh, buf, scores, means, errors, &header, chosen);
        }
    }
}
