use core::cmp::Ordering;

use baux::semantics::abi::{self, ArmDecision, SelectHeader};
use baux::semantics::key::Key;
use baux::semantics::morbo::dominates;
use baux::semantics::optimizer::surrogate::{BetterScore, pareto_dom};

use super::mods::{MAX_METRICS, MOD_MORBO};

pub(super) const TAG_PARETO: u64 = 0x5041_5245_544f_524b;

#[derive(Clone, Copy)]
pub(super) struct PickCtx {
    pub(super) cands: usize,
    pub(super) arms: usize,
    pub(super) m_cnt: usize,
    pub(super) nds_mode: bool,
    pub(super) mean_cols: usize,
    pub(super) acq_key: Key,
}

impl PickCtx {
    #[inline(always)]
    pub(super) fn from_header(header: &SelectHeader, arms: usize) -> Self {
        let m_cnt = (header.num_metrics as usize).clamp(1, MAX_METRICS);
        let nds_mode =
            header.acquisition == abi::ACQ_PARETO && m_cnt > 1 && (header.mode & MOD_MORBO) == 0;
        let acq_key = if nds_mode {
            Key::new(header.acq_seed).fold(TAG_PARETO)
        } else {
            Key::new(header.acq_seed)
        };
        Self {
            cands: header.num_candidates as usize,
            arms,
            m_cnt,
            nds_mode,
            mean_cols: if nds_mode { m_cnt } else { 1 },
            acq_key,
        }
    }
}

#[inline(always)]
pub fn better_arm(sc_a: f32, prio_a: u64, idx_a: u32, sc_b: f32, prio_b: u64, idx_b: u32) -> bool {
    if idx_a == u32::MAX {
        return false;
    }
    if idx_b == u32::MAX {
        return true;
    }
    match BetterScore(sc_a).cmp(&BetterScore(sc_b)) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => match prio_a.cmp(&prio_b) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => idx_a < idx_b,
        },
    }
}

#[inline(always)]
pub(super) fn make_arm(
    winner: u32,
    arm: u32,
    score: f32,
    means: &[f32],
    errors: &[f32],
    mean_cols: usize,
    header: &SelectHeader,
) -> ArmDecision {
    let cands = header.num_candidates as usize;
    let w = winner as usize;
    let valid = u32::from(winner < header.num_candidates);
    let pred_mean = if valid != 0 && w * mean_cols < means.len() {
        means[w * mean_cols]
    } else {
        0.0
    };
    let pred_se = if valid != 0 && w < errors.len() {
        errors[w]
    } else {
        0.0
    };
    let pred_epi = if valid != 0 && cands + w < errors.len() {
        errors[cands + w]
    } else {
        0.0
    };
    let pred_ale = if valid != 0 && 2 * cands + w < errors.len() {
        errors[2 * cands + w]
    } else {
        0.0
    };
    let neighbors = if valid != 0 && 3 * cands + w < errors.len() {
        errors[3 * cands + w] as u32
    } else {
        header.neighbors
    };
    ArmDecision {
        root_seed: header.root_seed,
        seed: Key::new(header.acq_seed).fold(u64::from(winner)).seed(),
        index: if valid != 0 { winner } else { 0 },
        arm,
        valid,
        mode: header.mode & 0xff,
        radius: header.radius,
        score,
        pred_mean,
        pred_se,
        pred_epi,
        pred_ale,
        incumbent_mean: header.axis_base,
        incumbent_se: header.axis_weight,
        neighbors,
        incumbent_k: header.neighbors,
    }
}

fn is_dominated(cand: usize, ctx: PickCtx, means: &[f32], errors: &[f32], state: &[u32]) -> bool {
    for other in 0..ctx.cands {
        if other == cand || state[other] != 0 {
            continue;
        }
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
    false
}

fn mark_front(ctx: PickCtx, means: &[f32], errors: &[f32], state: &mut [u32]) -> bool {
    let mut any_front = false;
    for cand in 0..ctx.cands {
        if state[cand] != 0 {
            state[ctx.cands + cand] = 0;
            continue;
        }
        let dom = is_dominated(cand, ctx, means, errors, state);
        state[ctx.cands + cand] = u32::from(!dom);
        any_front |= !dom;
    }
    any_front
}

#[allow(clippy::too_many_arguments)]
fn drain_front(
    ctx: PickCtx,
    scores: &[f32],
    means: &[f32],
    errors: &[f32],
    state: &mut [u32],
    selected: &mut [u32],
    decisions: &mut [ArmDecision],
    header: &SelectHeader,
    mut chosen: usize,
) -> usize {
    while chosen < ctx.arms {
        let mut best_idx = u32::MAX;
        let mut best_prio = 0_u64;
        for cand in 0..ctx.cands {
            if state[ctx.cands + cand] == 0 {
                continue;
            }
            let prio = ctx.acq_key.fold(cand as u64).seed();
            if better_arm(0.0, prio, cand as u32, 0.0, best_prio, best_idx) {
                best_idx = cand as u32;
                best_prio = prio;
            }
        }
        if best_idx == u32::MAX {
            break;
        }
        state[ctx.cands + best_idx as usize] = 0;
        selected[chosen] = best_idx;
        let sc = scores.get(best_idx as usize).copied().unwrap_or(0.0);
        decisions[chosen] = make_arm(
            best_idx,
            chosen as u32,
            sc,
            means,
            errors,
            ctx.mean_cols,
            header,
        );
        chosen += 1;
    }
    chosen
}

#[allow(clippy::too_many_arguments)]
fn host_ranked(
    ctx: PickCtx,
    scores: &[f32],
    means: &[f32],
    errors: &[f32],
    state: &mut [u32],
    selected: &mut [u32],
    decisions: &mut [ArmDecision],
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
        for cand in 0..ctx.cands {
            if state[cand] != 0 {
                continue;
            }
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
        if best_idx == u32::MAX {
            break;
        }
        state[best_idx as usize] = 1;
        selected[chosen] = best_idx;
        decisions[chosen] = make_arm(
            best_idx,
            chosen as u32,
            best_sc,
            means,
            errors,
            ctx.mean_cols,
            header,
        );
        chosen += 1;
    }
}

pub fn pick_host(
    scores: &[f32],
    means: &[f32],
    errors: &[f32],
    state: &mut [u32],
    selected: &mut [u32],
    decisions: &mut [ArmDecision],
    header: &SelectHeader,
) {
    let cands = header.num_candidates as usize;
    let arms = (header.num_arms as usize)
        .min(cands)
        .min(selected.len())
        .min(decisions.len());
    if cands == 0 || arms == 0 || state.len() < 2 * cands {
        return;
    }
    state[..2 * cands].fill(0);
    let ctx = PickCtx::from_header(header, arms);

    let mut chosen = 0usize;
    if header.forced_candidate != abi::NO_FORCED && (header.forced_candidate as usize) < cands {
        let w = header.forced_candidate;
        state[w as usize] = 1;
        selected[0] = w;
        let sc = scores.get(w as usize).copied().unwrap_or(0.0);
        decisions[0] = make_arm(w, 0, sc, means, errors, ctx.mean_cols, header);
        chosen = 1;
    }

    if header.acquisition == abi::ACQ_PARETO {
        while chosen < arms && mark_front(ctx, means, errors, state) {
            let front_start = chosen;
            chosen = drain_front(
                ctx, scores, means, errors, state, selected, decisions, header, chosen,
            );
            for &w in &selected[front_start..chosen] {
                state[w as usize] = 1;
            }
        }
        return;
    }

    host_ranked(
        ctx, scores, means, errors, state, selected, decisions, header, chosen,
    );
}
