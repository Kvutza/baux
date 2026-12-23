//! Memory-aware SSA wave scheduler for independent optimizer chains.
//!
//! Partitions the post-backward `PlanOp::Kernel` suffix into connected
//! dependency components (RAW/WAW/WAR on scratch values, linear consumptions,
//! and persistent roots), packs components into arena-budgeted wave groups,
//! and interleaves steps within each group by `(asap_level, spec_idx, orig)`.
//! Every wave level is recorded as `(w_start, w_end)` so TLSF extends liveness
//! to wave boundaries, eliminating false intra-wave WAR aliasing and allowing
//! `CompiledPlan::minimize_barriers` to collapse per-matrix barriers into one
//! barrier per wave level.

use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::ArenaLane;

use super::builder::{Ownership, PlanOp, PlanStep, ValDesc};

struct DagInfo {
    lvl: Vec<u32>,
    parent: Vec<usize>,
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb] = ra;
        } else {
            parent[ra] = rb;
        }
    }
}

fn step_sig(step: &PlanStep) -> (usize, &[(&'static str, u32)], Vec<u32>) {
    match &step.op {
        PlanOp::Kernel {
            spec_idx,
            dims,
            scalars,
            ..
        } => (
            *spec_idx,
            dims.as_slice(),
            scalars.iter().map(|s| s.to_bits()).collect(),
        ),
        _ => (usize::MAX, &[], Vec::new()),
    }
}

fn add_edge(i: usize, j: usize, lvl: &mut [u32], parent: &mut [usize]) {
    if j < i {
        lvl[i] = lvl[i].max(lvl[j] + 1);
        uf_union(parent, j, i);
    }
}

fn touch_keys(
    step: &PlanStep,
    values: &[ValDesc],
    roots: &[Option<u32>],
    groups: &[Option<u32>],
) -> (Vec<usize>, Vec<usize>) {
    let mut rd = Vec::with_capacity(step.reads.len() * 3);
    let mut wr = Vec::with_capacity(step.writes.len() * 4);
    for &r in &step.reads {
        let idx = r.0 as usize;
        if idx < values.len() {
            rd.push(idx);
            if let Some(rt) = roots[idx] {
                rd.push(rt as usize);
            }
            if let Some(g) = groups[idx] {
                rd.push(g as usize);
            }
        }
    }
    for &w in &step.writes {
        let idx = w.0 as usize;
        if idx < values.len() {
            wr.push(idx);
            if let Some(rt) = roots[idx] {
                wr.push(rt as usize);
            }
            if let Some(g) = groups[idx] {
                wr.push(g as usize);
            }
            if let Ownership::Linear(src) = values[idx].ownership {
                let sidx = src.0 as usize;
                if sidx < values.len() {
                    wr.push(sidx);
                }
            }
        }
    }
    (rd, wr)
}

fn build_dag(
    tail: &[PlanStep],
    values: &[ValDesc],
    roots: &[Option<u32>],
    groups: &[Option<u32>],
) -> DagInfo {
    let m = tail.len();
    let n_vals = values.len();
    let mut lvl = vec![0u32; m];
    let mut parent: Vec<usize> = (0..m).collect();
    let mut last_w: Vec<Option<usize>> = vec![None; n_vals];
    let mut last_r: Vec<Vec<usize>> = vec![Vec::new(); n_vals];
    for (i, step) in tail.iter().enumerate() {
        let (rd, wr) = touch_keys(step, values, roots, groups);
        for &k in &rd {
            if let Some(j) = last_w[k] {
                add_edge(i, j, &mut lvl, &mut parent);
            }
        }
        for &k in &wr {
            if let Some(j) = last_w[k] {
                add_edge(i, j, &mut lvl, &mut parent);
            }
            for &j in &last_r[k] {
                add_edge(i, j, &mut lvl, &mut parent);
            }
        }
        for &k in &rd {
            last_r[k].push(i);
        }
        for &k in &wr {
            last_w[k] = Some(i);
            last_r[k].clear();
        }
    }
    DagInfo { lvl, parent }
}

fn comp_peak(indices: &[usize], tail: &[PlanStep], values: &[ValDesc]) -> u64 {
    let mut first = alloc::collections::BTreeMap::<u32, usize>::new();
    let mut last = alloc::collections::BTreeMap::<u32, usize>::new();
    for (pos, &si) in indices.iter().enumerate() {
        for &v in tail[si].writes.iter().chain(tail[si].reads.iter()) {
            let idx = v.0 as usize;
            if idx < values.len() && matches!(values[idx].ownership, Ownership::Scratch) {
                first.entry(v.0).or_insert(pos);
                last.insert(v.0, pos);
            }
        }
    }
    let mut delta = vec![0i64; indices.len() + 1];
    for (vid, f) in first {
        let l = last[&vid];
        let b = values[vid as usize].bytes as i64;
        delta[f] = delta[f].saturating_add(b);
        delta[l + 1] = delta[l + 1].saturating_sub(b);
    }
    let (mut cur, mut peak) = (0i64, 0u64);
    for d in delta {
        cur = cur.saturating_add(d);
        if cur > 0 {
            peak = peak.max(cur as u64);
        }
    }
    peak
}

fn pack_waves(mut comps: Vec<(u64, Vec<usize>)>, budget: u64) -> Vec<Vec<usize>> {
    comps.sort_by_key(|(pk, idxs)| (*pk, idxs.first().copied().unwrap_or(0)));
    let mut groups: Vec<(u64, Vec<usize>)> = Vec::new();
    for (pk, idxs) in comps {
        if let Some((used, grp)) = groups
            .iter_mut()
            .find(|(used, _)| used.saturating_add(pk) <= budget)
        {
            *used = used.saturating_add(pk);
            grp.extend(idxs);
        } else {
            groups.push((pk, idxs));
        }
    }
    groups.into_iter().map(|(_, g)| g).collect()
}

/// Reorders the `PlanOp::Kernel` suffix `steps[start..]` into memory-bounded
/// concurrent waves sorted by `(asap_level, spec_idx, orig_idx)`, returning
/// inclusive `(w_start, w_end)` wave bounds per step for TLSF span widening.
pub(super) fn wave_opt(
    steps: &mut [PlanStep],
    values: &[ValDesc],
    roots: &[Option<u32>],
    groups: &[Option<u32>],
    start: usize,
    budget: u64,
) -> Vec<(u32, u32)> {
    let n = steps.len();
    if start >= n || n - start < 4 {
        return Vec::new();
    }
    let tail = &steps[start..];
    if !tail
        .iter()
        .all(|s| matches!(s.op, PlanOp::Kernel { .. }) && s.lane == ArenaLane::Compute)
    {
        return Vec::new();
    }
    let mut dag = build_dag(tail, values, roots, groups);
    let m = tail.len();
    let mut by_root: alloc::collections::BTreeMap<usize, Vec<usize>> =
        alloc::collections::BTreeMap::new();
    for i in 0..m {
        let r = uf_find(&mut dag.parent, i);
        by_root.entry(r).or_default().push(i);
    }
    if by_root.len() < 2 {
        return Vec::new();
    }
    let comps: Vec<(u64, Vec<usize>)> = by_root
        .into_values()
        .map(|idxs| (comp_peak(&idxs, tail, values), idxs))
        .collect();
    let groups = pack_waves(comps, budget);

    let mut order: Vec<usize> = Vec::with_capacity(m);
    let mut step_wave: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, i)).collect();
    let mut cursor = start as u32;
    for mut grp in groups {
        grp.sort_by_key(|&i| (dag.lvl[i], step_sig(&tail[i]), i));
        let mut gi = 0usize;
        while gi < grp.len() {
            let lv = dag.lvl[grp[gi]];
            let mut gj = gi + 1;
            while gj < grp.len() && dag.lvl[grp[gj]] == lv {
                gj += 1;
            }
            let ws = cursor;
            let we = cursor + (gj - gi) as u32 - 1;
            for &si in &grp[gi..gj] {
                order.push(si);
                step_wave[cursor as usize] = (ws, we);
                cursor += 1;
            }
            gi = gj;
        }
    }
    let orig: Vec<PlanStep> = steps[start..].to_vec();
    for (dst_i, &src_i) in order.iter().enumerate() {
        let mut st = orig[src_i].clone();
        st.barrier = true;
        steps[start + dst_i] = st;
    }
    step_wave
}
