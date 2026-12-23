//! Graph-level fusion driver over linearized [`PlanStep`] sequences with
//! prefix-boundary preservation and candidate family enumeration.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::super::egraph::opt_kernel;
use super::super::uop::{KernelSpec, Pattern};
use super::bind::{self, SlotPair};
use super::expr::{dims_match, merge_env, resolve_dim};
use super::{fan, flip, motion, rules};
use crate::plan::{Ownership, PlanOp, PlanStep, ValDesc, ValId};

fn find_mid(
    s1: &PlanStep,
    s2: &PlanStep,
    values: &[ValDesc],
    read_cnt: &[u32],
    write_cnt: &[u32],
) -> Option<ValId> {
    // Disjoint write roots across producer and consumer (no WAW or chained
    // Linear).
    for &w1 in &s1.writes {
        if s2.writes.iter().any(|&w2| bind::same_root(values, w1, w2)) {
            return None;
        }
    }
    // Exactly one connecting Scratch intermediate, dead after s2.
    let mut raw_hits: Vec<ValId> = Vec::new();
    for &w1 in &s1.writes {
        if s2.reads.iter().any(|&r2| bind::same_root(values, w1, r2)) && !raw_hits.contains(&w1) {
            raw_hits.push(w1);
        }
    }
    if raw_hits.len() != 1 {
        return None;
    }
    let v_mid = raw_hits[0];
    let desc = values.get(v_mid.0 as usize)?;
    if !matches!(desc.ownership, Ownership::Scratch)
        || write_cnt[v_mid.0 as usize] != 1
        || read_cnt[v_mid.0 as usize] != 1
        || s1.reads.contains(&v_mid)
        || s2.writes.contains(&v_mid)
    {
        return None;
    }
    // No cross-step WAR on a Linear value whose source is read by s1.
    for &r1 in &s1.reads {
        if s2.writes.iter().any(|&w2| {
            matches!(values[w2.0 as usize].ownership, Ownership::Linear(_))
                && bind::val_key(values, r1) == bind::val_key(values, w2)
                && !s2.reads.contains(&r1)
        }) {
            return None;
        }
    }
    Some(v_mid)
}

#[allow(clippy::too_many_arguments)]
fn match_fuse(
    k1: &KernelSpec,
    b1: &[SlotPair],
    d1: &[(&'static str, u32)],
    k2: &KernelSpec,
    b2: &[SlotPair],
    d2: &[(&'static str, u32)],
    sc2: &[f32],
    v_mid: ValId,
    values: &[ValDesc],
) -> Option<(KernelSpec, Vec<SlotPair>, bool, bool)> {
    let tmp = "fused_tmp";
    let ((fused_spec, pairs), use_m2, prefer_d2) = match (&k1.pattern, &k2.pattern) {
        (
            Pattern::Map {
                rows: r1, cols: c1, ..
            },
            Pattern::Map {
                rows: r2, cols: c2, ..
            },
        ) => {
            dims_match(*r1, *c1, &k1.dims, d1, *r2, *c2, &k2.dims, d2)?;
            (
                rules::map_fuse(k1, b1, k2, b2, v_mid, values, tmp)?,
                false,
                false,
            )
        }
        (
            Pattern::RowReduce {
                rows: r1, cols: c1, ..
            },
            Pattern::Map {
                rows: r2, cols: c2, ..
            },
        ) => {
            let (mr, nc) = dims_match(*r1, *c1, &k1.dims, d1, *r2, *c2, &k2.dims, d2)?;
            (
                rules::red_fuse(k1, b1, k2, b2, v_mid, mr, nc, values, tmp)?,
                false,
                false,
            )
        }
        (
            Pattern::Map {
                rows: r1, cols: c1, ..
            },
            Pattern::RowReduce {
                rows: r2, cols: c2, ..
            },
        ) => {
            dims_match(*r1, *c1, &k1.dims, d1, *r2, *c2, &k2.dims, d2)?;
            (
                rules::mapred_fuse(k1, b1, k2, b2, v_mid, values, tmp)?,
                true,
                false,
            )
        }
        (Pattern::Map { .. }, Pattern::AxisReduce { .. }) => (
            rules::mapax_fuse(k1, b1, d1, k2, b2, d2, v_mid, values, tmp)?,
            true,
            true,
        ),
        (Pattern::Map { .. }, Pattern::Gemm { .. }) => (
            flip::flip_fuse(k1, b1, d1, k2, b2, d2, v_mid, values, tmp)?,
            true,
            true,
        ),
        (
            Pattern::Gemm {
                m: m1,
                n: n1,
                batch: b1_dim,
                ..
            },
            Pattern::Map {
                rows: r2, cols: c2, ..
            },
        ) => {
            let rows = resolve_dim(*r2, &k2.dims, d2)?;
            let cols = resolve_dim(*c2, &k2.dims, d2)?;
            let batch = resolve_dim(*b1_dim, &k1.dims, d1)?;
            let m = resolve_dim(*m1, &k1.dims, d1)?;
            let n = resolve_dim(*n1, &k1.dims, d1)?;
            if batch.checked_mul(m)? != rows || n != cols {
                return None;
            }
            (
                rules::gemm_fuse(k1, b1, d1, k2, b2, d2, sc2, v_mid, values, tmp)?,
                false,
                false,
            )
        }
        _ => return None,
    };
    Some((opt_kernel(&fused_spec), pairs, use_m2, prefer_d2))
}

pub(super) fn try_pair<M: Clone + PartialEq>(
    s1: &PlanStep,
    s2: &PlanStep,
    v_mid: ValId,
    values: &[ValDesc],
    specs: &[(KernelSpec, M)],
) -> Option<(PlanStep, Option<(KernelSpec, M)>)> {
    if s1.lane != s2.lane {
        return None;
    }
    let (
        PlanOp::Kernel {
            spec_idx: si1,
            dims: d1,
            scalars: sc1,
            ..
        },
        PlanOp::Kernel {
            spec_idx: si2,
            dims: d2,
            scalars: sc2,
            ..
        },
    ) = (&s1.op, &s2.op)
    else {
        return None;
    };
    let (k1, m1) = specs.get(*si1)?;
    let (k2, m2) = specs.get(*si2)?;
    let b1 = bind::bind_vals(k1, s1, values)?;
    let b2 = bind::bind_vals(k2, s2, values)?;
    let (fused_spec, pairs, use_m2, prefer_d2) =
        match_fuse(k1, &b1, d1, k2, &b2, d2, sc2, v_mid, values)?;

    let meta = if use_m2 { m2.clone() } else { m1.clone() };
    let (spec_idx, push_spec) = if let Some(pos) = specs
        .iter()
        .position(|(s, m)| *m == meta && bind::same_spec(s, &fused_spec))
    {
        (pos, None)
    } else {
        let mut named = fused_spec;
        named.name = bind::pick_name(specs)?;
        (specs.len(), Some(named))
    };

    let mut fdims = if prefer_d2 {
        merge_env(d2, d1)
    } else {
        merge_env(d1, d2)
    };
    let mut fscalars = if matches!(
        (&k1.pattern, &k2.pattern),
        (Pattern::Map { .. }, Pattern::Gemm { .. })
    ) {
        sc2.clone()
    } else {
        sc1.iter().copied().chain(sc2.iter().copied()).collect()
    };
    let check_spec = push_spec.as_ref().unwrap_or_else(|| &specs[spec_idx].0);
    fdims.retain(|(k, _)| check_spec.dims.contains(k));
    fscalars.truncate(check_spec.scalars.len());
    let fstep = bind::build_step(
        check_spec, &pairs, values, spec_idx, fdims, fscalars, s1.lane, s1.barrier,
    )?;
    Some((fstep, push_spec.map(|sp| (sp, meta))))
}

fn try_fuse<M: Clone + PartialEq>(
    s1: &PlanStep,
    s2: &PlanStep,
    values: &[ValDesc],
    specs: &[(KernelSpec, M)],
    read_cnt: &[u32],
    write_cnt: &[u32],
) -> Option<(PlanStep, Option<(KernelSpec, M)>)> {
    let v_mid = find_mid(s1, s2, values, read_cnt, write_cnt)?;
    try_pair(s1, s2, v_mid, values, specs)
}

fn adj_fuse<M: Clone + PartialEq>(
    steps: &mut Vec<PlanStep>,
    values: &[ValDesc],
    specs: &mut Vec<(KernelSpec, M)>,
    splits: &mut [usize],
) -> usize {
    let mut fused = 0usize;
    let mut i = 0usize;
    let mut uses = motion::Uses::new(steps, values.len());
    while i + 1 < steps.len() {
        if splits.iter().any(|&sp| i + 1 == sp) {
            i += 1;
            continue;
        }
        if let Some((fstep, pushed)) = try_fuse(
            &steps[i],
            &steps[i + 1],
            values,
            specs,
            &uses.reads,
            &uses.writes,
        ) {
            if let Some(entry) = pushed {
                specs.push(entry);
            }
            uses.replace(&steps[i], &fstep);
            uses.remove(&steps[i + 1]);
            steps[i] = fstep;
            steps.remove(i + 1);
            for sp in splits.iter_mut() {
                if i + 1 < *sp {
                    *sp -= 1;
                }
            }
            fused += 1;
        } else {
            i += 1;
        }
    }
    fused
}

type FuseOut<M> = (Vec<PlanStep>, Vec<(KernelSpec, M)>, usize, Vec<usize>);
type FuseOne<M> = (Vec<PlanStep>, Vec<(KernelSpec, M)>, usize, usize);
type FuseBase<M> = (Vec<PlanStep>, Vec<(KernelSpec, M)>, usize);

fn fuse_core<M: Clone + PartialEq>(
    mut steps: Vec<PlanStep>,
    values: &[ValDesc],
    mut specs: Vec<(KernelSpec, M)>,
    mut splits: Vec<usize>,
) -> Result<FuseOut<M>, String> {
    let mut fused_count = 0usize;
    loop {
        let a = adj_fuse(&mut steps, values, &mut specs, &mut splits);
        let f = fan::fan_fuse(&mut steps, values, &mut specs, &mut splits, false);
        fused_count += a + f;
        if f == 0 {
            break;
        }
    }
    Ok((steps, specs, fused_count, splits))
}

/// Automatic graph-level kernel fusion over a linearized `PlanStep` sequence.
///
/// Fuses adjacent and multi-consumer same-lane `Map + Map`, `RowReduce + Map`,
/// `Map + RowReduce`, `Map + AxisReduce`, `Map(Transpose) + Gemm`, and
/// `Gemm + Map` steps connected by dead `Ownership::Scratch` intermediates,
/// eliminating global memory round trips and deduplicating structurally
/// identical fused specs.
pub fn fuse_plan<M: Clone + PartialEq>(
    steps: Vec<PlanStep>,
    values: &[ValDesc],
    specs: Vec<(KernelSpec, M)>,
) -> Result<FuseBase<M>, String> {
    let (steps, specs, count, _) = fuse_core(steps, values, specs, Vec::new())?;
    Ok((steps, specs, count))
}

/// Like [`fuse_plan`], while keeping `steps[..split]` and `steps[split..]`
/// separated so prefix execution (e.g. forward-only evaluation) stays exact.
///
/// Returns `(steps, specs, fused_pairs, new_split)`.
pub fn fuse_split<M: Clone + PartialEq>(
    steps: Vec<PlanStep>,
    values: &[ValDesc],
    specs: Vec<(KernelSpec, M)>,
    split: usize,
) -> Result<FuseOne<M>, String> {
    let (steps, specs, count, splits) = fuse_core(steps, values, specs, vec![split])?;
    Ok((steps, specs, count, splits[0]))
}

/// Like [`fuse_split`], preserving multiple prefix boundaries simultaneously
/// (e.g. forward evaluation and pre-optimizer backward accumulation).
#[allow(clippy::type_complexity)]
pub fn fuse_splits<M: Clone + PartialEq>(
    steps: Vec<PlanStep>,
    values: &[ValDesc],
    specs: Vec<(KernelSpec, M)>,
    splits: &[usize],
) -> Result<(Vec<PlanStep>, Vec<(KernelSpec, M)>, usize, Vec<usize>), String> {
    fuse_core(steps, values, specs, splits.to_vec())
}

/// Enumerate distinct fusion candidates by splitting at every prefix
/// boundary (symbolic-decoupling style: generate the candidate family,
/// selection happens downstream by cost). Deduped by resulting shape.
pub fn fuse_variants<M: Clone + PartialEq>(
    steps: &[PlanStep],
    values: &[ValDesc],
    specs: &[(KernelSpec, M)],
) -> Result<Vec<FuseOne<M>>, String> {
    let mut out: Vec<FuseOne<M>> = Vec::new();
    let mut seen: Vec<(usize, usize, usize, String)> = Vec::new();
    for split in 0..=steps.len() {
        let (st, sp, cnt, sps) = fuse_core(steps.to_vec(), values, specs.to_vec(), vec![split])?;
        let cand = (st, sp, cnt, sps[0]);
        let key = (
            cand.0.len(),
            cand.1.len(),
            cand.2,
            cand.1
                .iter()
                .map(|(s, _)| s.name)
                .collect::<Vec<_>>()
                .join(","),
        );
        if !seen.contains(&key) {
            seen.push(key);
            out.push(cand);
        }
    }
    Ok(out)
}
