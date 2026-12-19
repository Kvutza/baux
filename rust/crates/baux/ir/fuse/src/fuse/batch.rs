//! Wave-level horizontal batching of independent same-spec `PlanStep` runs
//! using contiguous scratch co-allocation (`PlanBuilder::pack_group`).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::vec::Vec;

use super::super::uop::{Access, DType, Dim, Expr, KernelSpec, OpHint, Pattern, Shape};
use super::{bind, expr};
use crate::plan::{Ownership, PlanBuilder, PlanOp, PlanStep, ValDesc, ValId};
use semantics::arena::{ARENA_ALIGN, ArenaLane, ViewSpec};

/// Maximum combined byte footprint of one horizontally packed scratch group
/// (`8 MiB`) so wave batching collapses under-occupying micro-launches without
/// inflating peak arena working sets beyond last-level cache.
const PACK_CAP: u64 = 8 * 1024 * 1024;
/// Skip horizontal batching when a single step already carries enough outer
/// parallelism (`>= 32` batches) to saturate the GPU on its own.
const BATCH_CAP: u32 = 16;
#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotMode {
    Pack,
    Shared,
}

struct BatchPlan {
    dim_name: &'static str,
    slots: Vec<SlotMode>,
}

fn dim_name(spec: &KernelSpec, d: Dim) -> Option<&'static str> {
    match d {
        Dim::Sym(s) if spec.dims.contains(&s) => Some(s),
        Dim::Var(i) => spec.dims.get(i as usize).copied(),
        _ => None,
    }
}

fn load_ok(
    buf_idx: usize,
    idx: &Expr,
    spec: &KernelSpec,
    scale_dim: Dim,
    slots: &[SlotMode],
) -> bool {
    let Some(&mode) = slots.get(buf_idx) else {
        return false;
    };
    let shape = spec.bufs[buf_idx].shape;
    match (mode, shape, idx) {
        (SlotMode::Pack, Shape::Vec(r), Expr::Row) => r.same_in(scale_dim, &spec.dims),
        (SlotMode::Shared, _, e) => !expr_blocks(e, spec, scale_dim, slots),
        _ => false,
    }
}

fn expr_blocks(e: &Expr, spec: &KernelSpec, scale_dim: Dim, slots: &[SlotMode]) -> bool {
    match e {
        Expr::Row | Expr::Idx | Expr::IsDiag => true,
        Expr::Load(bi, idx) => !load_ok(*bi, idx, spec, scale_dim, slots),
        Expr::Dim(d) => d.same_in(scale_dim, &spec.dims),
        Expr::Un(_, x) => expr_blocks(x, spec, scale_dim, slots),
        Expr::Bin(_, a, b) => {
            expr_blocks(a, spec, scale_dim, slots) || expr_blocks(b, spec, scale_dim, slots)
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            expr_blocks(a, spec, scale_dim, slots)
                || expr_blocks(b, spec, scale_dim, slots)
                || expr_blocks(c, spec, scale_dim, slots)
        }
        Expr::Let(_, r, b) => {
            expr_blocks(r, spec, scale_dim, slots) || expr_blocks(b, spec, scale_dim, slots)
        }
        _ => false,
    }
}

fn row_slots(spec: &KernelSpec, rows: Dim) -> Option<Vec<SlotMode>> {
    let mut out = Vec::with_capacity(spec.bufs.len());
    for b in &spec.bufs {
        if b.access == Access::ReadWrite {
            return None;
        }
        let mode = match b.shape {
            Shape::Mat(r, c) if r.same_in(rows, &spec.dims) && !c.same_in(rows, &spec.dims) => {
                SlotMode::Pack
            }
            Shape::Vec(r) if r.same_in(rows, &spec.dims) => SlotMode::Pack,
            Shape::Scalar | Shape::Vec(_) if b.access == Access::Read => SlotMode::Shared,
            _ => return None,
        };
        out.push(mode);
    }
    out.contains(&SlotMode::Pack).then_some(out)
}

fn batch_spec(spec: &KernelSpec, scalars: &[f32]) -> Option<BatchPlan> {
    if spec.bufs.iter().any(|b| b.access == Access::ReadWrite) {
        return None;
    }
    match &spec.pattern {
        Pattern::SmallSpd { batch, .. } => {
            let name = dim_name(spec, *batch)?;
            let mut slots = Vec::with_capacity(spec.bufs.len());
            for b in &spec.bufs {
                match b.shape {
                    Shape::BatchedMat(bd, _, _) if bd.same_in(*batch, &spec.dims) => {
                        slots.push(SlotMode::Pack);
                    }
                    _ => return None,
                }
            }
            Some(BatchPlan {
                dim_name: name,
                slots,
            })
        }
        Pattern::Gemm {
            batch,
            epilogue: None,
            ..
        } if spec.schedule.hint == OpHint::None => {
            let name = dim_name(spec, *batch)?;
            let mut slots = Vec::with_capacity(spec.bufs.len());
            for b in &spec.bufs {
                match b.shape {
                    Shape::BatchedMat(bd, _, _) if bd.same_in(*batch, &spec.dims) => {
                        slots.push(SlotMode::Pack);
                    }
                    Shape::Mat(..) if b.access == Access::Read => slots.push(SlotMode::Shared),
                    _ => return None,
                }
            }
            Some(BatchPlan {
                dim_name: name,
                slots,
            })
        }
        Pattern::RowReduce {
            rows,
            cols,
            map_in,
            post,
            ..
        } => {
            if rows.same_in(*cols, &spec.dims) {
                return None;
            }
            let name = dim_name(spec, *rows)?;
            let slots = row_slots(spec, *rows)?;
            if expr_blocks(&expr::drop_zdiag(map_in, scalars), spec, *rows, &slots)
                || post
                    .iter()
                    .any(|(_, e)| expr_blocks(&expr::drop_zdiag(e, scalars), spec, *rows, &slots))
            {
                return None;
            }
            Some(BatchPlan {
                dim_name: name,
                slots,
            })
        }
        Pattern::Map { rows, cols, stores } if spec.schedule.hint != OpHint::CastTrans => {
            if rows.same_in(*cols, &spec.dims) {
                return None;
            }
            let name = dim_name(spec, *rows)?;
            let slots = row_slots(spec, *rows)?;
            if stores
                .iter()
                .any(|(_, e)| expr_blocks(&expr::drop_zdiag(e, scalars), spec, *rows, &slots))
            {
                return None;
            }
            Some(BatchPlan {
                dim_name: name,
                slots,
            })
        }
        _ => None,
    }
}

fn same_call(a: &PlanStep, b: &PlanStep) -> bool {
    if a.lane != ArenaLane::Compute || b.lane != ArenaLane::Compute {
        return false;
    }
    match (&a.op, &b.op) {
        (
            PlanOp::Kernel {
                spec_idx: s1,
                dims: d1,
                scalars: sc1,
                ..
            },
            PlanOp::Kernel {
                spec_idx: s2,
                dims: d2,
                scalars: sc2,
                ..
            },
        ) => {
            s1 == s2
                && d1 == d2
                && sc1.len() == sc2.len()
                && sc1
                    .iter()
                    .zip(sc2.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
        }
        _ => false,
    }
}

fn indep_of(run: &[PlanStep], cand: &PlanStep, values: &[ValDesc]) -> bool {
    for prev in run {
        for &w in &prev.writes {
            if cand.reads.iter().any(|&r| bind::same_root(values, w, r))
                || cand.writes.iter().any(|&w2| bind::same_root(values, w, w2))
            {
                return false;
            }
        }
        for &w2 in &cand.writes {
            if prev.reads.iter().any(|&r| bind::same_root(values, w2, r)) {
                return false;
            }
        }
    }
    true
}

fn elem_align(shape: Shape, bytes: u64, dt: DType) -> bool {
    let eb = u64::from(dt.bytes());
    if bytes == 0 || !bytes.is_multiple_of(eb) {
        return false;
    }
    match shape {
        Shape::Mat(..) | Shape::BatchedMat(..) => bytes.is_multiple_of(ARENA_ALIGN),
        Shape::Vec(_) | Shape::Scalar => bytes.is_multiple_of(4),
    }
}

struct PackState {
    packed: BTreeMap<Vec<ValId>, ValId>,
    in_group: BTreeSet<ValId>,
}

impl PackState {
    fn new() -> Self {
        Self {
            packed: BTreeMap::new(),
            in_group: BTreeSet::new(),
        }
    }
}

fn try_batch(
    builder: &mut PlanBuilder,
    run: &[PlanStep],
    spec: &KernelSpec,
    bp: &BatchPlan,
    st: &mut PackState,
) -> Option<PlanStep> {
    let n = run.len();
    let values = builder.values();
    let mut bound: Vec<Vec<ValId>> = Vec::with_capacity(n);
    for step in run {
        let pairs = bind::bind_vals(spec, step, values)?;
        let mut vals = Vec::with_capacity(pairs.len());
        for p in pairs {
            vals.push(bind::slot_val(p));
        }
        bound.push(vals);
    }

    let PlanOp::Kernel {
        name,
        spec_idx,
        dims,
        scalars,
    } = &run[0].op
    else {
        return None;
    };
    let orig_scale = dims
        .iter()
        .find(|(dk, _)| *dk == bp.dim_name)
        .map(|(_, dv)| *dv)?;
    if matches!(
        spec.pattern,
        Pattern::SmallSpd { .. } | Pattern::Gemm { .. }
    ) && orig_scale > BATCH_CAP
    {
        return None;
    }

    let mut need_pack: BTreeMap<Vec<ValId>, (DType, u64)> = BTreeMap::new();
    let mut need_used: BTreeSet<ValId> = BTreeSet::new();
    let mut slot_members: Vec<Option<Vec<ValId>>> = Vec::with_capacity(spec.bufs.len());

    for (k, &mode) in bp.slots.iter().enumerate() {
        match mode {
            SlotMode::Shared => {
                let first = bound[0][k];
                if !bound.iter().all(|b| b[k] == first) {
                    return None;
                }
                slot_members.push(None);
            }
            SlotMode::Pack => {
                let members: Vec<ValId> = bound.iter().map(|b| b[k]).collect();
                let d0 = *values.get(members[0].0 as usize)?;
                if !matches!(d0.ownership, Ownership::Scratch)
                    || d0.lane != ArenaLane::Compute
                    || !elem_align(spec.bufs[k].shape, d0.bytes, d0.dtype)
                    || d0.bytes.saturating_mul(n as u64) > PACK_CAP
                {
                    return None;
                }
                for (mi, &m) in members.iter().enumerate() {
                    if members[..mi].contains(&m) {
                        return None;
                    }
                    let dm = *values.get(m.0 as usize)?;
                    if !matches!(dm.ownership, Ownership::Scratch)
                        || dm.lane != ArenaLane::Compute
                        || dm.bytes != d0.bytes
                        || dm.dtype != d0.dtype
                    {
                        return None;
                    }
                }
                if !st.packed.contains_key(&members) && !need_pack.contains_key(&members) {
                    if members
                        .iter()
                        .any(|m| st.in_group.contains(m) || need_used.contains(m))
                    {
                        return None;
                    }
                    for &m in &members {
                        need_used.insert(m);
                    }
                    need_pack.insert(members.clone(), (d0.dtype, d0.bytes));
                }
                slot_members.push(Some(members));
            }
        }
    }

    let mut views: Vec<(Vec<ValId>, DType, ViewSpec)> = Vec::with_capacity(need_pack.len());
    for (members, (dt, mbytes)) in need_pack {
        let eb = u64::from(dt.bytes());
        let elems_per = mbytes / eb;
        let view = ViewSpec::contiguous(&[n as u64, elems_per], eb)?;
        views.push((members, dt, view));
    }
    let mut created: Vec<(Vec<ValId>, ValId)> = Vec::with_capacity(views.len());
    for (members, dt, view) in views {
        let gval = builder.alloc_group(dt, view, members.clone()).ok()?;
        created.push((members, gval));
    }
    for (members, gval) in created {
        for &m in &members {
            st.in_group.insert(m);
        }
        st.packed.insert(members, gval);
    }

    let mut new_dims = dims.clone();
    let mut scaled = false;
    for (dk, dv) in &mut new_dims {
        if *dk == bp.dim_name {
            *dv = dv.checked_mul(n as u32)?;
            scaled = true;
            break;
        }
    }
    if !scaled {
        return None;
    }

    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for (k, bparam) in spec.bufs.iter().enumerate() {
        let vid = match &slot_members[k] {
            Some(members) => *st.packed.get(members)?,
            None => bound[0][k],
        };
        match bparam.access {
            Access::Read => reads.push(vid),
            Access::Write => writes.push(vid),
            Access::ReadWrite => return None,
        }
    }
    Some(PlanStep {
        op: PlanOp::Kernel {
            name,
            spec_idx: *spec_idx,
            dims: new_dims,
            scalars: scalars.clone(),
        },
        reads,
        writes,
        lane: ArenaLane::Compute,
        barrier: run.iter().any(|s| s.barrier),
    })
}

/// Horizontally batch contiguous independent same-spec runs in `steps[start..]`
/// by co-allocating per-step scratch operands contiguously via
/// [`PlanBuilder::pack_group`].
///
/// Returns the number of eliminated dispatches.
pub fn batch_waves<M>(
    builder: &mut PlanBuilder,
    steps: &mut Vec<PlanStep>,
    specs: &[(KernelSpec, M)],
    start: usize,
) -> usize {
    if start + 2 > steps.len() {
        return 0;
    }
    let mut st = PackState::new();
    let mut out = Vec::with_capacity(steps.len());
    out.extend_from_slice(&steps[..start]);
    let mut i = start;
    let mut saved = 0usize;
    while i < steps.len() {
        let PlanOp::Kernel {
            spec_idx, scalars, ..
        } = &steps[i].op
        else {
            out.push(steps[i].clone());
            i += 1;
            continue;
        };
        let Some((spec, _)) = specs.get(*spec_idx) else {
            out.push(steps[i].clone());
            i += 1;
            continue;
        };
        let Some(bp) = batch_spec(spec, scalars) else {
            out.push(steps[i].clone());
            i += 1;
            continue;
        };
        let mut j = i + 1;
        while j < steps.len()
            && same_call(&steps[i], &steps[j])
            && indep_of(&steps[i..j], &steps[j], builder.values())
        {
            j += 1;
        }
        let mut max_bytes = 0u64;
        if let Some(pairs) = bind::bind_vals(spec, &steps[i], builder.values()) {
            for (k, &mode) in bp.slots.iter().enumerate() {
                if mode == SlotMode::Pack {
                    let vid = bind::slot_val(pairs[k]);
                    if let Some(d) = builder.values().get(vid.0 as usize) {
                        max_bytes = max_bytes.max(d.bytes);
                    }
                }
            }
        }
        let chunk_lim = if max_bytes == 0 {
            j - i
        } else {
            usize::try_from((PACK_CAP / max_bytes).max(1)).unwrap_or(j - i)
        };
        let end = i + (j - i).min(chunk_lim);
        if end - i >= 2
            && let Some(merged) = try_batch(builder, &steps[i..end], spec, &bp, &mut st)
        {
            saved += (end - i) - 1;
            out.push(merged);
            i = end;
            continue;
        }
        out.push(steps[i].clone());
        i += 1;
    }
    *steps = out;
    saved
}
