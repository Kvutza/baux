use super::builder::{Ownership, PlanOp, PlanStep, StepKey, ValDesc, ValId};
use super::dag::{Liveness, scratch_buffer};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::{ArenaLane, ArenaSlot, SpecBits, anchor_size};
use semantics::hazard::{Access as HazardAccess, flush as hazard_flush};

fn check_read(
    rid: ValId,
    s: u32,
    values: &[ValDesc],
    groups: &[(ValId, Vec<ValId>)],
    lv: &mut Liveness,
) -> Result<(), String> {
    let r = rid.0 as usize;
    if r >= values.len() {
        return Err(format!("step {s}: read value v{} does not exist", rid.0));
    }
    if let Some(c) = lv.consumed_at[r] {
        return Err(format!(
            "step {s}: reads consumed linear value v{} (consumed at step {c})",
            rid.0
        ));
    }
    match values[r].ownership {
        Ownership::Scratch => {
            if lv.written_at[r].is_none()
                && let Some((_, members)) = groups.iter().find(|(g, _)| *g == rid)
                && members
                    .iter()
                    .all(|m| lv.written_at[m.0 as usize].is_some())
            {
                lv.written_at[r] = Some(s);
            }
            if lv.written_at[r].is_none() {
                return Err(format!(
                    "step {s}: reads unwritten scratch value v{}",
                    rid.0
                ));
            }
            lv.first_use[r] = Some(lv.first_use[r].map_or(s, |f| f.min(s)));
            lv.last_use[r] = Some(lv.last_use[r].map_or(s, |l| l.max(s)));
        }
        Ownership::Linear(_) if lv.written_at[r].is_none() => {
            return Err(format!("step {s}: reads unwritten linear value v{}", rid.0));
        }
        Ownership::Linear(_) | Ownership::Persistent => {}
    }
    Ok(())
}

fn check_linear(
    wid: ValId,
    src: ValId,
    s: u32,
    multi_trip: bool,
    step: &PlanStep,
    values: &[ValDesc],
    lv: &mut Liveness,
) -> Result<(), String> {
    if multi_trip {
        return Err(format!(
            "step {s}: linear write v{} is disallowed inside multi-trip Repeat",
            wid.0
        ));
    }
    let w = wid.0 as usize;
    let src_idx = src.0 as usize;
    if lv.written_at[w].is_some() {
        return Err(format!(
            "step {s}: linear value v{} written more than once",
            wid.0
        ));
    }
    if matches!(values[src_idx].ownership, Ownership::Linear(_)) && lv.written_at[src_idx].is_none()
    {
        return Err(format!(
            "step {s}: linear value v{} consumes unwritten linear source v{}",
            wid.0, src.0
        ));
    }
    if step.writes.contains(&src) {
        return Err(format!(
            "step {s}: writes both linear source v{} and successor v{}",
            src.0, wid.0
        ));
    }
    if let Some(prev) = lv.consumed_at[src_idx] {
        return Err(format!(
            "step {s}: linear source v{} already consumed at step {prev}",
            src.0
        ));
    }
    lv.written_at[w] = Some(s);
    lv.consumed_at[src_idx] = Some(s);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_write(
    wi: usize,
    wid: ValId,
    s: u32,
    multi_trip: bool,
    step: &PlanStep,
    values: &[ValDesc],
    groups: &[(ValId, Vec<ValId>)],
    lv: &mut Liveness,
) -> Result<(), String> {
    let w = wid.0 as usize;
    if w >= values.len() {
        return Err(format!("step {s}: write value v{} does not exist", wid.0));
    }
    if step.writes[..wi].contains(&wid) {
        return Err(format!("step {s}: duplicate write to value v{}", wid.0));
    }
    if let Some(c) = lv.consumed_at[w] {
        return Err(format!(
            "step {s}: writes consumed value v{} (consumed at step {c})",
            wid.0
        ));
    }
    match values[w].ownership {
        Ownership::Scratch => {
            if lv.written_at[w].is_none() {
                lv.written_at[w] = Some(s);
            }
            lv.first_use[w] = Some(lv.first_use[w].map_or(s, |f| f.min(s)));
            lv.last_use[w] = Some(lv.last_use[w].map_or(s, |l| l.max(s)));
            if let Some((_, members)) = groups.iter().find(|(g, _)| *g == wid) {
                for m in members {
                    let mi = m.0 as usize;
                    if lv.written_at[mi].is_none() {
                        lv.written_at[mi] = Some(s);
                    }
                }
            }
            Ok(())
        }
        Ownership::Linear(src) => check_linear(wid, src, s, multi_trip, step, values, lv),
        Ownership::Persistent => Ok(()),
    }
}

pub(super) fn check_liveness(
    step: &PlanStep,
    s: u32,
    multi_trip: bool,
    values: &[ValDesc],
    groups: &[(ValId, Vec<ValId>)],
    lv: &mut Liveness,
) -> Result<(), String> {
    for rid in step_reads(step) {
        check_read(rid, s, values, groups, lv)?;
    }
    for (wi, &wid) in step.writes.iter().enumerate() {
        check_write(wi, wid, s, multi_trip, step, values, groups, lv)?;
    }
    if let PlanOp::Repeat { name, trips, body } = &step.op {
        if *trips == 0 {
            return Err(format!("step {s}: Repeat '{name}' must have trips >= 1"));
        }
        let inner_multi = multi_trip || *trips > 1;
        for inner in body {
            check_liveness(inner, s, inner_multi, values, groups, lv)?;
        }
    }
    Ok(())
}

/// Resolve each value's persistent root ID (`None` for scratch), reject any
/// duplicate linear successor of the same source, and sum persistent bytes.
pub(super) fn resolve_roots(values: &[ValDesc]) -> Result<(Vec<Option<u32>>, u64), String> {
    let n = values.len();
    let mut roots: Vec<Option<u32>> = vec![None; n];
    let mut linear_child: Vec<Option<u32>> = vec![None; n];
    let mut persistent_bytes = 0u64;

    for (i, desc) in values.iter().enumerate() {
        if desc.id.0 as usize != i {
            return Err(format!(
                "value descriptor {} has mismatched id v{}",
                i, desc.id.0
            ));
        }
        match desc.ownership {
            Ownership::Persistent => {
                roots[i] = Some(desc.id.0);
                persistent_bytes = persistent_bytes
                    .checked_add(desc.bytes)
                    .ok_or_else(|| String::from("persistent byte total overflow"))?;
            }
            Ownership::Linear(src) => {
                let s = src.0 as usize;
                if s >= i {
                    return Err(format!(
                        "linear value v{} references invalid or forward source v{}",
                        desc.id.0, src.0
                    ));
                }
                let Some(root) = roots[s] else {
                    return Err(format!(
                        "linear value v{} cannot alias scratch source v{}",
                        desc.id.0, src.0
                    ));
                };
                if let Some(prev) = linear_child[s] {
                    return Err(format!(
                        "linear source v{} consumed more than once (v{prev} and v{})",
                        src.0, desc.id.0
                    ));
                }
                linear_child[s] = Some(desc.id.0);
                roots[i] = Some(root);
            }
            Ownership::Scratch => {
                roots[i] = None;
            }
        }
    }

    Ok((roots, persistent_bytes))
}

/// Collect all values read by `step`, including the indirect grid buffer of
/// [`PlanOp::Indirect`].
fn step_reads(step: &PlanStep) -> Vec<ValId> {
    let mut reads = step.reads.clone();
    if let PlanOp::Indirect { grid_val, .. } = step.op
        && !reads.contains(&grid_val)
    {
        reads.push(grid_val);
    }
    reads
}

fn step_accesses(
    step: &PlanStep,
    values: &[ValDesc],
    roots: &[Option<u32>],
    slot_map: &[Option<ArenaSlot>],
    out: &mut Vec<HazardAccess>,
) {
    for rid in step_reads(step) {
        let idx = rid.0 as usize;
        if let Some(root) = roots[idx] {
            out.push(HazardAccess {
                buffer: u64::from(root),
                start: 0,
                end: values[idx].bytes,
                write: false,
            });
        } else if let Some(slot) = slot_map[idx] {
            out.push(HazardAccess {
                buffer: scratch_buffer(slot.lane),
                start: slot.offset,
                end: slot.offset.saturating_add(slot.bytes),
                write: false,
            });
        }
    }
    for &wid in &step.writes {
        let idx = wid.0 as usize;
        if let Some(root) = roots[idx] {
            out.push(HazardAccess {
                buffer: u64::from(root),
                start: 0,
                end: values[idx].bytes,
                write: true,
            });
        } else if let Some(slot) = slot_map[idx] {
            out.push(HazardAccess {
                buffer: scratch_buffer(slot.lane),
                start: slot.offset,
                end: slot.offset.saturating_add(slot.bytes),
                write: true,
            });
        }
    }
    if let PlanOp::Repeat { body, .. } = &step.op {
        for inner in body {
            step_accesses(inner, values, roots, slot_map, out);
        }
    }
}

fn stamp_writes(step: &PlanStep, values: &mut [ValDesc], epoch: u32) {
    for &wid in &step.writes {
        values[wid.0 as usize].epoch = epoch;
    }
    if let PlanOp::Repeat { body, .. } = &step.op {
        for inner in body {
            stamp_writes(inner, values, epoch);
        }
    }
}

fn check_repeat(
    body: &[PlanStep],
    trips: u32,
    name: &str,
    outer_idx: usize,
    values: &[ValDesc],
    roots: &[Option<u32>],
    slot_map: &[Option<ArenaSlot>],
) -> Result<(), String> {
    let mut active: Vec<HazardAccess> = Vec::new();
    for (bi, step) in body.iter().enumerate() {
        if step.barrier {
            active.clear();
        }
        let mut pending = Vec::new();
        step_accesses(step, values, roots, slot_map, &mut pending);
        if hazard_flush(&active, &pending) {
            return Err(format!(
                "step {outer_idx}: intra-trip memory hazard in Repeat '{name}' at body step {bi} without barrier"
            ));
        }
        if let PlanOp::Repeat {
            name: nested,
            trips: ntrips,
            body: nbody,
        } = &step.op
        {
            check_repeat(nbody, *ntrips, nested, outer_idx, values, roots, slot_map)?;
        }
        active.extend_from_slice(&pending);
    }
    if trips > 1 && !body.is_empty() && !body[0].barrier {
        let mut tail = active;
        for (bi, step) in body.iter().enumerate() {
            if bi > 0 && step.barrier {
                break;
            }
            let mut pending = Vec::new();
            step_accesses(step, values, roots, slot_map, &mut pending);
            if hazard_flush(&tail, &pending) {
                return Err(format!(
                    "step {outer_idx}: cross-trip wrap-around hazard in Repeat '{name}' without barrier"
                ));
            }
            tail.extend_from_slice(&pending);
        }
    }
    Ok(())
}

fn is_sync(op: &PlanOp) -> bool {
    matches!(
        op,
        PlanOp::Collective { .. } | PlanOp::Indirect { .. } | PlanOp::Repeat { .. }
    )
}

pub(super) fn minimize_seq(
    steps: &mut [PlanStep],
    wrap_trips: u32,
    values: &[ValDesc],
    roots: &[Option<u32>],
    slot_map: &[Option<ArenaSlot>],
) -> usize {
    let mut removed = 0usize;
    for step in steps.iter_mut() {
        if let PlanOp::Repeat { trips, body, .. } = &mut step.op {
            removed += minimize_seq(body, *trips, values, roots, slot_map);
        }
    }

    let mut active: Vec<HazardAccess> = Vec::new();
    let mut epoch_lane: Option<ArenaLane> = None;

    for (idx, step) in steps.iter_mut().enumerate() {
        let mut pending = Vec::new();
        step_accesses(step, values, roots, slot_map, &mut pending);
        let special = is_sync(&step.op);
        let cross_lane = epoch_lane.is_some_and(|l| l != step.lane);
        let hazard = hazard_flush(&active, &pending);

        let defer_head = idx == 0 && wrap_trips > 1;
        if step.barrier && !defer_head && !special && !cross_lane && !hazard {
            step.barrier = false;
            removed += 1;
        }

        if step.barrier {
            active.clear();
            epoch_lane = Some(step.lane);
        } else if epoch_lane.is_none() {
            epoch_lane = Some(step.lane);
        }
        active.extend_from_slice(&pending);
    }

    if wrap_trips > 1 && !steps.is_empty() && steps[0].barrier {
        let mut need_wrap = is_sync(&steps[0].op) || epoch_lane.is_some_and(|l| l != steps[0].lane);
        if !need_wrap {
            let mut tail = active;
            for (bi, step) in steps.iter().enumerate() {
                if bi > 0 && step.barrier {
                    break;
                }
                let mut pending = Vec::new();
                step_accesses(step, values, roots, slot_map, &mut pending);
                if hazard_flush(&tail, &pending) {
                    need_wrap = true;
                    break;
                }
                tail.extend_from_slice(&pending);
            }
        }
        if !need_wrap {
            steps[0].barrier = false;
            removed += 1;
        }
    }
    removed
}

/// Enforce intra-epoch RAW/WAR/WAW hazard freedom across persistent roots and
/// per-lane TLSF scratch slots using [`semantics::hazard::flush`].
pub(super) fn check_hazards(
    steps: &[PlanStep],
    values: &mut [ValDesc],
    roots: &[Option<u32>],
    slot_map: &[Option<ArenaSlot>],
) -> Result<(), String> {
    let mut active: Vec<HazardAccess> = Vec::new();
    let mut epoch = 0u32;

    for (step_idx, step) in steps.iter().enumerate() {
        if step.barrier {
            active.clear();
            epoch = epoch.saturating_add(1);
        }

        let mut pending: Vec<HazardAccess> = Vec::new();
        step_accesses(step, values, roots, slot_map, &mut pending);

        if hazard_flush(&active, &pending) {
            return Err(format!(
                "step {step_idx}: intra-epoch memory hazard in epoch {epoch} without barrier"
            ));
        }

        if let PlanOp::Repeat { name, trips, body } = &step.op {
            check_repeat(body, *trips, name, step_idx, values, roots, slot_map)?;
        }

        active.extend_from_slice(&pending);
        stamp_writes(step, values, epoch);
    }

    Ok(())
}

fn first_val(step: &PlanStep) -> Option<ValId> {
    step.writes
        .first()
        .copied()
        .or_else(|| step.reads.first().copied())
        .or_else(|| match &step.op {
            PlanOp::Indirect { grid_val, .. } => Some(*grid_val),
            PlanOp::Repeat { body, .. } => body.iter().find_map(first_val),
            _ => None,
        })
}

/// Compute the extent-free [`StepKey`] from a step's primary output (or first
/// input) [`ViewSpec`].
pub(super) fn step_key(step: &PlanStep, values: &[ValDesc]) -> StepKey {
    match first_val(step) {
        Some(vid) => {
            let view = &values[vid.0 as usize].view;
            StepKey {
                spec_bits: SpecBits::from_view(view, 4),
                anchor: anchor_size(view.numel().unwrap_or(0), 64, 1_048_576),
            }
        }
        None => StepKey {
            spec_bits: SpecBits::default(),
            anchor: anchor_size(0, 64, 1_048_576),
        },
    }
}
