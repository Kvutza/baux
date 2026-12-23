//! SSA value root tracing, kernel buffer slot binding, unique naming, and
//! [`PlanStep`] reconstruction for plan-level fusion.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{Access, BufParam, KernelSpec, ScalarParam, Shape};
use super::expr::merge_access;
use crate::plan::{Ownership, PlanOp, PlanStep, ValDesc, ValId};
use semantics::arena::ArenaLane;

pub(super) type SlotPair = (Option<ValId>, Option<ValId>);

const FUSED_NAMES: [&str; 128] = [
    "fused_0",
    "fused_1",
    "fused_2",
    "fused_3",
    "fused_4",
    "fused_5",
    "fused_6",
    "fused_7",
    "fused_8",
    "fused_9",
    "fused_10",
    "fused_11",
    "fused_12",
    "fused_13",
    "fused_14",
    "fused_15",
    "fused_16",
    "fused_17",
    "fused_18",
    "fused_19",
    "fused_20",
    "fused_21",
    "fused_22",
    "fused_23",
    "fused_24",
    "fused_25",
    "fused_26",
    "fused_27",
    "fused_28",
    "fused_29",
    "fused_30",
    "fused_31",
    "fused_32",
    "fused_33",
    "fused_34",
    "fused_35",
    "fused_36",
    "fused_37",
    "fused_38",
    "fused_39",
    "fused_40",
    "fused_41",
    "fused_42",
    "fused_43",
    "fused_44",
    "fused_45",
    "fused_46",
    "fused_47",
    "fused_48",
    "fused_49",
    "fused_50",
    "fused_51",
    "fused_52",
    "fused_53",
    "fused_54",
    "fused_55",
    "fused_56",
    "fused_57",
    "fused_58",
    "fused_59",
    "fused_60",
    "fused_61",
    "fused_62",
    "fused_63",
    "fused_64",
    "fused_65",
    "fused_66",
    "fused_67",
    "fused_68",
    "fused_69",
    "fused_70",
    "fused_71",
    "fused_72",
    "fused_73",
    "fused_74",
    "fused_75",
    "fused_76",
    "fused_77",
    "fused_78",
    "fused_79",
    "fused_80",
    "fused_81",
    "fused_82",
    "fused_83",
    "fused_84",
    "fused_85",
    "fused_86",
    "fused_87",
    "fused_88",
    "fused_89",
    "fused_90",
    "fused_91",
    "fused_92",
    "fused_93",
    "fused_94",
    "fused_95",
    "fused_96",
    "fused_97",
    "fused_98",
    "fused_99",
    "fused_100",
    "fused_101",
    "fused_102",
    "fused_103",
    "fused_104",
    "fused_105",
    "fused_106",
    "fused_107",
    "fused_108",
    "fused_109",
    "fused_110",
    "fused_111",
    "fused_112",
    "fused_113",
    "fused_114",
    "fused_115",
    "fused_116",
    "fused_117",
    "fused_118",
    "fused_119",
    "fused_120",
    "fused_121",
    "fused_122",
    "fused_123",
    "fused_124",
    "fused_125",
    "fused_126",
    "fused_127",
];

const BUF_NAMES: [&str; 32] = [
    "fb0", "fb1", "fb2", "fb3", "fb4", "fb5", "fb6", "fb7", "fb8", "fb9", "fb10", "fb11", "fb12",
    "fb13", "fb14", "fb15", "fb16", "fb17", "fb18", "fb19", "fb20", "fb21", "fb22", "fb23", "fb24",
    "fb25", "fb26", "fb27", "fb28", "fb29", "fb30", "fb31",
];

const SCALAR_NAMES: [&str; 32] = [
    "fs0", "fs1", "fs2", "fs3", "fs4", "fs5", "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "fs12",
    "fs13", "fs14", "fs15", "fs16", "fs17", "fs18", "fs19", "fs20", "fs21", "fs22", "fs23", "fs24",
    "fs25", "fs26", "fs27", "fs28", "fs29", "fs30", "fs31",
];

pub(super) fn root_of(values: &[ValDesc], mut id: ValId) -> Option<ValId> {
    for _ in 0..=values.len() {
        let desc = values.get(id.0 as usize)?;
        match desc.ownership {
            Ownership::Persistent => return Some(id),
            Ownership::Linear(parent) => id = parent,
            Ownership::Scratch => return None,
        }
    }
    None
}

pub(super) fn same_root(values: &[ValDesc], a: ValId, b: ValId) -> bool {
    a == b || matches!((root_of(values, a), root_of(values, b)), (Some(ra), Some(rb)) if ra == rb)
}

pub(super) fn val_key(values: &[ValDesc], id: ValId) -> ValId {
    root_of(values, id).unwrap_or(id)
}

pub(super) fn slot_val(pair: SlotPair) -> ValId {
    pair.0.or(pair.1).unwrap_or(ValId(0))
}

pub(super) fn bind_vals(
    spec: &KernelSpec,
    step: &PlanStep,
    values: &[ValDesc],
) -> Option<Vec<SlotPair>> {
    let need_rw = spec
        .bufs
        .iter()
        .filter(|b| matches!(b.access, Access::ReadWrite))
        .count();
    let mut rw_pairs: Vec<(ValId, ValId)> = Vec::with_capacity(need_rw);
    let mut paired_w = vec![false; step.writes.len()];
    let mut read_only = Vec::new();
    for &r in &step.reads {
        if rw_pairs.len() < need_rw
            && let Some(wi) = step
                .writes
                .iter()
                .enumerate()
                .position(|(idx, &w)| !paired_w[idx] && same_root(values, r, w))
        {
            paired_w[wi] = true;
            rw_pairs.push((r, step.writes[wi]));
        } else {
            read_only.push(r);
        }
    }
    let mut write_only = Vec::new();
    for (idx, &w) in step.writes.iter().enumerate() {
        if !paired_w[idx] {
            write_only.push(w);
        }
    }
    let (mut ri, mut wi, mut rwi) = (0usize, 0usize, 0usize);
    let mut bound = Vec::with_capacity(spec.bufs.len());
    for b in &spec.bufs {
        match b.access {
            Access::Read => {
                let v = *read_only.get(ri)?;
                ri += 1;
                bound.push((Some(v), None));
            }
            Access::Write => {
                let v = *write_only.get(wi)?;
                wi += 1;
                bound.push((None, Some(v)));
            }
            Access::ReadWrite => {
                let (r, w) = *rw_pairs.get(rwi)?;
                rwi += 1;
                bound.push((Some(r), Some(w)));
            }
        }
    }
    if ri != read_only.len() || wi != write_only.len() || rwi != rw_pairs.len() {
        return None;
    }
    Some(bound)
}

pub(super) fn count_uses(steps: &[PlanStep], reads: &mut [u32], writes: &mut [u32]) {
    for step in steps {
        for &r in &step.reads {
            if let Some(c) = reads.get_mut(r.0 as usize) {
                *c = c.saturating_add(1);
            }
        }
        if let PlanOp::Indirect { grid_val, .. } = step.op
            && !step.reads.contains(&grid_val)
            && let Some(c) = reads.get_mut(grid_val.0 as usize)
        {
            *c = c.saturating_add(1);
        }
        for &w in &step.writes {
            if let Some(c) = writes.get_mut(w.0 as usize) {
                *c = c.saturating_add(1);
            }
        }
        if let PlanOp::Repeat { body, .. } = &step.op {
            count_uses(body, reads, writes);
        }
    }
}

pub(super) fn unique_buf(used: &[BufParam], want: &'static str) -> Option<&'static str> {
    if !used.iter().any(|b| b.name == want) {
        return Some(want);
    }
    BUF_NAMES
        .iter()
        .copied()
        .find(|cand| !used.iter().any(|b| b.name == *cand))
}

pub(super) fn unique_scalar(used: &[ScalarParam], want: &'static str) -> Option<&'static str> {
    if !used.iter().any(|s| s.name == want) {
        return Some(want);
    }
    SCALAR_NAMES
        .iter()
        .copied()
        .find(|cand| !used.iter().any(|s| s.name == *cand))
}

pub(super) fn same_spec(a: &KernelSpec, b: &KernelSpec) -> bool {
    a.dims == b.dims
        && a.bufs == b.bufs
        && a.scalars == b.scalars
        && a.schedule == b.schedule
        && a.pattern == b.pattern
}

pub(super) fn pick_name<M>(specs: &[(KernelSpec, M)]) -> Option<&'static str> {
    FUSED_NAMES
        .iter()
        .copied()
        .find(|cand| !specs.iter().any(|(s, _)| s.name == *cand))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_step(
    spec: &KernelSpec,
    pairs: &[SlotPair],
    values: &[ValDesc],
    spec_idx: usize,
    dims: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    lane: ArenaLane,
    barrier: bool,
) -> Option<PlanStep> {
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for (b, &(rv, wv)) in spec.bufs.iter().zip(pairs.iter()) {
        match b.access {
            Access::Read => reads.push(rv?),
            Access::Write => writes.push(wv?),
            Access::ReadWrite => {
                let r = rv?;
                let w = wv?;
                if !same_root(values, r, w) {
                    return None;
                }
                reads.push(r);
                writes.push(w);
            }
        }
    }
    let step = PlanStep {
        op: PlanOp::Kernel {
            name: spec.name,
            spec_idx,
            dims,
            scalars,
        },
        reads,
        writes,
        lane,
        barrier,
    };
    let check = bind_vals(spec, &step, values)?;
    if check != pairs {
        return None;
    }
    Some(step)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn merge_bufs(
    k1: &KernelSpec,
    b1: &[SlotPair],
    k2: &KernelSpec,
    b2: &[SlotPair],
    prod_out: usize,
    cons_in: usize,
    merge_mid: bool,
    values: &[ValDesc],
) -> Option<(Vec<BufParam>, Vec<SlotPair>, Vec<usize>)> {
    let mut bufs = k1.bufs.clone();
    let mut pairs = b1.to_vec();
    let mut map2 = Vec::with_capacity(k2.bufs.len());
    for (i, b) in k2.bufs.iter().enumerate() {
        if i == cons_in {
            if merge_mid {
                bufs[prod_out].access = merge_access(bufs[prod_out].access, b.access);
            }
            map2.push(prod_out);
            continue;
        }
        let v2 = slot_val(b2[i]);
        let hit = pairs
            .iter()
            .enumerate()
            .find(|(idx, p)| *idx != prod_out && same_root(values, slot_val(**p), v2));
        if let Some((pos, _)) = hit {
            if bufs[pos].dtype != b.dtype || bufs[pos].shape != b.shape {
                return None;
            }
            bufs[pos].access = merge_access(bufs[pos].access, b.access);
            let cur = pairs[pos];
            let next_r = cur.0.or(b2[i].0);
            let next_w = match (cur.1, b2[i].1) {
                (Some(_), Some(_)) => return None,
                (a, b) => a.or(b),
            };
            pairs[pos] = (next_r, next_w);
            map2.push(pos);
        } else {
            let name = unique_buf(&bufs, b.name)?;
            map2.push(bufs.len());
            bufs.push(BufParam { name, ..*b });
            pairs.push(b2[i]);
        }
    }
    Some((bufs, pairs, map2))
}

/// Appends the `used` read-only buffers of `src` onto `bufs`/`pairs` with
/// shapes remapped by `shape_of`, reusing an existing read-only slot holding
/// the same value. Returns the `src`-index to merged-index map (unused entries
/// are `0`). Rejects reads that alias any written slot.
pub(super) fn fold_reads(
    bufs: &mut Vec<BufParam>,
    pairs: &mut Vec<SlotPair>,
    src: &KernelSpec,
    src_pairs: &[SlotPair],
    used: &[usize],
    shape_of: impl Fn(Shape) -> Option<Shape>,
    values: &[ValDesc],
) -> Option<Vec<usize>> {
    let mut map = vec![0usize; src.bufs.len()];
    for &i in used {
        let sb = src.bufs[i];
        if sb.access != Access::Read {
            return None;
        }
        let shape = shape_of(sb.shape)?;
        let sv = slot_val(src_pairs[i]);
        if pairs
            .iter()
            .any(|p| p.1.is_some() && same_root(values, slot_val(*p), sv))
        {
            return None;
        }
        let hit = (0..bufs.len()).find(|&j| {
            bufs[j].access == Access::Read
                && bufs[j].dtype == sb.dtype
                && bufs[j].shape == shape
                && same_root(values, slot_val(pairs[j]), sv)
        });
        map[i] = match hit {
            Some(j) => j,
            None => {
                let name = unique_buf(bufs, sb.name)?;
                bufs.push(BufParam {
                    name,
                    dtype: sb.dtype,
                    shape,
                    access: Access::Read,
                });
                pairs.push(src_pairs[i]);
                bufs.len() - 1
            }
        };
    }
    Some(map)
}

pub(super) fn merge_scalars(k1: &KernelSpec, k2: &KernelSpec) -> Option<Vec<ScalarParam>> {
    let mut scalars = k1.scalars.clone();
    for sb in &k2.scalars {
        let name = unique_scalar(&scalars, sb.name)?;
        scalars.push(ScalarParam {
            name,
            dtype: sb.dtype,
        });
    }
    Some(scalars)
}
