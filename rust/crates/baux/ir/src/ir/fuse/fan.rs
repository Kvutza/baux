//! Multi-consumer pointwise `Map` inlining pass (`fan_fuse`).

use alloc::vec::Vec;

use super::super::uop::{Access, KernelSpec, Pattern};
use super::plan::try_pair;
use super::{bind, motion};
use crate::plan::{Ownership, PlanOp, PlanStep, ValDesc, ValId};

fn pair_safe(s1: &PlanStep, s2: &PlanStep, v_mid: ValId, values: &[ValDesc]) -> bool {
    for &w1 in &s1.writes {
        if s2.writes.iter().any(|&w2| bind::same_root(values, w1, w2)) {
            return false;
        }
    }
    if s2.writes.contains(&v_mid) {
        return false;
    }
    for &r1 in &s1.reads {
        if s2.writes.iter().any(|&w2| {
            matches!(values[w2.0 as usize].ownership, Ownership::Linear(_))
                && bind::val_key(values, r1) == bind::val_key(values, w2)
                && !s2.reads.contains(&r1)
        }) {
            return false;
        }
    }
    true
}

fn find_readers<M>(
    steps: &[PlanStep],
    specs: &[(KernelSpec, M)],
    i: usize,
    v_mid: ValId,
    want: usize,
    values: &[ValDesc],
    splits: &[usize],
) -> Option<Vec<usize>> {
    let lane = steps[i].lane;
    let mut cons = Vec::with_capacity(want);
    for (j, step) in steps.iter().enumerate().skip(i + 1) {
        if cons.len() == want {
            break;
        }
        let hits = step
            .reads
            .iter()
            .filter(|&&r| bind::same_root(values, r, v_mid))
            .count();
        if hits == 0 {
            continue;
        }
        let PlanOp::Kernel { spec_idx, .. } = step.op else {
            return None;
        };
        let (kj, _) = specs.get(spec_idx)?;
        if hits != 1
            || step.lane != lane
            || kj
                .bufs
                .iter()
                .any(|b| matches!(b.access, Access::ReadWrite))
        {
            return None;
        }
        cons.push(j);
    }
    if cons.len() != want {
        return None;
    }
    let last = *cons.last()?;
    if splits.iter().any(|&sp| i < sp && sp <= last) {
        return None;
    }
    motion::stable(&steps[i], &steps[i + 1..=last], values).then_some(cons)
}

fn cand_mid<M>(
    step: &PlanStep,
    specs: &[(KernelSpec, M)],
    values: &[ValDesc],
    uses: &motion::Uses,
    sink: bool,
) -> Option<(ValId, usize)> {
    let PlanOp::Kernel { spec_idx, .. } = step.op else {
        return None;
    };
    let (k1, _) = specs.get(spec_idx)?;
    if step.writes.len() != 1
        || k1
            .bufs
            .iter()
            .any(|b| matches!(b.access, Access::ReadWrite))
    {
        return None;
    }
    let v_mid = step.writes[0];
    let desc = values.get(v_mid.0 as usize)?;
    let rc = uses.reads[v_mid.0 as usize] as usize;
    if !matches!(desc.ownership, Ownership::Scratch)
        || uses.writes[v_mid.0 as usize] != 1
        || step.reads.contains(&v_mid)
    {
        return None;
    }
    if sink
        && rc == 1
        && matches!(
            k1.pattern,
            Pattern::Gemm { .. } | Pattern::RowReduce { .. } | Pattern::Map { .. }
        )
    {
        return Some((v_mid, rc));
    }
    let Pattern::Map { stores, .. } = &k1.pattern else {
        return None;
    };
    ((2..=3).contains(&rc) && stores.len() == 1 && !super::expr::has_load(&stores[0].1))
        .then_some((v_mid, rc))
}

pub(crate) fn fan_fuse<M: Clone + PartialEq>(
    steps: &mut Vec<PlanStep>,
    values: &[ValDesc],
    specs: &mut Vec<(KernelSpec, M)>,
    splits: &mut [usize],
    sink: bool,
) -> usize {
    let mut fused = 0usize;
    let mut i = 0usize;
    let mut uses = motion::Uses::new(steps, values.len());
    while i < steps.len() {
        let Some((v_mid, rc)) = cand_mid(&steps[i], specs, values, &uses, sink) else {
            i += 1;
            continue;
        };
        let Some(cons) = find_readers(steps, specs, i, v_mid, rc, values, splits) else {
            i += 1;
            continue;
        };
        let checkpoint = specs.len();
        let mut new_steps = Vec::with_capacity(cons.len());
        let mut ok = true;
        for (idx, &j) in cons.iter().enumerate() {
            if !pair_safe(&steps[i], &steps[j], v_mid, values) {
                ok = false;
                break;
            }
            let Some((mut fstep, pushed)) = try_pair(&steps[i], &steps[j], v_mid, values, specs)
            else {
                ok = false;
                break;
            };
            if let Some(entry) = pushed {
                specs.push(entry);
            }
            fstep.barrier = steps[j].barrier || (idx == 0 && steps[i].barrier);
            new_steps.push((j, fstep));
        }
        if !ok {
            specs.truncate(checkpoint);
            i += 1;
            continue;
        }
        for (j, fstep) in new_steps {
            uses.replace(&steps[j], &fstep);
            steps[j] = fstep;
        }
        uses.remove(&steps[i]);
        steps[i + 1].barrier |= steps[i].barrier;
        steps.remove(i);
        for sp in splits.iter_mut() {
            if i < *sp {
                *sp -= 1;
            }
        }
        fused += 1;
    }
    fused
}
