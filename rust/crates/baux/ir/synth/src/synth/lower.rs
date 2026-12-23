//! Tensor expressions to executable SSA.

use super::graph::{Graph, Op, Tensor};
use super::kernel::Call;
use super::program::{Kernels, Recipe, Source};
use crate::plan::{PlanBuilder, PlanStep, Sharding, ValId};
use crate::target::{State, Target};
use crate::{DType, KernelSpec, TileSchedule};
use semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

/// Input order is declaration order, output order is requested order.
/// Repeated outputs and pass-through inputs share their resident storage.
#[derive(Clone, Debug)]
pub struct Module {
    pub graph: Source,
    pub inputs: Vec<ValId>,
    pub outputs: Vec<ValId>,
}

// KernelSpec uses static symbols. A fixed, shared table avoids interning
// user-provided names or leaking strings while compiling successive graphs.
const fn symbols() -> [[u8; 8]; 4096] {
    let mut names = [*b"synth000"; 4096];
    let mut i = 0;
    while i < names.len() {
        let mut j = 0;
        while j < 3 {
            names[i][7 - j] = b"0123456789abcdef"[(i >> (4 * j)) & 15];
            j += 1;
        }
        i += 1;
    }
    names
}

fn intern(specs: &mut Kernels, mut spec: KernelSpec, keep_name: bool) -> Result<usize, String> {
    static SYMBOLS: [[u8; 8]; 4096] = symbols();
    spec.validate()?;
    for (i, (other, _)) in specs.iter().enumerate() {
        if !keep_name {
            spec.name = other.name;
        }
        if *other == spec {
            return Ok(i);
        }
    }
    let i = specs.len();
    if !keep_name {
        let bytes = SYMBOLS.get(i).ok_or("too many unique program kernels")?;
        spec.name = core::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    }
    let sched = spec.schedule;
    specs.push((spec, sched));
    Ok(i)
}

fn view_dt(size: [u32; 2], dtype: DType) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(&size.map(u64::from), u64::from(dtype.bytes()))
        .filter(|v| v.fits_i32())
        .ok_or_else(|| format!("tensor exceeds indexing bounds {size:?}"))
}

const fn dt_layout(dtype: DType) -> BlockLayout {
    match dtype {
        DType::F16 | DType::Bf16 => BlockLayout::f16(),
        _ => BlockLayout::f32(),
    }
}

fn lookup(slots: &[Option<ValId>], x: Tensor) -> Result<ValId, String> {
    slots
        .get(x.0)
        .copied()
        .flatten()
        .ok_or_else(|| format!("missing tensor {}", x.0))
}

impl Graph {
    fn resolve_alias(&self, mut x: Tensor) -> Tensor {
        while let Op::Remat(rid, oi) = self.nodes[x.0].op {
            x = self.remats[rid].fwd_outs[oi];
        }
        x
    }

    fn calls(&self, outputs: &[Tensor], sched: TileSchedule) -> Result<Vec<Call>, String> {
        let mut live = vec![false; self.nodes.len()];
        for &x in outputs {
            self.shape(x)?;
            live[self.resolve_alias(x).0] = true;
        }
        let mut emitted_custom = vec![false; self.customs.len()];
        let mut calls = Vec::new();
        for (i, &node) in self.nodes.iter().enumerate().rev() {
            if !live[i] {
                continue;
            }
            match node.op {
                Op::Input(_) => continue,
                Op::Remat(rid, oi) => {
                    live[self.resolve_alias(self.remats[rid].fwd_outs[oi]).0] = true;
                    continue;
                }
                Op::Custom(cid, _) => {
                    if emitted_custom[cid] {
                        continue;
                    }
                    emitted_custom[cid] = true;
                }
                _ => {}
            }
            let mut call = Call::build(self, Tensor(i), node, sched)?;
            for x in &mut call.inputs {
                *x = self.resolve_alias(*x);
                live[x.0] = true;
            }
            calls.push(call);
        }
        calls.reverse();
        Ok(calls)
    }

    /// Embeds a subgraph directly into an existing [`PlanBuilder`] and
    /// [`Kernels`] table using caller-supplied `ValId` bindings, preserving
    /// surrounding arena lifetimes and fusing internal dispatches via `recipe`.
    pub fn emit_into(
        &self,
        mut b: PlanBuilder,
        specs: &mut Kernels,
        bindings: &[(Tensor, ValId)],
        outputs: &[Tensor],
        recipe: Recipe,
        sched: TileSchedule,
    ) -> Result<(PlanBuilder, Vec<ValId>), String> {
        if outputs.is_empty() {
            return Err("emit_into requires at least one output".into());
        }
        let calls = self.calls(outputs, sched)?;
        let mut slots = vec![None; self.nodes.len()];
        for &(t, id) in bindings {
            self.shape(t)?;
            slots[t.0] = Some(id);
        }
        let mut sub_b = PlanBuilder::new("sub");
        let mut sub_map: Vec<ValId> = Vec::new();
        let mut node_to_sub = vec![None; self.nodes.len()];
        for (i, slot) in slots.iter().enumerate() {
            if let Some(ext) = *slot {
                let dt = self.dtype(Tensor(i))?;
                let sid;
                (sub_b, sid) = sub_b.persistent(
                    dt_layout(dt),
                    view_dt(self.shape(Tensor(i))?, dt)?,
                    Sharding::Replicated,
                );
                node_to_sub[i] = Some(sid);
                sub_map.push(ext);
            }
        }
        let mut sub_specs = Vec::new();
        for call in calls {
            let mut writes = Vec::with_capacity(call.outputs.len());
            for &x in &call.outputs {
                if node_to_sub[x.0].is_none() {
                    let dt = self.dtype(x)?;
                    let sid;
                    (sub_b, sid) =
                        sub_b.scratch_dt(dt, view_dt(self.shape(x)?, dt)?, ArenaLane::Compute);
                    node_to_sub[x.0] = Some(sid);
                }
                writes.push(lookup(&node_to_sub, x)?);
            }
            let spec = intern(&mut sub_specs, call.spec, call.keep_name)?;
            let reads = call
                .inputs
                .into_iter()
                .map(|t| lookup(&node_to_sub, t))
                .collect::<Result<_, _>>()?;
            sub_b = sub_b.step(PlanStep::kernel(
                sub_specs[spec].0.name,
                spec,
                call.dims,
                call.scalars,
                reads,
                writes,
                true,
            ));
        }
        let ex = Source::new(sub_b, sub_specs, vec![]).compile(recipe)?;
        let out_subs: Vec<ValId> = outputs
            .iter()
            .map(|&raw| lookup(&node_to_sub, self.resolve_alias(raw)))
            .collect::<Result<_, _>>()?;
        let mut remap = vec![None; ex.plan.values.len()];
        for (i, &ext) in sub_map.iter().enumerate() {
            remap[i] = Some(ext);
        }
        let mut spec_map = Vec::with_capacity(ex.specs.len());
        for (sp, _) in ex.specs {
            spec_map.push(intern(specs, sp, false)?);
        }
        for step in &ex.plan.steps {
            let crate::plan::PlanOp::Kernel {
                spec_idx,
                dims,
                scalars,
                ..
            } = &step.op
            else {
                return Err("emit_into expects flat kernel steps".into());
            };
            let mut reads = Vec::with_capacity(step.reads.len());
            for &r in &step.reads {
                reads.push(remap[r.0 as usize].ok_or("emit_into missing read slot")?);
            }
            let mut writes = Vec::with_capacity(step.writes.len());
            for &w in &step.writes {
                let id = match remap[w.0 as usize] {
                    Some(existing) => existing,
                    None => {
                        let vd = &ex.plan.values[w.0 as usize];
                        let nid;
                        (b, nid) = b.scratch(vd.layout, vd.view, step.lane);
                        remap[w.0 as usize] = Some(nid);
                        nid
                    }
                };
                writes.push(id);
            }
            let si = spec_map[*spec_idx];
            b = b.step(PlanStep::kernel(
                specs[si].0.name,
                si,
                dims.clone(),
                scalars.clone(),
                reads,
                writes,
                step.barrier,
            ));
        }
        let out_ids = out_subs
            .into_iter()
            .map(|s| remap[s.0 as usize].ok_or_else(|| format!("emit_into missing out {}", s.0)))
            .collect::<Result<_, _>>()?;
        Ok((b, out_ids))
    }

    /// Extract only reachable dispatches. Interface slots are allocated
    /// before temporaries, so rewrites can freely change intermediate shapes.
    pub fn lower(&self, outputs: &[Tensor], sched: TileSchedule) -> Result<Module, String> {
        if outputs.is_empty() {
            return Err("a program needs an output".into());
        }
        let calls = self.calls(outputs, sched)?;
        let mut slots = vec![None; self.nodes.len()];
        let mut b = PlanBuilder::new("tensor");
        let mut inputs = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if let Op::Input(_) = node.op {
                let id;
                (b, id) = b.persistent(
                    dt_layout(node.dtype),
                    view_dt(node.size, node.dtype)?,
                    Sharding::Replicated,
                );
                slots[i] = Some(id);
                inputs.push(id);
            }
        }
        for &raw in outputs {
            let x = self.resolve_alias(raw);
            if slots[x.0].is_none() {
                let dt = self.dtype(x)?;
                let id;
                (b, id) = b.persistent(
                    dt_layout(dt),
                    view_dt(self.shape(x)?, dt)?,
                    Sharding::Replicated,
                );
                slots[x.0] = Some(id);
            }
        }
        let mut specs = Vec::new();
        for call in calls {
            let mut writes = Vec::with_capacity(call.outputs.len());
            for &x in &call.outputs {
                if slots[x.0].is_none() {
                    let dt = self.dtype(x)?;
                    let id;
                    (b, id) = b.scratch_dt(dt, view_dt(self.shape(x)?, dt)?, ArenaLane::Compute);
                    slots[x.0] = Some(id);
                }
                writes.push(lookup(&slots, x)?);
            }
            let spec = intern(&mut specs, call.spec, call.keep_name)?;
            let reads = call
                .inputs
                .into_iter()
                .map(|t| lookup(&slots, t))
                .collect::<Result<_, _>>()?;
            b = b.step(PlanStep::kernel(
                specs[spec].0.name,
                spec,
                call.dims,
                call.scalars,
                reads,
                writes,
                true,
            ));
        }
        let outputs = outputs
            .iter()
            .map(|&raw| lookup(&slots, self.resolve_alias(raw)))
            .collect::<Result<_, _>>()?;
        Ok(Module {
            graph: Source::new(b, specs, vec![]),
            inputs,
            outputs,
        })
    }
}

impl Module {
    pub fn bind<T: Target<Err = String>>(
        &self,
        state: &mut State<T>,
        inputs: &[Vec<f32>],
    ) -> Result<(), String> {
        if inputs.len() != self.inputs.len() {
            return Err("incorrect number of inputs".into());
        }
        for (&slot, values) in self.inputs.iter().zip(inputs) {
            let desc = state
                .plan()
                .values
                .get(slot.0 as usize)
                .ok_or("invalid input slot")?;
            if values.len() as u64 * 4 != desc.bytes {
                return Err(format!(
                    "input {} expected {} elements, got {}",
                    slot.0,
                    desc.bytes / 4,
                    values.len()
                ));
            }
            state.write_f32(slot, values)?;
        }
        Ok(())
    }

    pub fn read<T: Target<Err = String>>(&self, state: &State<T>) -> Result<Vec<Vec<f32>>, String> {
        self.outputs
            .iter()
            .map(|&v| {
                let desc = state
                    .plan()
                    .values
                    .get(v.0 as usize)
                    .ok_or("invalid output slot")?;
                state.read_f32(v, desc.bytes as usize / 4)
            })
            .collect()
    }

    /// Compile and evaluate a mathematical program on any resident target.
    pub fn run<T: Target<Err = String>>(
        &self,
        target: T,
        recipe: Recipe,
        inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, String> {
        let ex = self.graph.clone().compile(recipe)?;
        let mut state = State::new(target, ex.plan, &ex.specs, vec![])?;
        self.bind(&mut state, inputs)?;
        self.read(&state.run()?)
    }
}
