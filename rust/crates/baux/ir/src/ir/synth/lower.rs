//! Tensor expressions to executable SSA.

use super::graph::{Graph, Op, Tensor};
use super::kernel::Call;
use super::program::{Kernels, Recipe, Source};
use crate::plan::{PlanBuilder, PlanStep, Sharding, ValId};
use crate::target::{State, Target};
use crate::{KernelSpec, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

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

fn intern(specs: &mut Kernels, mut spec: KernelSpec) -> Result<usize, String> {
    static SYMBOLS: [[u8; 8]; 4096] = symbols();
    spec.validate()?;
    for (i, (other, _)) in specs.iter().enumerate() {
        spec.name = other.name;
        if *other == spec {
            return Ok(i);
        }
    }
    let i = specs.len();
    let bytes = SYMBOLS.get(i).ok_or("too many unique program kernels")?;
    spec.name = core::str::from_utf8(bytes).map_err(|e| e.to_string())?;
    let sched = spec.schedule;
    specs.push((spec, sched));
    Ok(i)
}

fn view(size: [u32; 2]) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(&size.map(u64::from), 4)
        .filter(|v| v.fits_i32())
        .ok_or_else(|| format!("tensor exceeds indexing bounds {size:?}"))
}

fn lookup(slots: &[Option<ValId>], x: Tensor) -> Result<ValId, String> {
    slots
        .get(x.0)
        .copied()
        .flatten()
        .ok_or_else(|| format!("missing tensor {}", x.0))
}

impl Graph {
    fn calls(
        &self,
        outputs: &[Tensor],
        sched: TileSchedule,
    ) -> Result<Vec<(Tensor, Call)>, String> {
        let mut live = vec![false; self.nodes.len()];
        for &x in outputs {
            self.shape(x)?;
            live[x.0] = true;
        }
        let mut calls = Vec::new();
        for (i, &node) in self.nodes.iter().enumerate().rev() {
            if !live[i] || matches!(node.op, Op::Input(_)) {
                continue;
            }
            let call = Call::build(self, node, sched)?;
            for x in &call.inputs {
                live[x.0] = true;
            }
            calls.push((Tensor(i), call));
        }
        calls.reverse();
        Ok(calls)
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
                (b, id) = b.persistent(BlockLayout::f32(), view(node.size)?, Sharding::Replicated);
                slots[i] = Some(id);
                inputs.push(id);
            }
        }
        for &x in outputs {
            if slots[x.0].is_none() {
                let id;
                (b, id) = b.persistent(
                    BlockLayout::f32(),
                    view(self.shape(x)?)?,
                    Sharding::Replicated,
                );
                slots[x.0] = Some(id);
            }
        }
        let mut specs = Vec::new();
        for (x, call) in calls {
            if slots[x.0].is_none() {
                let id;
                (b, id) = b.scratch(
                    BlockLayout::f32(),
                    view(self.shape(x)?)?,
                    ArenaLane::Compute,
                );
                slots[x.0] = Some(id);
            }
            let spec = intern(&mut specs, call.spec)?;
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
                vec![lookup(&slots, x)?],
                true,
            ));
        }
        let outputs = outputs
            .iter()
            .map(|&x| lookup(&slots, x))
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
