//! Comparison of observable state across executions.

use crate::plan::{CompiledPlan, Ownership, PlanOp, PlanStep, ValId};
use crate::target::{State, Target, bind_step, decode_half, root_val};
use crate::{Access, DType, KernelSpec, TileSchedule};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tolerance {
    pub absolute: f64,
    pub relative: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ErrorStats {
    pub elements: u64,
    pub max_abs: f64,
    pub max_rel: f64,
}

/// Recover storage types from kernel bindings since a resident 32-bit
/// allocation can contain either floating-point data or integer indices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Interface {
    roots: Vec<(ValId, u64, Option<DType>)>,
}

impl Tolerance {
    pub fn validate(self) -> Result<(), String> {
        if !self.absolute.is_finite()
            || self.absolute < 0.
            || !self.relative.is_finite()
            || self.relative < 0.
        {
            return Err("tolerances must be finite and nonnegative".into());
        }
        Ok(())
    }
}

fn decode(t: DType, data: &[u8]) -> f64 {
    f64::from(match t {
        DType::F32 => f32::from_le_bytes([data[0], data[1], data[2], data[3]]),
        DType::F16 => decode_half(u16::from_le_bytes([data[0], data[1]])),
        DType::Bf16 => f32::from_le_bytes([0, 0, data[0], data[1]]),
        _ => unreachable!("only native float formats are decoded"),
    })
}

impl ErrorStats {
    fn compare(
        &mut self,
        dtype: Option<DType>,
        a: &[u8],
        b: &[u8],
        tol: Tolerance,
    ) -> Result<(), String> {
        let Some(t @ (DType::F32 | DType::F16 | DType::Bf16)) = dtype else {
            if a != b {
                return Err("exact state mismatch".into());
            }
            self.elements += a.len() as u64 / dtype.map_or(1, |dt| u64::from(dt.bytes()));
            return Ok(());
        };
        let stride = t.bytes() as usize;
        if a.len() != b.len() || !a.len().is_multiple_of(stride) {
            return Err("misaligned floating-point buffer".into());
        }
        for (i, (u, v)) in a
            .chunks_exact(stride)
            .zip(b.chunks_exact(stride))
            .enumerate()
        {
            let (x, y) = (decode(t, u), decode(t, v));
            let err = (x - y).abs();
            if !x.is_finite() || !y.is_finite() || err > tol.absolute + tol.relative * x.abs() {
                return Err(format!("element {i}: reference {x}, candidate {y}"));
            }
            self.max_abs = self.max_abs.max(err);
            if x != 0. {
                self.max_rel = self.max_rel.max(err / x.abs());
            }
            self.elements += 1;
        }
        Ok(())
    }
}

fn written(
    steps: &[PlanStep],
    plan: &CompiledPlan,
    specs: &[(KernelSpec, TileSchedule)],
    types: &mut [Option<DType>],
) -> Result<(), String> {
    for step in steps {
        let idx = match &step.op {
            PlanOp::Kernel { spec_idx, .. } | PlanOp::Indirect { spec_idx, .. } => *spec_idx,
            PlanOp::Repeat { body, .. } => {
                written(body, plan, specs, types)?;
                continue;
            }
            _ => return Err("opaque effects require an explicit oracle".into()),
        };
        let (spec, _) = specs.get(idx).ok_or("unbound dispatch")?;
        let ids = bind_step(spec, step, plan)?;
        for (buf, id) in spec.bufs.iter().zip(ids) {
            if buf.access == Access::Read
                || plan.values[id.0 as usize].ownership == Ownership::Scratch
            {
                continue;
            }
            let root = root_val(plan, id)?;
            let prior = types[root.0 as usize].replace(buf.dtype);
            if prior.is_some_and(|t| t != buf.dtype) {
                return Err(format!("conflicting write types on v{}", root.0));
            }
        }
    }
    Ok(())
}

fn fetch<T: Target<Err = String>>(
    state: &State<T>,
    id: ValId,
    at: u64,
    dst: &mut [u8],
) -> Result<(), String> {
    let off = state
        .persistent_map()
        .offset(id)
        .ok_or("missing resident root")?;
    let desc = state
        .plan()
        .values
        .get(id.0 as usize)
        .ok_or("unknown root")?;
    if at > desc.bytes || dst.len() as u64 > desc.bytes - at {
        return Err("state read outside root".into());
    }
    state
        .target()
        .read_persistent(state.persistent(), off + at, dst)
}

impl Interface {
    pub fn new(plan: &CompiledPlan, specs: &[(KernelSpec, TileSchedule)]) -> Result<Self, String> {
        let mut types = vec![None; plan.values.len()];
        written(&plan.steps, plan, specs, &mut types)?;
        let roots = plan
            .values
            .iter()
            .filter(|v| matches!(v.ownership, Ownership::Persistent))
            .map(|v| (v.id, v.bytes, types[v.id.0 as usize]))
            .collect();
        Ok(Self { roots })
    }

    /// Stream the entire resident state, including update slots and integer
    /// metadata. Scratch contents, padding and physical offsets may differ.
    pub fn compare<A: Target<Err = String>, B: Target<Err = String>>(
        &self,
        a: &State<A>,
        b: &State<B>,
        tol: Tolerance,
    ) -> Result<ErrorStats, String> {
        tol.validate()?;
        if a.step() != b.step() {
            return Err("execution counts differ".into());
        }
        let mut stats = ErrorStats::default();
        let capacity = self
            .roots
            .iter()
            .map(|&(_, n, _)| n)
            .max()
            .unwrap_or(0)
            .min(1 << 20) as usize;
        let (mut x, mut y) = (vec![0; capacity], vec![0; capacity]);
        for &(id, len, dtype) in &self.roots {
            let mut pos = 0;
            while pos < len {
                let n = (len - pos).min(capacity as u64) as usize;
                fetch(a, id, pos, &mut x[..n])?;
                fetch(b, id, pos, &mut y[..n])?;
                stats
                    .compare(dtype, &x[..n], &y[..n], tol)
                    .map_err(|e| format!("v{} at byte {pos}: {e}", id.0))?;
                pos += n as u64;
            }
        }
        Ok(stats)
    }
}
