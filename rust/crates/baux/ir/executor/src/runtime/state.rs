use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::{PersistentMap, Target, TensorEntry, WeightStats, decode_half};
use crate::plan::{CompiledPlan, ValId};
use crate::uop::{KernelSpec, TileSchedule};
use semantics::profile::StepProfile;

/// Pure FBIP linear-ownership resident state over any compiled [`Target`].
///
/// `prep` is declared before `arena`, `persistent`, and `kernels` so captured
/// device execution graphs drop before the backing buffers and modules.
pub struct State<T: Target> {
    prep: T::Prepared,
    target: T,
    plan: CompiledPlan,
    pmap: PersistentMap,
    arena: T::Arena,
    persistent: T::Persistent,
    kernels: Vec<T::Kernel>,
    entries: Vec<TensorEntry>,
    step: u64,
}

impl<T: Target> State<T> {
    /// Compile `specs` for `target`, allocate the single persistent and single
    /// TLSF scratch buffers required by `plan`, and pre-resolve every step.
    pub fn new(
        target: T,
        plan: CompiledPlan,
        specs: &[(KernelSpec, TileSchedule)],
        entries: Vec<TensorEntry>,
    ) -> Result<Self, T::Err> {
        let pmap = PersistentMap::build(&plan).map_err(T::Err::from)?;
        let arena = target.allocate_arena(&plan.arena)?;
        let persistent = target.allocate_persistent(pmap.total_bytes())?;
        let kernels = target.compile_kernels(&plan, specs)?;
        let prep = target.prepare_plan(&plan, &pmap, &arena, &persistent, &kernels)?;
        Ok(Self {
            prep,
            target,
            plan,
            pmap,
            arena,
            persistent,
            kernels,
            entries,
            step: 0,
        })
    }

    /// Linear-ownership FBIP transition: consumes `self`, executes `plan`
    /// in place over `persistent` and `arena`, and returns the updated `State`.
    pub fn run(mut self) -> Result<Self, T::Err> {
        self.target.run_plan(
            &self.plan,
            &mut self.arena,
            &mut self.persistent,
            &self.kernels,
            &mut self.prep,
        )?;
        self.step = self.step.saturating_add(1);
        Ok(self)
    }

    /// Linear-ownership FBIP transition executing `plan` with per-kernel
    /// hardware profiling enabled for this single step (zero overhead on
    /// regular [`Self::run`] calls).
    pub fn profile(mut self) -> Result<(Self, StepProfile), T::Err> {
        let prof = self.target.profile_plan(
            &self.plan,
            &mut self.arena,
            &mut self.persistent,
            &self.kernels,
            &mut self.prep,
        )?;
        self.step = self.step.saturating_add(1);
        Ok((self, prof))
    }

    /// Execute only the first `steps` steps of `plan` without advancing `step`.
    pub fn run_prefix(mut self, steps: usize) -> Result<Self, T::Err> {
        if steps > self.plan.steps.len() {
            return Err(T::Err::from(format!(
                "run_prefix steps {steps} exceeds plan len {}",
                self.plan.steps.len()
            )));
        }
        self.target.run_prefix(
            &self.plan,
            &mut self.arena,
            &mut self.persistent,
            &self.kernels,
            &mut self.prep,
            steps,
        )?;
        Ok(self)
    }

    /// Read raw bytes of persistent [`ValId`] into `dst`.
    pub fn read_val(&self, id: ValId, dst: &mut [u8]) -> Result<(), T::Err> {
        let desc = self
            .plan
            .values
            .get(id.0 as usize)
            .ok_or_else(|| T::Err::from(format!("ValId({}) out of range", id.0)))?;
        if (dst.len() as u64) > desc.bytes {
            return Err(T::Err::from(format!(
                "ValId({}) read {} B exceeds value size {} B",
                id.0,
                dst.len(),
                desc.bytes
            )));
        }
        let offset = self
            .pmap
            .offset(id)
            .ok_or_else(|| T::Err::from(format!("ValId({}) is not persistent", id.0)))?;
        self.target.read_persistent(&self.persistent, offset, dst)
    }

    /// Write raw bytes `src` into persistent [`ValId`].
    pub fn write_val(&mut self, id: ValId, src: &[u8]) -> Result<(), T::Err> {
        let desc = self
            .plan
            .values
            .get(id.0 as usize)
            .ok_or_else(|| T::Err::from(format!("ValId({}) out of range", id.0)))?;
        if (src.len() as u64) > desc.bytes {
            return Err(T::Err::from(format!(
                "ValId({}) write {} B exceeds value size {} B",
                id.0,
                src.len(),
                desc.bytes
            )));
        }
        let offset = self
            .pmap
            .offset(id)
            .ok_or_else(|| T::Err::from(format!("ValId({}) is not persistent", id.0)))?;
        self.target
            .write_persistent(&mut self.persistent, offset, src)
    }

    /// Write a slice of `f32` values into persistent [`ValId`].
    pub fn write_f32(&mut self, id: ValId, vals: &[f32]) -> Result<(), T::Err> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_val(id, &raw)
    }

    /// Write a slice of `u32` values into persistent [`ValId`].
    pub fn write_u32(&mut self, id: ValId, vals: &[u32]) -> Result<(), T::Err> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_val(id, &raw)
    }

    /// Read `len` `f32` values from persistent [`ValId`].
    pub fn read_f32(&self, id: ValId, len: usize) -> Result<Vec<f32>, T::Err> {
        let mut raw = vec![0u8; len * 4];
        self.read_val(id, &mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }

    /// Read `len` `u32` values from persistent [`ValId`].
    pub fn read_u32(&self, id: ValId, len: usize) -> Result<Vec<u32>, T::Err> {
        let mut raw = vec![0u8; len * 4];
        self.read_val(id, &mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }

    /// Audit all named FP16 persistent tensors for NaN/Inf and `max_abs`.
    pub fn stats_half(&self, base_val: ValId) -> Result<WeightStats, T::Err> {
        let base_off = self
            .pmap
            .offset(base_val)
            .ok_or_else(|| T::Err::from(format!("ValId({}) is not persistent", base_val.0)))?;
        let mut nans = 0usize;
        let mut infs = 0usize;
        let mut max_abs = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let elems: usize = entry.shape.iter().product();
            let mut raw = vec![0u8; elems * 2];
            self.target.read_persistent(
                &self.persistent,
                base_off + (entry.offset * 2) as u64,
                &mut raw,
            )?;
            let mut mx = 0.0f32;
            for &chunk in raw.as_chunks::<2>().0 {
                let v = decode_half(u16::from_le_bytes(chunk));
                if v.is_nan() {
                    nans += 1;
                } else if v.is_infinite() {
                    infs += 1;
                } else {
                    mx = mx.max(v.abs());
                }
            }
            max_abs.push((entry.name.clone(), mx));
        }
        Ok(WeightStats {
            finite: nans == 0 && infs == 0,
            nans,
            infs,
            max_abs,
        })
    }

    /// Target-independent SafeTensors serialization of all named FP16 tensors.
    pub fn encode_safetensors(&self, base_val: ValId) -> Result<Vec<u8>, T::Err> {
        let base_off = self
            .pmap
            .offset(base_val)
            .ok_or_else(|| T::Err::from(format!("ValId({}) is not persistent", base_val.0)))?;
        let mut header = String::from("{");
        let mut data_off = 0usize;
        let mut payloads = Vec::with_capacity(self.entries.len());
        for (i, entry) in self.entries.iter().enumerate() {
            let elems: usize = entry.shape.iter().product();
            let byte_len = elems * 2;
            let mut raw = vec![0u8; byte_len];
            self.target.read_persistent(
                &self.persistent,
                base_off + (entry.offset * 2) as u64,
                &mut raw,
            )?;
            if i > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{}\":{{\"dtype\":\"F16\",\"shape\":{:?},\"data_offsets\":[{},{}]}}",
                entry.name,
                entry.shape,
                data_off,
                data_off + byte_len
            ));
            data_off += byte_len;
            payloads.push(raw);
        }
        header.push('}');
        let mut out = Vec::with_capacity(8 + header.len() + data_off);
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for raw in payloads {
            out.extend_from_slice(&raw);
        }
        Ok(out)
    }

    pub fn plan(&self) -> &CompiledPlan {
        &self.plan
    }

    pub fn persistent_map(&self) -> &PersistentMap {
        &self.pmap
    }

    pub fn entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    pub const fn step(&self) -> u64 {
        self.step
    }

    /// Restores the logical execution step counter (for checkpoint reload).
    pub fn set_step(&mut self, step: u64) {
        self.step = step;
    }

    pub fn arena(&self) -> &T::Arena {
        &self.arena
    }

    pub fn persistent(&self) -> &T::Persistent {
        &self.persistent
    }

    pub fn kernels(&self) -> &[T::Kernel] {
        &self.kernels
    }

    pub fn target(&self) -> &T {
        &self.target
    }
}
