//! Modal GPU kernel launch contracts, power-of-two scale tracking, and pipeline
//! edge verification (`BauxResearch.Semantics.Kernel`, `[LWD+24]`, `[Rag13]`,
//! `[Til19]`).
//!
//! Brings `cuda-oxide`'s `DisjointSlice` + `#[launch_contract]` safety
//! discipline to Metal 4 dispatches without reinventing a kernel compiler:
//! - CUDA kernels compile directly from Rust via `NVlabs/cuda-oxide`
//!   (`rust/crates/cuda`).
//! - Verified single-source tensor IR lowers via Lean 4 `TensorIr` -> StableHLO
//!   -> IREE/TVM (`research/lean/BauxResearch/Codegen/TensorIr.lean`).
//! - Metal 4 hardware-native `mpp::tensor_ops::matmul2d` kernels bind through
//!   `Contract` synthesized automatically by `uop::KernelSpec::contract`.

use alloc::vec::Vec;

use crate::semantics::autotune::HardwareCaps;

/// Physical scalar element type shared by host, Metal 4, and `cuda-oxide`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Elem {
    I8,
    F16,
    Bf16,
    F32,
    U32,
}

impl Elem {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::I8 => 1,
            Self::F16 | Self::Bf16 => 2,
            Self::F32 | Self::U32 => 4,
        }
    }
}

/// Exact power-of-two scale exponent (`2^exp`) carried statically on tensor
/// slots.
///
/// Matches `BauxResearch.Semantics.Kernel.scaleVal`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Scale(pub i8);

impl Scale {
    pub const UNIT: Self = Self(0);
    pub const PRESCALE: Self = Self(14);

    pub const fn inv(self) -> Self {
        Self(-self.0)
    }

    pub const fn mul(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }

    /// Exact IEEE-754 `f32` value `2^exp` (`exp ∈ [-126, 127]`).
    pub const fn factor(self) -> f32 {
        let biased = (127i32 + self.0 as i32) as u32;
        f32::from_bits(biased << 23)
    }
}

/// Modal buffer access discipline (`Read` shared vs exclusive write).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Access {
    Read,
    WriteUnique,
    ReadWriteUnique,
}

impl Access {
    pub const fn writes(self) -> bool {
        !matches!(self, Self::Read)
    }
}

/// Static memory address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Space {
    Device,
    Shared,
    Const,
}

/// One typed buffer binding in a kernel's `[[buffer(i)]]` / parameter list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Slot {
    pub name: &'static str,
    pub elem: Elem,
    pub scale: Scale,
    pub access: Access,
    pub space: Space,
}

/// Uniform argument record bound after buffer slots (`baux::semantics::abi`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArgKind {
    Gemm,
    Belief,
    Em,
    CountU32,
}

impl ArgKind {
    pub const fn bytes(self) -> usize {
        match self {
            Self::Gemm => core::mem::size_of::<crate::semantics::abi::GemmArg>(),
            Self::Belief => core::mem::size_of::<crate::semantics::abi::BeliefArg>(),
            Self::Em => core::mem::size_of::<crate::semantics::abi::EmArg>(),
            Self::CountU32 => core::mem::size_of::<u32>(),
        }
    }
}

/// Ceiling launch grid geometry (`BauxResearch.Semantics.Kernel.grid_covers`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GridKind {
    Flat { tile: u32 },
    Tile2D { bx: u32, by: u32 },
    Tile2DSwiz { bx: u32, by: u32 },
    Tile3D { bx: u32, by: u32 },
}

/// Host-to-device launch contract enforced by
/// `fbt::tensor::Dispatch::launch_contract`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contract {
    pub name: &'static str,
    pub slots: Vec<Slot>,
    pub arg: ArgKind,
    pub threads: u32,
    pub smem: u32,
    pub grid: GridKind,
}

impl Contract {
    /// Verifies static hardware capacity preconditions before pipeline
    /// compilation.
    pub fn check(&self, caps: HardwareCaps) -> Result<(), &'static str> {
        if self.name.is_empty() {
            return Err("empty kernel name");
        }
        if self.slots.len() >= 12 {
            return Err("kernel exceeds 11 buffer slots");
        }
        if self.threads == 0 || self.threads > caps.max_threads {
            return Err("threadgroup size exceeds device limit");
        }
        if self.smem > caps.smem_bytes {
            return Err("shared memory exceeds device budget");
        }
        Ok(())
    }

    /// Metal `PipeSpec::immutable_mask` covering read-only buffers and constant
    /// arg.
    pub fn imm_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.access.writes() {
                mask |= 1u32 << i;
            }
        }
        mask |= 1u32 << self.slots.len();
        mask
    }

    /// Exact ceiling grid `[gx, gy, gz]`
    /// (`BauxResearch.Semantics.Kernel.grid_covers`).
    pub fn grid_dims(&self, m: u32, n: u32, batch: u32) -> [u32; 3] {
        match self.grid {
            GridKind::Flat { tile } => [m.div_ceil(tile.max(1)), 1, 1],
            GridKind::Tile2D { bx, by } => [n.div_ceil(bx.max(1)), m.div_ceil(by.max(1)), 1],
            GridKind::Tile2DSwiz { bx, by } => [m.div_ceil(by.max(1)), n.div_ceil(bx.max(1)), 1],
            GridKind::Tile3D { bx, by } => {
                [n.div_ceil(bx.max(1)), m.div_ceil(by.max(1)), batch.max(1)]
            }
        }
    }
}

/// Directed tensor edge connecting a producer kernel slot to a consumer slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipeEdge {
    pub producer: usize,
    pub prod_slot: usize,
    pub consumer: usize,
    pub cons_slot: usize,
}

/// Verified multi-kernel pipeline enforcing scale conservation, dtype equality,
/// and device resource bounds across linked dispatches.
#[derive(Clone, Debug)]
pub struct PipeGraph {
    pub contracts: Vec<Contract>,
    pub edges: Vec<PipeEdge>,
}

impl PipeGraph {
    pub fn verify(&self, caps: HardwareCaps) -> Result<(), &'static str> {
        for c in &self.contracts {
            c.check(caps)?;
        }
        for e in &self.edges {
            let pc = self
                .contracts
                .get(e.producer)
                .ok_or("producer out of bounds")?;
            let cc = self
                .contracts
                .get(e.consumer)
                .ok_or("consumer out of bounds")?;
            let ps = pc.slots.get(e.prod_slot).ok_or("prod slot out of bounds")?;
            let cs = cc.slots.get(e.cons_slot).ok_or("cons slot out of bounds")?;
            if !ps.access.writes() {
                return Err("producer slot is not writable");
            }
            if ps.elem != cs.elem {
                return Err("edge element dtype mismatch");
            }
            if ps.scale != cs.scale {
                return Err("edge power-of-two scale mismatch");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
