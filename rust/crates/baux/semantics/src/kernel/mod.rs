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
//! - Metal 4 hardware-native `mpp::tensor_ops::matmul2d` kernels live in
//!   `.metal` files and bind through `Contract` + `baux::semantics::abi` +
//!   `Dispatch::bind`.

use alloc::vec;
use alloc::vec::Vec;

use crate::semantics::autotune::HardwareCaps;
use ArgKind::{Belief, CountU32, Gemm};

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

pub(super) fn slot(name: &'static str, elem: Elem, scale: Scale, access: Access) -> Slot {
    Slot {
        name,
        elem,
        scale,
        access,
        space: Space::Device,
    }
}

pub(super) fn rd(name: &'static str, elem: Elem) -> Slot {
    slot(name, elem, Scale::UNIT, Access::Read)
}

pub(super) fn wr(name: &'static str, elem: Elem) -> Slot {
    slot(name, elem, Scale::UNIT, Access::WriteUnique)
}

pub(super) fn rw(name: &'static str, elem: Elem) -> Slot {
    slot(name, elem, Scale::UNIT, Access::ReadWriteUnique)
}

pub(super) fn spec(
    name: &'static str,
    slots: Vec<Slot>,
    arg: ArgKind,
    threads: u32,
    smem: u32,
    grid: GridKind,
) -> Contract {
    Contract {
        name,
        slots,
        arg,
        threads,
        smem,
        grid,
    }
}

/// Probability tile element and static scale selected by `RO_P_H16`.
pub(super) fn p_fmt(ro_p_h16: bool) -> (Elem, Scale) {
    if ro_p_h16 {
        (Elem::F16, Scale::PRESCALE)
    } else {
        (Elem::Bf16, Scale::UNIT)
    }
}

/// Tensor-op GEMM contract `c = a * b` with `c.scale = a.scale * b.scale`;
/// `tile = (by, bx, simdgroups)`.
pub(super) fn mm(
    name: &'static str,
    arg: ArgKind,
    a: (Elem, Scale),
    b: (Elem, Scale),
    c_acc: Access,
    tile: (u32, u32, u32),
) -> Contract {
    let slots = vec![
        slot("a", a.0, a.1, Access::Read),
        slot("b", b.0, b.1, Access::Read),
        slot("c", Elem::F32, a.1.mul(b.1), c_acc),
    ];
    spec(
        name,
        slots,
        arg,
        tile.2 * 32,
        0,
        GridKind::Tile2D {
            bx: tile.1,
            by: tile.0,
        },
    )
}

/// `sl![rd "a" F32, pw "p"]` builds `vec![rd("a", Elem::F32), pw("p")]`; the
/// element is omitted for closures that carry their own element and scale.
macro_rules! sl {
    ($($k:ident $n:literal $($e:ident)?),* $(,)?) => {
        vec![$(sl!(@one $k $n $($e)?)),*]
    };
    (@one $k:ident $n:literal $e:ident) => { $k($n, Elem::$e) };
    (@one $k:ident $n:literal) => { $k($n) };
}

/// Declares a contract-set struct and its `verify`, which checks every field
/// against `Contract::check`.
macro_rules! contract_set {
    ($(#[$m:meta])* $name:ident { $($f:ident),* $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Debug)]
        pub struct $name {
            $(pub $f: Contract),*
        }

        impl $name {
            pub fn verify(&self, caps: HardwareCaps) -> Result<(), &'static str> {
                $(self.$f.check(caps)?;)*
                Ok(())
            }
        }
    };
}

pub(super) fn edges(list: &[(usize, usize, usize, usize)]) -> Vec<PipeEdge> {
    list.iter()
        .map(|&(producer, prod_slot, consumer, cons_slot)| PipeEdge {
            producer,
            prod_slot,
            consumer,
            cons_slot,
        })
        .collect()
}

/// Verified BO-EP Flash-Readout contract graph (`neg -> logits -> lse -> exp_pg
/// -> delta/grad`).
///
/// Enforces exact `RO_P_H16` (`Scale::PRESCALE = 2^14`) conservation across
/// `ro_exp_pg` -> `ro_delta{,_acc}` and `ro_grad{,_acc}`.
pub fn readout_contracts(
    log: (u32, u32, u32),
    del: (u32, u32, u32),
    grd: (u32, u32, u32),
    ro_p_h16: bool,
) -> PipeGraph {
    use Access::{ReadWriteUnique as Acc, WriteUnique as Set};
    let p = p_fmt(ro_p_h16);
    let h = (Elem::F16, Scale::UNIT);
    let pw = |n| slot(n, p.0, p.1, Access::WriteUnique);
    let g = Gemm;
    let contracts = vec![
        spec(
            "boep_neg_h16",
            sl![rd "src" F16, wr "dst" F16],
            CountU32,
            256,
            0,
            GridKind::Flat { tile: 1024 },
        ),
        spec(
            "boep_ro_logits_h16",
            sl![rd "x_ro" F16, rd "weights" F16, wr "logits_out" F16],
            g,
            log.2 * 32,
            0,
            GridKind::Tile2D {
                bx: log.1,
                by: log.0,
            },
        ),
        spec(
            "boep_ro_lse_vec",
            sl![rd "logits" F16, rd "labels" U32, wr "lse_out" F32, wr "loss_out" F32],
            g,
            256,
            96,
            GridKind::Flat { tile: 1 },
        ),
        spec(
            "boep_ro_exp_pg",
            sl![rd "logits" F16, rd "lse" F32, pw "p_out", rw "prec_ro" F32],
            g,
            256,
            4096,
            GridKind::Flat { tile: 128 },
        ),
        mm("boep_ro_delta_bf16", g, p, h, Set, del),
        mm("boep_ro_delta_bf16_acc", g, p, h, Acc, del),
        mm("boep_ro_grad_bf16", g, h, p, Set, grd),
        mm("boep_ro_grad_bf16_acc", g, h, p, Acc, grd),
    ];
    let edges = edges(&[
        (1, 2, 2, 0),
        (1, 2, 3, 0),
        (2, 2, 3, 1),
        (3, 2, 4, 0),
        (3, 2, 5, 0),
        (0, 1, 6, 0),
        (3, 2, 6, 1),
        (0, 1, 7, 0),
        (3, 2, 7, 1),
    ]);
    PipeGraph { contracts, edges }
}

/// Verified single-pass `K`-draw Gumbel-max contrastive readout contracts
/// (`boep_ro_gumbel_sample`, `boep_ro_gumbel_delta`, `boep_ro_lse_gumbel_tile`,
/// `WakeFlow.lean`: `wake_unbiased`, `wake_var`).
pub fn gumbel_contracts() -> PipeGraph {
    let flat = GridKind::Flat { tile: 1 };
    let contracts = vec![
        spec(
            "boep_ro_gumbel_sample",
            sl![rd "logits" F16, wr "samples_out" U32],
            Gemm,
            256,
            512,
            flat,
        ),
        spec(
            "boep_ro_gumbel_delta",
            sl![rd "samples" U32, rd "weights" F16, wr "delta_out" F32],
            Gemm,
            256,
            32,
            flat,
        ),
        spec(
            "boep_ro_lse_gumbel_tile",
            sl![
                rd "logits" F16,
                rd "labels" U32,
                rw "lse_state" F32,
                rw "g_vals" F32,
                rw "samples_out" U32,
                wr "lse_out" F32,
                wr "loss_out" F32
            ],
            Gemm,
            256,
            640,
            flat,
        ),
    ];
    PipeGraph {
        contracts,
        edges: edges(&[(0, 1, 1, 0), (2, 4, 1, 0)]),
    }
}

/// Verified Defensive Importance-Sampled Softmax readout contracts
/// (`Bengio & Senecal 2008`, `Jean et al. 2015`, `Owen & Zhou 2000`).
pub fn sampled_contracts(ro_p_h16: bool) -> PipeGraph {
    let p = p_fmt(ro_p_h16);
    let pw = |n| slot(n, p.0, p.1, Access::WriteUnique);
    let flat = GridKind::Flat { tile: 1 };
    let contracts = vec![
        spec(
            "boep_ro_gather_sub",
            sl![rd "weights" F16, rd "cand_ids" U32, wr "w_sub" F16],
            Gemm,
            256,
            0,
            GridKind::Tile2D { bx: 256, by: 1 },
        ),
        spec(
            "boep_ro_sampled_soft",
            sl![
                rd "z_sub" F16,
                rd "lbl_slots" U32,
                rd "cand_bias" F32,
                pw "p_sub",
                wr "lse_out" F32,
                wr "loss_out" F32
            ],
            Gemm,
            256,
            128,
            flat,
        ),
        spec(
            "boep_ro_scatter_sub",
            sl![
                rd "g_sub" F32,
                rd "prec_sub" F32,
                rd "cand_ids" U32,
                rw "g_ro" F32,
                rw "prec_ro" F32
            ],
            Gemm,
            256,
            0,
            GridKind::Flat { tile: 256 },
        ),
        spec(
            "boep_ro_sampled_projp",
            sl![
                rw "delta" F32,
                rd "x_ro" F16
            ],
            Gemm,
            256,
            2048,
            flat,
        ),
        spec(
            "boep_polya_sparse",
            sl![
                wr "weights" F16,
                rw "master" F32,
                rw "msg" F32,
                rw "grad" F32,
                rw "batch_prec" F32,
                rw "prec_ema" F32,
                rd "active_toks" U32,
                rw "last_step" U32
            ],
            Belief,
            256,
            0,
            GridKind::Flat { tile: 256 },
        ),
    ];
    PipeGraph {
        contracts,
        edges: Vec::new(),
    }
}

mod contracts;
#[cfg(test)]
mod tests;

pub use contracts::{BeliefContracts, DenseContracts, RoutedContracts, SolverContracts};
