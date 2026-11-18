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

fn slot(name: &'static str, elem: Elem, scale: Scale, access: Access) -> Slot {
    Slot {
        name,
        elem,
        scale,
        access,
        space: Space::Device,
    }
}

fn rd(name: &'static str, elem: Elem) -> Slot {
    slot(name, elem, Scale::UNIT, Access::Read)
}

fn wr(name: &'static str, elem: Elem) -> Slot {
    slot(name, elem, Scale::UNIT, Access::WriteUnique)
}

fn rw(name: &'static str, elem: Elem) -> Slot {
    slot(name, elem, Scale::UNIT, Access::ReadWriteUnique)
}

fn spec(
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
fn p_fmt(ro_p_h16: bool) -> (Elem, Scale) {
    if ro_p_h16 {
        (Elem::F16, Scale::PRESCALE)
    } else {
        (Elem::Bf16, Scale::UNIT)
    }
}

/// Tensor-op GEMM contract `c = a * b` with `c.scale = a.scale * b.scale`;
/// `tile = (by, bx, simdgroups)`.
fn mm(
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

fn edges(list: &[(usize, usize, usize, usize)]) -> Vec<PipeEdge> {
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

contract_set! {
    /// Verified contracts for all 29 BO-EP solver kernels (`boep_solver.metal`).
    SolverContracts {
        spd_row, spd_red, spd_app, bgemm_nn, bgemm_nt, bgemm_tn, norm_hh, norm_hf, res0,
        step_r, upd_p, upd_b, rms_pull, unrope, mhc_rms, mhc_init, mhc_branch, mhc_step,
        mhc_sum, rt_sigm, vec_add, axpby, rnorm_hh, rnorm_ghh, rres0, rstep, rcgls_u,
        rcgls_g, rpull, rgather,
    }
}

impl SolverContracts {
    pub fn new(bm: u32, bn: u32, sg: u32) -> Self {
        let g3 = GridKind::Tile3D { bx: bn, by: bm };
        let gtg = sg * 32;
        let bg = |name| {
            spec(
                name,
                sl![rd "a" F32, rd "b" F32, wr "c" F32],
                Belief,
                gtg,
                0,
                g3,
            )
        };
        let flat = |name, slots, tile| spec(name, slots, Belief, 256, 0, GridKind::Flat { tile });
        let t2 =
            |name, slots, bx, by| spec(name, slots, Belief, 256, 0, GridKind::Tile2D { bx, by });
        let rcsr = |name| {
            let slots = sl![rd "a" F32, rd "b" F32, rd "r_off" U32, rd "r_load" U32, wr "out" F32];
            spec(name, slots, Belief, gtg, 0, g3)
        };
        Self {
            spd_row: t2(
                "boep_spd_row_stats",
                sl![rd "mat" F32, wr "row_stats" F32],
                1,
                1,
            ),
            spd_red: flat(
                "boep_spd_reduce",
                sl![rd "row_stats" F32, wr "mat_stats" F32],
                1,
            ),
            spd_app: flat(
                "boep_spd_apply",
                sl![rd "src" F32, rd "mat_stats" F32, wr "dst" F32, wr "p_buf" F32],
                256,
            ),
            bgemm_nn: bg("boep_bgemm_nn_f32"),
            bgemm_nt: bg("boep_bgemm_nt_f32"),
            bgemm_tn: bg("boep_bgemm_tn_f32"),
            norm_hh: t2(
                "boep_cgls_norm_hh",
                sl![rd "x" F16, rd "y" F16, wr "x_hat" F32, wr "r" F32],
                1,
                1,
            ),
            norm_hf: t2(
                "boep_cgls_norm_hf",
                sl![rd "x" F16, rd "y" F32, wr "x_hat" F32, wr "r" F32],
                1,
                1,
            ),
            res0: t2(
                "boep_cgls_res0",
                sl![rw "r" F32, rd "u" F32, wr "r2" F32, wr "y2" F32],
                64,
                1,
            ),
            step_r: t2(
                "boep_cgls_step_r",
                sl![rw "r" F32, rd "u" F32, rw "r2" F32, rd "y2" F32, wr "alpha" F32],
                64,
                1,
            ),
            upd_p: t2(
                "boep_cgls_upd_p",
                sl![
                    rd "g" F32, rw "p" F32, rd "r2" F32, rd "y2" F32, rw "g2" F32,
                    wr "alpha" F32, rd "z" F32
                ],
                1,
                1,
            ),
            upd_b: flat(
                "boep_cgls_upd_b",
                sl![rw "b_mat" F32, rd "p" F32, rd "alpha" F32],
                256,
            ),
            rms_pull: flat(
                "boep_rms_pull_gen",
                sl![rd "dx" F32, rd "x_norm" F16, rd "weights" F16, rd "inv_rms" F32, wr "dm_out" F32],
                1,
            ),
            unrope: flat(
                "boep_unrope_gen",
                sl![rd "y_qkv" F16, rd "phases" F32, wr "y_pre" F16],
                1,
            ),
            mhc_rms: flat(
                "boep_mhc_inv_rms",
                sl![rd "streams" F16, rd "coefs" F32, wr "inv_rms" F32],
                1,
            ),
            mhc_init: flat(
                "boep_mhc_init_streams",
                sl![rd "dm" F32, wr "streams" F32],
                256,
            ),
            mhc_branch: flat(
                "boep_mhc_branch_msg",
                sl![rd "streams" F32, rd "coefs" F32, wr "branch" F32],
                256,
            ),
            mhc_step: flat(
                "boep_mhc_stream_step",
                sl![rd "streams_in" F32, rd "dm" F32, rd "coefs" F32, wr "streams_out" F32],
                256,
            ),
            mhc_sum: flat(
                "boep_mhc_sum_streams",
                sl![rd "streams" F32, wr "dx_in" F32],
                256,
            ),
            rt_sigm: flat(
                "boep_router_sigm_scale",
                sl![rd "rt_tgt" F32, rd "scores" F16, wr "out" F32],
                256,
            ),
            vec_add: flat("boep_vec_add_f32", sl![rw "dst" F32, rd "src" F32], 256),
            axpby: flat(
                "boep_axpby_f32",
                sl![rd "x" F32, rd "y" F32, wr "dst" F32],
                256,
            ),
            rnorm_hh: t2(
                "boep_cgls_norm_r_hh",
                sl![
                    rd "x" F16, rd "y" F16, rd "r_off" U32, rd "r_load" U32, rd "r_tok" U32,
                    wr "x_hat" F32, wr "r" F32
                ],
                1,
                1,
            ),
            rnorm_ghh: t2(
                "boep_cgls_norm_r_ghh",
                sl![
                    rd "x" F16, rd "y" F16, rd "r_off" U32, rd "r_load" U32, rd "r_tok" U32,
                    wr "x_hat" F32, wr "r" F32
                ],
                1,
                1,
            ),
            rres0: t2(
                "boep_cgls_res0_r",
                sl![
                    rw "r" F32, rd "u" F32, rd "r_off" U32, rd "r_load" U32, wr "r2" F32,
                    wr "y2" F32
                ],
                64,
                1,
            ),
            rstep: t2(
                "boep_cgls_step_r_r",
                sl![
                    rw "r" F32, rd "u" F32, rd "r_off" U32, rd "r_load" U32, rw "r2" F32,
                    rd "y2" F32, wr "alpha" F32
                ],
                64,
                1,
            ),
            rcgls_u: rcsr("boep_cgls_u_routed"),
            rcgls_g: rcsr("boep_cgls_g_routed"),
            rpull: rcsr("boep_kacz_pull_routed"),
            rgather: flat(
                "boep_routed_gather_add",
                sl![rd "src" F32, rd "r_rows" U32, rw "dst" F32],
                1,
            ),
        }
    }
}

contract_set! {
    /// Verified contracts for all 18 BO-EP belief kernels (`boep_belief.metal`).
    BeliefContracts {
        init, pg_tile, pg_csr, fn_prec, prec_ema, polya, cast_h16, col_sq, rsq_h16, rsq_f32,
        diag_inv, gram_ema, msg_ema, diag_rows, kron_left, kron_right, kron_rms, kron_apply,
    }
}

impl BeliefContracts {
    pub fn new(kron_bm: u32, kron_bn: u32, kron_sg: u32, ro_p_h16: bool) -> Self {
        let p = p_fmt(ro_p_h16);
        let pr = |n| slot(n, p.0, p.1, Access::Read);
        let flat =
            |name, slots, tile, smem| spec(name, slots, Belief, 256, smem, GridKind::Flat { tile });
        let rsq = |name, elem| {
            let slots = vec![
                rd("src", elem),
                rd("r_off", Elem::U32),
                rd("r_load", Elem::U32),
                rw("out_d", Elem::F32),
            ];
            spec(
                name,
                slots,
                Belief,
                256,
                1024,
                GridKind::Tile2D { bx: 64, by: 1 },
            )
        };
        let ktg = kron_sg * 32;
        let kg = GridKind::Tile2D {
            bx: kron_bn,
            by: kron_bm,
        };
        Self {
            init: flat(
                "boep_init_master",
                sl![rd "weights" F16, wr "master" F32, wr "msg" F32],
                256,
                0,
            ),
            pg_tile: flat(
                "boep_pg_prec_tile",
                sl![pr "p_tile", rw "prec_ro" F32],
                64,
                1024,
            ),
            pg_csr: flat(
                "boep_pg_csr_prec",
                sl![
                    rw "prec_ro" F32, rd "uniq" U32, rd "off" U32, rd "cnt" U32, rd "rows" U32,
                    rd "losses" F32
                ],
                256,
                0,
            ),
            fn_prec: flat(
                "boep_fn_prec",
                sl![
                    rd "weights" F16, rd "x_ro" F16, rd "delta" F32, rw "g_fn" F32,
                    rw "prec_fn" F32
                ],
                256,
                0,
            ),
            prec_ema: flat(
                "boep_prec_ema",
                sl![rd "batch_p" F32, rw "ema_p" F32],
                256,
                0,
            ),
            polya: flat(
                "boep_polya_apply",
                sl![
                    wr "weights" F16, rw "master" F32, rw "msg" F32, rd "grad" F32,
                    rd "prec_ema" F32
                ],
                256,
                0,
            ),
            cast_h16: flat("boep_cast_h16", sl![rd "src" F32, wr "dst" F16], 256, 0),
            col_sq: flat("boep_col_sq", sl![rd "src" F32, rw "out_d" F32], 64, 1024),
            rsq_h16: rsq("boep_routed_sq_h16", Elem::F16),
            rsq_f32: rsq("boep_routed_sq_f32", Elem::F32),
            diag_inv: flat(
                "boep_diag_inv",
                sl![rd "batch_d" F32, rw "ema_d" F32, wr "inv_d" F32],
                1,
                1024,
            ),
            gram_ema: flat(
                "boep_gram_ema",
                sl![rd "batch_g" F32, rw "ema_g" F32, wr "a_work" F32],
                256,
                0,
            ),
            msg_ema: flat("boep_msg_ema", sl![rd "raw_g" F32, rw "msg" F32], 1024, 0),
            diag_rows: flat(
                "boep_diag_rows",
                sl![rd "msg" F32, rd "inv_left" F32, wr "out_m" F32],
                1024,
                0,
            ),
            kron_left: spec(
                "boep_kron_left",
                sl![rd "inv_x" F32, rd "msg" F32, wr "out_m" F32],
                Belief,
                ktg,
                0,
                GridKind::Tile3D {
                    bx: kron_bn,
                    by: kron_bm,
                },
            ),
            kron_right: spec(
                "boep_kron_right",
                sl![rd "src" F32, rd "inv_r" F32, wr "out_m" F32],
                Belief,
                ktg,
                0,
                kg,
            ),
            kron_rms: flat(
                "boep_kron_rms",
                sl![rd "dir" F32, rd "inv_right" F32, wr "rms_out" F32],
                1,
                1024,
            ),
            kron_apply: flat(
                "boep_kron_apply",
                sl![
                    wr "weights" F16, rw "master" F32, rd "dir" F32, rd "inv_right" F32,
                    rd "rms_buf" F32
                ],
                256,
                0,
            ),
        }
    }
}

contract_set! {
    /// Verified contracts for all 25 width-generic BO-EP dense kernels (`boep_dense.metal`).
    DenseContracts {
        embed, rms_fwd, lin_hh, lin_hf, rope_fwd, attn_fwd, swiglu_fwd, res_add, em_q, em_kv,
        cell, cross_hf, gram_hh, ro_logits, ro_lse, ro_exp, ro_del, del_acc, ro_lbl, ro_grd,
        grd_acc, lbl_acc, in_acc, neg_h16, scale_f32,
    }
}

impl DenseContracts {
    pub fn new(
        bgemm: (u32, u32, u32),
        del: (u32, u32, u32),
        grd: (u32, u32, u32),
        ro_p_h16: bool,
    ) -> Self {
        use Access::{ReadWriteUnique as Acc, WriteUnique as Set};
        let p = p_fmt(ro_p_h16);
        let h = (Elem::F16, Scale::UNIT);
        let pw = |n| slot(n, p.0, p.1, Access::WriteUnique);
        let flat = |name, slots, tile| spec(name, slots, Belief, 256, 0, GridKind::Flat { tile });
        let lin = |name, out_el| {
            let slots = vec![rd("x", Elem::F16), rd("w", Elem::F16), wr("y", out_el)];
            let grid = GridKind::Tile2D {
                bx: bgemm.1,
                by: bgemm.0,
            };
            spec(name, slots, Belief, bgemm.2 * 32, 0, grid)
        };
        let attn = |name, slots| {
            spec(
                name,
                slots,
                Belief,
                128,
                0,
                GridKind::Tile2D { bx: 32, by: 1 },
            )
        };
        let wide = |name, slots| {
            spec(
                name,
                slots,
                Belief,
                128,
                0,
                GridKind::Tile2D { bx: 64, by: 32 },
            )
        };
        Self {
            embed: flat(
                "boep_embed_gather_gen",
                sl![rd "w" F16, rd "toks" U32, wr "x" F16],
                1,
            ),
            rms_fwd: flat(
                "boep_rms_fwd_gen",
                sl![rd "x" F16, rd "w" F16, wr "xn" F16, wr "ir" F32],
                1,
            ),
            lin_hh: lin("boep_lin_fwd_hh", Elem::F16),
            lin_hf: lin("boep_lin_fwd_hf", Elem::F32),
            rope_fwd: flat("boep_rope_fwd_gen", sl![rw "qkv" F16, rd "ph" F32], 1),
            attn_fwd: attn(
                "boep_dense_attn_fwd",
                sl![rd "qkv" F16, wr "xo" F16, wr "lse" F32],
            ),
            swiglu_fwd: flat("boep_swiglu_fwd_gen", sl![rd "pre" F32, wr "act" F16], 256),
            res_add: flat(
                "boep_res_add_gen",
                sl![rd "a" F16, rd "b" F16, wr "dst" F16],
                256,
            ),
            em_q: attn(
                "boep_em_q_dense",
                sl![
                    rd "qkv" F16, rd "xo" F16, rd "do" F32, rd "lse" F32, rd "ph" F32,
                    wr "dqkv" F32, wr "qdot" F32
                ],
            ),
            em_kv: attn(
                "boep_em_kv_dense",
                sl![
                    rd "qkv" F16, rd "do" F32, rd "lse" F32, rd "qdot" F32, rd "ph" F32,
                    rw "dqkv" F32
                ],
            ),
            cell: spec(
                "boep_cell",
                sl![rd "pre" F32, rd "act" F16, rd "da" F32, wr "dp" F32],
                Gemm,
                256,
                0,
                GridKind::Flat { tile: 4 },
            ),
            cross_hf: wide(
                "boep_cross_hf_gen",
                sl![rd "x" F16, rd "dy" F32, rw "c" F32],
            ),
            gram_hh: wide("boep_gram_hh_gen", sl![rd "x" F16, rw "g" F32]),
            ro_logits: lin("boep_ro_logits_gen", Elem::F16),
            ro_lse: flat(
                "boep_ro_lse_gen",
                sl![rd "log" F16, rd "lbl" U32, wr "lse" F32, wr "loss" F32],
                1,
            ),
            ro_exp: spec(
                "boep_ro_exp_gen",
                sl![rd "log" F16, rd "lse" F32, pw "p"],
                Belief,
                256,
                0,
                GridKind::Tile2D { bx: 1024, by: 1 },
            ),
            ro_del: mm("boep_ro_delta_gen", Belief, p, h, Set, del),
            del_acc: mm("boep_ro_delta_gen_acc", Belief, p, h, Acc, del),
            ro_lbl: flat(
                "boep_ro_add_lbl_gen",
                sl![rw "delta" F32, rd "w" F16, rd "lbl" U32],
                1,
            ),
            ro_grd: mm("boep_ro_grad_gen", Belief, h, p, Set, grd),
            grd_acc: mm("boep_ro_grad_gen_acc", Belief, h, p, Acc, grd),
            lbl_acc: flat(
                "boep_lbl_accum_gen",
                sl![
                    rw "g_ro" F32, rd "uniq" U32, rd "x_ro" F16, rd "off" U32, rd "cnt" U32,
                    rd "rows" U32
                ],
                1,
            ),
            in_acc: flat(
                "boep_in_accum_gen",
                sl![
                    rw "g_ro" F32, rd "uniq" U32, rd "dx_in" F32, rd "off" U32, rd "cnt" U32,
                    rd "rows" U32
                ],
                1,
            ),
            neg_h16: flat("boep_neg_h16_gen", sl![rd "src" F16, wr "dst" F16], 256),
            scale_f32: flat("boep_scale_f32_gen", sl![rw "buf" F32], 256),
        }
    }
}

contract_set! {
    /// Verified contracts for routed MoE, readout tail, and chain dispatches
    /// (`bayes_op.metal`, `wake.metal`, `boep_tensorops.metal`).
    RoutedContracts {
        projp, lacc, tgat, inacc, cell, em_rt, cross, gemm, t_cross, rdg, rxz,
        rxz_ema, rbs, rpull, rcell, rgug,
    }
}

impl RoutedContracts {
    pub fn new() -> Self {
        let g = |name, slots, threads, grid| spec(name, slots, Gemm, threads, 0, grid);
        let flat = GridKind::Flat { tile: 1 };
        let t2 = |b| GridKind::Tile2D { bx: b, by: b };
        let t2w = GridKind::Tile2D { bx: 64, by: 32 };
        let t3 = GridKind::Tile3D { bx: 32, by: 32 };
        let t3r = GridKind::Tile3D { bx: 32, by: 1 };
        Self {
            projp: g(
                "boep_proj_perp",
                sl![rw "delta" F32, rd "x_ro" F16, rd "w" F16, rd "lbl" U32],
                256,
                flat,
            ),
            lacc: g(
                "boep_lbl_accum",
                sl![
                    rw "g_ro" F32, rd "uniq" U32, rd "x_ro" F16, rd "off" U32, rd "cnt" U32,
                    rd "rows" U32
                ],
                256,
                flat,
            ),
            tgat: g(
                "boep_tok_gather",
                sl![rd "w" F16, rd "toks" U32, wr "x0" F16],
                256,
                flat,
            ),
            inacc: g(
                "boep_in_accum",
                sl![
                    rw "g_ro" F32, rd "uniq" U32, rd "dx_in" F32, rd "off" U32, rd "cnt" U32,
                    rd "rows" U32
                ],
                256,
                flat,
            ),
            cell: g(
                "boep_cell_h16",
                sl![rd "pre" F16, rd "act" F16, rd "da" F32, wr "dp" F32],
                256,
                GridKind::Flat { tile: 4 },
            ),
            em_rt: g(
                "em_router_tgt",
                sl![
                    rd "r_out" F16, rd "r_rows" U32, rd "r_exp" U32, rd "r_rwt" F16,
                    rd "branch" F32, wr "rt_tgt" F32
                ],
                128,
                flat,
            ),
            cross: g(
                "boep_tcross_hf",
                sl![rd "a" F16, rd "b" F32, rw "c" F32],
                128,
                t2w,
            ),
            gemm: g(
                "boep_tgemm_ff",
                sl![rd "a" F32, rd "b" F32, wr "c" F32],
                128,
                t2w,
            ),
            t_cross: g(
                "boep_tcross_hh",
                sl![rd "a" F16, rd "b" F16, rw "c" F32],
                128,
                t2(64),
            ),
            rdg: g(
                "boep_rdown_grad_h16",
                sl![
                    rd "r_act" F16, rd "r_off" U32, rd "r_load" U32, rd "r_tok" U32,
                    rd "r_wt" F16, rd "delta" F16, rw "acc_rd" F32
                ],
                128,
                t3,
            ),
            rxz: g(
                "boep_rxz",
                sl![
                    rd "x_ro" F16, rd "r_act" F16, rd "r_off" U32, rd "r_load" U32,
                    rd "r_tok" U32, rw "batch" F32, rw "load_tot" U32
                ],
                128,
                t3,
            ),
            rxz_ema: g(
                "boep_rxz_ema",
                sl![rd "batch" F32, rd "load_tot" U32, rw "ema" F32, rw "seen" U32],
                256,
                flat,
            ),
            rbs: g(
                "boep_rb_solve",
                sl![rd "inv_ro" F32, rd "ema" F32, wr "b_out" F32],
                128,
                GridKind::Tile3D { bx: 64, by: 64 },
            ),
            rpull: g(
                "boep_rpull_dir",
                sl![
                    rd "delta" F32, rd "b_op" F32, rd "r_off" U32, rd "r_load" U32,
                    rd "r_tok" U32, rd "r_wt" F16, wr "r_act_tgt" F32
                ],
                128,
                t3r,
            ),
            rcell: g(
                "boep_rcell_h16",
                sl![
                    rd "r_pre_gu" F16, rd "r_act" F16, rd "r_act_tgt" F32, rd "r_off" U32,
                    rd "r_load" U32, wr "r_gu_tgt" F16
                ],
                256,
                GridKind::Tile2D { bx: 16, by: 1 },
            ),
            rgug: g(
                "boep_rgu_grad",
                sl![
                    rd "x_moe" F16, rd "r_gu_tgt" F32, rd "r_off" U32, rd "r_load" U32,
                    rd "r_tok" U32, rw "acc_rgu" F32
                ],
                128,
                t3,
            ),
        }
    }
}

impl Default for RoutedContracts {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_exact() {
        assert_eq!(Scale::UNIT.factor(), 1.0);
        assert_eq!(Scale::PRESCALE.factor(), 16_384.0);
        assert_eq!(Scale::PRESCALE.inv().factor(), 1.0 / 16_384.0);
        assert_eq!(Scale::PRESCALE.mul(Scale::PRESCALE.inv()), Scale::UNIT);
    }

    #[test]
    fn readout_verify() {
        let m4 = HardwareCaps::apple_gpu(10, 120, 32_768);
        let h16 = readout_contracts((64, 128, 8), (32, 128, 4), (64, 64, 4), true);
        let bf16 = readout_contracts((64, 64, 4), (64, 64, 4), (64, 64, 4), false);
        assert!(h16.verify(m4).is_ok());
        assert!(bf16.verify(m4).is_ok());
        assert!(SolverContracts::new(32, 64, 4).verify(m4).is_ok());
        assert!(BeliefContracts::new(32, 64, 4, true).verify(m4).is_ok());
        assert!(
            DenseContracts::new((32, 64, 4), (32, 128, 4), (64, 64, 4), true)
                .verify(m4)
                .is_ok()
        );
        assert!(RoutedContracts::new().verify(m4).is_ok());
        assert_eq!(h16.contracts[0].imm_mask(), (1 << 0) | (1 << 2));
        assert_eq!(h16.contracts[1].imm_mask(), (1 << 0) | (1 << 1) | (1 << 3));
        assert_eq!(h16.contracts[2].imm_mask(), (1 << 0) | (1 << 1) | (1 << 4));
        assert_eq!(h16.contracts[3].imm_mask(), (1 << 0) | (1 << 1) | (1 << 4));
        assert_eq!(h16.contracts[4].slots[2].scale, Scale::PRESCALE);
    }

    #[test]
    fn scale_drift() {
        let mut g = readout_contracts((64, 128, 8), (32, 128, 4), (64, 64, 4), true);
        g.contracts[6].slots[1].scale = Scale::UNIT;
        assert_eq!(
            g.verify(HardwareCaps::apple_gpu(10, 120, 32_768)),
            Err("edge power-of-two scale mismatch")
        );
    }
}
