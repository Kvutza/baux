use super::super::emit::{SpecBag, kstep, make_view};
use super::super::opt_ops::{OptMode, ada_bscale, ada_scale, block_sum, row_ssq, vec_sum};
use super::super::opt_sub;
use alloc::string::String;
use alloc::vec;
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::target::{State, Target};
use baux_ir::uop::DType;
use baux_semantics::arena::{ArenaLane, BlockLayout};

/// Architecture-agnostic matrix optimizer specification shared by dense
/// Transformers, discontinuous Moreau networks, `mHC-4`, and streaming plans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptSpec {
    pub mode: OptMode,
    pub polar_steps: u32,
    /// Low-rank spike basis dimension for `KronPolar`, `KronDiag`,
    /// `NewtonPolar`, `RmtPolar`, and `RelFaml`.
    pub spike_rank: u32,
    /// Full-rank orthogonal strip height `b` (`4..=32`) for `StripPolar`.
    pub strip_width: u32,
    pub momentum: f32,
    pub secant: f32,
    pub curv_beta: f32,
    pub mona_beta: Option<f32>,
    pub decay: f32,
    pub ridge: f32,
    pub ada_ns: bool,
    pub metric_gs: bool,
    pub gemm_dtype: Option<DType>,
}

impl OptSpec {
    /// Returns a copy with `mode` replaced (e.g. MoE expert policy override).
    #[must_use]
    pub const fn with_mode(mut self, mode: OptMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns whether single-matrix bi-diagonal MND is enabled by default for
    /// `self.mode`.
    #[must_use]
    pub const fn default_mnd(self) -> bool {
        matches!(
            self.mode,
            OptMode::MndDiag | OptMode::MndPolar | OptMode::RelFaml
        )
    }
}

/// Persistent SSA handles for `0-W^T` Dual Block Kaczmarz forward operator
/// identification (`BayesOp.op_exact`, `KaczVel`), orthogonal to optimizer
/// conditioning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KaczSlot {
    pub op: ValId,
    pub vel: Option<ValId>,
}

/// Persistent bi-diagonal MND row/column variance handles (`[PGO26]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MndSlots {
    pub row_v: ValId,
    pub col_v: ValId,
}

/// Algebraic per-mode conditioning state for one matrix parameter (or batched
/// expert stack). Makes illegal buffer combinations unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CondState {
    /// Diagonal column precision (`OptMode::Polya`).
    Polya { prec: ValId },
    /// Rectangular Polar Express (`OptMode::Polar`), optionally with `AdaNs`.
    Polar { ada_c: Option<ValId> },
    /// Bi-diagonal MND around Polar Express (`OptMode::MndPolar`).
    MndPolar { mnd: MndSlots, ada_c: Option<ValId> },
    /// Pure bi-diagonal MND without Newton--Schulz (`OptMode::MndDiag`).
    MndDiag { mnd: MndSlots },
    /// Two-sided `[FTU23]` `SpikeWhitener` + Polar (`OptMode::KronPolar`).
    KronPolar {
        left: opt_sub::SpikeSlots,
        right: opt_sub::SpikeSlots,
        ada_c: Option<ValId>,
    },
    /// Two-sided `[FTU23]` `SpikeWhitener` + RMS (`OptMode::KronDiag`).
    KronDiag {
        left: opt_sub::SpikeSlots,
        right: opt_sub::SpikeSlots,
    },
    /// Input-side `[FTU23]` `SpikeWhitener` + Polar (`OptMode::NewtonPolar`).
    NewtonPolar {
        left: opt_sub::SpikeSlots,
        ada_c: Option<ValId>,
    },
    /// Zero `D x D`-inversion RMT Relativistic Polar (`OptMode::RmtPolar`).
    RmtPolar { rmt: opt_sub::RmtSlots },
    /// Sub-cubic Relativistic Spiked FAML (`OptMode::RelFaml`), with optional
    /// single-matrix bi-diagonal MND (omitted on stacked MoE experts).
    RelFaml {
        rmt: opt_sub::RmtSlots,
        ada_c: ValId,
        prev_cross: ValId,
        mnd: Option<MndSlots>,
    },
    /// Stateless factored Hadamard Strip-Polar (`OptMode::StripPolar`):
    /// `strip = Some(..)` lowers factored Hadamard; `None` falls back to Polar.
    StripPolar {
        strip: Option<opt_sub::StripSlots>,
        ada_c: Option<ValId>,
    },
    /// Zero-lag Spiked-Block Relativistic Polar (`OptMode::PolyPolar`), with
    /// optional single-side `[FTU23]` forward input whitening (`spike`) on
    /// dense (`batch == 1`) matrices.
    PolyPolar {
        poly: opt_sub::PolySlots,
        spike: Option<opt_sub::SpikeSlots>,
    },
}

impl CondState {
    /// Single source of truth for the effective [`OptMode`] of this state.
    #[must_use]
    pub const fn mode(self) -> OptMode {
        match self {
            Self::Polya { .. } => OptMode::Polya,
            Self::Polar { .. } => OptMode::Polar,
            Self::MndPolar { .. } => OptMode::MndPolar,
            Self::MndDiag { .. } => OptMode::MndDiag,
            Self::KronPolar { .. } => OptMode::KronPolar,
            Self::KronDiag { .. } => OptMode::KronDiag,
            Self::NewtonPolar { .. } => OptMode::NewtonPolar,
            Self::RmtPolar { .. } => OptMode::RmtPolar,
            Self::RelFaml { .. } => OptMode::RelFaml,
            Self::StripPolar { .. } => OptMode::StripPolar,
            Self::PolyPolar { .. } => OptMode::PolyPolar,
        }
    }

    #[must_use]
    pub const fn mnd(self) -> Option<MndSlots> {
        match self {
            Self::MndPolar { mnd, .. } | Self::MndDiag { mnd } => Some(mnd),
            Self::RelFaml { mnd, .. } => mnd,
            _ => None,
        }
    }

    #[must_use]
    pub const fn ada_c(self) -> Option<ValId> {
        match self {
            Self::Polar { ada_c }
            | Self::MndPolar { ada_c, .. }
            | Self::KronPolar { ada_c, .. }
            | Self::NewtonPolar { ada_c, .. }
            | Self::StripPolar { ada_c, .. } => ada_c,
            Self::RelFaml { ada_c, .. } => Some(ada_c),
            Self::Polya { .. }
            | Self::MndDiag { .. }
            | Self::KronDiag { .. }
            | Self::RmtPolar { .. }
            | Self::PolyPolar { .. } => None,
        }
    }

    #[must_use]
    pub const fn rmt(self) -> Option<opt_sub::RmtSlots> {
        match self {
            Self::RmtPolar { rmt } | Self::RelFaml { rmt, .. } => Some(rmt),
            Self::PolyPolar { poly, .. } => Some(poly.rmt),
            _ => None,
        }
    }

    #[must_use]
    pub const fn strip(self) -> Option<opt_sub::StripSlots> {
        match self {
            Self::StripPolar { strip, .. } => strip,
            _ => None,
        }
    }

    #[must_use]
    pub const fn prev_cross(self) -> Option<ValId> {
        match self {
            Self::RelFaml { prev_cross, .. } => Some(prev_cross),
            _ => None,
        }
    }

    #[must_use]
    pub const fn prec(self) -> Option<ValId> {
        match self {
            Self::Polya { prec } => Some(prec),
            _ => None,
        }
    }

    #[must_use]
    pub const fn spikes(self) -> (Option<opt_sub::SpikeSlots>, Option<opt_sub::SpikeSlots>) {
        match self {
            Self::KronPolar { left, right, .. } | Self::KronDiag { left, right } => {
                (Some(left), Some(right))
            }
            Self::NewtonPolar { left, .. } => (Some(left), None),
            Self::PolyPolar { spike, .. } => (spike, None),
            _ => (None, None),
        }
    }
}

/// Persistent SSA handles for one matrix parameter (or batched stack of
/// `matrices` independent `[mat_rows, out_dim]` matrices with stacked height
/// `in_dim = matrices * mat_rows`), separating optimizer state (`cond`) from
/// optional `0-W^T` Kaczmarz credit assignment (`kacz`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatSlot {
    pub matrices: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub residual: bool,
    pub w: ValId,
    pub mom: ValId,
    pub mona: Option<ValId>,
    pub cond: CondState,
    pub kacz: Option<KaczSlot>,
}

impl MatSlot {
    /// Effective [`OptMode`] derived directly from `self.cond`.
    #[must_use]
    pub const fn mode(self) -> OptMode {
        self.cond.mode()
    }

    /// Per-matrix input row count `in_dim / matrices`.
    #[must_use]
    pub const fn mat_rows(self) -> u32 {
        self.in_dim / if self.matrices == 0 { 1 } else { self.matrices }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MatFlags {
    pub(crate) residual: bool,
    pub(crate) mnd: bool,
    pub(crate) kacz: bool,
    pub(crate) kacz_vel: bool,
}

fn alloc_mnd(b: PlanBuilder, in_dim: u32, out_dim: u32) -> Result<(PlanBuilder, MndSlots), String> {
    let vr = make_view(&[u64::from(in_dim)], "mat_r")?;
    let vc = make_view(&[u64::from(out_dim)], "mat_c")?;
    let (b, row_v) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, col_v) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
    Ok((b, MndSlots { row_v, col_v }))
}

fn alloc_ada(b: PlanBuilder, batch: u32, on: bool) -> Result<(PlanBuilder, Option<ValId>), String> {
    if !on {
        return Ok((b, None));
    }
    let va = make_view(&[u64::from(batch)], "mat_ac")?;
    let (b, ac) = b.persistent(BlockLayout::f32(), va, Sharding::Replicated);
    Ok((b, Some(ac)))
}

fn alloc_rfcond(
    b: PlanBuilder,
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    m_rows: u32,
    opt: OptSpec,
    with_mnd: bool,
) -> Result<(PlanBuilder, CondState), String> {
    let vw = make_view(&[u64::from(in_dim), u64::from(out_dim)], "mat_pc")?;
    let va = make_view(&[u64::from(batch)], "mat_ac")?;
    let (b, prev_cross) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, mnd) = if with_mnd {
        let (b, m) = alloc_mnd(b, in_dim, out_dim)?;
        (b, Some(m))
    } else {
        (b, None)
    };
    let (b, rmt) = opt_sub::alloc_rmt(b, batch, m_rows, out_dim, opt.spike_rank)?;
    let (b, ada_c) = b.persistent(BlockLayout::f32(), va, Sharding::Replicated);
    Ok((
        b,
        CondState::RelFaml {
            rmt,
            ada_c,
            prev_cross,
            mnd,
        },
    ))
}

fn alloc_spcond(
    b: PlanBuilder,
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    opt: OptSpec,
) -> Result<(PlanBuilder, CondState), String> {
    let (b, left) = opt_sub::alloc_spike(b, in_dim, opt.spike_rank)?;
    match opt.mode {
        OptMode::KronPolar => {
            let (b, right) = opt_sub::alloc_spike(b, out_dim, opt.spike_rank)?;
            let (b, ada_c) = alloc_ada(b, batch, opt.ada_ns)?;
            Ok((b, CondState::KronPolar { left, right, ada_c }))
        }
        OptMode::KronDiag => {
            let (b, right) = opt_sub::alloc_spike(b, out_dim, opt.spike_rank)?;
            Ok((b, CondState::KronDiag { left, right }))
        }
        _ => {
            let (b, ada_c) = alloc_ada(b, batch, opt.ada_ns)?;
            Ok((b, CondState::NewtonPolar { left, ada_c }))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn alloc_cond(
    b: PlanBuilder,
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    m_rows: u32,
    opt: OptSpec,
    with_mnd: bool,
) -> Result<(PlanBuilder, CondState), String> {
    match opt.mode {
        OptMode::Polya => {
            let vc = make_view(&[u64::from(out_dim)], "mat_c")?;
            let (b, prec) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
            Ok((b, CondState::Polya { prec }))
        }
        OptMode::Polar => {
            let (b, ada_c) = alloc_ada(b, batch, opt.ada_ns)?;
            Ok((b, CondState::Polar { ada_c }))
        }
        OptMode::MndPolar => {
            let (b, mnd) = alloc_mnd(b, in_dim, out_dim)?;
            let (b, ada_c) = alloc_ada(b, batch, opt.ada_ns)?;
            Ok((b, CondState::MndPolar { mnd, ada_c }))
        }
        OptMode::MndDiag => {
            let (b, mnd) = alloc_mnd(b, in_dim, out_dim)?;
            Ok((b, CondState::MndDiag { mnd }))
        }
        OptMode::KronPolar | OptMode::KronDiag | OptMode::NewtonPolar => {
            alloc_spcond(b, batch, in_dim, out_dim, opt)
        }
        OptMode::RmtPolar => {
            let (b, rmt) = opt_sub::alloc_rmt(b, batch, m_rows, out_dim, opt.spike_rank)?;
            Ok((b, CondState::RmtPolar { rmt }))
        }
        OptMode::RelFaml => alloc_rfcond(b, batch, in_dim, out_dim, m_rows, opt, with_mnd),
        OptMode::StripPolar => {
            let (b, strip) = opt_sub::alloc_strip(b, batch, m_rows, out_dim, opt.strip_width)?;
            let (b, ada_c) = alloc_ada(b, batch, opt.ada_ns && strip.is_none())?;
            Ok((b, CondState::StripPolar { strip, ada_c }))
        }
        OptMode::PolyPolar => {
            let (b, poly) =
                opt_sub::alloc_poly(b, batch, m_rows, out_dim, opt.spike_rank, opt.strip_width)?;
            let (b, spike) = if batch == 1 && m_rows >= 4 {
                let r = opt_sub::poly_srank(m_rows, opt.spike_rank);
                let (b, sp) = opt_sub::alloc_spike(b, m_rows, r)?;
                (b, Some(sp))
            } else {
                (b, None)
            };
            Ok((b, CondState::PolyPolar { poly, spike }))
        }
    }
}

fn alloc_kacz(
    b: PlanBuilder,
    in_dim: u32,
    out_dim: u32,
    with_kacz: bool,
    kacz_vel: bool,
) -> Result<(PlanBuilder, Option<KaczSlot>), String> {
    if !with_kacz {
        return Ok((b, None));
    }
    let vb = make_view(&[u64::from(out_dim), u64::from(in_dim)], "mat_kz")?;
    let (b, op) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
    let (b, vel) = if kacz_vel {
        let (b, kv) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
        (b, Some(kv))
    } else {
        (b, None)
    };
    Ok((b, Some(KaczSlot { op, vel })))
}

/// Allocates one [`MatSlot`] (`matrices = 1` for dense operators, `matrices =
/// E` for stacked MoE experts) with exact algebraic [`CondState`] buffers and
/// optional [`KaczSlot`] credit-assignment buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn alloc_mat(
    b: PlanBuilder,
    matrices: u32,
    in_dim: u32,
    out_dim: u32,
    opt: OptSpec,
    flags: MatFlags,
) -> Result<(PlanBuilder, MatSlot), String> {
    let batch = matrices.max(1);
    if !in_dim.is_multiple_of(batch) {
        return Err(format!(
            "matrix stack rows {in_dim} not divisible by matrices {batch}"
        ));
    }
    let vw = make_view(&[u64::from(in_dim), u64::from(out_dim)], "mat_w")?;
    let (b, w) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, mom) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, mona) = if opt.mona_beta.is_some() {
        let (b, em) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        (b, Some(em))
    } else {
        (b, None)
    };
    let (b, cond) = alloc_cond(b, batch, in_dim, out_dim, in_dim / batch, opt, flags.mnd)?;
    let (b, kacz) = alloc_kacz(b, in_dim, out_dim, flags.kacz, flags.kacz_vel)?;
    Ok((
        b,
        MatSlot {
            matrices: batch,
            in_dim,
            out_dim,
            residual: flags.residual,
            w,
            mom,
            mona,
            cond,
            kacz,
        },
    ))
}

fn init_mnd<T: Target>(st: &mut State<T>, slot: MatSlot, mnd: MndSlots) -> Result<(), T::Err> {
    st.write_f32(mnd.row_v, &vec![0.0f32; slot.in_dim as usize])?;
    st.write_f32(mnd.col_v, &vec![0.0f32; slot.out_dim as usize])
}

fn init_ada<T: Target>(
    st: &mut State<T>,
    slot: MatSlot,
    ada_c: Option<ValId>,
) -> Result<(), T::Err> {
    if let Some(ac) = ada_c {
        st.write_f32(ac, &vec![0.0f32; slot.matrices as usize])?;
    }
    Ok(())
}

fn init_optmnd<T: Target>(
    st: &mut State<T>,
    slot: MatSlot,
    mnd: Option<MndSlots>,
) -> Result<(), T::Err> {
    if let Some(m) = mnd {
        init_mnd(st, slot, m)?;
    }
    Ok(())
}

fn init_optstrip<T: Target>(
    st: &mut State<T>,
    strip: Option<opt_sub::StripSlots>,
) -> Result<(), T::Err> {
    if let Some(sp) = strip {
        opt_sub::init_strip(st, sp)?;
    }
    Ok(())
}

fn init_conds<T: Target>(st: &mut State<T>, slot: MatSlot, wlen: usize) -> Result<(), T::Err> {
    match slot.cond {
        CondState::Polya { prec } => st.write_f32(prec, &vec![1.0f32; slot.out_dim as usize]),
        CondState::Polar { ada_c } => init_ada(st, slot, ada_c),
        CondState::MndPolar { mnd, ada_c } => {
            init_mnd(st, slot, mnd)?;
            init_ada(st, slot, ada_c)
        }
        CondState::MndDiag { mnd } => init_mnd(st, slot, mnd),
        CondState::KronPolar { left, right, ada_c } => {
            opt_sub::init_spike(st, left)?;
            opt_sub::init_spike(st, right)?;
            init_ada(st, slot, ada_c)
        }
        CondState::KronDiag { left, right } => {
            opt_sub::init_spike(st, left)?;
            opt_sub::init_spike(st, right)
        }
        CondState::NewtonPolar { left, ada_c } => {
            opt_sub::init_spike(st, left)?;
            init_ada(st, slot, ada_c)
        }
        CondState::RmtPolar { rmt } => opt_sub::init_rmt(st, rmt),
        CondState::RelFaml {
            rmt,
            ada_c,
            prev_cross,
            mnd,
        } => {
            st.write_f32(prev_cross, &vec![0.0f32; wlen])?;
            init_optmnd(st, slot, mnd)?;
            opt_sub::init_rmt(st, rmt)?;
            init_ada(st, slot, Some(ada_c))
        }
        CondState::StripPolar { strip, ada_c } => {
            init_optstrip(st, strip)?;
            init_ada(st, slot, ada_c)
        }
        CondState::PolyPolar { poly, spike } => {
            if let Some(sp) = spike {
                opt_sub::init_spike(st, sp)?;
            }
            opt_sub::init_poly(st, poly)
        }
    }
}

/// Initializes all non-weight persistent buffers of one [`MatSlot`]
/// (conditioning state, optional MONA buffer, and optional Kaczmarz velocity).
/// Does not overwrite `w`, `mom`, or `kacz.op` (which callers initialize from
/// architecture-specific PRNG weight/operator schedules).
pub(crate) fn init_cond<T: Target>(st: &mut State<T>, slot: MatSlot) -> Result<(), T::Err> {
    let wlen = (slot.in_dim as usize) * (slot.out_dim as usize);
    if let Some(em) = slot.mona {
        st.write_f32(em, &vec![0.0f32; wlen])?;
    }
    if let Some(kz) = slot.kacz
        && let Some(kv) = kz.vel
    {
        st.write_f32(kv, &vec![0.0f32; wlen])?;
    }
    init_conds(st, slot, wlen)
}

/// Sums row energies within each of `m` independent matrices (`[m, n] -> [m]`).
/// Updates batched fitting-free `AdaNs` EMA scale `C_{t+1}[b] = beta * C_t[b] +
/// (1 - beta) * ||src_b||_F` directly on the post-momentum /
/// post-preconditioned matrix `src`, returning `(c_next, ssq)` for
/// zero-duplicate normalization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_bada(
    b: PlanBuilder,
    bag: SpecBag,
    batch: u32,
    m: u32,
    n: u32,
    beta: f32,
    src: ValId,
    c0: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag, ValId, ValId), String> {
    let (bag, s_rssq) = bag.def(row_ssq());
    let rows = batch.checked_mul(m).ok_or("ada row count overflow")?;
    let vr = make_view(&[u64::from(rows)], "bad_r")?;
    let vb = make_view(&[u64::from(batch)], "bad_b")?;
    let (nb, rsq) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let (nb, ssq) = nb.scratch(BlockLayout::f32(), vb, ArenaLane::Compute);
    let (nb, c1) = nb.linear(c0)?;
    let nb = nb.step(kstep(
        "row_ssq",
        s_rssq,
        vec![("m", rows), ("n", n)],
        vec![],
        vec![src],
        vec![rsq],
        true,
    ));
    if batch == 1 {
        let (bag, s_vs) = bag.def(vec_sum());
        let (bag, s_ada) = bag.def(ada_scale());
        let nb = nb
            .step(kstep(
                "vec_sum",
                s_vs,
                vec![("n", m)],
                vec![1.0],
                vec![rsq],
                vec![ssq],
                true,
            ))
            .step(kstep(
                "ada_scale",
                s_ada,
                vec![],
                vec![beta],
                vec![ssq, c0, gscale],
                vec![c1],
                true,
            ));
        return Ok((nb, bag, c1, ssq));
    }
    let (bag, s_bs) = bag.def(block_sum());
    let (bag, s_ada) = bag.def(ada_bscale());
    let nb = nb
        .step(kstep(
            "block_sum",
            s_bs,
            vec![("m", batch), ("n", m)],
            vec![],
            vec![rsq],
            vec![ssq],
            true,
        ))
        .step(kstep(
            "ada_bscale",
            s_ada,
            vec![("batch", batch)],
            vec![beta],
            vec![ssq, c0, gscale],
            vec![c1],
            true,
        ));
    Ok((nb, bag, c1, ssq))
}
