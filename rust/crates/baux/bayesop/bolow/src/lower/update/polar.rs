//! Pure-functional (`#![no_std]`) stage-composed matrix conditioning state
//! (`MetricState`, `SpecState`, `CondState`), allocator (`alloc_mat`),
//! initializer (`init_cond`), and `AdaNs` scale updater (`emit_bada`).

use super::super::emit::{SpecBag, kstep, make_view};
use super::super::opt_ops::{OptMode, ada_bscale, ada_scale, block_sum, row_ssq, vec_sum};
use super::super::opt_sub;
use super::super::tx::{BulkKind, MatrixTx, Metric, Mom, Post, Spectral};
use super::policy::ExpertOpt;
use ::executor::target::{State, Target};
use ::plan::plan::{PlanBuilder, Sharding, ValId};
use ::uop::uop::DType;
use alloc::string::String;
use alloc::vec;
use semantics::arena::{ArenaLane, BlockLayout};

/// Architecture-agnostic matrix optimizer specification shared by dense
/// Transformers, discontinuous Moreau networks, `mHC-4`, and streaming plans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OptSpec {
    pub mode: OptMode,
    pub expert_opt: ExpertOpt,
    pub polar_steps: u32,
    pub spike_rank: u32,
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
    pub lr_slot: u32,
    /// Optional explicit 4-stage transform (`Mom`, `Metric`, `Spectral`,
    /// `Post`). When `Some(tx)`, allocation and lowering execute `tx`
    /// verbatim with zero legacy `OptMode` switching.
    pub stages: Option<MatrixTx>,
}

impl OptSpec {
    #[must_use]
    pub const fn with_mode(mut self, mode: OptMode) -> Self {
        self.mode = mode;
        self.stages = None;
        self
    }

    #[must_use]
    pub const fn with_lrslot(mut self, lr_slot: u32) -> Self {
        self.lr_slot = lr_slot;
        self
    }

    #[must_use]
    pub const fn default_mnd(self) -> bool {
        if let Some(tx) = self.stages {
            return matches!(tx.metric, Metric::Bidiag { .. });
        }
        matches!(
            self.mode,
            OptMode::EquilDiag | OptMode::EquilPolar | OptMode::SecantSpiked
        )
    }

    /// Resolves this `OptSpec` into its exact 4-stage [`MatrixTx`]. Explicit
    /// `self.stages` is honored verbatim; legacy `OptMode` configs project
    /// cleanly to their exact historical stage composition.
    #[must_use]
    pub fn resolve_tx(self, batch: u32, m_rows: u32, with_mnd: bool) -> MatrixTx {
        if let Some(tx) = self.stages {
            return tx;
        }
        let mom = if let Some(smooth) = self.mona_beta {
            Mom::Mona {
                beta: self.momentum,
                smooth,
            }
        } else if matches!(self.mode, OptMode::SecantSpiked) {
            Mom::Secant {
                beta: self.momentum,
                alpha: self.secant,
            }
        } else {
            Mom::Ema {
                beta: self.momentum,
            }
        };
        let metric = match self.mode {
            OptMode::EquilPolar | OptMode::EquilDiag => Metric::Bidiag {
                beta: self.curv_beta,
            },
            OptMode::SecantSpiked if with_mnd => Metric::Bidiag {
                beta: self.curv_beta,
            },
            OptMode::NystromPolar | OptMode::NystromDiag => Metric::Kron {
                rank: self.spike_rank,
                beta: self.curv_beta,
                ridge: self.ridge,
            },
            OptMode::NystromLeft => Metric::Left {
                rank: self.spike_rank,
                beta: self.curv_beta,
                ridge: self.ridge,
            },
            OptMode::BlockPolar if batch == 1 && m_rows >= 4 => Metric::Left {
                rank: opt_sub::poly_srank(m_rows, self.spike_rank),
                beta: self.curv_beta,
                ridge: self.ridge,
            },
            OptMode::BlockPolar => Metric::Gauge,
            _ => Metric::Identity,
        };
        let spectral = match self.mode {
            OptMode::ColScale => Spectral::ColGamma {
                ridge: self.ridge,
                beta: self.curv_beta,
            },
            OptMode::EquilDiag | OptMode::NystromDiag => Spectral::SpecNorm,
            OptMode::Polar | OptMode::EquilPolar | OptMode::NystromPolar | OptMode::NystromLeft => {
                Spectral::Polar {
                    steps: self.polar_steps,
                }
            }
            OptMode::SpikedPolar => Spectral::Spiked {
                rank: self.spike_rank,
                bulk: BulkKind::Floor,
            },
            OptMode::SecantSpiked => Spectral::Spiked {
                rank: self.spike_rank,
                bulk: BulkKind::Cut,
            },
            OptMode::HadamardPolar => Spectral::Strip {
                width: self.strip_width,
            },
            OptMode::BlockPolar => Spectral::Block {
                rank: self.spike_rank,
                width: self.strip_width,
            },
        };
        let ada_beta = match spectral {
            Spectral::Spiked {
                bulk: BulkKind::Cut,
                ..
            } => Some(self.curv_beta),
            Spectral::Polar { .. } | Spectral::Strip { .. } if self.ada_ns => Some(self.curv_beta),
            _ => None,
        };
        MatrixTx {
            mom,
            metric,
            spectral,
            post: Post {
                ada_beta,
                tangent_proj: self.metric_gs,
                decay: self.decay,
                lr: 0.0025,
            },
        }
    }
}

/// Persistent SSA handles for weight-transport-free Dual Block Kaczmarz forward
/// operator identification (`BayesOp.op_exact`, `KaczVel`), orthogonal to
/// optimizer conditioning.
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

/// Orthogonal Stage-2 metric buffer state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricState {
    Identity,
    Bidiag(MndSlots),
    Left(opt_sub::SpikeSlots),
    Kron {
        left: opt_sub::SpikeSlots,
        right: opt_sub::SpikeSlots,
    },
    /// `None` when paired with `SpecState::Block` (which already carries its
    /// own `b_row`/`b_col` gauge tables inside `PolySlots`).
    Gauge(Option<opt_sub::GaugeSlots>),
}

/// Orthogonal Stage-3 spectral family buffer state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecState {
    ColGamma {
        prec: ValId,
    },
    SpecNorm,
    Polar,
    Spiked {
        rmt: opt_sub::RmtSlots,
        bulk: BulkKind,
    },
    Strip {
        strip: Option<opt_sub::StripSlots>,
    },
    Block {
        poly: opt_sub::PolySlots,
    },
}

/// Stage-composed conditioning state for one matrix parameter (or batched
/// expert stack). Replaces rigid 11-way mode enums with orthogonal `(metric,
/// spectral, ada_c, prev_cross)` handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CondState {
    pub mode: OptMode,
    pub metric: MetricState,
    pub spectral: SpecState,
    pub ada_c: Option<ValId>,
    pub prev_cross: Option<ValId>,
}

impl CondState {
    #[must_use]
    pub const fn mode(self) -> OptMode {
        self.mode
    }

    #[must_use]
    pub const fn mnd(self) -> Option<MndSlots> {
        match self.metric {
            MetricState::Bidiag(mnd) => Some(mnd),
            _ => None,
        }
    }

    #[must_use]
    pub const fn ada_c(self) -> Option<ValId> {
        self.ada_c
    }

    #[must_use]
    pub const fn rmt(self) -> Option<opt_sub::RmtSlots> {
        match self.spectral {
            SpecState::Spiked { rmt, .. } => Some(rmt),
            SpecState::Block { poly } => Some(poly.rmt),
            _ => None,
        }
    }

    #[must_use]
    pub const fn strip(self) -> Option<opt_sub::StripSlots> {
        match self.spectral {
            SpecState::Strip { strip } => strip,
            _ => None,
        }
    }

    #[must_use]
    pub const fn prev_cross(self) -> Option<ValId> {
        self.prev_cross
    }

    #[must_use]
    pub const fn prec(self) -> Option<ValId> {
        match self.spectral {
            SpecState::ColGamma { prec } => Some(prec),
            _ => None,
        }
    }

    #[must_use]
    pub const fn spikes(self) -> (Option<opt_sub::SpikeSlots>, Option<opt_sub::SpikeSlots>) {
        match self.metric {
            MetricState::Kron { left, right } => (Some(left), Some(right)),
            MetricState::Left(left) => (Some(left), None),
            _ => (None, None),
        }
    }
}

/// Persistent SSA handles for one matrix parameter (or batched stack of
/// `matrices` independent `[mat_rows, out_dim]` matrices with stacked height
/// `in_dim = matrices * mat_rows`).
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
    #[must_use]
    pub const fn mode(self) -> OptMode {
        self.cond.mode()
    }

    #[must_use]
    pub const fn mat_rows(self) -> u32 {
        self.in_dim / if self.matrices == 0 { 1 } else { self.matrices }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatFlags {
    pub residual: bool,
    pub mnd: bool,
    pub kacz: bool,
    pub kacz_vel: bool,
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

fn alloc_metric(
    b: PlanBuilder,
    batch: u32,
    in_dim: u32,
    out_dim: u32,
    m_rows: u32,
    metric: Metric,
    is_block: bool,
) -> Result<(PlanBuilder, MetricState), String> {
    match metric {
        Metric::Identity => Ok((b, MetricState::Identity)),
        Metric::Bidiag { .. } => {
            let (b, mnd) = alloc_mnd(b, in_dim, out_dim)?;
            Ok((b, MetricState::Bidiag(mnd)))
        }
        Metric::Left { rank, .. } => {
            let r = if rank == 0 {
                opt_sub::poly_srank(m_rows, 0)
            } else {
                rank
            };
            let (b, left) = opt_sub::alloc_spike(b, in_dim, r)?;
            Ok((b, MetricState::Left(left)))
        }
        Metric::Kron { rank, .. } => {
            let (b, left) = opt_sub::alloc_spike(b, in_dim, rank)?;
            let (b, right) = opt_sub::alloc_spike(b, out_dim, rank)?;
            Ok((b, MetricState::Kron { left, right }))
        }
        Metric::Gauge => {
            if is_block {
                Ok((b, MetricState::Gauge(None)))
            } else {
                let (b, gs) = opt_sub::alloc_gauge(b, batch, m_rows, out_dim)?;
                Ok((b, MetricState::Gauge(Some(gs))))
            }
        }
    }
}

fn alloc_spectral(
    b: PlanBuilder,
    batch: u32,
    out_dim: u32,
    m_rows: u32,
    spectral: Spectral,
) -> Result<(PlanBuilder, SpecState), String> {
    match spectral {
        Spectral::ColGamma { .. } => {
            let vc = make_view(&[u64::from(out_dim)], "mat_c")?;
            let (b, prec) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
            Ok((b, SpecState::ColGamma { prec }))
        }
        Spectral::SpecNorm => Ok((b, SpecState::SpecNorm)),
        Spectral::Polar { .. } => Ok((b, SpecState::Polar)),
        Spectral::Spiked { rank, bulk } => {
            let (b, rmt) = opt_sub::alloc_rmt(b, batch, m_rows, out_dim, rank)?;
            Ok((b, SpecState::Spiked { rmt, bulk }))
        }
        Spectral::Strip { width } => {
            let (b, strip) = opt_sub::alloc_strip(b, batch, m_rows, out_dim, width)?;
            Ok((b, SpecState::Strip { strip }))
        }
        Spectral::Block { rank, width } => {
            let (b, poly) = opt_sub::alloc_poly(b, batch, m_rows, out_dim, rank, width)?;
            Ok((b, SpecState::Block { poly }))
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
    let tx = opt.resolve_tx(batch, m_rows, with_mnd);
    let is_block = matches!(tx.spectral, Spectral::Block { .. });
    let (b, prev_cross) = if matches!(tx.mom, Mom::Secant { .. }) {
        let vw = make_view(&[u64::from(in_dim), u64::from(out_dim)], "mat_pc")?;
        let (b, pc) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        (b, Some(pc))
    } else {
        (b, None)
    };
    let (b, metric) = alloc_metric(b, batch, in_dim, out_dim, m_rows, tx.metric, is_block)?;
    let (b, spectral) = alloc_spectral(b, batch, out_dim, m_rows, tx.spectral)?;
    let need_ada = match spectral {
        SpecState::Spiked {
            bulk: BulkKind::Cut,
            ..
        } => true,
        SpecState::Polar => tx.post.ada_beta.is_some(),
        SpecState::Strip { strip: None } => tx.post.ada_beta.is_some(),
        _ => false,
    };
    let (b, ada_c) = alloc_ada(b, batch, need_ada)?;
    Ok((
        b,
        CondState {
            mode: tx.mode(),
            metric,
            spectral,
            ada_c,
            prev_cross,
        },
    ))
}

fn alloc_kacz(
    b: PlanBuilder,
    batch: u32,
    mat_rows: u32,
    out_dim: u32,
    with_kacz: bool,
    kacz_vel: bool,
) -> Result<(PlanBuilder, Option<KaczSlot>), String> {
    if !with_kacz {
        return Ok((b, None));
    }
    let b_out = batch
        .checked_mul(out_dim)
        .ok_or("kacz batch*out_dim overflow")?;
    let vb = make_view(&[u64::from(b_out), u64::from(mat_rows)], "mat_kz")?;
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
/// E` for stacked MoE experts) with orthogonal stage [`CondState`] buffers and
/// optional [`KaczSlot`] credit-assignment buffers.
#[allow(clippy::too_many_arguments)]
pub fn alloc_mat(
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
    let has_mona =
        opt.mona_beta.is_some() || opt.stages.is_some_and(|tx| tx.mom.mona_smooth().is_some());
    let (b, mona) = if has_mona {
        let (b, em) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        (b, Some(em))
    } else {
        (b, None)
    };
    let m_rows = in_dim / batch;
    let (b, cond) = alloc_cond(b, batch, in_dim, out_dim, m_rows, opt, flags.mnd)?;
    let (b, kacz) = alloc_kacz(b, batch, m_rows, out_dim, flags.kacz, flags.kacz_vel)?;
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

/// Initializes all non-weight persistent buffers of one [`MatSlot`].
pub fn init_cond<T: Target>(st: &mut State<T>, slot: MatSlot) -> Result<(), T::Err> {
    let wlen = (slot.in_dim as usize) * (slot.out_dim as usize);
    if let Some(em) = slot.mona {
        st.write_f32(em, &vec![0.0f32; wlen])?;
    }
    if let Some(kz) = slot.kacz
        && let Some(kv) = kz.vel
    {
        st.write_f32(kv, &vec![0.0f32; wlen])?;
    }
    if let Some(pc) = slot.cond.prev_cross {
        st.write_f32(pc, &vec![0.0f32; wlen])?;
    }
    if let Some(ac) = slot.cond.ada_c {
        st.write_f32(ac, &vec![0.0f32; slot.matrices as usize])?;
    }
    match slot.cond.metric {
        MetricState::Identity => {}
        MetricState::Bidiag(mnd) => init_mnd(st, slot, mnd)?,
        MetricState::Left(left) => opt_sub::init_spike(st, left)?,
        MetricState::Kron { left, right } => {
            opt_sub::init_spike(st, left)?;
            opt_sub::init_spike(st, right)?;
        }
        MetricState::Gauge(Some(gs)) => opt_sub::init_gauge(st, gs)?,
        MetricState::Gauge(None) => {}
    }
    match slot.cond.spectral {
        SpecState::ColGamma { prec } => st.write_f32(prec, &vec![1.0f32; slot.out_dim as usize]),
        SpecState::SpecNorm | SpecState::Polar => Ok(()),
        SpecState::Spiked { rmt, .. } => opt_sub::init_rmt(st, rmt),
        SpecState::Strip { strip: Some(sp) } => opt_sub::init_strip(st, sp),
        SpecState::Strip { strip: None } => Ok(()),
        SpecState::Block { poly } => opt_sub::init_poly(st, poly),
    }
}

/// Updates batched fitting-free `AdaNs` EMA scale `C_{t+1}[b] = beta * C_t[b] +
/// (1 - beta) * ||src_b||_F`.
#[allow(clippy::too_many_arguments)]
pub fn emit_bada(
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
