//! Pure-functional (`#![no_std]`) `0-W^T` Dual Block Kaczmarz credit
//! assignment (`kacz`), shared uniformly across dense Transformers
//! (`lower_ir`), discontinuous Moreau networks (`lower_prox`), `mHC-4`
//! (`lower_mhc`), and streaming plans (`lower_stream`).
//!
//! Unifies the previously duplicated `dense::emit_kacz` and
//! `mhc::kacz_thread`/`kacz_pull` paths into one single-source FBIP
//! emitter (`emit_kacz`) returning `(PlanBuilder, SpecBag, ValId, KaczSlot)`:
//! - Keeps tiny `[r, r]` Gram / SPD solves in FP32 (`ridge <= 1e-4` stability)
//!   while lowering the dominant `[seq, in_dim] = dy @ B` pullback through
//!   `gemm_step` with Tensor-Core `gemm_dtype` support across ALL
//!   architectures.
//! - Uses one consistent `spd_tiny` tolerance (`1e-4`) and `relax_fp` policy.
//! - Threads linear `KaczSlot { op, vel }` handles directly across multi-visit
//!   selective-FBT recurrences without parallel `Vec<Option<ValId>>` drift.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::emit::{CastCache, LowerCtx, SpecBag};
use super::update::KaczSlot;
use crate::exec::kacz_blocks;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, ValId};
use baux_ir::target as target_m;
use baux_ir::uop;
use baux_ir::uop::{Access, DType, Dim, Expr, Shape, TileSchedule, buf};

fn fin_mask(x: Expr) -> Expr {
    Expr::add(Expr::sub(x.clone(), x), Expr::c(1.0))
}

/// Terminal / linear pullback mode (all strictly avoid `[V, V]` Gram matrices).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PullMode {
    /// Exact tied prototype expectation `dh = (p - e_y) @ embed`.
    #[default]
    Expect,
    /// Strict `0-W^T` Dual Block Kaczmarz operator `B_ro [V, D]` via
    /// `spd_tiny`.
    Kacz,
    /// Zero-state matrix-free calibrated multi-block Natural / Ensemble-Kalman
    /// pullback (`PolyPolar.calNat`, `SublinearRmt.natPull`, `[CBS26]`,
    /// `[LLSW26]`): `0-W^T`, `0` persistent dual memory, native on batched MoE
    /// experts and `1M`-context streaming.
    Nat,
}

/// Configuration for `0-W^T` Dual Block Kaczmarz forward-operator
/// identification (`BayesOp.op_exact`, `KaczVel`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KaczSpec {
    pub rows: u32,
    pub iters: u32,
    pub spd_steps: u32,
    pub ridge: f32,
    pub deflate: bool,
    pub vel: f32,
}

/// Algebraic credit-assignment transport policy separating analytical
/// expectation pullback from `0-W^T` Dual Block Kaczmarz identification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CreditSpec {
    Expect,
    Kacz(KaczSpec),
}

impl CreditSpec {
    #[must_use]
    pub const fn kacz(self) -> Option<KaczSpec> {
        match self {
            Self::Expect => None,
            Self::Kacz(spec) => Some(spec),
        }
    }
}

/// Rotates disjoint `rows`-token Kaczmarz block indices across `[0..seq)` for
/// every block slot in `ridx`.
pub fn rotate_rows<T: target_m::Target>(
    st: &mut target_m::State<T>,
    ridx: &[ValId],
    rows: u32,
    seq: u32,
    step: u64,
) -> Result<(), T::Err> {
    if ridx.is_empty() {
        return Ok(());
    }
    let t = u64::from(seq.max(1));
    let n_blk = ridx.len() as u64;
    let mut buf = Vec::with_capacity(rows as usize);
    for (bi, &slot) in ridx.iter().enumerate() {
        buf.clear();
        let base = ((step.wrapping_mul(n_blk) + bi as u64) * u64::from(rows)) % t;
        for i in 0..rows {
            buf.push(((base + u64::from(i)) % t) as u32);
        }
        st.write_u32(slot, &buf)?;
    }
    Ok(())
}

/// Selects the number of Kaczmarz block iterations per layer.
#[must_use]
pub(crate) fn pick_iters(in_dim: u32, seq: u32, r: u32, override_n: u32) -> u32 {
    if override_n > 0 {
        override_n
    } else {
        kacz_blocks(in_dim, seq, r, u32::MAX)
    }
}

/// Gathers `r` rows indexed by `ridx: [r]` from `src: [t, n]` into `[r, n]`.
#[must_use]
pub fn row_gather() -> uop::KernelSpec {
    let (r, t, n) = (Dim::Sym("r"), Dim::Sym("t"), Dim::Sym("n"));
    let src_row = Expr::load(1, Expr::Row);
    let idx = Expr::fma(src_row, Expr::dim(n), Expr::Col);
    uop::KernelSpec {
        name: "row_gather",
        dims: vec!["r", "t", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(t, n), Access::Read),
            buf("ridx", DType::U32, Shape::Vec(r), Access::Read),
            buf("dst", DType::F32, Shape::Mat(r, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: r,
            cols: n,
            stores: vec![(2, Expr::load(0, idx))],
        },
    }
}

/// Column mean `mean[j] = inv_r * sum_i src[i, j]` without transpose copy
/// (rank-1 Kaczmarz mean-spike deflation).
#[must_use]
pub fn col_mean() -> uop::KernelSpec {
    let (n, r) = (Dim::Sym("n"), Dim::Sym("r"));
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    uop::KernelSpec {
        name: "col_mean",
        dims: vec!["n", "r"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(r, n), Access::Read),
            buf("mean", DType::F32, Shape::Vec(n), Access::Write),
        ],
        scalars: vec![uop::sp("inv_r")],
        schedule: TileSchedule::default(),
        pattern: uop::Pattern::RowReduce {
            rows: n,
            cols: r,
            op: uop::ReduceOp::Sum,
            map_in: Expr::mul(Expr::load(0, idx), Expr::Param(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Subtracts column vector `mean[j]` from each row of `src: [r, n]`.
#[must_use]
pub fn sub_mean() -> uop::KernelSpec {
    let (r, n) = (Dim::Sym("r"), Dim::Sym("n"));
    uop::KernelSpec {
        name: "sub_mean",
        dims: vec!["r", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(r, n), Access::Read),
            buf("mean", DType::F32, Shape::Vec(n), Access::Read),
            buf("dst", DType::F32, Shape::Mat(r, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: r,
            cols: n,
            stores: vec![(2, Expr::sub(Expr::mat(0), Expr::load(1, Expr::Col)))],
        },
    }
}

/// Device-gated in-place addition `dst += delta`, gated strictly on
/// `gscale[0] > 0` and candidate finiteness (protects persistent Kaczmarz duals
/// `B` on spike/NaN batches).
#[must_use]
pub fn gated_add() -> uop::KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let d_old = Expr::mat(0);
    let delta = Expr::mat(1);
    let gs = Expr::load(2, Expr::ConstU32(0));
    let cand = Expr::add(d_old.clone(), delta);
    let next = Expr::sel(
        gs,
        Expr::sel(fin_mask(cand.clone()), cand, d_old.clone()),
        d_old,
    );
    uop::KernelSpec {
        name: "gated_add",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("dst", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("delta", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: uop::Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, next)],
        },
    }
}

/// Velocity-extrapolated `0-W^T` Kaczmarz prediction `dst = b_old + kappa *
/// v_old`, gated on `ctrl[CTRL_LR] * gscale[0] > 0` so cold-start (`lr = 0`)
/// and spike-skip (`gscale = 0`) leave `dst == b_old` bit-identically.
#[must_use]
pub fn kacz_pred() -> uop::KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(target_m::CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let active = Expr::mul(
        Expr::load(2, Expr::ConstU32(target_m::CTRL_LR as u32)),
        Expr::load(3, Expr::ConstU32(0)),
    );
    let b0 = Expr::mat(0);
    let v0 = Expr::mat(1);
    let cand = Expr::fma(Expr::Param(0), v0, b0.clone());
    let out = Expr::sel(
        active,
        Expr::sel(fin_mask(cand.clone()), cand, b0.clone()),
        b0,
    );
    uop::KernelSpec {
        name: "kacz_pred",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("b_old", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("v_old", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![uop::sp("kappa")],
        schedule: TileSchedule::wide_map(),
        pattern: uop::Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(4, out)],
        },
    }
}

/// Device-gated `KaczVel` alpha-beta observer commit matching
/// `BauxResearch.Bench.Theorems.KaczVel`: writes `b_next = b_fin` when
/// `gscale[0] > 0` and updates `v_next = v_old + kappa * (b_next - b_pred)`
/// when `ctrl[CTRL_LR] * gscale[0] > 0`.
#[must_use]
pub fn kacz_vupd() -> uop::KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(target_m::CTRL_LEN as u32);
    let one = Dim::Lit(1);
    let gs = Expr::load(5, Expr::ConstU32(0));
    let active = Expr::mul(
        Expr::load(4, Expr::ConstU32(target_m::CTRL_LR as u32)),
        gs.clone(),
    );
    let b0 = Expr::mat(0);
    let v0 = Expr::mat(1);
    let bp = Expr::mat(2);
    let bf = Expr::mat(3);
    let kappa = Expr::Param(0);
    let b_next = Expr::sel(gs, Expr::sel(fin_mask(bf.clone()), bf, b0.clone()), b0);
    let innov = Expr::sub(b_next.clone(), bp);
    let v_cand = Expr::fma(kappa, innov, v0.clone());
    let v_next = Expr::sel(
        active,
        Expr::sel(fin_mask(v_cand.clone()), v_cand, v0.clone()),
        v0,
    );
    uop::KernelSpec {
        name: "kacz_vupd",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("b_old", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("v_old", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("b_pred", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("b_fin", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![uop::sp("kappa")],
        schedule: TileSchedule::wide_map(),
        pattern: uop::Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, b_next), (1, v_next)],
        },
    }
}

#[derive(Clone, Copy)]
pub(crate) struct KaczArgs {
    pub(crate) seq: u32,
    pub(crate) in_dim: u32,
    pub(crate) out_dim: u32,
    pub(crate) spec: KaczSpec,
    pub(crate) x_act: ValId,
    pub(crate) y_act: ValId,
    pub(crate) dy: ValId,
    pub(crate) slot: KaczSlot,
    pub(crate) ctrl: ValId,
    pub(crate) gscale: ValId,
}

fn kacz_gather(
    ctx: LowerCtx,
    ka: KaczArgs,
    r: u32,
    ri: ValId,
    deflate: bool,
) -> Result<(LowerCtx, ValId, ValId), String> {
    let (ctx, xs_raw) = ctx.scratch_mat(r, ka.in_dim, "kz_x")?;
    let (ctx, ys_raw) = ctx.scratch_mat(r, ka.out_dim, "kz_y")?;
    let ctx = ctx
        .run(
            row_gather(),
            vec![("r", r), ("t", ka.seq), ("n", ka.in_dim)],
            vec![],
            vec![ka.x_act, ri],
            vec![xs_raw],
        )
        .run(
            row_gather(),
            vec![("r", r), ("t", ka.seq), ("n", ka.out_dim)],
            vec![],
            vec![ka.y_act, ri],
            vec![ys_raw],
        );
    if !deflate {
        return Ok((ctx, xs_raw, ys_raw));
    }
    let inv_r = 1.0 / (r as f32);
    let (ctx, xm) = ctx.scratch_vec(ka.in_dim, "kz_xm")?;
    let (ctx, ym) = ctx.scratch_vec(ka.out_dim, "kz_ym")?;
    let (ctx, xc) = ctx.scratch_mat(r, ka.in_dim, "kz_xc")?;
    let (ctx, yc) = ctx.scratch_mat(r, ka.out_dim, "kz_yc")?;
    let ctx = ctx
        .run(
            col_mean(),
            vec![("n", ka.in_dim), ("r", r)],
            vec![inv_r],
            vec![xs_raw],
            vec![xm],
        )
        .run(
            col_mean(),
            vec![("n", ka.out_dim), ("r", r)],
            vec![inv_r],
            vec![ys_raw],
            vec![ym],
        )
        .run(
            sub_mean(),
            vec![("r", r), ("n", ka.in_dim)],
            vec![],
            vec![xs_raw, xm],
            vec![xc],
        )
        .run(
            sub_mean(),
            vec![("r", r), ("n", ka.out_dim)],
            vec![],
            vec![ys_raw, ym],
            vec![yc],
        );
    Ok((ctx, xc, yc))
}

#[allow(clippy::too_many_arguments)]
fn kacz_iter(
    ctx: LowerCtx,
    ka: KaczArgs,
    r: u32,
    spd_sched: TileSchedule,
    b_cur: ValId,
    ri: ValId,
    deflate: bool,
    use_vel: bool,
) -> Result<(LowerCtx, ValId), String> {
    let (ctx, xs, ys) = kacz_gather(ctx, ka, r, ri, deflate)?;
    let (ctx, u_sub) = ctx.scratch_mat(r, ka.out_dim, "kz_u")?;
    let (ctx, res) = ctx.scratch_mat(r, ka.out_dim, "kz_res")?;
    let (ctx, grr) = ctx.scratch_mat(r, r, "kz_rr")?;
    let (ctx, qrr) = ctx.scratch_mat(r, r, "kz_qrr")?;
    let (ctx, kinv) = ctx.scratch_mat(r, r, "kz_ki")?;
    let (ctx, z_rn) = ctx.scratch_mat(r, ka.out_dim, "kz_z")?;
    let (ctx, db) = ctx.scratch_mat(ka.out_dim, ka.in_dim, "kz_db")?;
    let ctx = ctx
        .gemm_f32(
            false, true, 1.0, 1, r, ka.out_dim, ka.in_dim, xs, b_cur, u_sub,
        )?
        .gemm_f32(false, true, 1.0, 1, r, r, ka.in_dim, xs, xs, grr)?
        .run(
            ops::axpby(),
            vec![("m", r), ("n", ka.out_dim)],
            vec![1.0, -1.0, 0.0],
            vec![ys, u_sub],
            vec![res],
        )
        .run(
            ops::spd_tiny(spd_sched),
            vec![
                ("batch", 1),
                ("dim", r),
                ("steps", ka.spec.spd_steps.max(1)),
            ],
            vec![ka.spec.ridge, 1.0e-4],
            vec![grr],
            vec![qrr, kinv],
        )
        .gemm_f32(false, false, 1.0, 1, r, ka.out_dim, r, kinv, res, z_rn)?
        .gemm_f32(true, false, 1.0, 1, ka.out_dim, ka.in_dim, r, z_rn, xs, db)?;
    if use_vel {
        let (ctx, bn) = ctx.scratch_mat(ka.out_dim, ka.in_dim, "kz_bn")?;
        let ctx = ctx.run(
            ops::axpby(),
            vec![("m", ka.out_dim), ("n", ka.in_dim)],
            vec![1.0, 1.0, 0.0],
            vec![b_cur, db],
            vec![bn],
        );
        Ok((ctx, bn))
    } else {
        let (ctx, bn) = ctx.linear(b_cur)?;
        let ctx = ctx.run(
            gated_add(),
            vec![("m", ka.out_dim), ("n", ka.in_dim)],
            vec![],
            vec![b_cur, db, ka.gscale],
            vec![bn],
        );
        Ok((ctx, bn))
    }
}

fn kacz_commit(
    ctx: LowerCtx,
    ka: KaczArgs,
    r: u32,
    n_it: u32,
    b_cur: ValId,
    vel_use: Option<ValId>,
    pred_slot: Option<ValId>,
) -> Result<(LowerCtx, ValId, Option<ValId>), String> {
    let (Some(v_root), Some(b_pred)) = (vel_use, pred_slot) else {
        return Ok((ctx, b_cur, ka.slot.vel));
    };
    let gamma = ((n_it.saturating_mul(r)) as f32 / (ka.in_dim.max(1) as f32)).clamp(1.0e-3, 1.0);
    let kappa = (ka.spec.vel * gamma).clamp(0.0, 0.95 * (2.0 * gamma) / (2.0 - gamma));
    let (ctx, b_commit) = ctx.linear(ka.slot.op)?;
    let (ctx, v_commit) = ctx.linear(v_root)?;
    let ctx = ctx.run(
        kacz_vupd(),
        vec![("m", ka.out_dim), ("n", ka.in_dim)],
        vec![kappa],
        vec![ka.slot.op, v_root, b_pred, b_cur, ka.ctrl, ka.gscale],
        vec![b_commit, v_commit],
    );
    Ok((ctx, b_commit, Some(v_commit)))
}

/// Unified pure-functional `0-W^T` Dual Block Kaczmarz pullback emitter.
/// Updates `slot.op` (and optional `slot.vel` alpha-beta observer) from
/// forward pairs `(x_act, y_act)` without ever reading `W^T`, then pulls `dy`
/// back via `dx = dy @ B_next` and returns the updated linear [`KaczSlot`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_kacz(
    b: PlanBuilder,
    bag: SpecBag,
    casts: &mut CastCache,
    sched: TileSchedule,
    gemm_dt: Option<DType>,
    ka: KaczArgs,
    ridx: &[ValId],
) -> Result<(PlanBuilder, SpecBag, ValId, KaczSlot), String> {
    let mut ctx = LowerCtx::new(b, bag, core::mem::take(casts), sched, gemm_dt);
    let (r, n_it) = (ka.spec.rows.max(1), ka.spec.iters.max(1));
    let spd_sched = TileSchedule {
        relax_fp: matches!(gemm_dt, Some(DType::F16 | DType::Bf16)) && !sched.use_tensorops,
        ..TileSchedule::default()
    };
    let vel_use = (ka.spec.vel > 0.0).then_some(ka.slot.vel).flatten();
    let (mut b_cur, pred_slot) = if let Some(v_root) = vel_use {
        let (nc, b_pred) = ctx.scratch_mat(ka.out_dim, ka.in_dim, "kz_bp")?;
        ctx = nc.run(
            kacz_pred(),
            vec![("m", ka.out_dim), ("n", ka.in_dim)],
            vec![1.0],
            vec![ka.slot.op, v_root, ka.ctrl, ka.gscale],
            vec![b_pred],
        );
        (b_pred, Some(b_pred))
    } else {
        (ka.slot.op, None)
    };
    for it in 0..n_it as usize {
        let deflate = ka.spec.deflate && it > 0 && r >= 2;
        (ctx, b_cur) = kacz_iter(
            ctx,
            ka,
            r,
            spd_sched,
            b_cur,
            ridx[it % ridx.len()],
            deflate,
            vel_use.is_some(),
        )?;
    }
    let (ctx, b_cur, vel_out) = kacz_commit(ctx, ka, r, n_it, b_cur, vel_use, pred_slot)?;
    let (ctx, dx) = ctx.scratch_mat(ka.seq, ka.in_dim, "kz_dx")?;
    let ctx = ctx.gemm(
        false, false, 1.0, 1, ka.seq, ka.in_dim, ka.out_dim, ka.dy, b_cur, dx,
    )?;
    let (nb, nbag, next_casts) = ctx.into_parts();
    *casts = next_casts;
    Ok((
        nb,
        nbag,
        dx,
        KaczSlot {
            op: b_cur,
            vel: vel_out,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::super::emit::make_view;
    use super::*;
    use baux_ir::plan::Sharding;
    use baux_ir::target::{Cpu, State};
    use baux_semantics::arena::BlockLayout;

    #[test]
    fn test_kaczspec() {
        assert!(CreditSpec::Expect.kacz().is_none());
        let ks = KaczSpec {
            rows: 4,
            iters: 2,
            spd_steps: 8,
            ridge: 1.0e-3,
            deflate: true,
            vel: 0.25,
        };
        assert_eq!(CreditSpec::Kacz(ks).kacz(), Some(ks));

        // Verify unified `emit_kacz` threads linear `KaczSlot { op, vel }`
        // cleanly and produces finite pullback `dx` on Cpu.
        let (seq, d_in, d_out, r) = (8u32, 6u32, 4u32, 4u32);
        let vx = make_view(&[u64::from(seq), u64::from(d_in)], "x").unwrap();
        let vy = make_view(&[u64::from(seq), u64::from(d_out)], "y").unwrap();
        let vb = make_view(&[u64::from(d_out), u64::from(d_in)], "b").unwrap();
        let vr = make_view(&[u64::from(r)], "r").unwrap();
        let vc = make_view(&[target_m::CTRL_LEN as u64], "c").unwrap();
        let v1 = make_view(&[1], "s").unwrap();
        let (b, x) =
            PlanBuilder::new("kz_t").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let (b, y) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
        let (b, dy) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
        let (b, b_op) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
        let (b, b_vel) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
        let (b, ri0) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let (b, ri1) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let (b, ctrl) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, gs) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let mut casts = CastCache::new();
        let slot = KaczSlot {
            op: b_op,
            vel: Some(b_vel),
        };
        let (b, bag, dx, next_slot) = emit_kacz(
            b,
            SpecBag::new(),
            &mut casts,
            TileSchedule::default(),
            None,
            KaczArgs {
                seq: seq,
                in_dim: d_in,
                out_dim: d_out,
                spec: ks,
                x_act: x,
                y_act: y,
                dy: dy,
                slot: slot,
                ctrl: ctrl,
                gscale: gs,
            },
            &[ri0, ri1],
        )
        .unwrap();
        assert_ne!(next_slot.op, slot.op);
        assert!(next_slot.vel.is_some() && next_slot.vel != slot.vel);
        let (b, dx_out) = b.persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(super::super::emit::kstep(
                "axpby",
                s_ax,
                vec![("m", seq), ("n", d_in)],
                vec![1.0, 0.0, 0.0],
                vec![dx, dx],
                vec![dx_out],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        let xv: Vec<f32> = (0..(seq * d_in) as usize)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let yv: Vec<f32> = (0..(seq * d_out) as usize)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.2)
            .collect();
        let dyv = vec![0.1f32; (seq * d_out) as usize];
        st.write_f32(x, &xv).unwrap();
        st.write_f32(y, &yv).unwrap();
        st.write_f32(dy, &dyv).unwrap();
        st.write_u32(ri0, &[0, 1, 2, 3]).unwrap();
        st.write_u32(ri1, &[4, 5, 6, 7]).unwrap();
        let mut cv = vec![0.0f32; target_m::CTRL_LEN];
        cv[target_m::CTRL_LR] = 0.05;
        st.write_f32(ctrl, &cv).unwrap();
        st.write_f32(gs, &[1.0]).unwrap();
        let st = st.run().unwrap();
        let out = st.read_f32(dx_out, (seq * d_in) as usize).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|v| v.abs() > 1.0e-4));
    }
}
