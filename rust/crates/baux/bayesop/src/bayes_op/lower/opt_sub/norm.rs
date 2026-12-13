use super::super::emit::{CastCache, GemmCall, SpecBag, gemm_step, kstep, make_view};
use super::super::opt_ops::gated_copy;
use crate::exec as exec_m;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, ValId};
use baux_ir::uop::{DType, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

/// Persistent `[FTU23]` `SpikeWhitener` SSA buffers for one side (`in_dim` or
/// `out_dim`) of a linear operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpikeSlots {
    pub dim: u32,
    pub rank: u32,
    pub u_mat: ValId,
    pub c_mat: ValId,
    pub m_mat: ValId,
    pub q_orth: ValId,
    pub q_core: ValId,
    pub p_core_inv: ValId,
    pub tau_stats: ValId,
}

#[derive(Clone, Copy)]
struct IrBuf(usize);

struct IrSlot {
    cur: ValId,
    view: ViewSpec,
}

struct IrCtx {
    b: Option<PlanBuilder>,
    bag: Option<SpecBag>,
    casts: CastCache,
    slots: Vec<IrSlot>,
}

fn ir_ctx(b: PlanBuilder, bag: SpecBag, casts: CastCache) -> IrCtx {
    IrCtx {
        b: Some(b),
        bag: Some(bag),
        casts,
        slots: Vec::new(),
    }
}

fn ir_bind(ctx: &mut IrCtx, val: ValId, view: ViewSpec) -> IrBuf {
    let idx = ctx.slots.len();
    ctx.slots.push(IrSlot { cur: val, view });
    IrBuf(idx)
}

fn ir_scratch(ctx: &mut IrCtx, view: ViewSpec) -> Result<IrBuf, String> {
    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let (nb, v) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    ctx.b = Some(nb);
    Ok(ir_bind(ctx, v, view))
}

fn ir_read(ctx: &IrCtx, buf: &IrBuf) -> ValId {
    ctx.slots[buf.0].cur
}

fn ir_write(ctx: &mut IrCtx, buf: &IrBuf) -> Result<ValId, String> {
    let view = ctx.slots[buf.0].view;
    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let (nb, v) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    ctx.b = Some(nb);
    ctx.slots[buf.0].cur = v;
    Ok(v)
}

struct IrExec {
    sched: TileSchedule,
    gemm_dt: Option<DType>,
}

impl IrExec {
    fn dir_gemm(
        &self,
        ctx: &mut IrCtx,
        ta: bool,
        tb: bool,
        a: &IrBuf,
        b_in: &IrBuf,
        c: &IrBuf,
        dims: [u32; 4],
    ) -> Result<(), String> {
        let va = ir_read(ctx, a);
        let vb = ir_read(ctx, b_in);
        let vc = ir_write(ctx, c)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nb, nbag) = gemm_step(
            b,
            bag,
            &mut ctx.casts,
            GemmCall {
                sched: self.sched,
                gemm_dt: self.gemm_dt,
                ta,
                tb,
                alpha: 1.0,
                batch: dims[3],
                m: dims[0],
                n: dims[1],
                k: dims[2],
                a_id: va,
                b_id: vb,
            },
            vc,
        )?;
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }
}

impl exec_m::LinearExec for IrExec {
    type Buf = IrBuf;
    type Ctx<'a> = IrCtx;
    type Err = String;

    fn bgemm_nn(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err> {
        self.dir_gemm(ctx, false, false, a, b, c, dims)
    }

    fn bgemm_nt(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err> {
        self.dir_gemm(ctx, false, true, a, b, c, dims)
    }

    fn bgemm_tn(
        &self,
        ctx: &mut Self::Ctx<'_>,
        a: &Self::Buf,
        b: &Self::Buf,
        c: &Self::Buf,
        dims: [u32; 4],
    ) -> Result<(), Self::Err> {
        self.dir_gemm(ctx, true, false, a, b, c, dims)
    }

    fn bgemm_tna(
        &self,
        _ctx: &mut Self::Ctx<'_>,
        _a: &Self::Buf,
        _b: &Self::Buf,
        _c: &Self::Buf,
        _dims: [u32; 4],
    ) -> Result<(), Self::Err> {
        Err(String::from(
            "IrExec does not support accumulating bgemm_tna",
        ))
    }

    fn ftu_core(
        &self,
        ctx: &mut Self::Ctx<'_>,
        p_core_inv: &Self::Buf,
        tau_stats: &Self::Buf,
        m_mat: &Self::Buf,
        _scratch: &Self::Buf,
        rank: u32,
    ) -> Result<(), Self::Err> {
        let vp = ir_read(ctx, p_core_inv);
        let vt = ir_read(ctx, tau_stats);
        let vm = ir_write(ctx, m_mat)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nbag, s_core) = bag.def(ops::ftu_core());
        let nb = b.step(kstep(
            "ftu_core",
            s_core,
            vec![("m", rank), ("n", rank)],
            vec![],
            vec![vp, vt],
            vec![vm],
            true,
        ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }

    fn ftu_apply(
        &self,
        ctx: &mut Self::Ctx<'_>,
        v_in: &Self::Buf,
        tau_stats: &Self::Buf,
        sub: &Self::Buf,
        dst: &Self::Buf,
        rows: u32,
        cols: u32,
    ) -> Result<(), Self::Err> {
        let vv = ir_read(ctx, v_in);
        let vt = ir_read(ctx, tau_stats);
        let vs = ir_read(ctx, sub);
        let vd = ir_write(ctx, dst)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nbag, s_app) = bag.def(ops::ftu_apply());
        let nb = b.step(kstep(
            "ftu_apply",
            s_app,
            vec![("m", rows), ("n", cols)],
            vec![],
            vec![vv, vt, vs],
            vec![vd],
            true,
        ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }

    fn spd_stats(
        &self,
        ctx: &mut Self::Ctx<'_>,
        src: &Self::Buf,
        row_stats: &Self::Buf,
        mat_stats: &Self::Buf,
        dim: u32,
        _batch: u32,
        aux: u32,
        ridge: f32,
    ) -> Result<(), Self::Err> {
        if aux != 2 {
            return Err(format!("IrExec spd_stats only supports aux=2, got {aux}"));
        }
        let vsrc = ir_read(ctx, src);
        let vrs = ir_write(ctx, row_stats)?;
        let v1 = make_view(&[1], "sp_uinf")?;
        let vu_inf = ir_scratch(ctx, v1)?;
        let vu = ir_read(ctx, &vu_inf);
        let vmat = ir_write(ctx, mat_stats)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nbag, s_rn) = bag.def(ops::spd_rownorm());
        let (nbag, s_tau) = nbag.def(ops::ftu_tau());
        let inv_ridge = if ridge > 0.0 { 1.0 / ridge } else { 1.0e34 };
        let nb = b
            .step(kstep(
                "spd_rownorm",
                s_rn,
                vec![("n", dim)],
                vec![],
                vec![vsrc],
                vec![vrs],
                true,
            ))
            .step(kstep(
                "ftu_tau",
                s_tau,
                vec![("n", dim)],
                vec![inv_ridge],
                vec![vrs],
                vec![vu, vmat],
                true,
            ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }

    fn spd_apply(
        &self,
        _ctx: &mut Self::Ctx<'_>,
        _src: &Self::Buf,
        _mat_stats: &Self::Buf,
        _dst: &Self::Buf,
        _p_buf: &Self::Buf,
        _dim: u32,
        _batch: u32,
        _aux: u32,
        _accum: u32,
    ) -> Result<(), Self::Err> {
        Err(String::from("IrExec does not support general spd_apply"))
    }

    fn axpby(
        &self,
        ctx: &mut Self::Ctx<'_>,
        x: &Self::Buf,
        y: &Self::Buf,
        dst: &Self::Buf,
        rows: u32,
        cols: u32,
        scale: f32,
        beta: f32,
        ident: bool,
    ) -> Result<(), Self::Err> {
        let vx = ir_read(ctx, x);
        let vy = ir_read(ctx, y);
        let vd = ir_write(ctx, dst)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (nbag, s_ax) = bag.def(ops::axpby());
        let scalars = if ident {
            vec![0.0, beta, scale]
        } else {
            vec![scale, beta, 0.0]
        };
        let nb = b.step(kstep(
            "axpby",
            s_ax,
            vec![("m", rows), ("n", cols)],
            scalars,
            vec![vx, vy],
            vec![vd],
            true,
        ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }

    fn spd_tiny(
        &self,
        ctx: &mut Self::Ctx<'_>,
        g_buf: &Self::Buf,
        q_fac: &Self::Buf,
        inv_buf: &Self::Buf,
        dim: u32,
        batch: u32,
        steps: u32,
        ridge: f32,
        tol: f32,
    ) -> Result<(), Self::Err> {
        let vg = ir_read(ctx, g_buf);
        let vq = ir_write(ctx, q_fac)?;
        let vinv = ir_write(ctx, inv_buf)?;
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let low_spd =
            matches!(self.gemm_dt, Some(DType::F16 | DType::Bf16)) && !self.sched.use_tensorops;
        let spd_sched = TileSchedule {
            relax_fp: low_spd,
            ..TileSchedule::default()
        };
        let eff_steps = if low_spd {
            steps.clamp(1, 12)
        } else {
            steps.max(1)
        };
        let (nbag, s_spd) = bag.def(ops::spd_tiny(spd_sched));
        let nb = b.step(kstep(
            "spd_tiny",
            s_spd,
            vec![("batch", batch), ("dim", dim), ("steps", eff_steps)],
            vec![ridge, tol],
            vec![vg],
            vec![vq, vinv],
            true,
        ));
        ctx.b = Some(nb);
        ctx.bag = Some(nbag);
        Ok(())
    }
}

fn spike_work(
    ctx: &mut IrCtx,
    rows: u32,
    dim: u32,
    rank: u32,
    cols_apply: u32,
) -> Result<(IrBuf, [IrBuf; 15]), String> {
    let v_tr = make_view(&[u64::from(rows), u64::from(rank)], "sw_tr")?;
    let v_dr = make_view(&[u64::from(dim), u64::from(rank)], "sw_dr")?;
    let v_rr = make_view(&[u64::from(rank), u64::from(rank)], "sw_rr")?;
    let v_rn = make_view(&[u64::from(cols_apply), u64::from(rank)], "sw_rn")?;
    let v_dn = make_view(&[u64::from(dim), u64::from(cols_apply)], "sw_dn")?;
    let v_r = make_view(&[u64::from(rank)], "sw_r")?;
    let v_1 = make_view(&[1], "sw_1")?;
    let un = ir_scratch(ctx, v_1)?;
    let views = [
        v_tr, v_dr, v_dr, v_dr, v_rr, v_rr, v_rn, v_rn, v_dn, v_rr, v_rr, v_rr, v_rr, v_r, v_1,
    ];
    let mut bufs = [un; 15];
    for (slot, vw) in bufs.iter_mut().zip(views) {
        *slot = ir_scratch(ctx, vw)?;
    }
    Ok((un, bufs))
}

fn scratch_refs(bufs: &[IrBuf; 15]) -> exec_m::SpikeScratchRefs<'_, IrBuf> {
    exec_m::SpikeScratchRefs {
        proj_tr: &bufs[0],
        y_dr: &bufs[1],
        uc_dr: &bufs[2],
        z_dr: &bufs[3],
        g_rr: &bufs[4],
        c_lam: &bufs[5],
        tmp_rn: &bufs[6],
        tmp_rn2: &bufs[7],
        tmp_dn: &bufs[8],
        spd_r: exec_m::SpdScratchRefs {
            s_mat: &bufs[9],
            tmp: &bufs[10],
            a_mat: &bufs[11],
            m_mat: &bufs[12],
            row_stats: &bufs[13],
            mat_stats: &bufs[14],
        },
    }
}

fn commit_gate(
    b: PlanBuilder,
    s_gcopy: usize,
    old: ValId,
    cand: ValId,
    gscale: ValId,
    rr: u32,
    cc: u32,
) -> Result<(PlanBuilder, ValId), String> {
    let (nb, nxt) = b.linear(old)?;
    let nb = nb.step(kstep(
        "gated_copy",
        s_gcopy,
        vec![("m", rr), ("n", cc)],
        vec![],
        vec![cand, old, gscale],
        vec![nxt],
        true,
    ));
    Ok((nb, nxt))
}

struct SpikeBound {
    u_b: IrBuf,
    c_b: IrBuf,
    m_b: IrBuf,
    qo_b: IrBuf,
    qc_b: IrBuf,
    pi_b: IrBuf,
    tau_b: IrBuf,
}

impl SpikeBound {
    fn bind(ctx: &mut IrCtx, sp: SpikeSlots) -> Result<Self, String> {
        let v_dr = make_view(&[u64::from(sp.dim), u64::from(sp.rank)], "sp_u")?;
        let v_rr = make_view(&[u64::from(sp.rank), u64::from(sp.rank)], "sp_r")?;
        let v_1 = make_view(&[1], "sp_tau")?;
        Ok(Self {
            u_b: ir_bind(ctx, sp.u_mat, v_dr),
            c_b: ir_bind(ctx, sp.c_mat, v_rr),
            m_b: ir_bind(ctx, sp.m_mat, v_rr),
            qo_b: ir_bind(ctx, sp.q_orth, v_rr),
            qc_b: ir_bind(ctx, sp.q_core, v_rr),
            pi_b: ir_bind(ctx, sp.p_core_inv, v_rr),
            tau_b: ir_bind(ctx, sp.tau_stats, v_1),
        })
    }

    fn refs(&self) -> exec_m::SpikeStateRefs<'_, IrBuf> {
        exec_m::SpikeStateRefs {
            u_mat: &self.u_b,
            c_mat: &self.c_b,
            m_mat: &self.m_b,
            q_orth: &self.qo_b,
            q_core: &self.qc_b,
            p_core_inv: &self.pi_b,
            tau_stats: &self.tau_b,
        }
    }

    fn commit(
        &self,
        mut ctx: IrCtx,
        sp: SpikeSlots,
        gscale: ValId,
    ) -> Result<(PlanBuilder, SpecBag, CastCache, ValId, ValId, ValId, ValId), String> {
        let cands = [
            ir_read(&ctx, &self.u_b),
            ir_read(&ctx, &self.c_b),
            ir_read(&ctx, &self.m_b),
            ir_read(&ctx, &self.qo_b),
            ir_read(&ctx, &self.qc_b),
            ir_read(&ctx, &self.pi_b),
            ir_read(&ctx, &self.tau_b),
        ];
        let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
        let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
        let (bag, s_gcopy) = bag.def(gated_copy());
        let (b, u1) = commit_gate(b, s_gcopy, sp.u_mat, cands[0], gscale, sp.dim, sp.rank)?;
        let (b, _) = commit_gate(b, s_gcopy, sp.c_mat, cands[1], gscale, sp.rank, sp.rank)?;
        let (b, m1) = commit_gate(b, s_gcopy, sp.m_mat, cands[2], gscale, sp.rank, sp.rank)?;
        let (b, _) = commit_gate(b, s_gcopy, sp.q_orth, cands[3], gscale, sp.rank, sp.rank)?;
        let (b, qc1) = commit_gate(b, s_gcopy, sp.q_core, cands[4], gscale, sp.rank, sp.rank)?;
        let (b, _) = commit_gate(
            b,
            s_gcopy,
            sp.p_core_inv,
            cands[5],
            gscale,
            sp.rank,
            sp.rank,
        )?;
        let (b, tau1) = commit_gate(b, s_gcopy, sp.tau_stats, cands[6], gscale, 1, 1)?;
        Ok((b, bag, ctx.casts, u1, m1, qc1, tau1))
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn warm_spike(
    b: PlanBuilder,
    bag: SpecBag,
    casts: CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    sp: SpikeSlots,
    x_act: ValId,
    rows: u32,
    beta: f32,
    ridge: f32,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecBag, CastCache, ValId, ValId, ValId, ValId), String> {
    let mut ctx = ir_ctx(b, bag, casts);
    let bound = SpikeBound::bind(&mut ctx, sp)?;
    let x_b = ir_bind(
        &mut ctx,
        x_act,
        make_view(&[u64::from(rows), u64::from(sp.dim)], "sp_x")?,
    );
    let (_un, bufs) = spike_work(&mut ctx, rows, sp.dim, sp.rank, 1)?;
    let exec = IrExec {
        sched: gsched,
        gemm_dt,
    };
    let _ = exec_m::spike_warm(
        &exec,
        &mut ctx,
        &bound.refs(),
        &scratch_refs(&bufs),
        &x_b,
        sp.dim,
        sp.rank,
        rows,
        beta,
        -ridge.clamp(1.0e-4, 0.1),
        exec_m::WarmFlags::ALL,
    )?;
    bound.commit(ctx, sp, gscale)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_half(
    b: PlanBuilder,
    bag: SpecBag,
    casts: CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    left: Option<(ValId, ValId, u32)>,
    right: Option<(ValId, ValId, u32)>,
    inp: ValId,
) -> Result<(PlanBuilder, SpecBag, CastCache, ValId), String> {
    let mut ctx = ir_ctx(b, bag, casts);
    let v_mn = make_view(&[u64::from(m), u64::from(n)], "ah_mn")?;
    let mut cur = ir_bind(&mut ctx, inp, v_mn);
    let exec = IrExec {
        sched: gsched,
        gemm_dt,
    };
    if let Some((ul, mhl, rl)) = left {
        let v_ul = make_view(&[u64::from(m), u64::from(rl)], "ah_ul")?;
        let v_ml = make_view(&[u64::from(rl), u64::from(rl)], "ah_ml")?;
        let ul_b = ir_bind(&mut ctx, ul, v_ul);
        let ml_b = ir_bind(&mut ctx, mhl, v_ml);
        let out = ir_scratch(&mut ctx, v_mn)?;
        let (_un_l, bufs_l) = spike_work(&mut ctx, 1, m, rl, n)?;
        let work_l = scratch_refs(&bufs_l);
        exec_m::half_left(&exec, &mut ctx, &ul_b, &ml_b, &work_l, &cur, &out, m, rl, n)?;
        cur = out;
    }
    if let Some((ur, mhr, rr)) = right {
        let v_ur = make_view(&[u64::from(n), u64::from(rr)], "ah_ur")?;
        let v_mr = make_view(&[u64::from(rr), u64::from(rr)], "ah_mr")?;
        let ur_b = ir_bind(&mut ctx, ur, v_ur);
        let mr_b = ir_bind(&mut ctx, mhr, v_mr);
        let out = ir_scratch(&mut ctx, v_mn)?;
        let (_un_r, bufs_r) = spike_work(&mut ctx, 1, n, rr, m)?;
        let work_r = scratch_refs(&bufs_r);
        exec_m::half_right(&exec, &mut ctx, &ur_b, &mr_b, &work_r, &cur, &out, m, n, rr)?;
        cur = out;
    }
    let out_val = ir_read(&ctx, &cur);
    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
    Ok((b, bag, ctx.casts, out_val))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_spike(
    b: PlanBuilder,
    bag: SpecBag,
    casts: CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    m: u32,
    n: u32,
    left: (ValId, ValId, ValId, u32),
    right: Option<(ValId, ValId, ValId, u32)>,
    inp: ValId,
) -> Result<(PlanBuilder, SpecBag, CastCache, ValId), String> {
    let mut ctx = ir_ctx(b, bag, casts);
    let exec = IrExec {
        sched: gsched,
        gemm_dt,
    };
    let v_mn = make_view(&[u64::from(m), u64::from(n)], "as_mn")?;
    let (ul, ml, tl, rl) = left;
    let ul_b = ir_bind(
        &mut ctx,
        ul,
        make_view(&[u64::from(m), u64::from(rl)], "as_u")?,
    );
    let ml_b = ir_bind(
        &mut ctx,
        ml,
        make_view(&[u64::from(rl), u64::from(rl)], "as_m")?,
    );
    let tl_b = ir_bind(&mut ctx, tl, make_view(&[1], "as_t")?);
    let upd_b = ir_bind(&mut ctx, inp, v_mn);
    let left_out = ir_scratch(&mut ctx, v_mn)?;
    let (_un_l, bufs_l) = spike_work(&mut ctx, 1, m, rl, n)?;
    exec_m::spike_apply(
        &exec,
        &mut ctx,
        &ul_b,
        &ml_b,
        &tl_b,
        &scratch_refs(&bufs_l),
        &upd_b,
        &left_out,
        m,
        rl,
        n,
    )?;
    let mut cur = left_out;
    if let Some((ur, mr, tr, rr)) = right {
        let ur_b = ir_bind(
            &mut ctx,
            ur,
            make_view(&[u64::from(n), u64::from(rr)], "as_u")?,
        );
        let mr_b = ir_bind(
            &mut ctx,
            mr,
            make_view(&[u64::from(rr), u64::from(rr)], "as_m")?,
        );
        let tr_b = ir_bind(&mut ctx, tr, make_view(&[1], "as_t")?);
        let right_out = ir_scratch(&mut ctx, v_mn)?;
        let (_un_r, bufs_r) = spike_work(&mut ctx, 1, n, rr, m)?;
        exec_m::spike_right(
            &exec,
            &mut ctx,
            &ur_b,
            &mr_b,
            &tr_b,
            &scratch_refs(&bufs_r),
            &cur,
            &right_out,
            m,
            n,
            rr,
        )?;
        cur = right_out;
    }
    let out_val = ir_read(&ctx, &cur);
    let b = ctx.b.take().ok_or("IrCtx missing PlanBuilder")?;
    let bag = ctx.bag.take().ok_or("IrCtx missing SpecBag")?;
    Ok((b, bag, ctx.casts, out_val))
}

#[derive(Clone, Copy)]
pub(crate) struct KronArgs {
    pub(crate) sp_l: SpikeSlots,
    pub(crate) sp_r: SpikeSlots,
    pub(crate) seq: u32,
    pub(crate) x_act: ValId,
    pub(crate) dy: ValId,
    pub(crate) upd: ValId,
    pub(crate) beta: f32,
    pub(crate) ridge: f32,
    pub(crate) gscale: ValId,
}

pub(crate) fn kron_pre(
    b: PlanBuilder,
    bag: SpecBag,
    casts: CastCache,
    gsched: TileSchedule,
    gemm_dt: Option<DType>,
    ka: KronArgs,
) -> Result<(PlanBuilder, SpecBag, CastCache, ValId), String> {
    let (b, bag, casts, ul, ml, _, tl) = warm_spike(
        b, bag, casts, gsched, gemm_dt, ka.sp_l, ka.x_act, ka.seq, ka.beta, ka.ridge, ka.gscale,
    )?;
    let (b, bag, casts, ur, mr, _, tr) = warm_spike(
        b, bag, casts, gsched, gemm_dt, ka.sp_r, ka.dy, ka.seq, ka.beta, ka.ridge, ka.gscale,
    )?;
    apply_spike(
        b,
        bag,
        casts,
        gsched,
        gemm_dt,
        ka.sp_l.dim,
        ka.sp_r.dim,
        (ul, ml, tl, ka.sp_l.rank),
        Some((ur, mr, tr, ka.sp_r.rank)),
        ka.upd,
    )
}
