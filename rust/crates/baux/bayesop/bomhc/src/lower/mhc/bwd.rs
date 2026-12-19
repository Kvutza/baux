//! Unified static-AD pullback policy and custom-VJP rules for `mHC-4` across
//! `Backprop`, `Kacz`, and `Natural` credit modes.

use super::fwd::MhcCtx;
use super::layout::{MhcDims, MhcSlots};
use super::nat::{NatParam, attn_lagpull};
use super::ops as ops_m;
use super::specs::{self as sp, MhcDtypes};
use crate::lower::{
    ad, emit, kacz as kacz_m, mhc_site as site_m, moe_ops, nat as nat_m, nat_chan, pisa as pisa_m,
    pull, readout as readout_m, update,
};
use ::bodense::lower::blocks;
use ::ops::ops;
use ::plan::plan::ValId;
use ::uop::uop::DType;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::{BlockLayout, ViewSpec};

/// Static AD graph specialization for `mHC-4` forward and backward lowering.
pub(super) type MhcAd = ad::AdGraph<emit::LowerCtx, ValId, MhcPolicy>;

#[derive(Clone, Copy)]
pub(super) struct LayerKacz {
    pub out: Option<update::KaczSlot>,
    pub qkv: Option<update::KaczSlot>,
    pub sdn: Option<update::KaczSlot>,
    pub sgu: Option<update::KaczSlot>,
    pub rtr: Option<update::KaczSlot>,
    pub moe_dn: Option<update::KaczSlot>,
    pub moe_gu: Option<update::KaczSlot>,
    pub attn_pr: Option<update::KaczSlot>,
    pub moe_pr: Option<update::KaczSlot>,
}

pub(super) enum SiteUpd {
    Deriv([ValId; 3]),
    Nat(site_m::NatUpd),
}

/// Pluggable pullback policy and linear-slot state threaded through
/// [`MhcAd::vjp`] across `Backprop`, `Kacz`, and `Natural`.
pub(super) struct MhcPolicy {
    pub dm: MhcDims,
    pub dt: MhcDtypes,
    pub cfg: readout_m::MhcCfg,
    pub groups: update::GroupSpec,
    pub sl: MhcSlots,
    pub rcos: ValId,
    pub rsin: ValId,
    pub opt_ctrl: Option<(ValId, ValId, ValId)>,
    pub grads: Vec<ops_m::LayerGrads>,
    pub kzs: Vec<LayerKacz>,
    pub ro_state: Option<ValId>,
    pub g_emb_ro: Option<ValId>,
    pub norm_acc: Option<ValId>,
    pub site_upds: Vec<Option<SiteUpd>>,
}

impl MhcPolicy {
    pub(super) fn new(
        mc: &MhcCtx<'_>,
        opt_ctrl: Option<(ValId, ValId, ValId)>,
        n_sites: usize,
    ) -> Self {
        let grads = (0..mc.sl.layers.len())
            .map(|_| ops_m::LayerGrads::default())
            .collect();
        let kzs = mc
            .sl
            .layers
            .iter()
            .map(|l| LayerKacz {
                out: l.out.kacz,
                qkv: l.qkv.kacz,
                sdn: l.shared.w_sdn.kacz,
                sgu: l.shared.w_sgu.kacz,
                rtr: l.router.kacz,
                moe_dn: l.moe.w_dn.kacz,
                moe_gu: l.moe.w_gu.kacz,
                attn_pr: l.attn_site.pred.kacz,
                moe_pr: l.moe_site.pred.kacz,
            })
            .collect();
        Self {
            dm: mc.dm,
            dt: mc.dt,
            cfg: mc.cfg,
            groups: mc.groups,
            sl: mc.sl.clone(),
            rcos: mc.rcos,
            rsin: mc.rsin,
            opt_ctrl,
            grads,
            kzs,
            ro_state: mc.sl.ro_kacz,
            g_emb_ro: None,
            norm_acc: None,
            site_upds: (0..n_sites).map(|_| None).collect(),
        }
    }

    pub(super) fn nat_opt(&self) -> Option<NatParam> {
        self.sl
            .nat
            .map(|ns| (ns, nat_m::nat_clam(self.cfg.ridge), self.cfg.spd_steps))
    }

    pub(super) fn kacz_gs(&self) -> Result<ValId, String> {
        self.opt_ctrl
            .map(|c| c.0)
            .or(self.sl.kacz_gate)
            .ok_or_else(|| String::from("missing kacz gscale"))
    }

    /// Type-safe linear input-transport dispatch across `Backprop`, `Kacz`,
    /// and `Natural` (`W^T` is structurally unrepresentable under
    /// `Kacz`/`Nat`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lin_pull(
        &mut self,
        ctx: emit::LowerCtx,
        w_id: ValId,
        trans_w: bool,
        kz: Option<update::KaczSlot>,
        routed: bool,
        dims: [u32; 4],
        vals: [ValId; 3],
        dts: [Option<DType>; 3],
        out_view: ViewSpec,
    ) -> Result<(emit::LowerCtx, ValId, Option<update::KaczSlot>), String> {
        let [batch, seq, in_dim, out_dim] = dims;
        let [x_act, y_act, dy] = vals;
        let mode = match self.cfg.pull {
            kacz_m::PullMode::Eki => {
                let (slots, c_lam, spd_steps) = self
                    .nat_opt()
                    .ok_or_else(|| String::from("nat pull requires allocated NatSlots"))?;
                pull::LinMode::Nat {
                    slots,
                    c_lam,
                    spd_steps,
                }
            }
            kacz_m::PullMode::Kacz => {
                let slot = kz.ok_or_else(|| {
                    String::from("kacz pull requires allocated KaczSlot on every mHC linear")
                })?;
                let gscale = self.kacz_gs()?;
                let (rows, iters, deflate, ridx) = if routed {
                    (
                        self.dm.kacz_r.min(seq.max(1)),
                        self.cfg.kacz_iters.max(1),
                        false,
                        self.sl.ridx_exp.as_slice(),
                    )
                } else {
                    (
                        self.dm.kacz_r,
                        self.cfg.kacz_iters,
                        true,
                        self.sl.ridx.as_slice(),
                    )
                };
                pull::LinMode::Kacz {
                    slot,
                    spec: kacz_m::KaczSpec {
                        rows,
                        iters,
                        spd_steps: self.cfg.spd_steps,
                        ridge: self.cfg.ridge,
                        deflate,
                        vel: self.cfg.kacz_vel,
                    },
                    ctrl: self.sl.ctrl,
                    gscale,
                    ridx,
                }
            }
            kacz_m::PullMode::Backprop => pull::LinMode::Backprop { w: w_id, trans_w },
        };
        pull::emit_linpull(
            ctx,
            mode,
            pull::LinArgs {
                batch,
                seq,
                in_dim,
                out_dim,
                x_act,
                y_act,
                dy,
                x_dt: dts[0],
                y_dt: dts[1],
                out_dt: dts[2],
                out_view,
            },
        )
    }
}

/// Unified SwiGLU pullback across `Backprop` (exact analytical `swiglu_bwd`),
/// `Kacz` (`emit_swstein`), and `Eki` (`emit_chanpair`).
#[allow(clippy::too_many_arguments)]
fn swiglu_pull(
    ctx: emit::LowerCtx,
    p: &MhcPolicy,
    batch: u32,
    seq: u32,
    x_dt: Option<DType>,
    y_dt: Option<DType>,
    dy_dt: Option<DType>,
    out_dt: Option<DType>,
    pre_gu: ValId,
    x_act: ValId,
    d_act: ValId,
    out_view: ViewSpec,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = p.dm;
    match p.cfg.pull {
        kacz_m::PullMode::Eki => {
            let nt = p
                .nat_opt()
                .ok_or_else(|| String::from("nat swiglu requires NatSlots"))?;
            nat_chan::emit_chanpair(
                ctx,
                nat_chan::ChanArgs {
                    batch,
                    seq,
                    width: dm.ffn,
                    c_lam: nt.1,
                    x_act: pre_gu,
                    y_act: x_act,
                    dy: d_act,
                    b_idx: (batch > 1).then_some(nt.0.exp_b),
                    x_dt,
                    y_dt,
                    dy_dt,
                    out_dt,
                },
                out_view,
            )
        }
        kacz_m::PullMode::Kacz => {
            let (ctx, d_gu) = ctx.scratch_bf(out_dt, out_view);
            let ctx = nat_chan::emit_swstein(
                ctx,
                batch.saturating_mul(seq),
                dm.ffn,
                out_dt,
                pre_gu,
                d_act,
                d_gu,
            )?;
            Ok((ctx, d_gu))
        }
        kacz_m::PullMode::Backprop => {
            let (ctx, d_gu) = ctx.scratch_bf(out_dt, out_view);
            let in_same = x_dt == out_dt && dy_dt == out_dt;
            let ctx = ctx.run(
                sp::swanal_dt(out_dt, in_same),
                vec![
                    ("t", batch.saturating_mul(seq)),
                    ("ff", dm.ffn),
                    ("gu", dm.gu),
                ],
                vec![],
                vec![pre_gu, d_act],
                vec![d_gu],
            );
            Ok((ctx, d_gu))
        }
    }
}

/// Unified Moreau proximal pullback.
pub(super) fn prox_pull(
    ctx: emit::LowerCtx,
    p: &MhcPolicy,
    y_moe: ValId,
    z_moe: ValId,
    dx_zmoe: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let Some(kind) = p.cfg.prox else {
        return Ok((ctx, dx_zmoe));
    };
    let dm = p.dm;
    let (_, bspec) = sp::prox_specs(kind);
    let tau = p.cfg.prox_tau.max(1.0e-3);
    let gp = p.cfg.prox_gp.max(1.0e-3);
    let gm = p.cfg.prox_gamma.max(1.0e-4);
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let (ctx, [z_star, y_star, move_y, dy_m]) =
        ctx.scratch_n(BlockLayout::f32(), [v_td, v_td, v_td, v_td]);
    let ctx = ctx
        .run(
            ops::axpby(),
            vec![("m", dm.t), ("n", dm.d)],
            vec![1.0, -tau, 0.0],
            vec![z_moe, dx_zmoe],
            vec![z_star],
        )
        .run(
            bspec,
            vec![("m", dm.t), ("n", dm.d)],
            vec![gm, gp],
            vec![y_moe, z_star],
            vec![y_star, move_y],
        )
        .run(
            ops::axpby(),
            vec![("m", dm.t), ("n", dm.d)],
            vec![-((gm + gp) / (gp * tau)), 0.0, 0.0],
            vec![move_y, move_y],
            vec![dy_m],
        );
    Ok((ctx, dy_m))
}

/// Unified `mHC-4` site update pullback (`Backprop`/`Kacz` vs `Natural`).
#[allow(clippy::too_many_arguments)]
pub(super) fn site_updpull(
    ctx: emit::LowerCtx,
    p: &mut MhcPolicy,
    sid: usize,
    sv: &site_m::SiteSaved,
    branch: ValId,
    st_out: ValId,
    dst_cur: ValId,
    dbr_bf: Option<DType>,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = p.dm;
    if let Some(nt) = p.nat_opt() {
        let (ctx, upd) = site_m::emit_natupd(
            ctx, p.sl.mtbl, sv, branch, st_out, dst_cur, dm.t, dm.d, p.dt.st_bf, dbr_bf, nt,
        )?;
        let d_br = upd.d_branch;
        p.site_upds[sid] = Some(SiteUpd::Nat(upd));
        Ok((ctx, d_br))
    } else {
        let (ctx, [d_br, d_st_res, d_hpost, d_hres]) =
            site_m::emit_updbwd(ctx, sv, branch, dst_cur, dm.t, dm.d, p.dt.st_bf, dbr_bf)?;
        p.site_upds[sid] = Some(SiteUpd::Deriv([d_st_res, d_hpost, d_hres]));
        Ok((ctx, d_br))
    }
}

/// Unified `mHC-4` site mix pullback (`Backprop`/`Kacz` vs `Natural`).
#[allow(clippy::too_many_arguments)]
pub(super) fn site_fwdpull(
    ctx: emit::LowerCtx,
    p: &mut MhcPolicy,
    sid: usize,
    li: usize,
    is_moe: bool,
    sv: &site_m::SiteSaved,
    d_xn: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = p.dm;
    let upd = p.site_upds[sid]
        .take()
        .ok_or("missing paired mHC site update cotangents")?;
    let (ctx, dst_prev, sg) = match upd {
        SiteUpd::Nat(nat_u) => {
            let nt = p.nat_opt().ok_or("missing NatSlots for site_natmix")?;
            let xn_bf = if is_moe { p.dt.m_bf } else { p.dt.a_bf };
            site_m::emit_natmix(
                ctx, p.sl.mtbl, sv, nat_u, d_xn, xn_bf, dm.t, dm.d, p.dt.st_bf, nt,
            )?
        }
        SiteUpd::Deriv([d_st_res, d_hpost, d_hres]) => {
            let site = if is_moe {
                p.sl.layers[li].moe_site
            } else {
                p.sl.layers[li].attn_site
            };
            let kz_slot = if is_moe {
                p.kzs[li].moe_pr
            } else {
                p.kzs[li].attn_pr
            };
            let sk = match kz_slot {
                Some(slot) => Some(site_m::SiteKacz {
                    slot,
                    spec: kacz_m::KaczSpec {
                        rows: dm.kacz_r,
                        iters: p.cfg.kacz_iters.max(1),
                        spd_steps: p.cfg.spd_steps,
                        ridge: p.cfg.ridge,
                        deflate: true,
                        vel: p.cfg.kacz_vel,
                    },
                    ctrl: p.sl.ctrl,
                    gscale: p.kacz_gs()?,
                    ridx: &p.sl.ridx,
                }),
                None => None,
            };
            let (ctx, dst, sg, nxt) = site_m::emit_mixbwd(
                ctx,
                p.sl.mtbl,
                site,
                sv,
                site_m::MixBwd {
                    d_xn,
                    d_st_res,
                    d_hpost,
                    d_hres,
                    t: dm.t,
                    d: dm.d,
                    st_bf: p.dt.st_bf,
                    nat: p.nat_opt(),
                    kacz: sk,
                },
            )?;
            if let Some(k) = nxt {
                if is_moe {
                    p.kzs[li].moe_pr = Some(k);
                } else {
                    p.kzs[li].attn_pr = Some(k);
                }
            }
            (ctx, dst, sg)
        }
    };
    let lg = &mut p.grads[li];
    if is_moe {
        let (ctx, am) = site_m::accum_site(ctx, lg.moe_sg, sg, dm.d)?;
        lg.moe_sg = Some(am);
        Ok((ctx, dst_prev))
    } else {
        let (ctx, aa) = site_m::accum_site(ctx, lg.attn_sg, sg, dm.d)?;
        lg.attn_sg = Some(aa);
        Ok((ctx, dst_prev))
    }
}

/// Unified shared-FFN pullback across `Backprop`, `Kacz`, and `Natural`.
#[allow(clippy::too_many_arguments)]
pub(super) fn shared_pull(
    ctx: emit::LowerCtx,
    p: &mut MhcPolicy,
    li: usize,
    xn_m: ValId,
    s_gu: ValId,
    s_act: ValId,
    y_sh: ValId,
    dy_moe: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, sh) = (p.dm, p.sl.layers[li].shared);
    let v_tgu = emit::make_view(&[u64::from(dm.t), u64::from(dm.gu)], "mc_tgu")?;
    let v_tff = emit::make_view(&[u64::from(dm.t), u64::from(dm.ffn)], "mc_tff")?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let (ctx, g_sdn) = ctx.scratch_mat(dm.ffn, dm.d, "mc_gsdn")?;
    let (ctx, g_sgu) = ctx.scratch_mat(dm.d, dm.gu, "mc_gsgu")?;
    let (ctx, d_sact, kz_dn) = p.lin_pull(
        ctx,
        sh.w_sdn.w,
        true,
        p.kzs[li].sdn,
        false,
        [1, dm.t, dm.ffn, dm.d],
        [s_act, y_sh, dy_moe],
        [p.dt.s_bf, None, p.dt.d_sact_bf],
        v_tff,
    )?;
    if let Some(k) = kz_dn {
        p.kzs[li].sdn = Some(k);
    }
    let ctx = ctx.gemm(
        true, false, 1.0, 1, dm.ffn, dm.d, dm.t, s_act, dy_moe, g_sdn,
    )?;
    let (ctx, d_sgu) = swiglu_pull(
        ctx,
        p,
        1,
        dm.t,
        p.dt.s_gu_bf,
        p.dt.s_bf,
        p.dt.d_sact_bf,
        p.dt.s_bf,
        s_gu,
        s_act,
        d_sact,
        v_tgu,
    )?;
    let ctx = ctx.gemm(true, false, 1.0, 1, dm.d, dm.gu, dm.t, xn_m, d_sgu, g_sgu)?;
    let (ctx, dx_sh, kz_gu) = p.lin_pull(
        ctx,
        sh.w_sgu.w,
        true,
        p.kzs[li].sgu,
        false,
        [1, dm.t, dm.d, dm.gu],
        [xn_m, s_gu, d_sgu],
        [p.dt.m_bf, p.dt.s_gu_bf, None],
        v_td,
    )?;
    if let Some(k) = kz_gu {
        p.kzs[li].sgu = Some(k);
    }
    let lg = &mut p.grads[li];
    let (ctx, asdn) = site_m::accum_opt(ctx, lg.g_sdn, g_sdn, dm.ffn, dm.d)?;
    let (ctx, asgu) = site_m::accum_opt(ctx, lg.g_sgu, g_sgu, dm.d, dm.gu)?;
    lg.g_sdn = Some(asdn);
    lg.sdn_act = Some((s_act, dy_moe, dm.t));
    lg.g_sgu = Some(asgu);
    lg.sgu_act = Some((xn_m, d_sgu, dm.t));
    Ok((ctx, dx_sh))
}

/// Saved forward handles for one routed MoE + router block.
#[derive(Clone, Copy)]
pub(super) struct RouteSaved {
    pub xn_m: ValId,
    pub scores: ValId,
    pub top_vals: ValId,
    pub top_idx: ValId,
    pub rt_wts: ValId,
    pub sig_sum: ValId,
    pub slot_pos: ValId,
    pub t_idx: ValId,
    pub t_w: ValId,
    pub x_tile: ValId,
    pub pre_gu: ValId,
    pub act_ff: ValId,
    pub y_tile: ValId,
}

/// Unified routed-MoE + router pullback across `Backprop`, `Kacz`, and
/// `Natural`. Returns `(dx_rt, dx_rtr)` so `AdGraph::vjp` automatically fuses
/// `[dx_sh, dx_rt, dx_rtr]` via `PlanOps::add_tri` (1 launch).
pub(super) fn routed_pull(
    ctx: emit::LowerCtx,
    p: &mut MhcPolicy,
    li: usize,
    sv: RouteSaved,
    dy_moe: ValId,
) -> Result<(emit::LowerCtx, ValId, ValId), String> {
    let (dm, lyr, rt) = (p.dm, p.sl.layers[li], p.sl.rtbl);
    let (moe, cap) = (lyr.moe, rt.cap);
    let ec = dm.e.saturating_mul(cap);
    let v_ecd = emit::make_view(&[u64::from(ec), u64::from(dm.d)], "mc_ecd")?;
    let v_ecff = emit::make_view(&[u64::from(ec), u64::from(dm.ffn)], "mc_ecff")?;
    let v_ecgu = emit::make_view(&[u64::from(ec), u64::from(dm.gu)], "mc_ecgu")?;
    let v_tk = emit::make_view(&[u64::from(dm.t), u64::from(dm.top_k)], "mc_tk")?;
    let v_te = emit::make_view(&[u64::from(dm.t), u64::from(dm.e)], "mc_te")?;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let v_rd = emit::make_view(&[u64::from(dm.routed), u64::from(dm.d)], "mc_rd")?;

    let (ctx, dy_tile) = ctx.scratch_bf(p.dt.r_bf, v_ecd);
    let (ctx, g_dn) = ctx.scratch_mat(moe.w_dn.in_dim, moe.w_dn.out_dim, "mc_gdn")?;
    let (ctx, g_gu) = ctx.scratch_mat(moe.w_gu.in_dim, moe.w_gu.out_dim, "mc_ggu")?;
    let ctx = ctx
        .run(
            sp::tgath_dt(p.dt.moe_dbr_bf, p.dt.r_bf),
            vec![("ec", ec), ("rows", dm.t), ("cols", dm.d)],
            vec![],
            vec![dy_moe, sv.t_idx, sv.t_w],
            vec![dy_tile],
        )
        .gemm(
            true, false, 1.0, dm.e, dm.ffn, dm.d, cap, sv.act_ff, dy_tile, g_dn,
        )?;
    let (ctx, d_act, kz_dn) = p.lin_pull(
        ctx,
        moe.w_dn.w,
        true,
        p.kzs[li].moe_dn,
        true,
        [dm.e, cap, dm.ffn, dm.d],
        [sv.act_ff, sv.y_tile, dy_tile],
        [p.dt.r_bf, p.dt.r_bf, p.dt.r_bf],
        v_ecff,
    )?;
    if let Some(k) = kz_dn {
        p.kzs[li].moe_dn = Some(k);
    }
    let (ctx, d_gu) = swiglu_pull(
        ctx, p, dm.e, cap, p.dt.r_bf, p.dt.r_bf, p.dt.r_bf, p.dt.r_bf, sv.pre_gu, sv.act_ff, d_act,
        v_ecgu,
    )?;
    let ctx = ctx.gemm(
        true, false, 1.0, dm.e, dm.d, dm.gu, cap, sv.x_tile, d_gu, g_gu,
    )?;
    let (ctx, dx_tile, kz_gu) = p.lin_pull(
        ctx,
        moe.w_gu.w,
        true,
        p.kzs[li].moe_gu,
        true,
        [dm.e, cap, dm.d, dm.gu],
        [sv.x_tile, sv.pre_gu, d_gu],
        [p.dt.r_bf, p.dt.r_bf, p.dt.r_bf],
        v_ecd,
    )?;
    if let Some(k) = kz_gu {
        p.kzs[li].moe_gu = Some(k);
    }

    let (ctx, dx_tok) = ctx.scratch(ops_m::lay_opt(p.dt.r_bf), v_rd);
    let (ctx, dx_rt) = ctx.scratch(BlockLayout::f32(), v_td);
    let (ctx, rt_dw) = ctx.scratch(BlockLayout::f32(), v_tk);
    let (ctx, g_rt) = ctx.scratch_mat(dm.d, dm.e, "mc_grt")?;
    let ctx = ctx
        .run(
            sp::dxgath_dt(p.dt.r_bf),
            vec![("r", dm.routed), ("d", dm.d), ("cap", rt.cap), ("ec", ec)],
            vec![],
            vec![dx_tile, sv.top_idx, sv.slot_pos],
            vec![dx_tok],
        )
        .run(
            sp::msum_dt(p.dt.r_bf),
            vec![("outer", dm.t), ("reduce", dm.top_k), ("inner", dm.d)],
            vec![],
            vec![dx_tok],
            vec![dx_rt],
        )
        .run(
            sp::rdw_dt(p.dt.r_bf, p.dt.moe_dbr_bf),
            vec![
                ("r", dm.routed),
                ("d", dm.d),
                ("t", dm.t),
                ("cap", rt.cap),
                ("ec", ec),
            ],
            vec![],
            vec![dy_moe, sv.y_tile, sv.top_idx, sv.slot_pos, rt.rt_t],
            vec![rt_dw],
        );

    let (ctx, d_scr) = if let Some(nt) = p.nat_opt() {
        let (ctx, [w_sp, dw_sp]) = ctx.scratch_n(BlockLayout::f32(), [v_te; 2]);
        let ctx = ctx
            .run(
                moe_ops::route_dscr(dm.top_k, DType::F32),
                vec![("t", dm.t), ("e", dm.e)],
                vec![],
                vec![sv.top_idx, sv.rt_wts],
                vec![w_sp],
            )
            .run(
                moe_ops::route_dscr(dm.top_k, DType::F32),
                vec![("t", dm.t), ("e", dm.e)],
                vec![],
                vec![sv.top_idx, rt_dw],
                vec![dw_sp],
            );
        nat_m::emit_op(
            ctx,
            nt,
            [1, dm.t, dm.e, dm.e],
            [sv.scores, w_sp, dw_sp],
            [None, None, p.dt.m_bf],
            v_te,
        )?
    } else {
        let (ctx, rt_dtop) = ctx.scratch(BlockLayout::f32(), v_tk);
        let (ctx, rt_wdot) = ctx.scratch_vec(dm.t, "mc_t")?;
        let (ctx, d_scr) = ctx.scratch_bf(p.dt.m_bf, v_te);
        let ctx = ctx
            .run(
                blocks::route_bwd(),
                vec![("t", dm.t), ("k", dm.top_k)],
                vec![],
                vec![sv.top_vals, rt_dw, sv.sig_sum],
                vec![rt_wdot, rt_dtop],
            )
            .run(
                moe_ops::route_dscr(dm.top_k, p.dt.m_bf.unwrap_or(DType::F32)),
                vec![("t", dm.t), ("e", dm.e)],
                vec![],
                vec![sv.top_idx, rt_dtop],
                vec![d_scr],
            );
        (ctx, d_scr)
    };

    let ctx = ctx.gemm(true, false, 1.0, 1, dm.d, dm.e, dm.t, sv.xn_m, d_scr, g_rt)?;
    let (ctx, dx_rtr, kz_rt) = p.lin_pull(
        ctx,
        lyr.router.w,
        true,
        p.kzs[li].rtr,
        false,
        [1, dm.t, dm.d, dm.e],
        [sv.xn_m, sv.scores, d_scr],
        [p.dt.m_bf, None, None],
        v_td,
    )?;
    if let Some(k) = kz_rt {
        p.kzs[li].rtr = Some(k);
    }

    let lg = &mut p.grads[li];
    let (ctx, adn) = site_m::accum_opt(ctx, lg.g_dn, g_dn, moe.w_dn.in_dim, moe.w_dn.out_dim)?;
    let (ctx, agu) = site_m::accum_opt(ctx, lg.g_gu, g_gu, moe.w_gu.in_dim, moe.w_gu.out_dim)?;
    let (ctx, art) = site_m::accum_opt(ctx, lg.g_rt, g_rt, dm.d, dm.e)?;
    lg.g_dn = Some(adn);
    lg.g_gu = Some(agu);
    lg.g_rt = Some(art);
    lg.rt_act = Some((sv.xn_m, d_scr, dm.t));
    Ok((ctx, dx_rt, dx_rtr))
}

fn scatter_dkv(
    ctx: emit::LowerCtx,
    p: &MhcPolicy,
    sm: &ops_m::StreamMhc,
    d_raw: ValId,
    cache: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (dm, pisa) = (p.dm, p.sl.pisa);
    let v_tkw = emit::make_view(&[u64::from(dm.t), u64::from(dm.kw)], "mc_tkw")?;
    let v_kvtd = emit::make_view(&[u64::from(dm.kvt), u64::from(dm.hd)], "mc_kvtd")?;
    let (ctx, [d_cross, d_past]) = ctx.scratch_n(BlockLayout::f32(), [v_tkw, v_tkw]);
    let (ctx, c1) = ctx.linear(cache)?;
    let (ctx, c2) = ctx.linear(c1)?;
    let (ctx, d_cur) = ctx.scratch(ops_m::lay_opt(p.dt.attn_dt), v_kvtd);
    let (dp_sp, dc_sp) = sp::dkv_specs(p.dt.attn_dt);
    let ctx = ctx
        .run(
            pisa_m::col_gather(),
            vec![("rows", dm.t), ("width", dm.kw), ("vocab", dm.ctx)],
            vec![],
            vec![cache, sm.chunk_ids],
            vec![d_cross],
        )
        .run(
            ops::lbl_accum(),
            vec![
                ("width", dm.kw),
                ("vocab", dm.ctx),
                ("slots", dm.t),
                ("tokens", dm.t),
                ("pairs", dm.t),
            ],
            vec![-1.0],
            vec![
                cache,
                sm.chunk_ids,
                d_cross,
                sm.id_seq,
                sm.one_cnt,
                sm.id_seq,
            ],
            vec![c1],
        )
        .run(
            dp_sp,
            vec![
                ("t", dm.t),
                ("kw", dm.kw),
                ("wkvt", dm.wkvt),
                ("wseq", dm.wseq),
                ("hd", dm.hd),
            ],
            vec![],
            vec![d_raw, sm.kw_h, sm.kw_d],
            vec![d_past],
        )
        .run(
            ops::lbl_accum(),
            vec![
                ("width", dm.kw),
                ("vocab", dm.ctx),
                ("slots", dm.t),
                ("tokens", dm.t),
                ("pairs", dm.t),
            ],
            vec![1.0],
            vec![c1, sm.win_ids, d_past, sm.id_seq, sm.win_cnt, sm.id_seq],
            vec![c2],
        )
        .run(
            dc_sp,
            vec![
                ("kvt", dm.kvt),
                ("hd", dm.hd),
                ("wkvt", dm.wkvt),
                ("wseq", dm.wseq),
                ("t", dm.t),
                ("kw", dm.kw),
            ],
            vec![],
            vec![d_raw, d_cross, pisa.kv_h, pisa.kv_t, p.sl.ctrl],
            vec![d_cur],
        );
    Ok((ctx, d_cur))
}

#[allow(clippy::too_many_arguments)]
fn sparse_pull(
    ctx: emit::LowerCtx,
    p: &MhcPolicy,
    q: ValId,
    k: ValId,
    v: ValId,
    lse: ValId,
    d_o: ValId,
    d_dot: ValId,
) -> Result<(emit::LowerCtx, [ValId; 3]), String> {
    let (dm, pisa) = (p.dm, p.sl.pisa);
    let alay = ops_m::lay_opt(p.dt.attn_dt);
    let v_htd = emit::make_view(&[u64::from(dm.ht), u64::from(dm.hd)], "mc_htd")?;
    let v_dko = if dm.is_stream {
        emit::make_view(&[u64::from(dm.wkvt), u64::from(dm.hd)], "mc_wkv")?
    } else {
        emit::make_view(&[u64::from(dm.kvt), u64::from(dm.hd)], "mc_kvtd")?
    };
    let (ctx, dq) = ctx.scratch(alay, v_htd);
    let (ctx, [dk_raw, dv_raw]) = ctx.scratch_n(alay, [v_dko, v_dko]);
    let mut sb_dims = vec![
        ("heads", dm.qh),
        ("kv_heads", dm.kvh),
        ("seq_q", dm.t),
        ("seq_kv", dm.wseq),
        ("head_dim", dm.hd),
        ("block_size", pisa.block_size),
        ("sel_k", pisa.sel_k),
        ("q_blocks", pisa.q_blocks),
    ];
    let mut sb_reads = vec![q, k, v, d_o, pisa.sel, pisa.cnt, lse, d_dot];
    let mut sc = ctx.sched;
    sc.use_tensorops =
        sc.use_tensorops && pisa.block_size >= 32 && pisa.block_size.is_multiple_of(32);
    if sc.use_tensorops {
        sc.threads = 256;
        sc.sg = 8;
    }
    let sb_sp = sp::sbwd_dt(p.dt.attn_dt, p.dt.split_gqa, p.dt.split_q, sc);
    if p.dt.split_gqa {
        let dkh = p.dt.split_q * dm.qh;
        let v_dkh = if p.dt.split_q > 1 {
            sb_dims.push(("dk_heads", dkh));
            sb_dims.push(("q_blkp1", pisa.kv_blocks + 1));
            sb_dims.push(("rev_len", pisa.q_blocks * pisa.sel_k));
            sb_reads.push(pisa.rev_off);
            sb_reads.push(pisa.rev_q);
            emit::make_view(
                &[u64::from(dkh), u64::from(dm.wseq), u64::from(dm.hd)],
                "mc_dkh",
            )?
        } else if dm.is_stream {
            emit::make_view(&[u64::from(dm.qh * dm.wseq), u64::from(dm.hd)], "mc_hqw")?
        } else {
            v_htd
        };
        let (ctx, [dk_h, dv_h]) = ctx.scratch_n(alay, [v_dkh, v_dkh]);
        let ctx = ctx
            .run_sched(
                sb_sp,
                sc,
                sb_dims,
                vec![dm.attn_scale],
                sb_reads,
                vec![dq, dk_h, dv_h],
            )
            .run(
                sp::gsum_dt(p.dt.attn_dt),
                vec![
                    ("outer", dm.kvh),
                    ("reduce", p.dt.split_q * (dm.qh / dm.kvh)),
                    ("inner", dm.wseq * dm.hd),
                ],
                vec![],
                vec![dk_h, dv_h],
                vec![dk_raw, dv_raw],
            );
        Ok((ctx, [dq, dk_raw, dv_raw]))
    } else {
        let ctx = ctx.run_sched(
            sb_sp,
            sc,
            sb_dims,
            vec![dm.attn_scale],
            sb_reads,
            vec![dq, dk_raw, dv_raw],
        );
        Ok((ctx, [dq, dk_raw, dv_raw]))
    }
}

/// Saved forward handles for one PISA attention core custom primitive.
#[derive(Clone, Copy)]
pub(super) struct AttnCore {
    pub visit: usize,
    pub y_qkv: ValId,
    pub q: ValId,
    pub k: ValId,
    pub v: ValId,
    pub out_ht: ValId,
    pub lse: ValId,
    pub x_attn: ValId,
}

/// Unified PISA / Natural attention core pullback (`y_qkv -> x_attn`).
pub(super) fn attn_corepull(
    ctx: emit::LowerCtx,
    p: &MhcPolicy,
    ac: AttnCore,
    d_attn: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    if let Some(nt) = p.nat_opt() {
        return attn_lagpull(ctx, p, ac.y_qkv, ac.x_attn, d_attn, nt);
    }
    let (dm, pisa) = (p.dm, p.sl.pisa);
    let v_htd = emit::make_view(&[u64::from(dm.ht), u64::from(dm.hd)], "mc_htd")?;
    let (ctx, d_o) = ctx.scratch(ops_m::lay_opt(p.dt.attn_dt), v_htd);
    let (ctx, d_dot) = ctx.scratch_vec(dm.ht, "mc_ht")?;
    let (aunp_sp, fdot_sp) = sp::aunp_specs(p.dt.attn_dt);
    let ctx = ctx
        .run(
            aunp_sp,
            vec![("ht", dm.ht), ("t", dm.t), ("d", dm.d), ("hd", dm.hd)],
            vec![],
            vec![d_attn, pisa.ht_h, pisa.ht_t],
            vec![d_o],
        )
        .run(
            fdot_sp,
            vec![("ht", dm.ht), ("hd", dm.hd)],
            vec![],
            vec![ac.out_ht, d_o],
            vec![d_dot],
        );
    let (ctx, [dq, dk_raw, dv_raw]) = sparse_pull(ctx, p, ac.q, ac.k, ac.v, ac.lse, d_o, d_dot)?;
    let (ctx, dk, dv) = if let Some(sm) = &p.sl.stream {
        let vkv = sm.visits[ac.visit];
        let (ctx, dk_c) = scatter_dkv(ctx, p, sm, dk_raw, vkv.dk_cache)?;
        let (ctx, dv_c) = scatter_dkv(ctx, p, sm, dv_raw, vkv.dv_cache)?;
        (ctx, dk_c, dv_c)
    } else {
        (ctx, dk_raw, dv_raw)
    };
    let v_qc = emit::make_view(&[u64::from(dm.t), u64::from(dm.qc)], "mc_qc")?;
    let (ctx, dqkv) = ctx.scratch_bf(p.dt.a_bf, v_qc);
    let ctx = ctx.run(
        sp::djoin_dt(p.dt.attn_dt, p.dt.a_bf),
        vec![
            ("t", dm.t),
            ("qc", dm.qc),
            ("ht", dm.ht),
            ("kvt", dm.kvt),
            ("hd", dm.hd),
        ],
        vec![],
        vec![
            dq, dk, dv, pisa.ckind, pisa.chead, pisa.cdim, pisa.cpair, pisa.cisgn, p.rcos, p.rsin,
        ],
        vec![dqkv],
    );
    Ok((ctx, dqkv))
}

/// Unified QKV linear pullback across `Backprop`, `Kacz`, and `Natural`.
pub(super) fn qkv_pull(
    ctx: emit::LowerCtx,
    p: &mut MhcPolicy,
    li: usize,
    xn_a: ValId,
    y_qkv: ValId,
    dqkv: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = p.dm;
    let w_qkv = p.sl.layers[li].qkv.w;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let (ctx, g_qkv) = ctx.scratch_mat(dm.d, dm.qc, "mc_gq")?;
    let ctx = ctx.gemm(true, false, 1.0, 1, dm.d, dm.qc, dm.t, xn_a, dqkv, g_qkv)?;
    let (ctx, dx_na, kz_q) = p.lin_pull(
        ctx,
        w_qkv,
        true,
        p.kzs[li].qkv,
        false,
        [1, dm.t, dm.d, dm.qc],
        [xn_a, y_qkv, dqkv],
        [p.dt.a_bf, None, None],
        v_td,
    )?;
    if let Some(k) = kz_q {
        p.kzs[li].qkv = Some(k);
    }
    let lg = &mut p.grads[li];
    let (ctx, aqkv) = site_m::accum_opt(ctx, lg.g_qkv, g_qkv, dm.d, dm.qc)?;
    lg.g_qkv = Some(aqkv);
    lg.qkv_act = Some((xn_a, dqkv, dm.t));
    Ok((ctx, dx_na))
}

/// Unified attention output-projection linear pullback across `Backprop`,
/// `Kacz`, and `Natural`.
pub(super) fn out_pull(
    ctx: emit::LowerCtx,
    p: &mut MhcPolicy,
    li: usize,
    x_attn: ValId,
    y_out: ValId,
    dx_yout: ValId,
) -> Result<(emit::LowerCtx, ValId), String> {
    let dm = p.dm;
    let w_out = p.sl.layers[li].out.w;
    let v_td = emit::make_view(&[u64::from(dm.t), u64::from(dm.d)], "mc_td")?;
    let (ctx, g_out) = ctx.scratch_mat(dm.d, dm.d, "mc_go")?;
    let ctx = ctx.gemm(
        true, false, 1.0, 1, dm.d, dm.d, dm.t, x_attn, dx_yout, g_out,
    )?;
    let (ctx, d_attn, kz_o) = p.lin_pull(
        ctx,
        w_out,
        true,
        p.kzs[li].out,
        false,
        [1, dm.t, dm.d, dm.d],
        [x_attn, y_out, dx_yout],
        [p.dt.a_bf, None, None],
        v_td,
    )?;
    if let Some(k) = kz_o {
        p.kzs[li].out = Some(k);
    }
    let lg = &mut p.grads[li];
    let (ctx, aout) = site_m::accum_opt(ctx, lg.g_out, g_out, dm.d, dm.d)?;
    lg.g_out = Some(aout);
    lg.out_act = Some((x_attn, dx_yout, dm.t));
    Ok((ctx, d_attn))
}
