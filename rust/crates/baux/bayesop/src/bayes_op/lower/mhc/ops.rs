use crate::lower::{emit, mhc_site, pisa as pisa_m, routed as moe_m};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::plan::{PlanBuilder, ValId};
use baux_ir::target::{State, Target};
use baux_ir::uop;
use baux_ir::uop::{Access, BinOp, DType, Dim, Expr, Shape};
use baux_semantics::arena::BlockLayout;
use baux_semantics::bayes_op::model::YarnConfig;
use baux_semantics::real::Real;

pub(crate) fn c(v: f32) -> Expr {
    Expr::c(v)
}

pub(crate) fn add_tri() -> uop::KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    uop::KernelSpec {
        name: "add_tri",
        dims: vec!["m", "n"],
        bufs: vec![
            uop::buf("a", DType::F32, Shape::Mat(m, n), Access::Read),
            uop::buf("b", DType::F32, Shape::Mat(m, n), Access::Read),
            uop::buf("c", DType::F32, Shape::Mat(m, n), Access::Read),
            uop::buf("out", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::wide_map(),
        pattern: uop::Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(
                3,
                Expr::add(Expr::add(Expr::mat(0), Expr::mat(1)), Expr::mat(2)),
            )],
        },
    }
}

pub(crate) fn slice_mat(in_dt: DType, out_dt: DType) -> uop::KernelSpec {
    let (c_dim, d, t) = (Dim::Sym("c"), Dim::Sym("d"), Dim::Sym("t"));
    let idx = Expr::fma(
        Expr::add(Expr::Param(0), Expr::Row),
        Expr::dim(d),
        Expr::Col,
    );
    let name = match (in_dt, out_dt) {
        (DType::Bf16, DType::Bf16) => "slice_mbf",
        (DType::F16, DType::F16) => "slice_mh16",
        (DType::U32, DType::F32) => "slice_u2f",
        _ => "slice_mat",
    };
    uop::KernelSpec {
        name,
        dims: vec!["c", "d", "t"],
        bufs: vec![
            uop::buf("src", in_dt, Shape::Mat(t, d), Access::Read),
            uop::buf("dst", out_dt, Shape::Mat(c_dim, d), Access::Write),
        ],
        scalars: vec![uop::sp("off")],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: c_dim,
            cols: d,
            stores: vec![(1, Expr::load(0, idx))],
        },
    }
}

pub(crate) fn cat_mat(dt: DType) -> uop::KernelSpec {
    let (mt, d, ma, mb) = (
        Dim::Sym("mt"),
        Dim::Sym("d"),
        Dim::Sym("ma"),
        Dim::Sym("mb"),
    );
    let in_a = Expr::sub(Expr::sub(Expr::dim(ma), c(0.5)), Expr::Row);
    let ra = Expr::bin(
        BinOp::Min,
        Expr::Row,
        Expr::max(Expr::sub(Expr::dim(ma), c(1.0)), c(0.0)),
    );
    let rb = Expr::max(Expr::sub(Expr::Row, Expr::dim(ma)), c(0.0));
    let va = Expr::load(0, Expr::fma(ra, Expr::dim(d), Expr::Col));
    let vb = Expr::load(1, Expr::fma(rb, Expr::dim(d), Expr::Col));
    let name = match dt {
        DType::Bf16 => "cat_mbf",
        DType::F16 => "cat_mh16",
        _ => "cat_mat",
    };
    uop::KernelSpec {
        name,
        dims: vec!["mt", "d", "ma", "mb"],
        bufs: vec![
            uop::buf("a", dt, Shape::Mat(ma, d), Access::Read),
            uop::buf("b", dt, Shape::Mat(mb, d), Access::Read),
            uop::buf("out", dt, Shape::Mat(mt, d), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: mt,
            cols: d,
            stores: vec![(2, Expr::sel(in_a, va, vb))],
        },
    }
}

pub(crate) fn exact_chunk(t: u32, s_pad: u32, lim: u64) -> Option<u32> {
    if u64::from(t).saturating_mul(u64::from(s_pad)) <= lim {
        return None;
    }
    let cap = (lim / 2).max(u64::from(s_pad));
    let mut c = t / 2;
    while c >= 16 {
        if t.is_multiple_of(c) && u64::from(c).saturating_mul(u64::from(s_pad)) <= cap {
            return Some(c);
        }
        c /= 2;
    }
    let max_c = (cap / u64::from(s_pad.max(1))).clamp(1, u64::from(t)) as u32;
    (1..=max_c).rev().find(|&d| t.is_multiple_of(d))
}

pub(crate) fn merge_rows(
    mut ctx: emit::LowerCtx,
    cols: u32,
    mut chunks: Vec<(ValId, u32)>,
    final_dst: Option<ValId>,
) -> Result<(emit::LowerCtx, ValId), String> {
    if chunks.len() == 1 {
        return Ok((ctx, chunks[0].0));
    }
    while chunks.len() > 1 {
        let mut next = Vec::with_capacity(chunks.len().div_ceil(2));
        let last_round = chunks.len() == 2;
        let mut i = 0usize;
        while i + 1 < chunks.len() {
            let (va, ma) = chunks[i];
            let (vb, mb) = chunks[i + 1];
            let mt = ma.checked_add(mb).ok_or("merge_rows overflow")?;
            let (nc, dst) = if last_round && final_dst.is_some() {
                (ctx, final_dst.unwrap())
            } else if cols == 1 {
                ctx.scratch_vec(mt, "mr_v")?
            } else {
                ctx.scratch_mat(mt, cols, "mr_m")?
            };
            ctx = nc.run(
                cat_mat(DType::F32),
                vec![("mt", mt), ("d", cols), ("ma", ma), ("mb", mb)],
                vec![],
                vec![va, vb],
                vec![dst],
            );
            next.push((dst, mt));
            i += 2;
        }
        if i < chunks.len() {
            next.push(chunks[i]);
        }
        chunks = next;
    }
    Ok((ctx, chunks[0].0))
}

/// Persistent SSA handles for one `mHC4` layer (4-Stream Sinkhorn + PISA
/// Attention + Shared/Routed MoE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSlots {
    pub attn_site: mhc_site::SiteSlots,
    pub qkv: moe_m::DenseSlots,
    pub out: moe_m::DenseSlots,
    pub moe_site: mhc_site::SiteSlots,
    pub router: moe_m::DenseSlots,
    pub shared: moe_m::SharedSlots,
    pub moe: moe_m::MoeSlots,
}

/// Per-visit full-context KV and reverse cross-chunk `dK, dV` persistent cache
/// handles (`[kvh * hd, context]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisitKv {
    pub k_cache: ValId,
    pub v_cache: ValId,
    pub dk_cache: ValId,
    pub dv_cache: ValId,
}

/// Persistent cross-chunk gradient accumulators for one `mHC-4` site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiteAcc {
    pub pred: ValId,
    pub bias: ValId,
    pub ctrl: ValId,
    pub norm: ValId,
}

/// Persistent cross-chunk gradient accumulators for one unique `mHC-4` layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerAcc {
    pub attn_site: SiteAcc,
    pub qkv: ValId,
    pub out: ValId,
    pub moe_site: SiteAcc,
    pub router: ValId,
    pub sgu: ValId,
    pub sdn: ValId,
    pub gu: ValId,
    pub dn: ValId,
}

/// Persistent cross-chunk streaming buffers for `context > chunk_rows`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamMhc {
    pub chunk_ids: ValId,
    pub win_ids: ValId,
    pub win_cnt: ValId,
    pub id_seq: ValId,
    pub one_cnt: ValId,
    pub kw_h: ValId,
    pub kw_d: ValId,
    pub w_kh: ValId,
    pub w_ti: ValId,
    pub w_cur: ValId,
    pub bcos: ValId,
    pub bsin: ValId,
    pub blk_off: ValId,
    pub k_roff: ValId,
    pub q_roff: ValId,
    pub q_blk: ValId,
    pub k_blk: ValId,
    pub loss_acc: ValId,
    pub fn_acc: ValId,
    pub emb_acc: ValId,
    pub visits: Vec<VisitKv>,
    pub layers: Vec<LayerAcc>,
}

/// Shifts base `[0..chunk_rows)` YaRN `(rcos0, rsin0)` tables by chunk base
/// angle `(bcos, bsin)` on-device (`512 B` host upload per chunk).
pub(crate) fn yarn_shift() -> uop::KernelSpec {
    let (t, hd) = (Dim::Sym("t"), Dim::Sym("hd"));
    let (c0, s0) = (Expr::mat(0), Expr::mat(1));
    let (bc, bs) = (Expr::load(2, Expr::Col), Expr::load(3, Expr::Col));
    let rcos = Expr::sub(
        Expr::mul(bc.clone(), c0.clone()),
        Expr::mul(bs.clone(), s0.clone()),
    );
    let rsin = Expr::fma(bs, c0, Expr::mul(bc, s0));
    uop::KernelSpec {
        name: "yarn_shift",
        dims: vec!["t", "hd"],
        bufs: vec![
            uop::buf("rcos0", DType::F32, Shape::Mat(t, hd), Access::Read),
            uop::buf("rsin0", DType::F32, Shape::Mat(t, hd), Access::Read),
            uop::buf("bcos", DType::F32, Shape::Vec(hd), Access::Read),
            uop::buf("bsin", DType::F32, Shape::Vec(hd), Access::Read),
            uop::buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Write),
            uop::buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: t,
            cols: hd,
            stores: vec![(4, rcos), (5, rsin)],
        },
    }
}

fn alloc_siteacc(b: PlanBuilder, d: u32) -> Result<(PlanBuilder, SiteAcc), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let vp = emit::make_view(&[u64::from(d4), 24], "sa_p")?;
    let vb = emit::make_view(&[24], "sa_b")?;
    let vc = emit::make_view(&[4], "sa_c")?;
    let vn = emit::make_view(&[u64::from(d)], "sa_n")?;
    let (b, [pred, bias, ctrl, norm]) = emit::pers_many(b, [vp, vb, vc, vn]);
    Ok((
        b,
        SiteAcc {
            pred,
            bias,
            ctrl,
            norm,
        },
    ))
}

fn alloc_sbase(b: PlanBuilder, dims: [u32; 8]) -> Result<(PlanBuilder, [ValId; 20]), String> {
    let [t, d, qh, kvh, hd, q_blocks, bs, vocab] = dims;
    let kw = kvh.saturating_mul(hd);
    let wkvt = kvh
        .checked_mul(t.checked_mul(2).ok_or("stream wseq overflow")?)
        .ok_or("stream wkvt overflow")?;
    let v_t = emit::make_view(&[u64::from(t)], "sm_t")?;
    let v_1 = emit::make_view(&[1], "sm_1")?;
    let v_d = emit::make_view(&[u64::from(d)], "sm_d")?;
    let v_hd = emit::make_view(&[u64::from(hd)], "sm_hd")?;
    let v_qb = emit::make_view(&[u64::from(q_blocks)], "sm_qb")?;
    let v_kro = emit::make_view(&[u64::from(kvh.saturating_mul(bs))], "sm_kr")?;
    let v_qro = emit::make_view(&[u64::from(qh.saturating_mul(bs))], "sm_qr")?;
    let v_qbh = emit::make_view(&[u64::from(q_blocks), u64::from(hd)], "sm_qbh")?;
    let v_kw = emit::make_view(&[u64::from(kw)], "sm_kw")?;
    let v_wk = emit::make_view(&[u64::from(wkvt)], "sm_wk")?;
    let v_vd = emit::make_view(&[u64::from(vocab), u64::from(d)], "sm_vd")?;
    let (b, p1) = emit::pers_many(b, [v_t, v_t, v_t, v_t, v_t, v_kw, v_kw, v_wk, v_wk, v_wk]);
    let (b, p2) = emit::pers_many(
        b,
        [v_hd, v_hd, v_qb, v_kro, v_qro, v_qbh, v_qbh, v_1, v_d, v_vd],
    );
    let mut ids = [p1[0]; 20];
    ids[..10].copy_from_slice(&p1);
    ids[10..].copy_from_slice(&p2);
    Ok((b, ids))
}

fn alloc_slayer(
    b: PlanBuilder,
    d: u32,
    lyr: &LayerSlots,
) -> Result<(PlanBuilder, LayerAcc), String> {
    let (b, attn_site) = alloc_siteacc(b, d)?;
    let (b, moe_site) = alloc_siteacc(b, d)?;
    let vq = emit::make_view(
        &[u64::from(lyr.qkv.in_dim), u64::from(lyr.qkv.out_dim)],
        "sa_q",
    )?;
    let vo = emit::make_view(
        &[u64::from(lyr.out.in_dim), u64::from(lyr.out.out_dim)],
        "sa_o",
    )?;
    let vr = emit::make_view(
        &[u64::from(lyr.router.in_dim), u64::from(lyr.router.out_dim)],
        "sa_r",
    )?;
    let vsgu = emit::make_view(
        &[
            u64::from(lyr.shared.w_sgu.in_dim),
            u64::from(lyr.shared.w_sgu.out_dim),
        ],
        "sa_sgu",
    )?;
    let vsdn = emit::make_view(
        &[
            u64::from(lyr.shared.w_sdn.in_dim),
            u64::from(lyr.shared.w_sdn.out_dim),
        ],
        "sa_sdn",
    )?;
    let vgu = emit::make_view(
        &[
            u64::from(lyr.moe.w_gu.in_dim),
            u64::from(lyr.moe.w_gu.out_dim),
        ],
        "sa_gu",
    )?;
    let vdn = emit::make_view(
        &[
            u64::from(lyr.moe.w_dn.in_dim),
            u64::from(lyr.moe.w_dn.out_dim),
        ],
        "sa_dn",
    )?;
    let (b, [qkv, out, router, sgu, sdn, gu, dn]) =
        emit::pers_many(b, [vq, vo, vr, vsgu, vsdn, vgu, vdn]);
    Ok((
        b,
        LayerAcc {
            attn_site,
            qkv,
            out,
            moe_site,
            router,
            sgu,
            sdn,
            gu,
            dn,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn alloc_stream(
    b: PlanBuilder,
    dims: [u32; 9],
    n_visits: usize,
    layers: &[LayerSlots],
) -> Result<(PlanBuilder, StreamMhc), String> {
    let [t, ctx, d, qh, kvh, hd, q_blocks, bs, vocab] = dims;
    let kw = kvh.saturating_mul(hd);
    let (mut b, ids) = alloc_sbase(b, [t, d, qh, kvh, hd, q_blocks, bs, vocab])?;
    let v_kv = emit::make_view(&[u64::from(kw), u64::from(ctx)], "sm_kv")?;
    let mut visits = Vec::with_capacity(n_visits);
    for _ in 0..n_visits {
        let (nb, [k_cache, v_cache, dk_cache, dv_cache]) =
            emit::pers_many(b, [v_kv, v_kv, v_kv, v_kv]);
        b = nb;
        visits.push(VisitKv {
            k_cache,
            v_cache,
            dk_cache,
            dv_cache,
        });
    }
    let mut lacc = Vec::with_capacity(layers.len());
    for lyr in layers {
        let (nb, la) = alloc_slayer(b, d, lyr)?;
        b = nb;
        lacc.push(la);
    }
    Ok((
        b,
        StreamMhc {
            chunk_ids: ids[0],
            win_ids: ids[1],
            win_cnt: ids[2],
            id_seq: ids[3],
            one_cnt: ids[4],
            kw_h: ids[5],
            kw_d: ids[6],
            w_kh: ids[7],
            w_ti: ids[8],
            w_cur: ids[9],
            bcos: ids[10],
            bsin: ids[11],
            blk_off: ids[12],
            k_roff: ids[13],
            q_roff: ids[14],
            q_blk: ids[15],
            k_blk: ids[16],
            loss_acc: ids[17],
            fn_acc: ids[18],
            emb_acc: ids[19],
            visits,
            layers: lacc,
        },
    ))
}

pub(crate) fn accum_grad(
    ctx: emit::LowerCtx,
    acc0: ValId,
    grad: ValId,
    ctrl: ValId,
    m: u32,
    n: u32,
) -> Result<(emit::LowerCtx, ValId), String> {
    let (ctx, acc1) = ctx.linear(acc0)?;
    let ctx = ctx.run(
        pisa_m::grad_accum(),
        vec![("m", m), ("n", n)],
        vec![],
        vec![acc0, grad, ctrl],
        vec![acc1],
    );
    Ok((ctx, acc1))
}

pub(crate) fn accum_sacc(
    ctx: emit::LowerCtx,
    acc: SiteAcc,
    sg: mhc_site::SiteGrads,
    ctrl: ValId,
    d: u32,
) -> Result<(emit::LowerCtx, mhc_site::SiteGrads), String> {
    let d4 = d.checked_mul(4).ok_or("mhc4 d4 overflow")?;
    let (ctx, g_pred) = accum_grad(ctx, acc.pred, sg.g_pred, ctrl, d4, 24)?;
    let (ctx, g_bias) = accum_grad(ctx, acc.bias, sg.g_bias, ctrl, 24, 1)?;
    let (ctx, g_ctrl) = accum_grad(ctx, acc.ctrl, sg.g_ctrl, ctrl, 4, 1)?;
    let (ctx, g_norm) = accum_grad(ctx, acc.norm, sg.g_norm, ctrl, d, 1)?;
    Ok((
        ctx,
        mhc_site::SiteGrads {
            g_pred,
            pred_x: sg.pred_x,
            pred_dy: sg.pred_dy,
            g_bias,
            g_ctrl,
            g_norm,
        },
    ))
}

pub(crate) fn write_ybase<T: Target>(
    st: &mut State<T>,
    bcos_id: ValId,
    bsin_id: ValId,
    yarn: YarnConfig,
    hd: u32,
    pos_base: u32,
) -> Result<(), T::Err> {
    let mut bcos = Vec::with_capacity(hd as usize);
    let mut bsin = Vec::with_capacity(hd as usize);
    let pos = f64::from(pos_base);
    for c_i in 0..hd {
        let ang = pos * yarn.inv_freq(c_i / 2, hd);
        bcos.push(Real::cos(ang) as f32);
        bsin.push(Real::sin(ang) as f32);
    }
    st.write_f32(bcos_id, &bcos)?;
    st.write_f32(bsin_id, &bsin)
}

pub(crate) struct SavedMhc {
    pub(crate) visit: usize,
    pub(crate) layer: usize,
    pub(crate) attn_sv: mhc_site::SiteSaved,
    pub(crate) xn_a: ValId,
    pub(crate) y_qkv: ValId,
    pub(crate) q: ValId,
    pub(crate) k: ValId,
    pub(crate) v: ValId,
    pub(crate) out_ht: ValId,
    pub(crate) lse: ValId,
    pub(crate) x_attn: ValId,
    pub(crate) y_out: ValId,
    pub(crate) st_mid: ValId,
    pub(crate) moe_sv: mhc_site::SiteSaved,
    pub(crate) xn_m: ValId,
    pub(crate) s_gu: ValId,
    pub(crate) s_act: ValId,
    pub(crate) y_sh: ValId,
    pub(crate) scores: ValId,
    pub(crate) top_idx: ValId,
    pub(crate) rt_sig: ValId,
    pub(crate) rt_wts: ValId,
    pub(crate) slot_pos: ValId,
    pub(crate) t_idx: ValId,
    pub(crate) t_w: ValId,
    pub(crate) x_tile: ValId,
    pub(crate) pre_gu: ValId,
    pub(crate) act_ff: ValId,
    pub(crate) y_tile: ValId,
    pub(crate) y_moe: ValId,
    pub(crate) z_moe: ValId,
    pub(crate) st_next: ValId,
}

#[derive(Default)]
pub(crate) struct LayerGrads {
    pub(crate) attn_sg: Option<mhc_site::SiteGrads>,
    pub(crate) g_qkv: Option<ValId>,
    pub(crate) qkv_act: Option<(ValId, ValId, u32)>,
    pub(crate) g_out: Option<ValId>,
    pub(crate) out_act: Option<(ValId, ValId, u32)>,
    pub(crate) moe_sg: Option<mhc_site::SiteGrads>,
    pub(crate) g_rt: Option<ValId>,
    pub(crate) rt_act: Option<(ValId, ValId, u32)>,
    pub(crate) g_sgu: Option<ValId>,
    pub(crate) sgu_act: Option<(ValId, ValId, u32)>,
    pub(crate) g_sdn: Option<ValId>,
    pub(crate) sdn_act: Option<(ValId, ValId, u32)>,
    pub(crate) g_gu: Option<ValId>,
    pub(crate) g_dn: Option<ValId>,
}

pub(crate) struct VisitGrads {
    pub(crate) moe_sg: mhc_site::SiteGrads,
    pub(crate) attn_sg: mhc_site::SiteGrads,
    pub(crate) g_sdn: ValId,
    pub(crate) g_sgu: ValId,
    pub(crate) g_rt: ValId,
    pub(crate) g_dn: ValId,
    pub(crate) g_gu: ValId,
    pub(crate) g_out: ValId,
    pub(crate) g_qkv: ValId,
    pub(crate) dy_moe: ValId,
    pub(crate) d_sgu: ValId,
    pub(crate) d_scr: ValId,
    pub(crate) dx_yout: ValId,
    pub(crate) dqkv: ValId,
}

pub(crate) fn lay_opt(bf: Option<DType>) -> BlockLayout {
    if bf.is_some() {
        BlockLayout::f16()
    } else {
        BlockLayout::f32()
    }
}
