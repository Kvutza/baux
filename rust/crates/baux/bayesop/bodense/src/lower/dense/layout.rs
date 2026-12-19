use super::super::emit;
use super::super::kacz as kacz_m;
use super::super::update as update_m;
use super::block::{NormSlots, alloc_tables};
use super::slots::LinSlots;
use super::step::{TrainCfg, TrainSlots};
use ::executor::target;
use ::plan::plan as plan_m;
use alloc::string::String;
use alloc::vec::Vec;
use semantics::arena::BlockLayout;
use semantics::bayes_op::model::{BlockOp, GraphSpec};

type GraphGeom = (Option<(u32, u32)>, Vec<u32>);

pub(crate) fn validate_graph(graph: &GraphSpec, seq: u32) -> Result<GraphGeom, String> {
    let d = graph.width;
    let mut attn_geom: Option<(u32, u32)> = None;
    let mut dims_to_check = Vec::new();
    for blk in &graph.blocks {
        match blk {
            BlockOp::Attn {
                qkv,
                out,
                q_heads,
                kv_heads,
                ..
            } => {
                if *q_heads == 0
                    || *kv_heads == 0
                    || *kv_heads > *q_heads
                    || !d.is_multiple_of(*q_heads)
                {
                    return Err(format!(
                        "invalid attention heads q={q_heads} kv={kv_heads} for width={d}"
                    ));
                }
                if !(d / *q_heads).is_multiple_of(2) {
                    return Err(format!("RoPE requires even head_dim, got {}", d / *q_heads));
                }
                let want_qc = (*q_heads + 2 * *kv_heads) * (d / *q_heads);
                if qkv.out_dim != want_qc {
                    return Err(format!(
                        "attn qkv.out_dim {} != expected {want_qc}",
                        qkv.out_dim
                    ));
                }
                if let Some((pq, pk)) = attn_geom
                    && (pq != *q_heads || pk != *kv_heads)
                {
                    return Err(String::from(
                        "lower_train requires uniform (q_heads, kv_heads) across blocks",
                    ));
                }
                attn_geom = Some((*q_heads, *kv_heads));
                dims_to_check.push(qkv.in_dim);
                dims_to_check.push(out.in_dim);
            }
            BlockOp::SwiGluMlp {
                gate_up,
                down,
                ff_dim,
                ..
            } => {
                if *ff_dim == 0 || gate_up.out_dim != 2 * *ff_dim || down.in_dim != *ff_dim {
                    return Err(format!(
                        "SwiGLU dims mismatch: ff={} gate_up.out={} down.in={}",
                        ff_dim, gate_up.out_dim, down.in_dim
                    ));
                }
                dims_to_check.push(gate_up.in_dim);
                dims_to_check.push(down.in_dim);
            }
        }
    }
    let _ = seq;
    Ok((attn_geom, dims_to_check))
}

pub(super) fn check_cfg(graph: &GraphSpec, cfg: TrainCfg) -> Result<(), String> {
    let bad = graph.width == 0
        || graph.vocab == 0
        || cfg.seq == 0
        || !cfg.gh_sigma.is_finite()
        || cfg.gh_sigma <= 0.0
        || !cfg.ridge.is_finite()
        || cfg.ridge < 0.0
        || !cfg.kacz_vel.is_finite()
        || !(0.0..=1.0).contains(&cfg.kacz_vel)
        || !cfg.tied_cap.is_finite()
        || cfg.tied_cap < 0.0
        || !cfg.secant.is_finite()
        || cfg.secant < 0.0;
    if bad {
        return Err(format!(
            "lower_train invalid config: width={} vocab={} seq={} gh_sigma={} ridge={} kacz_vel={} tied_cap={} secant={}",
            graph.width,
            graph.vocab,
            cfg.seq,
            cfg.gh_sigma,
            cfg.ridge,
            cfg.kacz_vel,
            cfg.tied_cap,
            cfg.secant
        ));
    }
    if matches!(cfg.pull, kacz_m::PullMode::Eki) {
        return Err(String::from(
            "PullMode::Eki is unsupported for dense arch; use PullMode::Backprop or PullMode::Kacz",
        ));
    }
    let _ = cfg.group_spec()?;
    Ok(())
}

fn alloc_blocks(
    mut b: plan_m::PlanBuilder,
    graph: &GraphSpec,
    opt: update_m::OptSpec,
    norm_kind: update_m::NormKind,
    use_kacz: bool,
    vel_on: bool,
) -> Result<(plan_m::PlanBuilder, Vec<NormSlots>, Vec<LinSlots>, u32), String> {
    let d = graph.width;
    let vd = emit::make_view(&[u64::from(d)], "dim")?;
    let (mut norms, mut linears, mut layers) = (Vec::new(), Vec::new(), 0u32);
    let fl_in = update_m::MatFlags {
        residual: false,
        mnd: opt.default_mnd(),
        kacz: use_kacz,
        kacz_vel: use_kacz && vel_on,
    };
    let fl_res = update_m::MatFlags {
        residual: true,
        ..fl_in
    };
    for blk in &graph.blocks {
        let (nb, nw) = b.persistent(BlockLayout::f32(), vd, plan_m::Sharding::Replicated);
        let (nb, nm) = if matches!(norm_kind, update_m::NormKind::VecNorm) {
            let (nb, m) = nb.persistent(BlockLayout::f32(), vd, plan_m::Sharding::Replicated);
            (nb, Some(m))
        } else {
            (nb, None)
        };
        norms.push(NormSlots {
            dim: d,
            w: nw,
            mom: nm,
        });
        let ((m1, n1), (m2, n2)) = match blk {
            BlockOp::Attn { qkv, out, .. } => {
                layers += 1;
                ((qkv.in_dim, qkv.out_dim), (out.in_dim, out.out_dim))
            }
            BlockOp::SwiGluMlp { gate_up, down, .. } => (
                (gate_up.in_dim, gate_up.out_dim),
                (down.in_dim, down.out_dim),
            ),
        };
        let (nb, l1) = update_m::alloc_mat(nb, 1, m1, n1, opt, fl_in)?;
        let (nb, l2) = update_m::alloc_mat(nb, 1, m2, n2, opt, fl_res)?;
        linears.push(l1);
        linears.push(l2);
        b = nb;
    }
    Ok((b, norms, linears, layers))
}

type IoSlots = (
    plan_m::PlanBuilder,
    [plan_m::ValId; 16],
    Option<plan_m::ValId>,
    Vec<plan_m::ValId>,
);

fn alloc_io(
    t: u32,
    d: u32,
    v: u32,
    r: u32,
    max_iters: u32,
    kacz_ro: bool,
) -> Result<IoSlots, String> {
    let vt = emit::make_view(&[u64::from(t)], "seq")?;
    let vd = emit::make_view(&[u64::from(d)], "dim")?;
    let v1 = emit::make_view(&[1], "one")?;
    let vc = emit::make_view(&[target::CTRL_LEN as u64], "ctrl")?;
    let v_emb = emit::make_view(&[u64::from(v), u64::from(d)], "embed")?;
    let v_r = emit::make_view(&[u64::from(r)], "ridx")?;
    let (b, head_ids) = emit::pers_many(
        plan_m::PlanBuilder::new("boep_train"),
        [
            vt, vt, vt, vt, vt, vt, vc, v1, v1, v1, v1, vt, v_emb, v_emb, vd,
        ],
    );
    let (mut b, ro_kacz) = if kacz_ro {
        let (nb, bk) = b.persistent(BlockLayout::f32(), v_emb, plan_m::Sharding::Replicated);
        (nb, Some(bk))
    } else {
        (b, None)
    };
    let (nb, fn_w) = b.persistent(BlockLayout::f32(), vd, plan_m::Sharding::Replicated);
    b = nb;
    let mut ridx = Vec::with_capacity(if kacz_ro { max_iters as usize } else { 0 });
    if kacz_ro {
        for _ in 0..max_iters {
            let (nb, ri) = b.persistent(BlockLayout::f32(), v_r, plan_m::Sharding::Replicated);
            b = nb;
            ridx.push(ri);
        }
    }
    let mut ids = [fn_w; 16];
    ids[..15].copy_from_slice(&head_ids);
    Ok((b, ids, ro_kacz, ridx))
}

fn alloc_polyopt(
    b: plan_m::PlanBuilder,
    d: u32,
    norm_kind: update_m::NormKind,
) -> Result<(plan_m::PlanBuilder, Option<plan_m::ValId>), String> {
    if !matches!(norm_kind, update_m::NormKind::VecNorm) {
        return Ok((b, None));
    }
    let vd = emit::make_view(&[u64::from(d)], "dim")?;
    let (nb, fm) = b.persistent(BlockLayout::f32(), vd, plan_m::Sharding::Replicated);
    Ok((nb, Some(fm)))
}

pub(super) fn alloc_train(
    graph: &GraphSpec,
    cfg: TrainCfg,
    groups: update_m::GroupSpec,
    r: u32,
    max_iters: u32,
    attn_geom: Option<(u32, u32)>,
) -> Result<(plan_m::PlanBuilder, TrainSlots, u32), String> {
    let (d, v, t) = (graph.width, graph.vocab, cfg.seq);
    let kacz_ro = matches!(cfg.pull, kacz_m::PullMode::Kacz);
    let (b, ids, ro_kacz, ridx) = alloc_io(t, d, v, r, max_iters, kacz_ro)?;
    let (mut b, fn_mom) = alloc_polyopt(b, d, groups.norm)?;
    let attn = if let Some((qh, kvh)) = attn_geom {
        let (nb, at) = alloc_tables(b, t, d, qh, kvh)?;
        b = nb;
        Some(at)
    } else {
        None
    };
    let (b, norms, linears, layers) = alloc_blocks(
        b,
        graph,
        cfg.opt_spec(),
        groups.norm,
        kacz_ro,
        cfg.kacz_vel > 0.0,
    )?;
    Ok((
        b,
        TrainSlots {
            tokens: ids[0],
            labels: ids[1],
            csr_uniq: ids[2],
            csr_off: ids[3],
            csr_cnt: ids[4],
            csr_rows: ids[5],
            ctrl: ids[6],
            g_ema: ids[7],
            g_bk: ids[8],
            g_scale: ids[9],
            g_acc: ids[10],
            nll: ids[11],
            embed: ids[12],
            emb_mom: ids[13],
            emb_prec: ids[14],
            ro_kacz,
            final_norm: NormSlots {
                dim: d,
                w: ids[15],
                mom: fn_mom,
            },
            norms,
            linears,
            ridx,
            attn,
        },
        layers,
    ))
}
