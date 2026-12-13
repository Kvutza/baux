//! Persistent weight and optimizer-state tensor inventory for dense and `mHC4`
//! unified-IR training plans.

use baux_bayesop::lower::mhc_site::SiteSlots;
use baux_bayesop::lower::opt_sub::{RmtSlots, SpikeSlots};
use baux_bayesop::lower::{CondState, MatSlot, MhcPlan, MndSlots};
use baux_bayesop::{BlockOp, EvalPlan, GraphSpec, TrainPlan};
use baux_ir::plan::ValId;
use baux_ir::target::{CTRL_LEN, State, Target};

use super::session::PlanKind;

pub type LayoutEntry = (String, usize, Vec<usize>);

/// Named persistent tensor slot inside a compiled training plan.
pub struct SlotMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub id: ValId,
}

fn push_slot(out: &mut Vec<SlotMeta>, name: String, shape: Vec<usize>, id: ValId) {
    out.push(SlotMeta { name, shape, id });
}

fn dense_weights(graph: &GraphSpec, tp: &TrainPlan) -> Vec<SlotMeta> {
    let (d, v) = (tp.width as usize, tp.vocab as usize);
    let mut out = Vec::with_capacity(2 + graph.blocks.len() * 3);
    push_slot(
        &mut out,
        String::from("embedding_readout"),
        vec![v, d],
        tp.slots.embed,
    );
    for (bi, blk) in graph.blocks.iter().enumerate() {
        let layer = bi / 2;
        match blk {
            BlockOp::Attn { qkv, out: wo, .. } => {
                push_slot(
                    &mut out,
                    format!("l{layer}.att_norm"),
                    vec![d],
                    tp.slots.norms[bi].w,
                );
                push_slot(
                    &mut out,
                    format!("l{layer}.qkv"),
                    vec![qkv.in_dim as usize, qkv.out_dim as usize],
                    tp.slots.linears[bi * 2].w,
                );
                push_slot(
                    &mut out,
                    format!("l{layer}.out"),
                    vec![wo.in_dim as usize, wo.out_dim as usize],
                    tp.slots.linears[bi * 2 + 1].w,
                );
            }
            BlockOp::SwiGluMlp { gate_up, down, .. } => {
                push_slot(
                    &mut out,
                    format!("l{layer}.ffn_norm"),
                    vec![d],
                    tp.slots.norms[bi].w,
                );
                push_slot(
                    &mut out,
                    format!("l{layer}.gate_up"),
                    vec![gate_up.in_dim as usize, gate_up.out_dim as usize],
                    tp.slots.linears[bi * 2].w,
                );
                push_slot(
                    &mut out,
                    format!("l{layer}.down"),
                    vec![down.in_dim as usize, down.out_dim as usize],
                    tp.slots.linears[bi * 2 + 1].w,
                );
            }
        }
    }
    push_slot(
        &mut out,
        String::from("final_norm"),
        vec![d],
        tp.slots.final_norm.w,
    );
    out
}

fn site_weights(out: &mut Vec<SlotMeta>, tag: &str, site: &SiteSlots, d: usize) {
    push_slot(out, format!("{tag}_norm"), vec![d], site.norm);
    push_slot(
        out,
        format!("{tag}_pred"),
        vec![site.pred.in_dim as usize, site.pred.out_dim as usize],
        site.pred.w,
    );
    push_slot(out, format!("{tag}_bias"), vec![24], site.bias);
    push_slot(out, format!("{tag}_ctrl"), vec![4], site.ctrl);
}

fn mat_weight(out: &mut Vec<SlotMeta>, name: String, slot: &MatSlot) {
    push_slot(
        out,
        name,
        vec![slot.in_dim as usize, slot.out_dim as usize],
        slot.w,
    );
}

fn mhc_weights(mp: &MhcPlan) -> Vec<SlotMeta> {
    let d = mp.model.d_model as usize;
    let v = mp.slots.short.vocab as usize;
    let mut out = Vec::with_capacity(2 + mp.slots.layers.len() * 15);
    push_slot(
        &mut out,
        String::from("embedding_readout"),
        vec![v, d],
        mp.slots.embed,
    );
    for (li, lyr) in mp.slots.layers.iter().enumerate() {
        site_weights(&mut out, &format!("l{li}.att"), &lyr.attn_site, d);
        mat_weight(&mut out, format!("l{li}.qkv"), &lyr.qkv);
        mat_weight(&mut out, format!("l{li}.out"), &lyr.out);
        site_weights(&mut out, &format!("l{li}.moe"), &lyr.moe_site, d);
        mat_weight(&mut out, format!("l{li}.router"), &lyr.router);
        mat_weight(&mut out, format!("l{li}.shared_gu"), &lyr.shared.w_sgu);
        mat_weight(&mut out, format!("l{li}.shared_dn"), &lyr.shared.w_sdn);
        mat_weight(&mut out, format!("l{li}.gate_up"), &lyr.moe.w_gu);
        mat_weight(&mut out, format!("l{li}.down"), &lyr.moe.w_dn);
    }
    push_slot(
        &mut out,
        String::from("final_norm"),
        vec![d],
        mp.slots.final_norm,
    );
    out
}

/// Canonical trainable parameter slots for a compiled plan.
pub fn slot_table<T: Target<Err = String>>(kind: &PlanKind<T>) -> Vec<SlotMeta> {
    match kind {
        PlanKind::Dense { graph, tp, .. } => dense_weights(graph, tp),
        PlanKind::Mhc { mp, .. } => mhc_weights(mp),
    }
}

fn spike_table(out: &mut Vec<SlotMeta>, base: &str, side: &str, sp: &SpikeSlots) {
    let (dim, rank) = (sp.dim as usize, sp.rank as usize);
    for (tag, shape, id) in [
        ("u", vec![dim, rank], sp.u_mat),
        ("c", vec![rank, rank], sp.c_mat),
        ("m", vec![rank, rank], sp.m_mat),
        ("qorth", vec![rank, rank], sp.q_orth),
        ("qcore", vec![rank, rank], sp.q_core),
        ("pcoreinv", vec![rank, rank], sp.p_core_inv),
        ("tau", vec![1], sp.tau_stats),
    ] {
        push_slot(out, format!("{base}.spike_{side}.{tag}"), shape, id);
    }
}

fn rmt_table(out: &mut Vec<SlotMeta>, base: &str, rmt: &RmtSlots) {
    let k = rmt.rank as usize;
    push_slot(
        out,
        format!("{base}.rmt.q"),
        vec![rmt.batch as usize * rmt.dim as usize, k],
        rmt.q_mat,
    );
    push_slot(out, format!("{base}.rmt.eye"), vec![k, k], rmt.eye);
}

fn site_table(out: &mut Vec<SlotMeta>, base: &str, site: &SiteSlots, d: usize) {
    mat_table(out, &format!("{base}_pred"), &site.pred);
    for (tag, shape, id) in [
        ("bias.mom", vec![24], Some(site.bias_m)),
        ("bias.var", vec![24], site.bias_v),
        ("ctrl.mom", vec![4], Some(site.ctrl_m)),
        ("ctrl.var", vec![4], site.ctrl_v),
        ("norm.mom", vec![d], Some(site.norm_m)),
        ("norm.var", vec![d], site.norm_v),
    ] {
        if let Some(vid) = id {
            push_slot(out, format!("{base}_{tag}"), shape, vid);
        }
    }
}

fn push_mnd(out: &mut Vec<SlotMeta>, base: &str, di: usize, do_: usize, mnd: MndSlots) {
    push_slot(out, format!("{base}.row_v"), vec![di], mnd.row_v);
    push_slot(out, format!("{base}.col_v"), vec![do_], mnd.col_v);
}

fn push_ada(out: &mut Vec<SlotMeta>, base: &str, mats: u32, ada_c: Option<ValId>) {
    if let Some(ac) = ada_c {
        push_slot(out, format!("{base}.ada_c"), vec![mats as usize], ac);
    }
}

fn opt_spike(out: &mut Vec<SlotMeta>, base: &str, tag: &str, sp: Option<SpikeSlots>) {
    if let Some(sp) = sp {
        spike_table(out, base, tag, &sp);
    }
}

fn cond_table(out: &mut Vec<SlotMeta>, base: &str, slot: &MatSlot) {
    let (di, do_) = (slot.in_dim as usize, slot.out_dim as usize);
    match slot.cond {
        CondState::Polya { prec } => push_slot(out, format!("{base}.prec"), vec![do_], prec),
        CondState::Polar { ada_c } => push_ada(out, base, slot.matrices, ada_c),
        CondState::MndPolar { mnd, ada_c } => {
            push_mnd(out, base, di, do_, mnd);
            push_ada(out, base, slot.matrices, ada_c);
        }
        CondState::MndDiag { mnd } => push_mnd(out, base, di, do_, mnd),
        CondState::KronPolar { left, right, ada_c } => {
            spike_table(out, base, "l", &left);
            spike_table(out, base, "r", &right);
            push_ada(out, base, slot.matrices, ada_c);
        }
        CondState::KronDiag { left, right } => {
            spike_table(out, base, "l", &left);
            spike_table(out, base, "r", &right);
        }
        CondState::NewtonPolar { left, ada_c } => {
            spike_table(out, base, "l", &left);
            push_ada(out, base, slot.matrices, ada_c);
        }
        CondState::RmtPolar { rmt } => rmt_table(out, base, &rmt),
        CondState::RelFaml {
            rmt,
            ada_c,
            prev_cross,
            mnd,
        } => {
            push_slot(out, format!("{base}.prev_g"), vec![di, do_], prev_cross);
            if let Some(m) = mnd {
                push_mnd(out, base, di, do_, m);
            }
            rmt_table(out, base, &rmt);
            push_ada(out, base, slot.matrices, Some(ada_c));
        }
        CondState::StripPolar { strip: _, ada_c } => push_ada(out, base, slot.matrices, ada_c),
        CondState::PolyPolar { poly, spike } => {
            opt_spike(out, base, "l", spike);
            rmt_table(out, base, &poly.rmt);
        }
    }
}

fn mat_table(out: &mut Vec<SlotMeta>, base: &str, slot: &MatSlot) {
    let (di, do_) = (slot.in_dim as usize, slot.out_dim as usize);
    push_slot(out, format!("{base}.mom"), vec![di, do_], slot.mom);
    if let Some(m) = slot.mona {
        push_slot(out, format!("{base}.mona"), vec![di, do_], m);
    }
    cond_table(out, base, slot);
    if let Some(kz) = slot.kacz {
        push_slot(out, format!("{base}.kacz"), vec![do_, di], kz.op);
        if let Some(kv) = kz.vel {
            push_slot(out, format!("{base}.kacz_v"), vec![do_, di], kv);
        }
    }
}

fn dense_state(graph: &GraphSpec, tp: &TrainPlan) -> Vec<SlotMeta> {
    let (d, v, sl) = (tp.width as usize, tp.vocab as usize, &tp.slots);
    let mut out = Vec::with_capacity(8 + graph.blocks.len() * 6);
    for (name, shape, id) in [
        ("ctrl", vec![CTRL_LEN], sl.ctrl),
        ("g_ema", vec![1], sl.g_ema),
        ("g_bk", vec![1], sl.g_bk),
        ("g_scale", vec![1], sl.g_scale),
        ("embedding_readout.mom", vec![v, d], sl.emb_mom),
        ("embedding_readout.prec", vec![d], sl.emb_prec),
    ] {
        push_slot(&mut out, String::from(name), shape, id);
    }
    if let Some(fm) = sl.final_norm.mom {
        push_slot(&mut out, String::from("final_norm.mom"), vec![d], fm);
    }
    for (ni, nm) in sl.norms.iter().enumerate() {
        if let Some(m) = nm.mom {
            push_slot(&mut out, format!("norm{ni}.mom"), vec![d], m);
        }
    }
    if let Some(kz) = sl.ro_kacz {
        push_slot(&mut out, String::from("readout_kacz"), vec![v, d], kz);
    }
    for (bi, blk) in graph.blocks.iter().enumerate() {
        let layer = bi / 2;
        let (n0, n1) = match blk {
            BlockOp::Attn { .. } => ("qkv", "out"),
            BlockOp::SwiGluMlp { .. } => ("gate_up", "down"),
        };
        mat_table(&mut out, &format!("l{layer}.{n0}"), &sl.linears[bi * 2]);
        mat_table(&mut out, &format!("l{layer}.{n1}"), &sl.linears[bi * 2 + 1]);
    }
    out
}

fn mhc_state(mp: &MhcPlan) -> Vec<SlotMeta> {
    let (d, v, sl) = (
        mp.model.d_model as usize,
        mp.slots.short.vocab as usize,
        &mp.slots,
    );
    let mut out = Vec::with_capacity(10 + sl.layers.len() * 24);
    for (name, shape, id) in [
        ("ctrl", vec![CTRL_LEN], Some(sl.ctrl)),
        ("g_ema", vec![1], Some(sl.g_ema)),
        ("g_bk", vec![1], Some(sl.g_bk)),
        ("g_scale", vec![1], Some(sl.g_scale)),
        ("embedding_readout.mom", vec![v, d], Some(sl.emb_mom)),
        ("embedding_readout.var", vec![v, d], sl.emb_var),
        ("adam.bc1", vec![1], Some(sl.bc1)),
        ("adam.bc2", vec![1], Some(sl.bc2)),
        ("final_norm.mom", vec![d], Some(sl.fn_mom)),
        ("final_norm.var", vec![d], sl.fn_var),
    ] {
        if let Some(vid) = id {
            push_slot(&mut out, String::from(name), shape, vid);
        }
    }
    for (li, lyr) in sl.layers.iter().enumerate() {
        site_table(&mut out, &format!("l{li}.att"), &lyr.attn_site, d);
        mat_table(&mut out, &format!("l{li}.qkv"), &lyr.qkv);
        mat_table(&mut out, &format!("l{li}.out"), &lyr.out);
        site_table(&mut out, &format!("l{li}.moe"), &lyr.moe_site, d);
        mat_table(&mut out, &format!("l{li}.router"), &lyr.router);
        mat_table(&mut out, &format!("l{li}.shared_gu"), &lyr.shared.w_sgu);
        mat_table(&mut out, &format!("l{li}.shared_dn"), &lyr.shared.w_sdn);
        mat_table(&mut out, &format!("l{li}.gate_up"), &lyr.moe.w_gu);
        mat_table(&mut out, &format!("l{li}.down"), &lyr.moe.w_dn);
    }
    out
}

/// Every persistent optimizer/controller buffer read before writing on future
/// steps (excluded per-step scratch like `nll` and CSR tables).
pub fn state_table<T: Target<Err = String>>(kind: &PlanKind<T>) -> Vec<SlotMeta> {
    match kind {
        PlanKind::Dense { graph, tp, .. } => dense_state(graph, tp),
        PlanKind::Mhc { mp, .. } => mhc_state(mp),
    }
}

pub fn inventory<T: Target<Err = String>>(kind: &PlanKind<T>) -> Vec<(String, Vec<usize>)> {
    slot_table(kind)
        .into_iter()
        .chain(state_table(kind))
        .map(|s| (s.name, s.shape))
        .collect()
}

pub fn layout<T: Target<Err = String>>(kind: &PlanKind<T>) -> Vec<LayoutEntry> {
    let slots = slot_table(kind);
    let mut cursor = 0usize;
    let mut entries = Vec::with_capacity(slots.len());
    for slot in slots {
        let elems: usize = slot.shape.iter().product();
        entries.push((slot.name, cursor, slot.shape));
        cursor += elems;
    }
    entries
}

pub fn param_count<T: Target<Err = String>>(kind: &PlanKind<T>) -> usize {
    slot_table(kind)
        .iter()
        .map(|s| s.shape.iter().product::<usize>())
        .sum()
}

pub fn zero_dense<T: Target<Err = String>>(
    graph: &GraphSpec,
    tp: &TrainPlan,
    ep: &EvalPlan,
    est: &mut State<T>,
    span: &str,
) -> Result<(), String> {
    if matches!(span, "embedding_readout" | "embed") {
        let len = (tp.vocab as usize) * (tp.width as usize);
        return est.write_f32(ep.embed, &vec![0.0f32; len]);
    }
    let mut matched = false;
    for (bi, blk) in graph.blocks.iter().enumerate() {
        let layer = bi / 2;
        let (m0, m1) = match blk {
            BlockOp::Attn { qkv, out, .. } => (
                span == "qkv" || span == qkv.name || span == format!("layers.{layer}.qkv"),
                matches!(span, "attention_output" | "out")
                    || span == out.name
                    || span == format!("layers.{layer}.attention_output"),
            ),
            BlockOp::SwiGluMlp { gate_up, down, .. } => (
                matches!(span, "expert_gate_up" | "gate_up")
                    || span == gate_up.name
                    || span == format!("layers.{layer}.expert_gate_up"),
                matches!(span, "expert_down" | "mlp_down" | "down")
                    || span == down.name
                    || span == format!("layers.{layer}.expert_down"),
            ),
        };
        if m0 {
            let (pw, m, n) = ep.weights[bi * 2];
            est.write_f32(pw, &vec![0.0f32; (m as usize) * (n as usize)])?;
            matched = true;
        }
        if m1 {
            let (pw, m, n) = ep.weights[bi * 2 + 1];
            est.write_f32(pw, &vec![0.0f32; (m as usize) * (n as usize)])?;
            matched = true;
        }
    }
    if !matched {
        return Err(format!("unknown tensor span {span:?} for zeroing"));
    }
    Ok(())
}

fn mhc_spans(mp: &MhcPlan, span: &str) -> Result<Vec<(ValId, usize)>, String> {
    let d = mp.model.d_model as usize;
    let v = mp.slots.short.vocab as usize;
    if matches!(span, "embedding_readout" | "embed") {
        return Ok(vec![(mp.slots.embed, v * d)]);
    }
    let mut out = Vec::new();
    let push = |out: &mut Vec<(ValId, usize)>, s: &MatSlot| {
        out.push((s.w, (s.in_dim as usize) * (s.out_dim as usize)));
    };
    for (li, lyr) in mp.slots.layers.iter().enumerate() {
        if span == "qkv" || span == format!("layers.{li}.qkv") {
            push(&mut out, &lyr.qkv);
        }
        if matches!(span, "attention_output" | "out")
            || span == format!("layers.{li}.attention_output")
        {
            push(&mut out, &lyr.out);
        }
        if matches!(span, "expert_gate_up" | "gate_up")
            || span == format!("layers.{li}.expert_gate_up")
        {
            push(&mut out, &lyr.moe.w_gu);
            push(&mut out, &lyr.shared.w_sgu);
        }
        if matches!(span, "expert_down" | "mlp_down" | "down")
            || span == format!("layers.{li}.expert_down")
        {
            push(&mut out, &lyr.moe.w_dn);
            push(&mut out, &lyr.shared.w_sdn);
        }
        if span == "router" || span == format!("layers.{li}.router") {
            push(&mut out, &lyr.router);
        }
    }
    if out.is_empty() {
        return Err(format!("unknown tensor span {span:?} for zeroing"));
    }
    Ok(out)
}

fn restore_saved<T: Target<Err = String>>(st: &mut State<T>, saved: Vec<(ValId, Vec<u8>)>) {
    for (id, raw) in saved.into_iter().rev() {
        let _ = st.write_val(id, &raw);
    }
}

pub fn zero_mhc<T: Target<Err = String>>(
    mp: &MhcPlan,
    st: &mut State<T>,
    spans: &[String],
) -> Result<Vec<(ValId, Vec<u8>)>, String> {
    let mut saved = Vec::new();
    for span in spans {
        let list = match mhc_spans(mp, span.as_str()) {
            Ok(v) => v,
            Err(err) => {
                restore_saved(st, saved);
                return Err(err);
            }
        };
        for (id, elems) in list {
            let mut raw = vec![0u8; elems * 4];
            if let Err(err) = st
                .read_val(id, &mut raw)
                .and_then(|()| st.write_f32(id, &vec![0.0f32; elems]))
            {
                restore_saved(st, saved);
                return Err(err);
            }
            saved.push((id, raw));
        }
    }
    Ok(saved)
}
