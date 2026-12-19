//! Machine-computed credit-assignment inspection directly over a lowered
//! [`CompiledPlan`] (no hardcoded claims from configuration flags).

use alloc::vec;
use alloc::vec::Vec;

use super::kacz::PullMode;
use ::plan::plan::{CompiledPlan, Ownership, PlanOp, ValId};
use ::uop::uop::{KernelSpec, Pattern, TileSchedule};

/// Persistent weight and optional Kaczmarz dual handles for one model
/// component.
#[derive(Clone, Debug, Default)]
pub struct GroupSlots {
    pub weights: Vec<(ValId, usize)>,
    pub kacz_ops: Vec<ValId>,
}

/// Architecture-independent slot inventory inspected by [`inspect_credit`].
#[derive(Clone, Debug)]
pub struct CreditSlots {
    pub pull: PullMode,
    pub has_mhc: bool,
    pub has_attn: bool,
    pub has_mlp: bool,
    pub qkv: GroupSlots,
    pub out: GroupSlots,
    pub shared: GroupSlots,
    pub router: GroupSlots,
    pub routed_moe: GroupSlots,
    pub readout: GroupSlots,
    pub mhc_pred: GroupSlots,
    pub norm_params: usize,
    pub site_params: usize,
}

/// Machine-computed per-component credit mechanisms and exact
/// weight-transport-free / derivative-free parameter coverage derived from a
/// lowered [`CompiledPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CreditInfo {
    pub pull: PullMode,
    pub qkv: &'static str,
    pub out: &'static str,
    pub shared: &'static str,
    pub router: &'static str,
    pub routed_moe: &'static str,
    pub readout: &'static str,
    pub attention: &'static str,
    pub swiglu: &'static str,
    pub norms: &'static str,
    pub mhc_site: &'static str,
    pub total_params: usize,
    pub matrix_params: usize,
    pub zero_wt_params: usize,
    pub zero_deriv_params: usize,
    pub wt_gemms: usize,
    pub deriv_kernels: usize,
}

impl CreditInfo {
    /// Exact fraction of matrix/embedding parameters whose backward pullback
    /// executes zero `W^T` GEMMs (`1.0` when `matrix_params == 0`).
    #[must_use]
    pub fn wt_ratio(&self) -> f64 {
        if self.matrix_params == 0 {
            1.0
        } else {
            (self.zero_wt_params as f64) / (self.matrix_params as f64)
        }
    }

    /// Exact fraction of total parameters whose backward credit path executes
    /// zero `W^T` GEMMs and zero analytical/FD derivatives (`1.0` when
    /// `total_params == 0`).
    #[must_use]
    pub fn deriv_ratio(&self) -> f64 {
        if self.total_params == 0 {
            1.0
        } else {
            (self.zero_deriv_params as f64) / (self.total_params as f64)
        }
    }
}

fn root_id(plan: &CompiledPlan, mut id: ValId) -> ValId {
    let mut hops = 0usize;
    while let Some(v) = plan.values.get(id.0 as usize) {
        match v.ownership {
            Ownership::Linear(parent) if hops < plan.values.len() => {
                id = parent;
                hops += 1;
            }
            _ => break,
        }
    }
    id
}

fn is_viewop(name: &str) -> bool {
    name.starts_with("cast_")
        || name.starts_with("pad_")
        || name == "embed_gather"
        || name.starts_with("slice_")
}

fn is_transop(name: &str) -> bool {
    name.starts_with("cast_") && name.ends_with("_t")
}

fn is_kaczop(name: &str) -> bool {
    matches!(
        name,
        "gated_add" | "kacz_vupd" | "kacz_pred" | "kacz_sdiff" | "axpby" | "row_accum"
    )
}

fn is_kaczid(slots: &CreditSlots, id: ValId) -> bool {
    slots.qkv.kacz_ops.contains(&id)
        || slots.out.kacz_ops.contains(&id)
        || slots.shared.kacz_ops.contains(&id)
        || slots.router.kacz_ops.contains(&id)
        || slots.routed_moe.kacz_ops.contains(&id)
        || slots.readout.kacz_ops.contains(&id)
        || slots.mhc_pred.kacz_ops.contains(&id)
}

fn is_weightid(slots: &CreditSlots, id: ValId) -> bool {
    let has = |g: &GroupSlots| g.weights.iter().any(|&(w, _)| w == id);
    has(&slots.qkv)
        || has(&slots.out)
        || has(&slots.shared)
        || has(&slots.router)
        || has(&slots.routed_moe)
        || has(&slots.readout)
        || has(&slots.mhc_pred)
}

fn is_readoutw(slots: &CreditSlots, id: ValId) -> bool {
    slots.readout.weights.iter().any(|&(w, _)| w == id)
}

type Origin = Option<(ValId, bool)>;

fn lookup_orig(plan: &CompiledPlan, orig: &[Origin], id: ValId) -> Origin {
    orig.get(id.0 as usize)
        .copied()
        .flatten()
        .or_else(|| orig.get(root_id(plan, id).0 as usize).copied().flatten())
}

fn prop_origins(
    plan: &CompiledPlan,
    slots: &CreditSlots,
    steps: &[::plan::plan::PlanStep],
    orig: &mut [Origin],
) {
    for step in steps {
        match &step.op {
            PlanOp::Repeat { body, .. } => prop_origins(plan, slots, body, orig),
            PlanOp::Kernel { name, .. } => {
                let Some(&r0) = step.reads.first() else {
                    continue;
                };
                if is_viewop(name) {
                    if let Some((o, tr)) = lookup_orig(plan, orig, r0) {
                        let next_tr = tr ^ is_transop(name);
                        for &w in &step.writes {
                            if let Some(dst) = orig.get_mut(w.0 as usize) {
                                *dst = Some((o, next_tr));
                            }
                        }
                    }
                } else if is_kaczop(name)
                    && let Some((o, tr)) = lookup_orig(plan, orig, r0)
                    && is_kaczid(slots, o)
                {
                    for &w in &step.writes {
                        if let Some(dst) = orig.get_mut(w.0 as usize) {
                            *dst = Some((o, tr));
                        }
                    }
                }
            }
            PlanOp::Opaque { .. } | PlanOp::Collective { .. } | PlanOp::Indirect { .. } => {}
        }
    }
}

fn seed_origins(plan: &CompiledPlan, slots: &CreditSlots) -> Vec<Origin> {
    let n = plan.values.len();
    let mut orig = vec![None; n];
    let mut mark = |id: ValId| {
        if let Some(slot) = orig.get_mut(id.0 as usize) {
            *slot = Some((id, false));
        }
    };
    for g in [
        &slots.qkv,
        &slots.out,
        &slots.shared,
        &slots.router,
        &slots.routed_moe,
        &slots.readout,
        &slots.mhc_pred,
    ] {
        for &(w, _) in &g.weights {
            mark(w);
        }
        for &k in &g.kacz_ops {
            mark(k);
        }
    }
    prop_origins(plan, slots, &plan.steps, &mut orig);
    orig
}

#[derive(Default)]
struct ScanAcc {
    wt_reads: Vec<ValId>,
    kz_reads: Vec<ValId>,
    wt_gemms: usize,
    deriv_kernels: usize,
    has_nat_op: bool,
    has_attn_bwd: bool,
    has_attn_nat: bool,
    has_sw_bwd: bool,
    has_sw_gh3: bool,
    has_sw_stein: bool,
    has_sw_nat: bool,
    has_rms_tan: bool,
    has_norm_nat: bool,
    has_site_deriv: bool,
    has_site_nat: bool,
    has_route_deriv: bool,
}

fn push_uniq(list: &mut Vec<ValId>, id: ValId) {
    if !list.contains(&id) {
        list.push(id);
    }
}

fn scan_gemm(
    plan: &CompiledPlan,
    slots: &CreditSlots,
    orig: &[Origin],
    reads: &[ValId],
    ta: bool,
    tb: bool,
    acc: &mut ScanAcc,
) {
    let a_tr = reads
        .first()
        .and_then(|&r| lookup_orig(plan, orig, r))
        .is_some_and(|(_, tr)| tr);
    let b_tr = reads
        .get(1)
        .and_then(|&r| lookup_orig(plan, orig, r))
        .is_some_and(|(_, tr)| tr);
    let log_ta = ta ^ a_tr;
    let log_tb = tb ^ b_tr;
    for &r in reads.iter().take(2) {
        let Some((o, _)) = lookup_orig(plan, orig, r) else {
            continue;
        };
        if is_weightid(slots, o) {
            // Chunked exact readout rematerializes forward logits via logical
            // `h_c @ sub_emb^T` (`log_ta=false, log_tb=true`), whereas exact
            // readout pullback is logical `delta @ sub_emb` (`log_ta=false,
            // log_tb=false`, even when Tensor-Core `fold_nt` fuses a
            // `cast_*_t` transpose onto `sub_emb` and flips physical `tb`).
            let is_ro_remat = is_readoutw(slots, o) && !log_ta && log_tb;
            if !is_ro_remat {
                acc.wt_gemms += 1;
                push_uniq(&mut acc.wt_reads, o);
            }
        } else if is_kaczid(slots, o) && !log_ta && !log_tb {
            push_uniq(&mut acc.kz_reads, o);
        }
    }
}

fn scan_step(
    plan: &CompiledPlan,
    specs: &[(KernelSpec, TileSchedule)],
    slots: &CreditSlots,
    orig: &[Origin],
    step: &::plan::plan::PlanStep,
    acc: &mut ScanAcc,
) {
    let PlanOp::Kernel { name, spec_idx, .. } = &step.op else {
        if let PlanOp::Repeat { body, .. } = &step.op {
            for sub in body {
                scan_step(plan, specs, slots, orig, sub, acc);
            }
        }
        return;
    };
    if let Some((spec, _)) = specs.get(*spec_idx) {
        match spec.pattern {
            Pattern::Gemm {
                trans_a, trans_b, ..
            } => scan_gemm(plan, slots, orig, &step.reads, trans_a, trans_b, acc),
            Pattern::RaggedGemm { trans_b, .. } => {
                scan_gemm(plan, slots, orig, &step.reads, false, trans_b, acc);
            }
            _ => {}
        }
    }
    if name.starts_with("sparse_bwd")
        || name.starts_with("sparse_hbwd")
        || name.starts_with("sparse_sbwd")
        || name.starts_with("sparse_pull")
        || name.starts_with("flash_pull")
        || *name == "em_score"
    {
        acc.has_attn_bwd = true;
        acc.deriv_kernels += 1;
    } else if name.starts_with("mn_l") {
        acc.has_attn_nat = true;
    } else if name.starts_with("swiglu_bwd") || name.starts_with("swbwd_") {
        acc.has_sw_bwd = true;
        acc.deriv_kernels += 1;
    } else if name.starts_with("swiglu_gh3") {
        acc.has_sw_gh3 = true;
        acc.deriv_kernels += 1;
    } else if name.starts_with("sw_st") {
        acc.has_sw_stein = true;
    } else if *name == "nat_mslope" {
        acc.has_sw_nat = true;
    } else if *name == "rms_tangent" {
        acc.has_rms_tan = true;
        acc.deriv_kernels += 1;
    } else if *name == "nat_cslope" {
        acc.has_norm_nat = true;
    } else if *name == "sink4_bwd"
        || *name == "raw_pull"
        || name.starts_with("mhc_bwd")
        || *name == "site_dst"
        || name.starts_with("sdst_")
    {
        acc.has_site_deriv = true;
        acc.deriv_kernels += 1;
    } else if name.starts_with("ns_") {
        acc.has_site_nat = true;
    } else if *name == "route_dtop" {
        acc.has_route_deriv = true;
        acc.deriv_kernels += 1;
    } else if name.starts_with("nt_xs") || *name == "nt_fit" {
        acc.has_nat_op = true;
    }
}

fn classify_mat(group: &GroupSlots, acc: &ScanAcc) -> (&'static str, usize, usize) {
    if group.weights.is_empty() {
        return ("none", 0, 0);
    }
    let mut total = 0usize;
    let mut zero_wt = 0usize;
    for &(w, p) in &group.weights {
        total += p;
        if !acc.wt_reads.contains(&w) {
            zero_wt += p;
        }
    }
    let mech = if zero_wt == 0 {
        "backprop"
    } else if zero_wt < total {
        "mixed"
    } else if !group.kacz_ops.is_empty() && group.kacz_ops.iter().all(|k| acc.kz_reads.contains(k))
    {
        "kacz"
    } else if acc.has_nat_op {
        "eki"
    } else {
        "unknown"
    };
    (mech, total, zero_wt)
}

/// Inspects `plan.steps[eval_steps..]` directly to compute per-component
/// credit mechanisms and exact weight-transport-free / derivative-free
/// parameter coverage.
#[must_use]
pub fn inspect_credit(
    plan: &CompiledPlan,
    specs: &[(KernelSpec, TileSchedule)],
    eval_steps: usize,
    slots: &CreditSlots,
) -> CreditInfo {
    let orig = seed_origins(plan, slots);
    let mut acc = ScanAcc::default();
    let start = eval_steps.min(plan.steps.len());
    for step in &plan.steps[start..] {
        scan_step(plan, specs, slots, &orig, step, &mut acc);
    }

    let (qkv, p_qkv, z_qkv) = classify_mat(&slots.qkv, &acc);
    let (out, p_out, z_out) = classify_mat(&slots.out, &acc);
    let (shared, p_sh, z_sh) = classify_mat(&slots.shared, &acc);
    let (router, p_rt, z_rt) = classify_mat(&slots.router, &acc);
    let (routed_moe, p_moe, z_moe) = classify_mat(&slots.routed_moe, &acc);
    let (readout, p_ro, z_ro) = classify_mat(&slots.readout, &acc);
    let (pred_m, p_pr, z_pr) = classify_mat(&slots.mhc_pred, &acc);

    let attention = if !slots.has_attn {
        "none"
    } else if acc.has_attn_bwd {
        "backprop"
    } else if acc.has_attn_nat || acc.has_nat_op {
        "eki"
    } else {
        "unknown"
    };
    let swiglu = if !slots.has_mlp {
        "none"
    } else if acc.has_sw_bwd {
        "backprop"
    } else if acc.has_sw_gh3 {
        "gh3"
    } else if acc.has_sw_stein {
        "stein"
    } else if acc.has_sw_nat {
        "eki"
    } else {
        "unknown"
    };
    let norms = if slots.norm_params == 0 {
        "none"
    } else if acc.has_rms_tan {
        "backprop"
    } else if acc.has_norm_nat {
        "eki"
    } else {
        "unknown"
    };
    let mhc_site = if !slots.has_mhc {
        "none"
    } else if acc.has_site_nat && !acc.has_site_deriv && pred_m == "eki" {
        "eki"
    } else if pred_m == "kacz" && acc.has_site_deriv {
        "kacz+deriv"
    } else if pred_m == "backprop" {
        "backprop"
    } else {
        pred_m
    };

    let matrix_params = p_qkv + p_out + p_sh + p_rt + p_moe + p_ro + p_pr;
    let total_params = matrix_params + slots.norm_params + slots.site_params;
    let zero_wt_params = z_qkv + z_out + z_sh + z_rt + z_moe + z_ro + z_pr;
    let zero_deriv_params = if acc.wt_gemms == 0 && acc.deriv_kernels == 0 {
        total_params
    } else {
        let mut zd = z_ro;
        if !acc.has_attn_bwd {
            zd += z_qkv + z_out;
        }
        if !acc.has_sw_bwd && !acc.has_sw_gh3 {
            zd += z_sh + z_moe;
        }
        if !acc.has_route_deriv {
            zd += z_rt;
        }
        if !acc.has_site_deriv {
            zd += z_pr + slots.site_params;
        }
        if !acc.has_rms_tan {
            zd += slots.norm_params;
        }
        zd
    };

    CreditInfo {
        pull: slots.pull,
        qkv,
        out,
        shared,
        router,
        routed_moe,
        readout,
        attention,
        swiglu,
        norms,
        mhc_site,
        total_params,
        matrix_params,
        zero_wt_params,
        zero_deriv_params,
        wt_gemms: acc.wt_gemms,
        deriv_kernels: acc.deriv_kernels,
    }
}
