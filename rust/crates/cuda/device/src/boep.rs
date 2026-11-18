//! CUDA PTX `sm_80` device kernels for Bayesian Operator Expectation
//! Propagation (BO-EP), sharing `baux::semantics::abi::{GemmArg, EmArg}` with
//! Apple Metal and enforcing linear-modal `ptx::{InFlight, MmaTile}` +
//! `DisjointSlice` + `launch_contract` discipline.

mod attn_kv;
mod attn_q;
mod belief;
mod belief_diag;
mod belief_kron;
mod bgemm;
mod cast;
mod cell;
mod cgls;
mod cgls_route;
mod chain;
mod cross;
mod gemm;
mod gemm_nt;
mod gemm_tn;
mod kron;
mod rcell;
mod readout;
mod readout_gemm;
mod readout_tail;
mod readout_wide;
mod routed_grad;
mod routed_op;
mod routed_tile;
mod spd;

use baux::semantics::abi::{BeliefArg, EmArg, GemmArg};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};

#[rustfmt::skip]
#[cuda_module]
pub mod boep_kernels {
    use super::*;

    // ---- Tensor Core GEMMs (sm_80 mma.sync) ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_nn_f16(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm::run_gemm_nn::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_nt_bf16(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_nt::run_gemm_nt::<true>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_nt128(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_nt::nt_128x64::<true>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_splitk(
        a: &[u16],
        b: &[u16],
        mut partials: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_nt::nt_splitk::<true>(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_splitk128(
        a: &[u16],
        b: &[u16],
        mut partials: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_nt::nt_splitk128::<true>(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_half(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_nt::run_gemm_nt::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_wide(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_nt::nt_128x64::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_skh(
        a: &[u16],
        b: &[u16],
        mut partials: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_nt::nt_splitk::<false>(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_skw(
        a: &[u16],
        b: &[u16],
        mut partials: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_nt::nt_splitk128::<false>(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_tn_f16(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_tn::gemm_tn::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_tn_bf16(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_tn::gemm_tn::<true>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_tn128(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_tn::tn_128x64::<true>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn tn_wide(
        a: &[u16],
        b: &[u16],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_tn::tn_128x64::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn tn_splitk(
        a: &[u16],
        b: &[u16],
        mut partials: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        gemm_tn::tn_splitk(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cross_hf(
        a: &[u16],
        b: &[f32],
        mut c: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        cross::run_cross_hf(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cross_splitk(
        a: &[u16],
        b: &[f32],
        mut partials: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        cross::cross_splitk(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn reduce_splitk(
        partials: &[f32],
        mut out: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        cross::reduce_splitk(partials, &mut out, arg);
    }

    // ---- Pure BO-EP Bayesian Belief Kernels (Polya-Gamma + Kronecker) ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_init_master(weights: &[u16], mut master: DisjointSlice<f32>, mut msg: DisjointSlice<f32>, arg: BeliefArg) {
        belief::run_init_master(weights, &mut master, &mut msg, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_pg_prec_tile(p_bf16: &[u16], mut prec_ro: DisjointSlice<f32>, arg: BeliefArg) {
        belief::run_pg_prec_tile(p_bf16, &mut prec_ro, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_pg_csr_prec(mut prec_ro: DisjointSlice<f32>, uniq: &[u32], off: &[u32], cnt: &[u32], rows: &[u32], losses: &[f32], arg: BeliefArg) {
        belief::run_pg_csr_prec(&mut prec_ro, uniq, off, cnt, rows, losses, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_fn_prec(fn_w: &[u16], x_ro: &[u16], delta: &[f32], mut g_fn: DisjointSlice<f32>, mut prec_fn: DisjointSlice<f32>, arg: BeliefArg) {
        belief::run_fn_prec(fn_w, x_ro, delta, &mut g_fn, &mut prec_fn, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_prec_ema(batch_p: &[f32], mut ema_p: DisjointSlice<f32>, arg: BeliefArg) {
        belief::run_prec_ema(batch_p, &mut ema_p, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_polya_apply(mut weights: DisjointSlice<u16>, mut master: DisjointSlice<f32>, mut msg: DisjointSlice<f32>, grad: &[f32], prec: &[f32], arg: BeliefArg) {
        belief::run_polya_apply(&mut weights, &mut master, &mut msg, grad, prec, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_col_sq(src: &[f32], mut out_d: DisjointSlice<f32>, arg: BeliefArg) {
        belief_diag::run_col_sq(src, &mut out_d, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_routed_sq_h16(src: &[u16], r_off: &[u32], r_load: &[u32], mut out_d: DisjointSlice<f32>, arg: BeliefArg) {
        belief_diag::run_routed_sq_h16(src, r_off, r_load, &mut out_d, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_routed_sq_f32(src: &[f32], r_off: &[u32], r_load: &[u32], mut out_d: DisjointSlice<f32>, arg: BeliefArg) {
        belief_diag::run_routed_sq_f32(src, r_off, r_load, &mut out_d, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_diag_inv(batch_d: &[f32], mut ema_d: DisjointSlice<f32>, mut inv_d: DisjointSlice<f32>, arg: BeliefArg) {
        belief_diag::run_diag_inv(batch_d, &mut ema_d, &mut inv_d, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_gram_ema(batch_g: &[f32], mut ema_g: DisjointSlice<f32>, mut a_work: DisjointSlice<f32>, arg: BeliefArg) {
        belief_diag::run_gram_ema(batch_g, &mut ema_g, &mut a_work, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_msg_ema(raw_g: &[f32], mut msg: DisjointSlice<f32>, arg: BeliefArg) {
        belief_kron::run_msg_ema(raw_g, &mut msg, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_msg_nest(
        raw_g: &[f32],
        mut msg: DisjointSlice<f32>,
        mut eff: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        belief_kron::run_msg_nest(raw_g, &mut msg, &mut eff, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_diag_rows(msg: &[f32], inv_left: &[f32], mut out_m: DisjointSlice<f32>, arg: BeliefArg) {
        belief_kron::run_diag_rows(msg, inv_left, &mut out_m, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_kron_left(inv_x: &[f32], msg: &[f32], mut out_m: DisjointSlice<f32>, arg: BeliefArg) {
        kron::run_kron_left(inv_x, msg, &mut out_m, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_kron_rms(dir: &[f32], inv_right: &[f32], mut rms_out: DisjointSlice<f32>, arg: BeliefArg) {
        belief_kron::run_kron_rms(dir, inv_right, &mut rms_out, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_kron_apply(mut weights: DisjointSlice<u16>, mut master: DisjointSlice<f32>, dir: &[f32], inv_r: &[f32], rms: &[f32], arg: BeliefArg) {
        belief_kron::run_kron_apply(&mut weights, &mut master, dir, inv_r, rms, arg);
    }

    // ---- Fused Readout GEMM + Exact Softmax/LSE + Embedding Credit ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn ro_logits_lse(
        x_ro: &[u16],
        e_ro: &[u16],
        labels: &[u32],
        mut partials: DisjointSlice<f32>,
        mut logits_out: DisjointSlice<u16>,
        arg: GemmArg,
    ) {
        readout_gemm::run_ro_logits_lse(x_ro, e_ro, labels, &mut partials, &mut logits_out, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn ro_logits128(
        x_ro: &[u16],
        e_ro: &[u16],
        labels: &[u32],
        mut partials: DisjointSlice<f32>,
        mut logits_out: DisjointSlice<u16>,
        arg: GemmArg,
    ) {
        readout_wide::ro_logits128(x_ro, e_ro, labels, &mut partials, &mut logits_out, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 0)]
    pub fn exact_lse(
        partials: &[f32],
        mut lse_out: DisjointSlice<f32>,
        mut loss_out: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        readout::run_exact_lse(partials, &mut lse_out, &mut loss_out, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn ro_exp_bf16(
        logits: &[u16],
        lse: &[f32],
        mut probs_bf16: DisjointSlice<u16>,
        arg: GemmArg,
    ) {
        readout::run_ro_exp_bf16(logits, lse, &mut probs_bf16, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn ro_exp_half(
        logits: &[u16],
        lse: &[f32],
        mut probs_h16: DisjointSlice<u16>,
        arg: GemmArg,
    ) {
        readout::run_ro_exp_half(logits, lse, &mut probs_h16, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn ro_exp_pg_bf16(
        logits: &[u16],
        lse: &[f32],
        mut probs_bf16: DisjointSlice<u16>,
        mut prec_ro: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        readout::run_ro_exp_pg::<true>(logits, lse, &mut probs_bf16, &mut prec_ro, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn ro_exp_pg_half(
        logits: &[u16],
        lse: &[f32],
        mut probs_h16: DisjointSlice<u16>,
        mut prec_ro: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        readout::run_ro_exp_pg::<false>(logits, lse, &mut probs_h16, &mut prec_ro, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn proj_perp(
        mut delta_buf: DisjointSlice<f32>,
        x_ro: &[u16],
        ro_w: &[u16],
        labels: &[u32],
        arg: GemmArg,
    ) {
        readout::run_proj_perp(&mut delta_buf, x_ro, ro_w, labels, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn proj_emb(
        mut delta_buf: DisjointSlice<f32>,
        x_ro: &[u16],
        embed: &[f32],
        labels: &[u32],
        arg: GemmArg,
    ) {
        readout::run_proj_emb(&mut delta_buf, x_ro, embed, labels, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_ro_gumbel_sample(
        logits: &[u16],
        mut samples_out: DisjointSlice<u32>,
        arg: GemmArg,
    ) {
        readout::gumbel_sample(logits, &mut samples_out, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_ro_gumbel_delta(
        samples: &[u32],
        weights: &[u16],
        mut delta: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        readout::gumbel_delta(samples, weights, &mut delta, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn lbl_accum(
        mut g_ro: DisjointSlice<f32>,
        uniq_toks: &[u32],
        x_ro: &[u16],
        lbl_off: &[u32],
        lbl_cnt: &[u32],
        lbl_rows: &[u32],
        arg: GemmArg,
    ) {
        readout_tail::run_lbl_accum(&mut g_ro, uniq_toks, x_ro, lbl_off, lbl_cnt, lbl_rows, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn tok_gather(
        ro_w: &[u16],
        tokens: &[u32],
        mut x0: DisjointSlice<u16>,
        arg: GemmArg,
    ) {
        readout_tail::run_tok_gather(ro_w, tokens, &mut x0, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gather_emb(
        embed: &[f32],
        tokens: &[u32],
        mut x0: DisjointSlice<u16>,
        arg: GemmArg,
    ) {
        readout_tail::run_gather_emb(embed, tokens, &mut x0, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn in_accum(
        mut g_ro: DisjointSlice<f32>,
        uniq_toks: &[u32],
        dx_in: &[f32],
        in_off: &[u32],
        in_cnt: &[u32],
        in_rows: &[u32],
        arg: GemmArg,
    ) {
        readout_tail::run_in_accum(&mut g_ro, uniq_toks, dx_in, in_off, in_cnt, in_rows, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn fn_grad(
        fn_w: &[u16],
        x_ro: &[u16],
        delta: &[f32],
        mut g_fn: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        readout_tail::run_fn_grad(fn_w, x_ro, delta, &mut g_fn, arg);
    }

    // ---- [Li24] SPD Congruence Whitener + Batched 2x-TF32 FP32 GEMMs ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn bgemm_nn(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>, arg: BeliefArg) {
        bgemm::run_bgemm_nn(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn bgemm_nt(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>, arg: BeliefArg) {
        bgemm::run_bgemm_nt(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn bgemm_tn(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>, arg: BeliefArg) {
        bgemm::run_bgemm_tn(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn spd_rows(mat: &[f32], mut stats: DisjointSlice<f32>, arg: BeliefArg) {
        spd::run_spd_rows(mat, &mut stats, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn spd_reduce(rows: &[f32], mut mats: DisjointSlice<f32>, arg: BeliefArg) {
        spd::run_spd_reduce(rows, &mut mats, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn spd_apply(
        src: &[f32],
        mats: &[f32],
        mut dst: DisjointSlice<f32>,
        mut q_buf: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        spd::run_spd_apply(src, mats, &mut dst, &mut q_buf, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_axpby_f32(
        x: &[f32],
        y: &[f32],
        mut dst: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        spd::run_axpby_f32(x, y, &mut dst, arg);
    }

    // ---- [HS52]/[Nec19] Matrix-Free Row-Normalized PCGLS (Dense + Routed) ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cgls_norm(
        x_in: &[u16],
        y_in: &[u16],
        mut x_hat: DisjointSlice<f32>,
        mut r_buf: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls::run_cgls_norm(x_in, y_in, &mut x_hat, &mut r_buf, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cgls_normf(
        x_in: &[u16],
        y_in: &[f32],
        mut x_hat: DisjointSlice<f32>,
        mut r_buf: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls::run_cgls_normf(x_in, y_in, &mut x_hat, &mut r_buf, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cgls_res(
        mut r_buf: DisjointSlice<f32>,
        u_buf: &[f32],
        mut r_sq: DisjointSlice<f32>,
        mut y_sq: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls::run_cgls_res(&mut r_buf, u_buf, &mut r_sq, &mut y_sq, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cgls_step(
        mut r_buf: DisjointSlice<f32>,
        u_buf: &[f32],
        mut r_sq: DisjointSlice<f32>,
        y_sq: &[f32],
        mut alpha: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls::run_cgls_step(&mut r_buf, u_buf, &mut r_sq, y_sq, &mut alpha, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cgls_dir(
        g_buf: &[f32],
        mut p_buf: DisjointSlice<f32>,
        r_sq: &[f32],
        y_sq: &[f32],
        mut g_sq: DisjointSlice<f32>,
        mut alpha: DisjointSlice<f32>,
        z_buf: &[f32],
        arg: BeliefArg,
    ) {
        cgls::run_cgls_dir(g_buf, &mut p_buf, r_sq, y_sq, &mut g_sq, &mut alpha, z_buf, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cgls_upd(
        mut b_mat: DisjointSlice<f32>,
        p_buf: &[f32],
        alpha: &[f32],
        arg: BeliefArg,
    ) {
        cgls::run_cgls_upd(&mut b_mat, p_buf, alpha, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn rcgls_norm(
        x_in: &[u16],
        y_in: &[u16],
        r_off: &[u32],
        r_load: &[u32],
        r_tok: &[u32],
        mut x_hat: DisjointSlice<f32>,
        mut r_buf: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls_route::run_rcgls_norm(x_in, y_in, r_off, r_load, r_tok, &mut x_hat, &mut r_buf, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn rcgls_normf(
        x_in: &[u16],
        y_in: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        r_tok: &[u32],
        mut x_hat: DisjointSlice<f32>,
        mut r_buf: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls_route::run_rcgls_normf(x_in, y_in, r_off, r_load, r_tok, &mut x_hat, &mut r_buf, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn rcgls_res(
        mut r_buf: DisjointSlice<f32>,
        u_buf: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        mut r_sq: DisjointSlice<f32>,
        mut y_sq: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls_route::run_rcgls_res(&mut r_buf, u_buf, r_off, r_load, &mut r_sq, &mut y_sq, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn rcgls_step(
        mut r_buf: DisjointSlice<f32>,
        u_buf: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        mut r_sq: DisjointSlice<f32>,
        y_sq: &[f32],
        mut alpha: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls_route::run_rcgls_step(&mut r_buf, u_buf, r_off, r_load, &mut r_sq, y_sq, &mut alpha, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn rcgls_fwd(
        x_hat: &[f32],
        p_mat: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        mut u_out: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls_route::run_rcgls_fwd(x_hat, p_mat, r_off, r_load, &mut u_out, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn rcgls_grad(
        r_buf: &[f32],
        x_hat: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        mut g_out: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls_route::run_rcgls_grad(r_buf, x_hat, r_off, r_load, &mut g_out, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn rcgls_pull(
        dy: &[f32],
        b_mat: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        mut dx_out: DisjointSlice<f32>,
        arg: BeliefArg,
    ) {
        cgls_route::run_rcgls_pull(dy, b_mat, r_off, r_load, &mut dx_out, arg);
    }

    // ---- 1D Bilinear & Conditional SwiGLU Inversion ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_cell(
        pre_gu: &[f32],
        z_out: &[u16],
        act_tgt: &[f32],
        mut gu_tgt: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        cell::run_cell(pre_gu, z_out, act_tgt, &mut gu_tgt, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rcell(
        r_pre_gu: &[f32],
        r_act: &[u16],
        r_act_tgt: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        mut r_gu_tgt: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        rcell::run_rcell(r_pre_gu, r_act, r_act_tgt, r_off, r_load, &mut r_gu_tgt, arg);
    }

    // ---- PISA-Aligned Causal EM Attention ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_em_q(
        y_qkv: &[u16],
        kv_buf: &[u16],
        blocks: &[u32],
        delta_o: &[f32],
        phases: &[f32],
        mut tp_tgt: DisjointSlice<f32>,
        mut q_stats: DisjointSlice<f32>,
        mut blk_cnt: DisjointSlice<u32>,
        mut blk_qs: DisjointSlice<u32>,
        arg: EmArg,
    ) {
        attn_q::run_em_q(
            y_qkv,
            kv_buf,
            blocks,
            delta_o,
            phases,
            &mut tp_tgt,
            &mut q_stats,
            &mut blk_cnt,
            &mut blk_qs,
            arg,
        );
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_em_kv_part(
        y_qkv: &[u16],
        kv_buf: &[u16],
        delta_o: &[f32],
        q_stats: &[f32],
        blk_cnt: &[u32],
        blk_qs: &[u32],
        mut kv_part: DisjointSlice<f32>,
        arg: EmArg,
    ) {
        attn_kv::run_em_kv_part(
            y_qkv,
            kv_buf,
            delta_o,
            q_stats,
            blk_cnt,
            blk_qs,
            &mut kv_part,
            arg,
        );
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_em_kv_reduce(
        kv_part: &[f32],
        phases: &[f32],
        blk_cnt: &[u32],
        mut tp_tgt: DisjointSlice<f32>,
        arg: EmArg,
    ) {
        attn_kv::run_em_kv_reduce(kv_part, phases, blk_cnt, &mut tp_tgt, arg);
    }

    // ---- Routed MoE Direct Multi-Hop Kernels ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 0)]
    pub fn em_router_tgt(
        r_out: &[u16],
        r_rows: &[u32],
        r_exp: &[u32],
        r_rwt: &[u16],
        r_scores: &[f32],
        r_load: &[u32],
        delta: &[f32],
        mut rt_tgt: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        routed_tile::run_em_router_tgt(r_out, r_rows, r_exp, r_rwt, r_scores, r_load, delta, &mut rt_tgt, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rxz(
        x_ro: &[u16],
        r_act: &[u16],
        r_off: &[u32],
        r_load: &[u32],
        r_tok: &[u32],
        mut out_xz: DisjointSlice<f32>,
        mut load_sum: DisjointSlice<u32>,
        arg: GemmArg,
    ) {
        routed_op::run_rxz(x_ro, r_act, r_off, r_load, r_tok, &mut out_xz, &mut load_sum, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rxz_ema(
        batch_xz: &[f32],
        load_sum: &[u32],
        mut ema_xz: DisjointSlice<f32>,
        mut seen_flag: DisjointSlice<u32>,
        arg: GemmArg,
    ) {
        routed_op::run_rxz_ema(batch_xz, load_sum, &mut ema_xz, &mut seen_flag, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rb_solve(
        inv_ro: &[f32],
        ema_xz: &[f32],
        mut b_out: DisjointSlice<f32>,
    ) {
        routed_op::run_rb_solve(inv_ro, ema_xz, &mut b_out);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rdown_grad(
        r_act: &[u16],
        r_off: &[u32],
        r_load: &[u32],
        r_tok: &[u32],
        r_wt: &[u16],
        delta: &[f32],
        mut out_grad: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        routed_grad::run_rdown_grad(
            r_act,
            r_off,
            r_load,
            r_tok,
            r_wt,
            delta,
            &mut out_grad,
            arg,
        );
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rpull_dir(
        delta: &[f32],
        b_op: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        r_tok: &[u32],
        r_wt: &[u16],
        mut r_act_tgt: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        routed_grad::run_rpull_dir(delta, b_op, r_off, r_load, r_tok, r_wt, &mut r_act_tgt, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rgu_fwd(
        x_moe: &[u16],
        weights: &[u16],
        r_off: &[u32],
        r_load: &[u32],
        r_tok: &[u32],
        mut r_pre_gu: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        routed_grad::run_rgu_fwd(x_moe, weights, r_off, r_load, r_tok, &mut r_pre_gu, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rgu_grad(
        x_moe: &[u16],
        r_gu_tgt: &[f32],
        r_off: &[u32],
        r_load: &[u32],
        r_tok: &[u32],
        mut out_grad: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        routed_grad::run_rgu_grad(x_moe, r_gu_tgt, r_off, r_load, r_tok, &mut out_grad, arg);
    }

    // ---- Cast / Sync / Routing Pack / Zero Kernels ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cast_f32_to_f16(src: &[f32], mut dst: DisjointSlice<u16>, n: u32) {
        cast::run_f32_to_f16(src, &mut dst, n);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cast_kv16(src: &[f32], mut dst: DisjointSlice<u16>, offset: u32, count: u32) {
        cast::run_kv16(src, &mut dst, offset, count);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cast_f32_to_bf16(src: &[f32], mut dst: DisjointSlice<u16>, n: u32) {
        cast::run_f32_to_bf16(src, &mut dst, n);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cast_f16_to_f32(src: &[u16], mut dst: DisjointSlice<f32>, src_off: u32, dst_off: u32, n: u32) {
        cast::run_f16_to_f32(src, &mut dst, src_off, dst_off, n);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cast_f16_to_bf16(src: &[u16], mut dst: DisjointSlice<u16>, n: u32) {
        cast::run_f16_to_bf16(src, &mut dst, n);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn sync_readout(
        ro_h16: &[u16],
        mut ro_bf16: DisjointSlice<u16>,
        mut embed_f32: DisjointSlice<f32>,
        dim: u32,
        vocab: u32,
        v_stride: u32,
    ) {
        cast::run_sync_readout(ro_h16, &mut ro_bf16, &mut embed_f32, dim, vocab, v_stride);
    }

    // ---- Chained Single-Hop mHC-4 Stream & Pullback Kernels ----

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_stream_rms(
        streams: &[f32],
        coefs: &[f32],
        mut inv_rms: DisjointSlice<f32>,
        rows: u32,
        mean: u32,
    ) {
        chain::run_stream_rms(streams, coefs, &mut inv_rms, rows, mean);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rms_pull(
        dx: &[f32],
        x_h16: &[u16],
        gamma: &[f32],
        inv_rms: &[f32],
        mut dm: DisjointSlice<f32>,
        rows: u32,
        dim: u32,
    ) {
        chain::run_rms_pull(dx, x_h16, gamma, inv_rms, &mut dm, rows, dim);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_mhc_init(dm: &[f32], mut streams: DisjointSlice<f32>, rows: u32) {
        chain::run_mhc_init(dm, &mut streams, rows);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_mhc_branch(
        streams: &[f32],
        coefs: &[f32],
        mut branch: DisjointSlice<f32>,
        rows: u32,
    ) {
        chain::run_mhc_branch(streams, coefs, &mut branch, rows);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_mhc_step(
        streams: &[f32],
        dm: &[f32],
        coefs: &[f32],
        mut out_streams: DisjointSlice<f32>,
        rows: u32,
    ) {
        chain::run_mhc_step(streams, dm, coefs, &mut out_streams, rows);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_mhc_sum4(streams: &[f32], mut out_x0: DisjointSlice<f32>, rows: u32) {
        chain::run_mhc_sum4(streams, &mut out_x0, rows);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_unrope_qkv(
        y_qkv: &[u16],
        phases: &[f32],
        mut out_h16: DisjointSlice<u16>,
        rows: u32,
        row_start: u32,
    ) {
        chain::run_unrope_qkv(y_qkv, phases, &mut out_h16, rows, row_start);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_add_f32(mut dst: DisjointSlice<f32>, src: &[f32], n: u32) {
        chain::run_add_f32(&mut dst, src, n);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_rscatter_add(
        r_dx: &[f32],
        r_rows: &[u32],
        mut dx_moe: DisjointSlice<f32>,
        rows: u32,
    ) {
        chain::run_rscatter_add(r_dx, r_rows, &mut dx_moe, rows);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn pack_route(
        mapping: &[u32],
        route_weights: &[f32],
        mut r_tok: DisjointSlice<u32>,
        mut r_wt: DisjointSlice<u16>,
        mut r_rwt: DisjointSlice<u16>,
        total: u32,
    ) {
        cast::run_pack_route(mapping, route_weights, &mut r_tok, &mut r_wt, &mut r_rwt, total);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn zero_u32(mut dst: DisjointSlice<u32>, n: u32) {
        cast::run_zero_u32(&mut dst, n);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn zero_f32(mut dst: DisjointSlice<f32>, off: u32, n: u32) {
        cast::run_zero_f32(&mut dst, off, n);
    }
}
