use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};

use super::{readout, readout_gemm, readout_gumbel, readout_pg, readout_tail, readout_wide};

#[rustfmt::skip]
#[cuda_module]
pub mod readout_mod {
    use super::*;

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
        readout_pg::run_ro_exp_pg::<true>(logits, lse, &mut probs_bf16, &mut prec_ro, arg);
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
        readout_pg::run_ro_exp_pg::<false>(logits, lse, &mut probs_h16, &mut prec_ro, arg);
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
        readout_gumbel::gumbel_sample(logits, &mut samples_out, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn boep_ro_gumbel_delta(
        samples: &[u32],
        weights: &[u16],
        mut delta: DisjointSlice<f32>,
        arg: GemmArg,
    ) {
        readout_gumbel::gumbel_delta(samples, weights, &mut delta, arg);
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
}
