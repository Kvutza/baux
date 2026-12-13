use baux::semantics::abi::{EmArg, GemmArg};
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};

use super::{attn_kv, attn_q, cell, rcell, routed_grad, routed_op, routed_tile};

#[rustfmt::skip]
#[cuda_module]
pub mod routed_mod {
    use super::*;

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
}
