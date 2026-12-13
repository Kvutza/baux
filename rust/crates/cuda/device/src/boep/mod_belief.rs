use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};

use super::{belief, belief_diag, belief_kron, kron};

#[rustfmt::skip]
#[cuda_module]
pub mod belief_mod {
    use super::*;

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
}
