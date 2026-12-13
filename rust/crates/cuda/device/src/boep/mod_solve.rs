use baux::semantics::abi::BeliefArg;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};

use super::{bgemm, cgls, cgls_route, cgls_step, rcgls_gemm, spd};

#[rustfmt::skip]
#[cuda_module]
pub mod solve_mod {
    use super::*;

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
        cgls_step::run_cgls_step(&mut r_buf, u_buf, &mut r_sq, y_sq, &mut alpha, arg);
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
        cgls_step::run_cgls_dir(g_buf, &mut p_buf, r_sq, y_sq, &mut g_sq, &mut alpha, z_buf, arg);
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
        rcgls_gemm::run_rcgls_fwd(x_hat, p_mat, r_off, r_load, &mut u_out, arg);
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
        rcgls_gemm::run_rcgls_grad(r_buf, x_hat, r_off, r_load, &mut g_out, arg);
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
        rcgls_gemm::run_rcgls_pull(dy, b_mat, r_off, r_load, &mut dx_out, arg);
    }
}
