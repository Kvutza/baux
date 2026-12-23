//! FP32 optimizer state, FP16 matrix storage, and Tensor Core (MMA + ldmatrix)
//! fused Polar Express products compatible with `sm_75` (Turing) and newer.
pub use baux::semantics::muon as spec;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};
pub use spec::{Polynomial, Shape, Step};

mod apply;
mod meq;
mod meq_aux;
mod mma;
mod norm;
mod polar;
pub(crate) mod ptx;
mod vs;

#[cuda_module]
pub mod updates {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn init(
        weights: &[u16],
        mut master: DisjointSlice<f32>,
        mut momentum: DisjointSlice<f32>,
        count: u32,
    ) {
        norm::init(weights, &mut master, &mut momentum, count);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn adam_init(
        weights: &[u16],
        mut master: DisjointSlice<f32>,
        mut first: DisjointSlice<f32>,
        mut second: DisjointSlice<f32>,
        count: u32,
    ) {
        norm::adam_init(weights, &mut master, &mut first, &mut second, count);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn momentum(
        mut gradient: DisjointSlice<f32>,
        mut momentum: DisjointSlice<f32>,
        mut partials: DisjointSlice<f32>,
        shape: Shape,
        step: Step,
    ) {
        norm::momentum(&mut gradient, &mut momentum, &mut partials, shape, step);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn norm(partials: &[f32], mut norms: DisjointSlice<f32>, shape: Shape, step: Step) {
        norm::norm(partials, &mut norms, shape, step);
    }

    /// Coalesced vectorized normalize when `rows <= cols` (no transpose).
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn norm_wide(gradient: &[f32], norms: &[f32], mut x: DisjointSlice<u16>, shape: Shape) {
        norm::norm_wide(gradient, norms, &mut x, shape);
    }

    /// Bank-conflict-free 16×17 tiled shared-memory transpose + normalize when
    /// `rows > cols`.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn norm_tall(gradient: &[f32], norms: &[f32], mut x: DisjointSlice<u16>, shape: Shape) {
        norm::norm_tall(gradient, norms, &mut x, shape);
    }

    /// Fused Tensor Core symmetric Gram `A = X * X^T` (`mma.m16n8k8` +
    /// `ldmatrix`). Consumes row-major `X` directly without any `transpose`
    /// kernel or FP32 product buffer.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 0)]
    pub fn gram(x: &[u16], mut out: DisjointSlice<u16>, shape: Shape) {
        polar::gram(x, &mut out, shape);
    }

    /// Fused Tensor Core symmetric polynomial `B = poly.b * A + poly.c * A^2`.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 0)]
    pub fn poly(gram: &[u16], mut out: DisjointSlice<u16>, shape: Shape, c: Polynomial) {
        polar::poly(gram, &mut out, shape, c);
    }

    /// Fused Tensor Core Polar Express step `X_next = poly.a * X + B * X`.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (128, 1, 1), dynamic_shared = 0)]
    pub fn stepx(
        poly_in: &[u16],
        x: &[u16],
        mut next: DisjointSlice<u16>,
        shape: Shape,
        c: Polynomial,
    ) {
        polar::stepx(poly_in, x, &mut next, shape, c);
    }

    /// Coalesced vectorized weight update when `rows <= cols`.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn upd_wide(
        direction: &[u16],
        mut master: DisjointSlice<f32>,
        mut weights: DisjointSlice<u16>,
        count: u32,
        step: Step,
    ) {
        apply::upd_wide(direction, &mut master, &mut weights, count, step);
    }

    /// Bank-conflict-free 16×17 tiled transpose + weight update when `rows >
    /// cols`.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn upd_tall(
        direction: &[u16],
        mut master: DisjointSlice<f32>,
        mut weights: DisjointSlice<u16>,
        shape: Shape,
        step: Step,
    ) {
        apply::upd_tall(direction, &mut master, &mut weights, shape, step);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn adam(
        gradient: &[f32],
        mut first: DisjointSlice<f32>,
        mut second: DisjointSlice<f32>,
        mut master: DisjointSlice<f32>,
        mut weights: DisjointSlice<u16>,
        count: u32,
        step: Step,
    ) {
        apply::adam(
            gradient,
            &mut first,
            &mut second,
            &mut master,
            &mut weights,
            count,
            step,
        );
    }

    /// Variance-Adaptive Muon (`Muon-VS`, arXiv:2601.14603 Alg. 1): fused
    /// centered online variance, Nesterov pre-NS scaling, and Frobenius chunk
    /// partials with 128-bit streaming vector loads/stores.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn vs_momentum(
        mut gradient: DisjointSlice<f32>,
        mut momentum: DisjointSlice<f32>,
        mut variance: DisjointSlice<f32>,
        mut partials: DisjointSlice<f32>,
        shape: Shape,
        step: Step,
    ) {
        vs::vs_mom(
            &mut gradient,
            &mut momentum,
            &mut variance,
            &mut partials,
            shape,
            step,
        );
    }

    /// MeqMuon row RMS on wide Polar output `X` (`wide = (wm, wn, batch)`).
    /// 8 warps per block = 1 warp per row; zero shared memory or barriers.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_row_rms(x: &[u16], mut row_rms: DisjointSlice<f32>, wide: Shape) {
        meq::row_rms(x, &mut row_rms, wide);
    }

    /// MeqMuon column RMS on wide Polar output `X` (coalesced unit stride
    /// across columns).
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_col_rms(x: &[u16], mut col_rms: DisjointSlice<f32>, wide: Shape) {
        meq::col_rms(x, &mut col_rms, wide);
    }

    /// Exact two-pass centered CV comparison (`delta = 1e-7`) per matrix.
    /// Converts `row_rms` and `col_rms` in place to inverse RMS scales and
    /// stores `axis_flags[batch]` (`1` = normalize wide rows, `0` = wide cols).
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_decide(
        mut row_rms: DisjointSlice<f32>,
        mut col_rms: DisjointSlice<f32>,
        mut axis_flags: DisjointSlice<u32>,
        orig: Shape,
    ) {
        meq::decide(&mut row_rms, &mut col_rms, &mut axis_flags, orig);
    }

    /// Equilibrated weight update when `rows <= cols`.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn vs_upd_wide(
        direction: &[u16],
        row_inv: &[f32],
        col_inv: &[f32],
        axis_flags: &[u32],
        mut master: DisjointSlice<f32>,
        mut weights: DisjointSlice<u16>,
        shape: Shape,
        step: Step,
    ) {
        vs::vs_wide(
            direction,
            row_inv,
            col_inv,
            axis_flags,
            &mut master,
            &mut weights,
            shape,
            step,
        );
    }

    /// Bank-conflict-free 16×17 tiled transpose + equilibrated weight update
    /// when `rows > cols`.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn vs_upd_tall(
        direction: &[u16],
        row_inv: &[f32],
        col_inv: &[f32],
        axis_flags: &[u32],
        mut master: DisjointSlice<f32>,
        mut weights: DisjointSlice<u16>,
        shape: Shape,
        step: Step,
    ) {
        vs::vs_tall(
            direction,
            row_inv,
            col_inv,
            axis_flags,
            &mut master,
            &mut weights,
            shape,
            step,
        );
    }

    /// MeqMuon two-sided normalization for non-hidden 2D matrices `[rows,
    /// cols]` (`[WIDTH, VOCAB]` readout): column RMS first, then row RMS.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_aux_col_rms(
        gradient: &[f32],
        mut momentum: DisjointSlice<f32>,
        mut col_inv: DisjointSlice<f32>,
        shape: Shape,
        step: Step,
    ) {
        meq_aux::col_rms(gradient, &mut momentum, &mut col_inv, shape, step);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_aux_row_rms(
        momentum: &[f32],
        col_inv: &[f32],
        mut row_inv: DisjointSlice<f32>,
        shape: Shape,
    ) {
        meq_aux::row_rms(momentum, col_inv, &mut row_inv, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_aux_apply(
        momentum: &[f32],
        col_inv: &[f32],
        row_inv: &[f32],
        mut master: DisjointSlice<f32>,
        mut weights: DisjointSlice<u16>,
        shape: Shape,
        step: Step,
    ) {
        meq_aux::apply(
            momentum,
            col_inv,
            row_inv,
            &mut master,
            &mut weights,
            shape,
            step,
        );
    }

    /// MeqMuon 1D global-RMS normalized momentum update.
    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_vec_mom(
        gradient: &[f32],
        mut momentum: DisjointSlice<f32>,
        mut partials: DisjointSlice<f32>,
        count: u32,
        step: Step,
    ) {
        meq_aux::vec_mom(gradient, &mut momentum, &mut partials, count, step);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_vec_norm(partials: &[f32], mut norm: DisjointSlice<f32>, count: u32) {
        meq_aux::vec_norm(partials, &mut norm, count);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn meq_vec_apply(
        momentum: &[f32],
        norm: &[f32],
        mut master: DisjointSlice<f32>,
        mut weights: DisjointSlice<u16>,
        count: u32,
        step: Step,
    ) {
        meq_aux::vec_apply(momentum, norm, &mut master, &mut weights, count, step);
    }
}
