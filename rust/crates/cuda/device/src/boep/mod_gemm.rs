use baux::semantics::abi::GemmArg;
use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};

use super::{cross, gemm, gemm_nt, gemm_tn};

#[rustfmt::skip]
#[cuda_module]
pub mod gemm_mod {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_nn_f16(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm::run_gemm_nn::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_nt_bf16(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm_nt::run_gemm_nt::<true>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_nt128(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm_nt::nt_128x64::<true>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_splitk(a: &[u16], b: &[u16], mut partials: DisjointSlice<f32>, arg: GemmArg) {
        gemm_nt::nt_splitk::<true>(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_splitk128(a: &[u16], b: &[u16], mut partials: DisjointSlice<f32>, arg: GemmArg) {
        gemm_nt::nt_splitk128::<true>(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_half(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm_nt::run_gemm_nt::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_wide(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm_nt::nt_128x64::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_skh(a: &[u16], b: &[u16], mut partials: DisjointSlice<f32>, arg: GemmArg) {
        gemm_nt::nt_splitk::<false>(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn nt_skw(a: &[u16], b: &[u16], mut partials: DisjointSlice<f32>, arg: GemmArg) {
        gemm_nt::nt_splitk128::<false>(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_tn_f16(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm_tn::gemm_tn::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_tn_bf16(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm_tn::gemm_tn::<true>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gemm_tn128(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm_tn::tn_128x64::<true>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn tn_wide(a: &[u16], b: &[u16], mut c: DisjointSlice<f32>, arg: GemmArg) {
        gemm_tn::tn_128x64::<false>(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn tn_splitk(a: &[u16], b: &[u16], mut partials: DisjointSlice<f32>, arg: GemmArg) {
        gemm_tn::tn_splitk(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cross_hf(a: &[u16], b: &[f32], mut c: DisjointSlice<f32>, arg: GemmArg) {
        cross::run_cross_hf(a, b, &mut c, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cross_splitk(a: &[u16], b: &[f32], mut partials: DisjointSlice<f32>, arg: GemmArg) {
        cross::cross_splitk(a, b, &mut partials, arg);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn reduce_splitk(partials: &[f32], mut out: DisjointSlice<f32>, arg: GemmArg) {
        cross::reduce_splitk(partials, &mut out, arg);
    }
}
