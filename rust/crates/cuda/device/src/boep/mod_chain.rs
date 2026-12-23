use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};

use super::{cast, chain};

#[rustfmt::skip]
#[cuda_module]
pub mod chain_mod {
    use super::*;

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
