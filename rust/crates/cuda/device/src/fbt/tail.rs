use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract};

use crate::fbt_math::GaussianShape;
use crate::fbt_types::{
    FbtShape, FeedbackShape, Mhc4EncodeShape, MoeShape, ObjectiveStats, PairShape, PisaShape,
    RouteShape,
};
use crate::{fbt_cache, fbt_eval, fbt_math, fbt_obj, fbt_pisa, fbt_pool, fbt_stream};

#[rustfmt::skip]
#[cuda_module]
pub mod fbt_tail {
    use super::*;

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn embed_packed(
        weights: &[f32],
        tokens: &[u32],
        mut output: DisjointSlice<f32>,
        shape: FbtShape,
    ) {
        fbt_math::run_embed(weights, tokens, &mut output, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn residual(input: &[f32], branch: &[f32], mut output: DisjointSlice<f32>, elements: u32) {
        fbt_math::run_residual(input, branch, &mut output, elements);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn rms(input: &[f32], weight: &[f32], mut output: DisjointSlice<f32>, shape: FbtShape) {
        fbt_math::run_rms(input, weight, &mut output, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn routed_activate(projection: &[f32], mut output: DisjointSlice<f32>, rows: u32) {
        fbt_math::run_activate(projection, &mut output, rows);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn pisa_select(
        qkv: &[f32],
        kv: &[f32],
        pyramid: &[f32],
        mut blocks: DisjointSlice<u32>,
        shape: PisaShape,
    ) {
        crate::pisa_select::run_select(qkv, kv, pyramid, &mut blocks, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn pisa_shadow_refine(
        qkv: &[f32],
        kv: &[f32],
        pyramid: &[f32],
        incumbent: &[u32],
        mut blocks: DisjointSlice<u32>,
        visit_offset: u32,
        shape: PisaShape,
    ) {
        crate::pisa_refine::run_refine(
            qkv,
            kv,
            pyramid,
            incumbent,
            &mut blocks,
            visit_offset,
            shape,
        );
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn routetopk(
        scores_input: &[f32],
        experts_output: DisjointSlice<u32>,
        weights_output: DisjointSlice<f32>,
        margin_output: DisjointSlice<f32>,
        shape: RouteShape,
    ) {
        fbt_pisa::run_routetopk(scores_input, experts_output, weights_output, margin_output, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn pisa_attention(
        qkv: &[f32],
        kv: &[f32],
        blocks: &[u32],
        output: DisjointSlice<f32>,
        shape: PisaShape,
    ) {
        fbt_pisa::run_attention(qkv, kv, blocks, output, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn pisa_multihead(
        qkv: &[f32],
        kv: &[f32],
        blocks: &[u32],
        output: DisjointSlice<f32>,
        shape: PisaShape,
    ) {
        fbt_pisa::run_multihead(qkv, kv, blocks, output, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (64, 1, 1), dynamic_shared = 0)]
    pub fn cache_leaves(kv: &[f32], mut tree: DisjointSlice<f32>, first: u32, count: u32) {
        fbt_cache::run_cacheleaves(kv, &mut tree, first, count);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn cache_split(
        qkv: &[f32],
        mut queries: DisjointSlice<f32>,
        mut kv: DisjointSlice<f32>,
        rows: u32,
        first: u32,
    ) {
        fbt_cache::run_cachesplit(qkv, &mut queries, &mut kv, rows, first);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (64, 1, 1), dynamic_shared = 0)]
    pub fn cache_ancestors(mut tree: DisjointSlice<f32>, leaves: u32, first: u32, end: u32) {
        fbt_cache::run_ancestors(&mut tree, leaves, first, end);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (64, 1, 1), dynamic_shared = 0)]
    pub fn cache_parents(
        mut tree: DisjointSlice<f32>,
        child: u32,
        parent: u32,
        first: u32,
        count: u32,
    ) {
        fbt_cache::run_parents(&mut tree, child, parent, first, count);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (64, 1, 1), dynamic_shared = 0)]
    pub fn pisaupper(mut pyramid: DisjointSlice<f32>, shape: PisaShape) {
        fbt_cache::run_pisaupper(&mut pyramid, shape);
    }

    #[kernel]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn convert_check(
        input: &[f32],
        mut narrowed: DisjointSlice<u16>,
        mut widened: DisjointSlice<u32>,
        count: u32,
    ) {
        fbt_pool::run_convcheck(input, &mut narrowed, &mut widened, count);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn mhc_update(
        mut streams: DisjointSlice<f32>,
        branch: &[f32],
        coefficients: &[f32],
        rows: u32,
    ) {
        fbt_stream::run_update(&mut streams, branch, coefficients, rows);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn combine_mhc(
        route_weights: &[f32],
        packed_rows: &[u32],
        routed_output: &[f32],
        shared_output: &[f32],
        coefficients: &[f32],
        mut streams: DisjointSlice<f32>,
        route_shape: RouteShape,
        moe_shape: MoeShape,
    ) {
        fbt_pool::run_combinemhc(
            route_weights,
            packed_rows,
            routed_output,
            shared_output,
            coefficients,
            &mut streams,
            route_shape,
            moe_shape,
        );
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn mhc4_encode(
        readout: &[f32],
        tokens: &[u32],
        positions: &[f32],
        mask: &[f32],
        mut output: DisjointSlice<f32>,
        shape: Mhc4EncodeShape,
    ) {
        fbt_eval::run_encode(readout, tokens, positions, mask, &mut output, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn gaussian_fp16(
        base: &[f32],
        scales: &[f32],
        thresholds: &[u32],
        widths: &[f32],
        densities: &[f32],
        mut candidate: DisjointSlice<f32>,
        mut status: DisjointSlice<u32>,
        shape: GaussianShape,
    ) {
        fbt_pool::run_gaussian(
            base,
            scales,
            thresholds,
            widths,
            densities,
            &mut candidate,
            &mut status,
            shape,
        );
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn proposal_status(
        status: &[u32],
        mut summary: DisjointSlice<u32>,
        blocks: u32,
        tensor: u32,
    ) {
        fbt_pool::run_propstatus(status, &mut summary, blocks, tensor);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (64, 1, 1), dynamic_shared = 0)]
    pub fn patch_mean_nll(losses: &[f32], mut patches: DisjointSlice<f32>, tokens: u32) {
        fbt_obj::run_patchnll(losses, &mut patches, tokens);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn mhc4_objective(
        losses: &[f32],
        generated: &[u32],
        expected: &[u32],
        mut output: DisjointSlice<ObjectiveStats>,
        baseline: &[f32],
        shape: PairShape,
        mut patches: DisjointSlice<f32>,
    ) {
        fbt_obj::run_mhc4obj(
            losses,
            generated,
            expected,
            &mut output,
            baseline,
            shape,
            &mut patches,
        );
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn feedback_shift(
        history: &[u16],
        mut previous: DisjointSlice<u16>,
        mut fused: DisjointSlice<u32>,
        shape: FeedbackShape,
    ) {
        fbt_pool::run_fbshift(history, &mut previous, &mut fused, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn feedback_norm(input: &[u16], mut output: DisjointSlice<u16>, shape: FeedbackShape) {
        fbt_pool::run_fbnorm(input, &mut output, shape);
    }

    #[kernel(unchecked_indexing)]
    #[launch_contract(domain = 1, block = (256, 1, 1), dynamic_shared = 0)]
    pub fn feedback_combine(
        value: &[u16],
        logit: &[u16],
        tokens: &[u16],
        fused: &[u32],
        mut output: DisjointSlice<u16>,
        shape: FeedbackShape,
    ) {
        fbt_pool::run_fbcombine(value, logit, tokens, fused, &mut output, shape);
    }
}
