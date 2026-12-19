//! Metal 4 pure standalone `ENN-Charts` workspace and typestate preparation.

use super::super::*;
use crate::apple_gpu::PipeSpec;
use crate::moe::bayes_op::state::tops_src;
use crate::tensor::{Dispatch, F16, F32, Fence, U32, View};
use baux::semantics::abi::{GemmArg, metal_source};
use baux::semantics::bayes_op::ChartSpec;

const WAKE_METAL: &str = include_str!("../../wake.metal");
const ENN_METAL: &str = include_str!("../../enn_pull.metal");

/// Persistent Metal 4 GPU workspace & pipelines for Pure Standalone
/// `ENN-Charts` `512D` hidden-state transport (0 global ridge `B_0`, 0 CPU-GPU
/// syncs).
pub(crate) struct ChartSpace {
    spec: ChartSpec,
    rows: u32,
    tgram_pipe: ComputePipelineState,
    tcross_pipe: ComputePipelineState,
    gemm_pipe: ComputePipelineState,
    scales_pipe: ComputePipelineState,
    anchors_pipe: ComputePipelineState,
    weights_pipe: ComputePipelineState,
    epi_pipe: ComputePipelineState,
    blend_pipe: ComputePipelineState,
    center_pipe: ComputePipelineState,
    gemm_acc_pipe: ComputePipelineState,
    copy_pipe: ComputePipelineState,
    inv_avg_pipe: ComputePipelineState,
    pub(crate) gram_xx: Buffer,
    pub(crate) scales: Buffer,
    pub(crate) row_sum: Buffer,
    pub(crate) min_dist: Buffer,
    pub(crate) anchors: Buffer,
    pub(crate) raw_w: Buffer,
    pub(crate) chart_w: Buffer,
    pub(crate) epi: Buffer,
    pub(crate) mean_epi: Buffer,
    pub(crate) delta_chart: Buffer,
    pub(crate) x_sqrt: Buffer,
    pub(crate) u_chart: Buffer,
    pub(crate) inv_chart: Buffer,
    pub(crate) chart_a: Buffer,
    pub(crate) chart_y: Buffer,
}

/// Move-only typestate witness proving [`ChartSpace::prepare`] was encoded on
/// the current command encoder before any per-site
/// [`PreparedCharts::encode_pull`].
#[must_use = "prepared ENN charts must be used for pullback or explicitly dropped"]
pub(crate) struct PreparedCharts<'a> {
    space: &'a ChartSpace,
}

impl ChartSpace {
    pub(crate) fn new(runtime: &Runtime, rows: u32, spec: ChartSpec) -> Result<Self, String> {
        let t = rows as usize;
        let m = spec.charts() as usize;
        let d = WIDTH as usize;
        let src = metal_source(ENN_METAL);
        let t_src = tops_src();
        let enn_pipe = |label, name| runtime.metal4_precise(&src, label, name, &[]);
        let top_spec = |mask: u32| PipeSpec {
            simd_multiple: true,
            max_threads: 128,
            immutable_mask: mask,
        };
        Ok(Self {
            spec,
            rows,
            tgram_pipe: runtime.metal4_fast(
                &t_src,
                "t_gram",
                "boep_tgram_xx",
                top_spec((1 << 0) | (1 << 2)),
            )?,
            tcross_pipe: runtime.metal4_fast(
                &t_src,
                "t_crhh",
                "boep_tcross_hh",
                top_spec((1 << 0) | (1 << 1) | (1 << 3)),
            )?,
            gemm_pipe: runtime.metal4_precise(WAKE_METAL, "gemm_nn", "gemm_nn_f32", &[])?,
            scales_pipe: enn_pipe("e_scl", "enn_row_scales")?,
            anchors_pipe: enn_pipe("e_anc", "enn_select_anchors")?,
            weights_pipe: enn_pipe("e_wgt", "enn_chart_weights")?,
            epi_pipe: enn_pipe("e_epi", "enn_epi_stats")?,
            blend_pipe: enn_pipe("e_bld", "enn_blend_delta")?,
            center_pipe: enn_pipe("e_ctr", "enn_chart_center")?,
            gemm_acc_pipe: enn_pipe("e_gac", "enn_gemm_acc_f32")?,
            copy_pipe: enn_pipe("e_cpy", "enn_copy_mat")?,
            inv_avg_pipe: enn_pipe("e_avg", "enn_inv_avg")?,
            gram_xx: runtime.private_buf::<f32>(t * t),
            scales: runtime.private_buf::<f32>(t),
            row_sum: runtime.private_buf::<f32>(t),
            min_dist: runtime.private_buf::<f32>(t),
            anchors: runtime.buffer::<u32>(m),
            raw_w: runtime.private_buf::<f32>(m * t),
            chart_w: runtime.private_buf::<f32>(m * t),
            epi: runtime.private_buf::<f32>(t),
            mean_epi: runtime.private_buf::<f32>(1),
            delta_chart: runtime.private_buf::<f32>(m * t * d),
            x_sqrt: runtime.private_buf::<u16>(m * t * d),
            u_chart: runtime.private_buf::<u16>(m * t * d),
            inv_chart: runtime.private_buf::<f32>(m * d * d),
            chart_a: runtime.private_buf::<f32>(d * d),
            chart_y: runtime.private_buf::<f32>(d * d),
        })
    }

    /// Encodes all once-per-step ENN-Charts preparation onto `enc` and returns
    /// a [`PreparedCharts`] typestate handle for per-site pullbacks.
    pub(crate) fn prepare<'a, F>(
        &'a self,
        enc: &ComputeCommandEncoderRef,
        x_ro: &BufferRef,
        delta: &BufferRef,
        inv_avg_out: &BufferRef,
        encode_ns_inv: F,
    ) -> PreparedCharts<'a>
    where
        F: FnMut(&ComputeCommandEncoderRef, &BufferRef, &BufferRef),
    {
        self.scales_anchors(enc, x_ro);
        self.weights_center(enc, x_ro, delta);
        self.encode_inverses(enc, inv_avg_out, encode_ns_inv);
        PreparedCharts { space: self }
    }

    fn scales_anchors(&self, enc: &ComputeCommandEncoderRef, x_ro: &BufferRef) {
        let n = self.rows;
        let d = WIDTH;
        let ea = self.spec.to_abi(n);
        let gram_arg = GemmArg {
            rows: n,
            m_dim: n,
            n_dim: n,
            k_dim: d,
            offset: 0,
            aux: 0,
            accum: 0,
            scale: 1.0,
        };
        let g_v = View::<F32>::matrix(&self.gram_xx, n);
        let s_v = View::<F32>::whole(&self.scales);
        let rs_v = View::<F32>::whole(&self.row_sum);

        Dispatch::new(enc, &self.tgram_pipe, Fence::None)
            .read(View::<F16>::matrix(x_ro, d))
            .write(g_v.out())
            .bytes(&gram_arg)
            .groups_2d([n.div_ceil(64), n.div_ceil(64)], 128);

        Dispatch::new(enc, &self.scales_pipe, Fence::None)
            .read(g_v)
            .write(s_v.out())
            .write(rs_v.out())
            .bytes(&ea)
            .groups(n, 128);

        Dispatch::new(enc, &self.anchors_pipe, Fence::None)
            .read(g_v)
            .read(s_v)
            .read(rs_v)
            .write(View::<U32>::whole(&self.anchors).out())
            .write(View::<F32>::whole(&self.min_dist).out())
            .bytes(&ea)
            .groups(1, 256);
    }

    fn weights_center(&self, enc: &ComputeCommandEncoderRef, x_ro: &BufferRef, delta: &BufferRef) {
        let n = self.rows;
        let m = self.spec.charts();
        let d = WIDTH;
        let ea = self.spec.to_abi(n);
        let rw_v = View::<F32>::matrix(&self.raw_w, n);
        let cw_v = View::<F32>::matrix(&self.chart_w, n);
        let epi_v = View::<F32>::whole(&self.epi);
        let me_v = View::<F32>::whole(&self.mean_epi);

        Dispatch::new(enc, &self.weights_pipe, Fence::None)
            .read(View::<F32>::matrix(&self.gram_xx, n))
            .read(View::<F32>::whole(&self.scales))
            .read(View::<U32>::whole(&self.anchors))
            .write(rw_v.out())
            .write(cw_v.out())
            .bytes(&ea)
            .groups(m, 256);

        Dispatch::new(enc, &self.epi_pipe, Fence::None)
            .read(rw_v)
            .write(epi_v.out())
            .write(me_v.out())
            .bytes(&ea)
            .groups(1, 256);

        Dispatch::new(enc, &self.blend_pipe, Fence::None)
            .read(rw_v)
            .read(epi_v)
            .read(me_v)
            .read(View::<F32>::matrix(delta, d))
            .write(View::<F32>::matrix(&self.delta_chart, d).out())
            .bytes(&ea)
            .groups(n, 256);

        Dispatch::new(enc, &self.center_pipe, Fence::None)
            .read(View::<F16>::matrix(x_ro, d))
            .read(cw_v)
            .write(View::<F16>::matrix(&self.x_sqrt, d).out())
            .write(View::<F16>::matrix(&self.u_chart, d).out())
            .bytes(&ea)
            .groups_2d([d, m], 128);
    }

    fn encode_inverses<F>(
        &self,
        enc: &ComputeCommandEncoderRef,
        inv_avg_out: &BufferRef,
        mut encode_ns_inv: F,
    ) where
        F: FnMut(&ComputeCommandEncoderRef, &BufferRef, &BufferRef),
    {
        let n = self.rows;
        let m = self.spec.charts();
        let d = WIDTH;
        let dd = d * d;
        let ea = self.spec.to_abi(n);
        let gh_arg = GemmArg {
            rows: n,
            m_dim: d,
            n_dim: d,
            k_dim: d,
            offset: 0,
            aux: 0,
            accum: 0,
            scale: 1.0f32 / n as f32,
        };
        let xs_all = View::<F16>::matrix(&self.x_sqrt, d);
        let inv_all = View::<F32>::matrix(&self.inv_chart, d);
        let a_v = View::<F32>::matrix(&self.chart_a, d);
        let y_v = View::<F32>::matrix(&self.chart_y, d);

        for a in 0..m {
            let xs = xs_all.window(a * n, n);
            Dispatch::new(enc, &self.tcross_pipe, Fence::None)
                .read(xs)
                .read(xs)
                .write(a_v.out())
                .bytes(&gh_arg)
                .groups_2d([d.div_ceil(64), d.div_ceil(64)], 128);

            encode_ns_inv(enc, &self.chart_a, &self.chart_y);

            Dispatch::new(enc, &self.copy_pipe, Fence::None)
                .read(y_v)
                .write(inv_all.window(a * d, d).out())
                .bytes(&dd)
                .threads(u64::from(dd), 256);
        }

        Dispatch::new(enc, &self.inv_avg_pipe, Fence::None)
            .read(inv_all)
            .write(View::<F32>::matrix(inv_avg_out, d).out())
            .bytes(&ea)
            .threads(u64::from(dd), 256);
    }
}

impl PreparedCharts<'_> {
    /// Encodes per-site ENN-Charts pullback `tgt[T, n_dim] = sum_a
    /// delta_chart[a] @ B_a`.
    pub(crate) fn encode_pull(
        &self,
        enc: &ComputeCommandEncoderRef,
        h_buf: &BufferRef,
        rhs_mat: &BufferRef,
        b_op_mat: &BufferRef,
        tgt_buf: &BufferRef,
        n_dim: u32,
    ) {
        let s = self.space;
        let n = s.rows;
        let m = s.spec.charts();
        let d = WIDTH;
        let cross_arg = GemmArg {
            rows: n,
            m_dim: d,
            n_dim,
            k_dim: d,
            offset: 0,
            aux: 0,
            accum: 0,
            scale: 1.0f32 / n as f32,
        };
        let b_arg = GemmArg {
            rows: 0,
            m_dim: d,
            n_dim,
            k_dim: d,
            offset: 0,
            aux: 0,
            accum: 0,
            scale: 1.0,
        };
        let u_all = View::<F16>::matrix(&s.u_chart, d);
        let inv_all = View::<F32>::matrix(&s.inv_chart, d);
        let del_all = View::<F32>::matrix(&s.delta_chart, d);
        let h_v = View::<F16>::matrix(h_buf, n_dim);
        let rhs_v = View::<F32>::new(rhs_mat, 0, d, n_dim);
        let bop_v = View::<F32>::new(b_op_mat, 0, d, n_dim);
        let tgt_v = View::<F32>::new(tgt_buf, 0, n, n_dim);

        for a in 0..m {
            Dispatch::new(enc, &s.tcross_pipe, Fence::None)
                .read(u_all.window(a * n, n))
                .read(h_v)
                .write(rhs_v.out())
                .bytes(&cross_arg)
                .groups_2d([n_dim.div_ceil(64), d.div_ceil(64)], 128);

            Dispatch::new(enc, &s.gemm_pipe, Fence::None)
                .read(inv_all.window(a * d, d))
                .read(rhs_v)
                .write(bop_v.out())
                .bytes(&b_arg)
                .groups_2d([n_dim.div_ceil(32), d.div_ceil(32)], 128);

            let pull_arg = GemmArg {
                rows: 0,
                m_dim: n,
                n_dim,
                k_dim: d,
                offset: 0,
                aux: 0,
                accum: u32::from(a > 0),
                scale: 1.0,
            };
            Dispatch::new(enc, &s.gemm_acc_pipe, Fence::None)
                .read(del_all.window(a * n, n))
                .read(bop_v)
                .write(tgt_v.out())
                .bytes(&pull_arg)
                .groups_2d([n_dim.div_ceil(32), n.div_ceil(32)], 128);
        }
    }
}
