//! Unit and GPU-vs-FP64 parity tests for ENN local-scale hidden-state
//! transport (`gram_parity`, `chart_parity`).

use super::super::*;
use super::gpu::ChartSpace;
use super::oracle::{
    LlrPlan, LlrSpec, apply_linear, charts_reference, global_ridge, sq_dists, to_half,
};
use baux::semantics::abi::GemmArg;
use baux::semantics::bayes_op::ChartSpec;
use baux::semantics::neighbor::Dissimilarity;
use metal::objc::rc::autoreleasepool;

const WAKE_METAL: &str = include_str!("../../wake.metal");

fn cosine_all(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    }
}

fn ns_test(
    enc: &ComputeCommandEncoderRef,
    frob_pipe: &ComputePipelineState,
    init_ns_pipe: &ComputePipelineState,
    gemm_pipe: &ComputePipelineState,
    ns_two_pipe: &ComputePipelineState,
    part_ft: &BufferRef,
    t_mat: &BufferRef,
    y_next: &BufferRef,
    a_buf: &BufferRef,
    y_out: &BufferRef,
    ridge: f32,
) {
    let d = WIDTH;
    let total = u64::from(d) * u64::from(d);
    let arg_bytes = std::mem::size_of::<GemmArg>() as u64;
    let tg_sg = metal::MTLSize {
        width: 128,
        height: 1,
        depth: 1,
    };
    let tg_256 = metal::MTLSize {
        width: 256,
        height: 1,
        depth: 1,
    };
    let init_arg = GemmArg {
        rows: 0,
        m_dim: d,
        n_dim: d,
        k_dim: 64,
        offset: 0,
        aux: 0,
        accum: 0,
        scale: ridge,
    };
    enc.set_compute_pipeline_state(frob_pipe);
    enc.set_buffer(0, Some(a_buf), 0);
    enc.set_buffer(1, Some(part_ft), 0);
    enc.set_bytes(2, arg_bytes, std::ptr::from_ref(&init_arg).cast());
    enc.dispatch_thread_groups(
        metal::MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
        tg_256,
    );

    enc.set_compute_pipeline_state(init_ns_pipe);
    enc.set_buffer(0, Some(a_buf), 0);
    enc.set_buffer(1, Some(y_out), 0);
    enc.set_buffer(2, Some(part_ft), 0);
    enc.set_bytes(3, arg_bytes, std::ptr::from_ref(&init_arg).cast());
    enc.dispatch_thread_groups(
        metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        tg_256,
    );

    let gemm_arg = GemmArg {
        rows: 0,
        m_dim: d,
        n_dim: d,
        k_dim: d,
        offset: 0,
        aux: 0,
        accum: 0,
        scale: 1.0,
    };
    let g_sq = metal::MTLSize {
        width: u64::from(d).div_ceil(32),
        height: u64::from(d).div_ceil(32),
        depth: 1,
    };
    for it in 0..14usize {
        let (y_src, y_dst) = if it % 2 == 0 {
            (y_out, y_next)
        } else {
            (y_next, y_out)
        };
        enc.set_compute_pipeline_state(gemm_pipe);
        enc.set_buffer(0, Some(a_buf), 0);
        enc.set_buffer(1, Some(y_src), 0);
        enc.set_buffer(2, Some(t_mat), 0);
        enc.set_bytes(3, arg_bytes, std::ptr::from_ref(&gemm_arg).cast());
        enc.dispatch_thread_groups(g_sq, tg_sg);

        enc.set_compute_pipeline_state(ns_two_pipe);
        enc.set_buffer(0, Some(t_mat), 0);
        enc.set_bytes(1, 4, std::ptr::from_ref(&d).cast());
        enc.dispatch_thread_groups(
            metal::MTLSize {
                width: total.div_ceil(256),
                height: 1,
                depth: 1,
            },
            tg_256,
        );

        enc.set_compute_pipeline_state(gemm_pipe);
        enc.set_buffer(0, Some(y_src), 0);
        enc.set_buffer(1, Some(t_mat), 0);
        enc.set_buffer(2, Some(y_dst), 0);
        enc.set_bytes(3, arg_bytes, std::ptr::from_ref(&gemm_arg).cast());
        enc.dispatch_thread_groups(g_sq, tg_sg);
    }
}

#[test]
fn gram_parity() -> Result<(), String> {
    autoreleasepool(|| {
        let runtime = Runtime::shared()?;
        let rows = 256usize;
        let dim = 512usize;
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| (((i * 37 + 13) % 89) as f32 / 44.5 - 1.0) * 0.35)
            .collect();
        let (d2_gpu, ms) = sq_dists(&runtime, &x, rows, dim)?;
        let mut max_rel = 0.0f64;
        for i in 0..32 {
            for j in 0..32 {
                let ref_d2: f64 = (0..dim)
                    .map(|c| {
                        let diff = f64::from(x[i * dim + c]) - f64::from(x[j * dim + c]);
                        diff * diff
                    })
                    .sum();
                let rel = (f64::from(d2_gpu[i * rows + j]) - ref_d2).abs() / ref_d2.max(1.0);
                max_rel = max_rel.max(rel);
            }
        }
        assert!(
            max_rel < 2.0e-3,
            "boep_tgram_xx max_rel={max_rel} ({ms:.2}ms)"
        );

        let m = 16usize;
        let w_true: Vec<f64> = (0..dim * m)
            .map(|i| (((i * 19 + 7) % 53) as f64 / 26.5 - 1.0) * 0.2)
            .collect();
        let h = apply_linear(&x, &w_true, rows, dim, m);
        let delta: Vec<f32> = (0..rows * dim)
            .map(|i| (((i * 41 + 5) % 71) as f32 / 35.5 - 1.0) * 0.5)
            .collect();
        let true_pull = apply_linear(&delta, &w_true, rows, dim, m);
        let plan = LlrPlan::build(
            &x,
            &delta,
            &d2_gpu,
            rows,
            dim,
            LlrSpec {
                metric: Dissimilarity::Hyperbolic { local_k: 8 },
                k: 32,
                s0_sq: 1.0,
                c_e: 1.0,
                lam_loc: 0.25,
                epi_gamma: 0.5,
            },
        );
        let r_pure = plan.pull_pure(&h, m);
        assert!(cosine_all(&r_pure, &true_pull) > 0.10);
        let (b0, r_glob) = global_ridge(&x, &h, &delta, rows, dim, m, 0.4);
        let r_stein = plan.pull_stein(&h, &b0, dim, m);
        let x_b0 = apply_linear(&x, &b0, rows, dim, m);
        let resid: Vec<f32> = h.iter().zip(&x_b0).map(|(&a, &b)| a - b).collect();
        let r_corr = plan.pull_pure(&resid, m);
        let max_err = r_stein
            .iter()
            .zip(r_glob.iter().zip(&r_corr))
            .map(|(&s, (&g, &c))| (s - (g + c)).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1.0e-4, "Stein Woodbury identity err={max_err}");
        Ok(())
    })
}

/// Exact Stage 2 Metal 4 `ChartSpace` GPU vs FP64 CPU reference parity test.
#[test]
fn chart_parity() -> Result<(), String> {
    autoreleasepool(|| {
        let runtime = Runtime::shared()?;
        let rows = 128usize;
        let d = WIDTH as usize;
        let m_out = 256usize;
        let ridge = 0.40f32;
        let spec = ChartSpec::new(
            4,
            64,
            Dissimilarity::Hyperbolic { local_k: 8 },
            0.5,
            2.0,
            0.25,
        )?;
        let x: Vec<f32> = (0..rows * d)
            .map(|i| (((i * 37 + 13) % 89) as f32 / 44.5 - 1.0) * 0.35)
            .collect();
        let h: Vec<f32> = (0..rows * m_out)
            .map(|i| (((i * 29 + 11) % 73) as f32 / 36.5 - 1.0) * 0.30)
            .collect();
        let delta: Vec<f32> = (0..rows * d)
            .map(|i| (((i * 41 + 5) % 71) as f32 / 35.5 - 1.0) * 0.50)
            .collect();
        let (d2_gpu, _) = sq_dists(&runtime, &x, rows, d)?;
        let (ref_anc, ref_inv, ref_pull) = charts_reference(
            &x,
            &h,
            &delta,
            &d2_gpu,
            rows,
            d,
            m_out,
            spec,
            f64::from(ridge),
        );

        let x_h: Vec<u16> = x.iter().map(|&v| to_half(v)).collect();
        let h_h: Vec<u16> = h.iter().map(|&v| to_half(v)).collect();
        let x_buf = runtime.buffer_with(&x_h);
        let h_buf = runtime.buffer_with(&h_h);
        let del_buf = runtime.buffer_with(&delta);
        let inv_avg = runtime.buffer::<f32>(d * d);
        let rhs_mat = runtime.buffer::<f32>(d * d);
        let b_op_mat = runtime.buffer::<f32>(d * d);
        let tgt_buf = runtime.buffer::<f32>(rows * m_out);
        let part_ft = runtime.buffer::<[f32; 2]>(64);
        let t_mat = runtime.buffer::<f32>(d * d);
        let y_next = runtime.buffer::<f32>(d * d);

        let wake = |l, n| runtime.metal4_precise(WAKE_METAL, l, n, &[]);
        let frob_p = wake("frob", "frob_trace_part")?;
        let init_p = wake("init_ns", "init_ridge_ns")?;
        let gemm_p = wake("gemm", "gemm_nn_f32")?;
        let two_p = wake("ns_two", "ns_two_minus_f32")?;
        let space = ChartSpace::new(&runtime, rows as u32, spec)?;

        let cmd = runtime.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        let prepared = space.prepare(enc, &x_buf, &del_buf, &inv_avg, |e, a, y| {
            ns_test(
                e, &frob_p, &init_p, &gemm_p, &two_p, &part_ft, &t_mat, &y_next, a, y, ridge,
            );
        });
        prepared.encode_pull(enc, &h_buf, &rhs_mat, &b_op_mat, &tgt_buf, m_out as u32);
        enc.end_encoding();
        complete(cmd)?;

        let gpu_anc =
            crate::apple_gpu::buffer_slice::<u32>(&space.anchors, spec.charts() as usize)?;
        let gpu_anc_us: Vec<usize> = gpu_anc.iter().map(|&v| v as usize).collect();
        assert_eq!(gpu_anc_us, ref_anc, "ENN-Charts anchor selection mismatch");

        let gpu_inv = crate::apple_gpu::buffer_slice::<f32>(&inv_avg, d * d)?;
        let inv_cos = cosine_all(
            gpu_inv,
            &ref_inv.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        );
        let ref_max = ref_inv.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        let max_rel = gpu_inv
            .iter()
            .zip(&ref_inv)
            .map(|(&g, &r)| (f64::from(g) - r).abs() / ref_max)
            .fold(0.0f64, f64::max);
        let gpu_pull = crate::apple_gpu::buffer_slice::<f32>(&tgt_buf, rows * m_out)?;
        let cos = cosine_all(gpu_pull, &ref_pull);
        eprintln!("chart_parity: inv_cos={inv_cos:.6} inv_max_rel={max_rel:.5} pull_cos={cos:.6}");
        assert!(
            inv_cos > 0.9999 && max_rel < 5.0e-3,
            "ENN-Charts inv_avg parity inv_cos={inv_cos} max_rel={max_rel}"
        );
        assert!(
            cos > 0.999,
            "ENN-Charts GPU vs FP64 CPU pullback cosine={cos}"
        );
        Ok(())
    })
}
