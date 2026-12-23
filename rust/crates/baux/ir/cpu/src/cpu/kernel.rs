//! Top-level CPU reference kernel dispatcher (`eval_kernel`).

use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{KernelSpec, Pattern};
use super::eval::Run;
use super::{attn, dense, eval, gemm, mhc, pull, spd};

fn eval_dense(spec: &KernelSpec, run: &mut Run<'_>) -> Option<Result<(), String>> {
    match &spec.pattern {
        Pattern::Map { rows, cols, stores } => Some(dense::eval_map(run, *rows, *cols, stores)),
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => Some(dense::eval_rowred(
            run,
            (*rows, *cols),
            *op,
            map_in,
            *out_buf,
            post,
        )),
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            map_in,
            out_bufs,
        } => Some(dense::eval_axisred(
            run,
            [*outer, *reduce, *inner],
            ops,
            map_in,
            out_bufs,
        )),
        Pattern::SegmentReduce {
            segments,
            lane,
            op,
            map_in,
            off_buf,
            out_buf,
        } => Some(dense::eval_segred(
            run,
            (*segments, *lane),
            *op,
            map_in,
            [*off_buf, *out_buf],
        )),
        Pattern::Scan {
            rows,
            steps,
            lane,
            a_buf,
            b_buf,
            h_buf,
            out_buf,
        } => Some(dense::eval_scan(
            run,
            [*rows, *steps, *lane],
            [*a_buf, *b_buf, *h_buf, *out_buf],
        )),
        Pattern::TopK {
            rows,
            cols,
            k,
            largest,
            in_buf,
            val_buf,
            idx_buf,
        } => Some(dense::eval_topk(
            run,
            [*rows, *cols, *k],
            *largest,
            [*in_buf, *val_buf, *idx_buf],
        )),
        Pattern::Gemm {
            m,
            n,
            k,
            batch,
            trans_a,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
        } => Some(gemm::eval_gemm(
            run,
            [*m, *n, *k, *batch],
            [*trans_a, *trans_b, *accum],
            [*a_buf, *b_buf, *c_buf],
            *alpha_param,
            epilogue.as_ref(),
        )),
        Pattern::RaggedGemm {
            experts,
            n,
            k,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            off_buf,
            tok_buf,
            alpha_param,
            ..
        } => Some(gemm::eval_ragged(
            run,
            [*experts, *n, *k],
            [*trans_b, *accum],
            [*a_buf, *b_buf, *c_buf, *off_buf, *tok_buf],
            *alpha_param,
        )),
        Pattern::CsrAccum {
            slots,
            width,
            vocab,
            dst_buf,
            uniq_buf,
            src_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            scale_param,
        } => Some(gemm::eval_csr(
            run,
            [*slots, *width, *vocab],
            [*dst_buf, *uniq_buf, *src_buf, *off_buf, *cnt_buf, *rows_buf],
            *scale_param,
        )),
        _ => None,
    }
}

/// Evaluates `spec` on concrete dims, scalars, and buffers.
pub fn eval_kernel(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    scalars: &[f32],
    bufs: &mut [Vec<f32>],
    u32_bufs: &[Vec<u32>],
) -> Result<(), String> {
    spec.validate()?;
    eval::check_bufs(spec, env, scalars, bufs, u32_bufs)?;
    // U32/I32 buffers materialize through the f32 working set: seed each
    // integer buffer's f32 slot from its u32 contents so stores (Map,
    // RowReduce post, TopK indices, Scan) land in `bufs[i]` as exact
    // integral floats, mirroring the Metal `uint(float)` store cast.
    // Callers that pass a pre-sized f32 slot keep their contents.
    for (i, bp) in spec.bufs.iter().enumerate() {
        if matches!(
            bp.dtype,
            super::super::uop::DType::U32 | super::super::uop::DType::I32
        ) && bufs[i].len() < u32_bufs[i].len()
        {
            bufs[i] = u32_bufs[i]
                .iter()
                .map(|&v| <f32 as semantics::real::Real>::from_word(v))
                .collect();
        }
    }
    let mut run = Run {
        spec,
        env,
        scalars,
        bufs,
        u32_bufs,
    };
    if let Some(res) = eval_dense(spec, &mut run) {
        return res;
    }
    match &spec.pattern {
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            mask,
            canvas0,
            q_buf,
            k_buf,
            v_buf,
            out_buf,
        } => attn::eval_flash(
            &mut run,
            [*seq_q, *seq_kv, *heads, *head_dim, *canvas0],
            *mask,
            [*q_buf, *k_buf, *v_buf, *out_buf],
        ),
        Pattern::BlockSparseAttn {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            mask,
            canvas0,
            q_buf,
            k_buf,
            v_buf,
            sel_buf,
            cnt_buf,
            out_buf,
            scale_param,
        } => attn::eval_sparse(
            &mut run,
            [
                *seq_q,
                *seq_kv,
                *heads,
                *kv_heads,
                *head_dim,
                *block_size,
                *sel_k,
                *canvas0,
            ],
            *mask,
            [*q_buf, *k_buf, *v_buf, *sel_buf, *cnt_buf, *out_buf],
            *scale_param,
        ),
        Pattern::SparseAttnPull {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            mask,
            canvas0,
            q_buf,
            k_buf,
            v_buf,
            do_buf,
            sel_buf,
            cnt_buf,
            dq_buf,
            dk_buf,
            dv_buf,
            scale_param,
        } => pull::eval_pull(
            &mut run,
            [
                *seq_q,
                *seq_kv,
                *heads,
                *kv_heads,
                *head_dim,
                *block_size,
                *sel_k,
                *canvas0,
            ],
            *mask,
            [
                *q_buf, *k_buf, *v_buf, *do_buf, *sel_buf, *cnt_buf, *dq_buf, *dk_buf, *dv_buf,
            ],
            *scale_param,
        ),
        Pattern::SmallSpd {
            batch,
            dim: dim_sym,
            steps,
            g_buf,
            q_buf,
            inv_buf,
            ridge_param,
            tol_param,
        } => spd::eval_spd(
            &mut run,
            [*batch, *dim_sym, *steps],
            [*g_buf, *q_buf, *inv_buf],
            [*ridge_param, *tol_param],
        ),
        Pattern::Sink4 {
            tokens,
            steps,
            backward,
        } => mhc::eval_sink4(&mut run, *tokens, *steps, *backward),
        Pattern::MhcUpd { tokens, dim, op } => mhc::eval_mhcupd(&mut run, *tokens, *dim, *op),
        _ => unreachable!(),
    }
}
