//! StableHLO MLIR renderer targeting TVM, IREE (`llvm-cpu`, `metal-spirv`), and
//! PJRT/XLA.
//!
//! `emit_hlo` specializes a `KernelSpec` to concrete dimensions and prints one
//! self-contained `module @<name> { func.func @main(...) }`. All five patterns
//! are pure tensor programs (no atomics, no loops over host state):
//!
//! - `Map`: the `Expr` DAG over a `rows x cols` f32 tensor.
//! - `RowReduce`: `stablehlo.reduce` over dim 1, then optional post stores.
//! - `Gemm`: `stablehlo.dot_general` over `[batch, m, n, k]`.
//! - `CsrAccum`: `stablehlo.gather` of source rows, a slot-membership mask
//!   contraction, and `stablehlo.scatter` with an add combiner.
//! - `FlashAttn`: `Q K^T`, optional causal mask, stable softmax, `P V`.
//!
//! Function signature: arguments are every buffer that is not `Access::Write`
//! (in buffer order) followed by every scalar parameter (rank-0 tensors);
//! results are the stored buffers in store order. Buffers are reshaped to the
//! logical shape each pattern needs and converted to f32 for arithmetic.
//!
//! Layout conventions: `CsrAccum` slot `s` covers `rows[off[s] .. off[s] +
//! cnt[s]]`, `src` is `[nrows, width]`, `dst` is `[width, vocab]`. `FlashAttn`
//! tensors are `[heads, seq, head_dim]`; causal masking is bottom-right aligned
//! (`col <= row + seq_kv - seq_q`). `RowReduce` post stores run per element
//! (`rows x cols`, `RedVal` broadcast) when the destination has `rows * cols`
//! elements and per row when it has `rows` elements.

mod attn;
mod dense;
mod dialect;
mod emit;
mod expr;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::uop::{Access, DType, KernelSpec, Pattern};
use emit::{Emit, Res, shape_dims, ty};

pub(super) const fn hlo_ty(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::Bf16 => "bf16",
        DType::Fp8E4M3 => "f8E4M3FN",
        DType::Fp8E5M2 => "f8E5M2",
        DType::Fp4E2M1 => "f4E2M1FN",
        DType::U32 => "ui32",
        DType::I32 => "i32",
    }
}

fn lower_pattern(spec: &KernelSpec, em: &mut Emit<'_>) -> Res<()> {
    match &spec.pattern {
        Pattern::Map { rows, cols, stores } => dense::map(em, *rows, *cols, stores),
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => dense::row_reduce(em, (*rows, *cols), *op, map_in, *out_buf, post),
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
        } => dense::gemm(
            em,
            [*m, *n, *k, *batch],
            [*trans_a, *trans_b, *accum],
            [*a_buf, *b_buf, *c_buf],
            *alpha_param,
            epilogue.as_ref(),
        ),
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
        } => attn::csr(
            em,
            [*slots, *width, *vocab],
            [*dst_buf, *uniq_buf, *src_buf, *off_buf, *cnt_buf, *rows_buf],
            *scale_param,
        ),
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
        } => attn::flash(
            em,
            [*seq_q, *seq_kv, *heads, *head_dim],
            *mask,
            *canvas0,
            [*q_buf, *k_buf, *v_buf, *out_buf],
        ),
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            map_in,
            out_bufs,
        } => dense::axis_reduce(em, [*outer, *reduce, *inner], ops, map_in, out_bufs),
        Pattern::TopK {
            rows,
            cols,
            k,
            largest,
            in_buf,
            val_buf,
            idx_buf,
        } => dense::topk(
            em,
            [*rows, *cols, *k],
            *largest,
            [*in_buf, *val_buf, *idx_buf],
        ),
        Pattern::SegmentReduce {
            segments,
            lane,
            op,
            map_in,
            off_buf,
            out_buf,
        } => dense::segment_reduce(em, [*segments, *lane], *op, map_in, *off_buf, *out_buf),
        Pattern::Sink4 {
            tokens,
            steps,
            backward,
        } => dense::sink4(em, *tokens, *steps, *backward),
        Pattern::Scan {
            rows,
            steps,
            lane,
            a_buf,
            b_buf,
            h_buf,
            out_buf,
        } => dense::scan(
            em,
            [*rows, *steps, *lane],
            [*a_buf, *b_buf, *h_buf, *out_buf],
        ),
        Pattern::RaggedGemm { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. }
        | Pattern::SmallSpd { .. }
        | Pattern::MhcUpd { .. } => Err(format!(
            "{}: dynamic ragged/block-sparse pattern targets Metal 4 / CUDA / TileIR directly",
            em.spec.name
        )),
    }
}

/// Emits a self-contained StableHLO module specialized to `env`.
pub fn emit_hlo(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<String, String> {
    spec.validate()?;
    let mut args: Vec<String> = Vec::new();
    let mut bufarg = Vec::new();
    for b in &spec.bufs {
        if b.access == Access::Write {
            bufarg.push(None);
        } else {
            let t = ty(&shape_dims(b.shape, &spec.dims, env)?, hlo_ty(b.dtype));
            bufarg.push(Some(args.len()));
            args.push(t);
        }
    }
    let mut scalarg = Vec::new();
    for p in &spec.scalars {
        scalarg.push(args.len());
        args.push(ty(&[], hlo_ty(p.dtype)));
    }
    let mut em = Emit {
        spec,
        env,
        body: String::new(),
        next: 0,
        bufarg,
        scalarg,
        results: Vec::new(),
        lets: Vec::new(),
        let_used: Vec::new(),
    };
    lower_pattern(spec, &mut em)?;
    let sig: Vec<String> = args
        .iter()
        .enumerate()
        .map(|(i, t)| format!("%arg{i}: {t}"))
        .collect();
    let names: Vec<&str> = em.results.iter().map(|r| r.1.as_str()).collect();
    let types: Vec<&str> = em.results.iter().map(|r| r.2.as_str()).collect();
    Ok(format!(
        "module @{} {{\n  func.func @main({}) -> ({}) {{\n{}    return {} : {}\n  }}\n}}\n",
        spec.name,
        sig.join(", "),
        types.join(", "),
        em.body,
        names.join(", "),
        types.join(", "),
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_dialect() {
        for src in [
            include_str!("dense.rs"),
            include_str!("attn.rs"),
            include_str!("expr.rs"),
            include_str!("emit.rs"),
        ] {
            assert!(
                !src.contains("stablehlo."),
                "StableHLO syntax belongs in dialect.rs"
            );
        }
    }
}
