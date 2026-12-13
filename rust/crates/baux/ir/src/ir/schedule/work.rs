//! Algorithmic FLOP and minimum-byte workload estimation for roofline
//! reporting and analytical prior ranking.

use super::super::uop::{DType, Dim, KernelSpec, MhcOp, Pattern};
use baux_semantics::autotune::{OpDtype, OpWorkload};

const fn op_dtype(dt: DType) -> OpDtype {
    match dt {
        DType::F16 => OpDtype::F16,
        DType::Bf16 => OpDtype::Bf16,
        _ => OpDtype::F32,
    }
}

fn buf_bytes(spec: &KernelSpec, env: &[(&str, u32)]) -> Option<u64> {
    let mut bytes = 0u64;
    for b in &spec.bufs {
        let n = b.shape.elems_in(&spec.dims, env).ok()? as u64;
        bytes = bytes.saturating_add(n * u64::from(b.dtype.bytes()));
    }
    Some(bytes.max(1))
}

fn work_flat(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    rows: Dim,
    cols: Dim,
    flop_mul: u64,
) -> Option<OpWorkload> {
    let r = rows.resolve_in(&spec.dims, env).ok()?;
    let c = cols.resolve_in(&spec.dims, env).ok()?;
    let elems = u64::from(r) * u64::from(c);
    Some(OpWorkload {
        flops: elems.saturating_mul(flop_mul),
        min_bytes: buf_bytes(spec, env)?,
        m: r,
        n: c,
        k: 1,
        batch: 1,
        dtype: OpDtype::F32,
    })
}

fn work_gemm(spec: &KernelSpec, env: &[(&str, u32)]) -> Option<OpWorkload> {
    match &spec.pattern {
        Pattern::Gemm {
            m,
            n,
            k,
            batch,
            accum,
            a_buf,
            ..
        } => {
            let mv = m.resolve_in(&spec.dims, env).ok()?;
            let nv = n.resolve_in(&spec.dims, env).ok()?;
            let kv = k.resolve_in(&spec.dims, env).ok()?;
            let bv = batch.resolve_in(&spec.dims, env).ok()?;
            let is_sk = spec.schedule.hint == super::super::uop::OpHint::SplitK;
            let mut w = OpWorkload::gemm(
                mv,
                nv,
                kv,
                if is_sk { 1 } else { bv },
                op_dtype(spec.bufs[*a_buf].dtype),
                *accum,
            );
            if is_sk {
                let extra_c = u64::from(bv.saturating_sub(1)) * u64::from(mv) * u64::from(nv) * 4;
                w.min_bytes = w.min_bytes.saturating_add(extra_c);
            }
            Some(w)
        }
        Pattern::RaggedGemm {
            tokens,
            n,
            k,
            accum,
            a_buf,
            ..
        } => {
            let tv = tokens.resolve_in(&spec.dims, env).ok()?;
            let nv = n.resolve_in(&spec.dims, env).ok()?;
            let kv = k.resolve_in(&spec.dims, env).ok()?;
            Some(OpWorkload::gemm(
                tv,
                nv,
                kv,
                1,
                op_dtype(spec.bufs[*a_buf].dtype),
                *accum,
            ))
        }
        _ => None,
    }
}

fn work_sparse(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    dims: [Dim; 6],
    q_buf: usize,
    muls: [u64; 3],
) -> Option<OpWorkload> {
    let sq = dims[0].resolve_in(&spec.dims, env).ok()?;
    let h = dims[1].resolve_in(&spec.dims, env).ok()?;
    let kvh = dims[2].resolve_in(&spec.dims, env).ok()?;
    let d = dims[3].resolve_in(&spec.dims, env).ok()?;
    let bs = dims[4].resolve_in(&spec.dims, env).ok()?;
    let sk = dims[5].resolve_in(&spec.dims, env).ok()?;
    let active_kv = u64::from(bs) * u64::from(sk);
    let flops = muls[0] * u64::from(h) * u64::from(sq) * active_kv * u64::from(d);
    let eb = u64::from(spec.bufs[q_buf].dtype.bytes());
    let q_bytes = muls[1] * u64::from(h) * u64::from(sq) * u64::from(d) * eb;
    let kv_bytes = muls[2] * u64::from(kvh) * active_kv * u64::from(d) * eb;
    Some(OpWorkload {
        flops,
        min_bytes: (q_bytes + kv_bytes).max(1),
        m: sq,
        n: (bs * sk).max(1),
        k: d,
        batch: h,
        dtype: op_dtype(spec.bufs[q_buf].dtype),
    })
}

fn work_attn(spec: &KernelSpec, env: &[(&str, u32)]) -> Option<OpWorkload> {
    match &spec.pattern {
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            heads,
            head_dim,
            mask,
            canvas0,
            q_buf,
            ..
        } => {
            let sq = seq_q.resolve_in(&spec.dims, env).ok()?;
            let sk = seq_kv.resolve_in(&spec.dims, env).ok()?;
            let h = heads.resolve_in(&spec.dims, env).ok()?;
            let d = head_dim.resolve_in(&spec.dims, env).ok()?;
            let eff_k = match mask {
                super::super::uop::AttnMask::Causal => (sk / 2).max(1),
                super::super::uop::AttnMask::Canvas => {
                    let c0 = canvas0.resolve_in(&spec.dims, env).ok()?.min(sk);
                    let canvas_rows = sq.saturating_sub(c0);
                    let committed_rows = sq - canvas_rows;
                    ((committed_rows * (c0 / 2).max(1) + canvas_rows * (c0 + 1)) / sq.max(1))
                        .clamp(1, sk)
                }
                super::super::uop::AttnMask::None => sk,
            };
            let flops = 4u64 * u64::from(h) * u64::from(sq) * u64::from(eff_k) * u64::from(d);
            let eb = u64::from(spec.bufs[*q_buf].dtype.bytes());
            let min_bytes = 2 * u64::from(h) * (u64::from(sq) + u64::from(sk)) * u64::from(d) * eb;
            Some(OpWorkload {
                flops,
                min_bytes: min_bytes.max(1),
                m: sq,
                n: sk,
                k: d,
                batch: h,
                dtype: op_dtype(spec.bufs[*q_buf].dtype),
            })
        }
        Pattern::BlockSparseAttn {
            seq_q,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            q_buf,
            ..
        } => work_sparse(
            spec,
            env,
            [*seq_q, *heads, *kv_heads, *head_dim, *block_size, *sel_k],
            *q_buf,
            [4, 2, 2],
        ),
        Pattern::SparseAttnPull {
            seq_q,
            heads,
            kv_heads,
            head_dim,
            block_size,
            sel_k,
            q_buf,
            ..
        } => work_sparse(
            spec,
            env,
            [*seq_q, *heads, *kv_heads, *head_dim, *block_size, *sel_k],
            *q_buf,
            [10, 3, 4],
        ),
        _ => None,
    }
}

fn work_reduce(spec: &KernelSpec, env: &[(&str, u32)]) -> Option<OpWorkload> {
    match &spec.pattern {
        Pattern::CsrAccum { slots, width, .. } => {
            let s = slots.resolve_in(&spec.dims, env).ok()?;
            let w = width.resolve_in(&spec.dims, env).ok()?;
            Some(OpWorkload {
                flops: u64::from(s) * u64::from(w) * 2,
                min_bytes: (u64::from(s) * u64::from(w) * 12).max(1),
                m: s,
                n: w,
                k: 1,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops,
            ..
        } => {
            let o = outer.resolve_in(&spec.dims, env).ok()?;
            let r = reduce.resolve_in(&spec.dims, env).ok()?;
            let j = inner.resolve_in(&spec.dims, env).ok()?;
            let elems = u64::from(o) * u64::from(r) * u64::from(j);
            Some(OpWorkload {
                flops: elems.saturating_mul(ops.len() as u64 * 2 + 1),
                min_bytes: buf_bytes(spec, env)?,
                m: o.saturating_mul(j),
                n: r,
                k: 1,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::TopK { rows, cols, k, .. } => {
            let r = rows.resolve_in(&spec.dims, env).ok()?;
            let c = cols.resolve_in(&spec.dims, env).ok()?;
            let kk = k.resolve_in(&spec.dims, env).ok()?;
            let bytes = (u64::from(r) * u64::from(c) + 2 * u64::from(r) * u64::from(kk)) * 4;
            Some(OpWorkload {
                flops: u64::from(r) * u64::from(c) * u64::from(kk.max(1)),
                min_bytes: bytes.max(1),
                m: r,
                n: kk,
                k: c,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::Scan {
            rows, steps, lane, ..
        } => {
            let r = rows.resolve_in(&spec.dims, env).ok()?;
            let t = steps.resolve_in(&spec.dims, env).ok()?;
            let l = lane.resolve_in(&spec.dims, env).ok()?;
            Some(OpWorkload {
                flops: u64::from(r) * u64::from(t) * u64::from(l) * 2,
                min_bytes: buf_bytes(spec, env)?,
                m: r,
                n: l,
                k: t,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        _ => None,
    }
}

fn work_dense(spec: &KernelSpec, env: &[(&str, u32)]) -> Option<OpWorkload> {
    match &spec.pattern {
        Pattern::SmallSpd {
            batch, dim, steps, ..
        } => {
            let b = batch.resolve_in(&spec.dims, env).ok()?;
            let d = dim.resolve_in(&spec.dims, env).ok()?;
            let st = steps.resolve_in(&spec.dims, env).ok()?;
            let flops = u64::from(b)
                * (3 * u64::from(st) + 1)
                * 2
                * u64::from(d)
                * u64::from(d)
                * u64::from(d);
            let bytes = 3 * u64::from(b) * u64::from(d) * u64::from(d) * 4;
            Some(OpWorkload {
                flops,
                min_bytes: bytes.max(1),
                m: d,
                n: d,
                k: d,
                batch: b,
                dtype: OpDtype::F32,
            })
        }
        Pattern::Sink4 { tokens, steps, .. } => {
            let t = tokens.resolve_in(&spec.dims, env).ok()?;
            let bytes = u64::from(t) * (2 * u64::from(*steps) + 2) * 16 * 4;
            Some(OpWorkload {
                flops: u64::from(t) * u64::from(*steps) * 64,
                min_bytes: bytes.max(1),
                m: t,
                n: 16,
                k: *steps,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        Pattern::MhcUpd { tokens, dim, op } => {
            let t = tokens.resolve_in(&spec.dims, env).ok()?;
            let d = dim.resolve_in(&spec.dims, env).ok()?;
            let (fl, by) = match *op {
                MhcOp::Fwd => (36u64, 9u64 * 4),
                MhcOp::Bwd => (72u64, 14u64 * 4),
                MhcOp::Pull => (24u64, 17u64 * 4),
            };
            Some(OpWorkload {
                flops: u64::from(t) * u64::from(d) * fl,
                min_bytes: (u64::from(t) * u64::from(d) * by).max(1),
                m: t,
                n: d,
                k: 4,
                batch: 1,
                dtype: OpDtype::F32,
            })
        }
        _ => None,
    }
}

/// Exact algorithmic FLOP and minimum byte workload for roofline efficiency
/// reporting and analytical prior ranking.
pub fn workload(spec: &KernelSpec, env: &[(&str, u32)]) -> Option<OpWorkload> {
    match &spec.pattern {
        Pattern::Map { rows, cols, .. } => work_flat(spec, env, *rows, *cols, 4),
        Pattern::RowReduce { rows, cols, .. } => work_flat(spec, env, *rows, *cols, 3),
        Pattern::SegmentReduce { segments, lane, .. } => work_flat(spec, env, *segments, *lane, 4),
        Pattern::Gemm { .. } | Pattern::RaggedGemm { .. } => work_gemm(spec, env),
        Pattern::FlashAttn { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. } => work_attn(spec, env),
        Pattern::CsrAccum { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::TopK { .. }
        | Pattern::Scan { .. } => work_reduce(spec, env),
        Pattern::SmallSpd { .. } | Pattern::Sink4 { .. } | Pattern::MhcUpd { .. } => {
            work_dense(spec, env)
        }
    }
}
