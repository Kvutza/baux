//! Metal 4 threadgroup launch grid calculation and uniform argument packing.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::super::uop::{DType, Dim, KernelSpec, MhcOp, Pattern, Shape};
use super::emit::{
    Launch, flash_bm, flash_tops, tiles, use_gqasum, use_moesum, use_sksum, use_trans, vec_w,
};

fn launch_map(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    rows: Dim,
    cols: Dim,
    threads: u32,
) -> Result<[u32; 3], String> {
    if use_trans(spec) {
        let m = Dim::Sym("m").resolve_in(&spec.dims, env)?;
        let n = Dim::Sym("n").resolve_in(&spec.dims, env)?;
        return Ok([n.div_ceil(32).max(1), m.div_ceil(32).max(1), 1]);
    }
    let vw = u64::from(vec_w(spec.schedule.vec_width));
    let total =
        u64::from(rows.resolve_in(&spec.dims, env)?) * u64::from(cols.resolve_in(&spec.dims, env)?);
    let g = total.div_ceil(u64::from(threads) * vw);
    Ok([u32::try_from(g).map_err(|e| e.to_string())?, 1, 1])
}

fn launch_axis(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    outer: Dim,
    inner: Dim,
    threads: u32,
) -> Result<[u32; 3], String> {
    if use_sksum(spec) {
        let n = inner.resolve_in(&spec.dims, env)?;
        let g = u64::from(n).div_ceil(u64::from(threads) * 4).max(1);
        return Ok([u32::try_from(g).map_err(|e| e.to_string())?, 1, 1]);
    }
    if use_gqasum(spec) || use_moesum(spec) {
        let n = u64::from(outer.resolve_in(&spec.dims, env)?)
            .saturating_mul(u64::from(inner.resolve_in(&spec.dims, env)?));
        let g = n.div_ceil(u64::from(threads)).max(1);
        return Ok([u32::try_from(g).map_err(|e| e.to_string())?, 1, 1]);
    }
    let total = outer
        .resolve_in(&spec.dims, env)?
        .saturating_mul(inner.resolve_in(&spec.dims, env)?);
    Ok([total, 1, 1])
}

fn launch_pull(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    sizes: [Dim; 4],
    dk_buf: usize,
) -> Result<[u32; 3], String> {
    let [seq_q, seq_kv, heads, kv_heads] = sizes;
    let sq = seq_q.resolve_in(&spec.dims, env)?;
    let sk = seq_kv.resolve_in(&spec.dims, env)?;
    let h = heads.resolve_in(&spec.dims, env)?;
    let kvh = kv_heads.resolve_in(&spec.dims, env)?;
    let split_h = match spec.bufs[dk_buf].shape {
        Shape::BatchedMat(d0, _, _) => {
            d0.same_in(heads, &spec.dims) && !heads.same_in(kv_heads, &spec.dims)
        }
        _ => false,
    };
    let rev_split = match spec.bufs[dk_buf].shape {
        Shape::BatchedMat(Dim::Var(i), _, _) => {
            spec.dims.get(i as usize).copied() == Some("dk_heads")
        }
        _ => false,
    };
    let kv_h = if rev_split {
        match spec.bufs[dk_buf].shape {
            Shape::BatchedMat(d0, _, _) => d0.resolve_in(&spec.dims, env)?,
            _ => kvh,
        }
    } else if split_h {
        h
    } else {
        kvh
    };
    let (q_n, kv_n) = if flash_tops(spec) {
        (
            sq.div_ceil(32).saturating_mul(h),
            sk.div_ceil(32).saturating_mul(kv_h),
        )
    } else {
        (sq.saturating_mul(h), sk.saturating_mul(kv_h))
    };
    Ok([q_n.max(kv_n).max(1), 2, 1])
}

fn launch_dense(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    threads: u32,
) -> Option<Result<[u32; 3], String>> {
    match &spec.pattern {
        Pattern::Map { rows, cols, .. } => Some(launch_map(spec, env, *rows, *cols, threads)),
        Pattern::RowReduce { rows, .. } | Pattern::Scan { rows, .. } => {
            Some(rows.resolve_in(&spec.dims, env).map(|r| [r, 1, 1]))
        }
        Pattern::SegmentReduce { segments, .. } => {
            Some(segments.resolve_in(&spec.dims, env).map(|s| [s, 1, 1]))
        }
        Pattern::CsrAccum { slots, .. } => {
            Some(slots.resolve_in(&spec.dims, env).map(|s| [s, 1, 1]))
        }
        Pattern::TopK { rows, cols, k, .. } => Some((|| {
            if k.resolve_in(&spec.dims, env)? > cols.resolve_in(&spec.dims, env)? {
                return Err(format!("{}: topk k > cols", spec.name));
            }
            Ok([rows.resolve_in(&spec.dims, env)?, 1, 1])
        })()),
        Pattern::Gemm { m, n, batch, .. } => Some((|| {
            let (bm, bn) = (tiles(spec.schedule.bm), tiles(spec.schedule.bn));
            Ok([
                n.resolve_in(&spec.dims, env)?.div_ceil(bn),
                m.resolve_in(&spec.dims, env)?.div_ceil(bm),
                batch.resolve_in(&spec.dims, env)?,
            ])
        })()),
        Pattern::RaggedGemm {
            experts, tokens, n, ..
        } => Some((|| {
            let (bm, bn) = (tiles(spec.schedule.bm), tiles(spec.schedule.bn));
            let tv = tokens.resolve_in(&spec.dims, env)?;
            let ev = experts.resolve_in(&spec.dims, env)?;
            let gy = tv
                .min(tv.div_ceil(bm).saturating_add(ev.saturating_sub(1)))
                .max(1);
            Ok([n.resolve_in(&spec.dims, env)?.div_ceil(bn).max(1), gy, 1])
        })()),
        _ => None,
    }
}

fn launch_other(spec: &KernelSpec, env: &[(&str, u32)], threads: u32) -> Result<[u32; 3], String> {
    match &spec.pattern {
        Pattern::FlashAttn { seq_q, heads, .. } => {
            let sq = seq_q.resolve_in(&spec.dims, env)?;
            let gx = if flash_tops(spec) {
                sq.div_ceil(flash_bm(spec)).max(1)
            } else {
                sq
            };
            Ok([gx, heads.resolve_in(&spec.dims, env)?, 1])
        }
        Pattern::BlockSparseAttn { seq_q, heads, .. } => {
            let sq = seq_q.resolve_in(&spec.dims, env)?;
            let gx = if flash_tops(spec) {
                sq.div_ceil(32).max(1)
            } else {
                sq
            };
            Ok([gx, heads.resolve_in(&spec.dims, env)?, 1])
        }
        Pattern::AxisReduce { outer, inner, .. } => launch_axis(spec, env, *outer, *inner, threads),
        Pattern::SparseAttnPull {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            dk_buf,
            ..
        } => launch_pull(spec, env, [*seq_q, *seq_kv, *heads, *kv_heads], *dk_buf),
        Pattern::SmallSpd { batch, dim, .. } => {
            let b = batch.resolve_in(&spec.dims, env)?;
            let d = dim.resolve_in(&spec.dims, env)?;
            Ok([if d <= 16 { b.div_ceil(4) } else { b }, 1, 1])
        }
        Pattern::Sink4 { tokens, .. } => Ok([
            tokens.resolve_in(&spec.dims, env)?.div_ceil(threads).max(1),
            1,
            1,
        ]),
        Pattern::MhcUpd { tokens, dim, op } => {
            let t = tokens.resolve_in(&spec.dims, env)?;
            if *op == MhcOp::Bwd {
                return Ok([t.max(1), 1, 1]);
            }
            let d = dim.resolve_in(&spec.dims, env)?;
            let n = u64::from(t).saturating_mul(u64::from(d));
            let g = n.div_ceil(u64::from(threads)).max(1);
            Ok([u32::try_from(g).map_err(|e| e.to_string())?, 1, 1])
        }
        _ => unreachable!(),
    }
}

/// Threadgroup grid for `spec` at concrete dimensions `env`.
pub fn launch(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<Launch, String> {
    let threads = if use_trans(spec) {
        256
    } else {
        spec.schedule.threads
    };
    let groups = match launch_dense(spec, env, threads) {
        Some(res) => res?,
        None => launch_other(spec, env, threads)?,
    };
    Ok(Launch { groups, threads })
}

/// Words of `struct <name>Arg`: dims from `env` in `spec.dims` order, then
/// scalars (`F32` as bit patterns, integers by value).
pub fn arg_words(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    scalars: &[f32],
) -> Result<Vec<u32>, String> {
    if scalars.len() != spec.scalars.len() {
        return Err(format!(
            "{}: {} scalars given, {} expected",
            spec.name,
            scalars.len(),
            spec.scalars.len()
        ));
    }
    let mut w = Vec::new();
    for d in &spec.dims {
        w.push(Dim::Sym(d).resolve_in(&spec.dims, env)?);
    }
    for (p, v) in spec.scalars.iter().zip(scalars) {
        w.push(match p.dtype {
            DType::U32 => *v as u32,
            DType::I32 => (*v as i32) as u32,
            _ => v.to_bits(),
        });
    }
    if w.is_empty() {
        w.push(0);
    }
    Ok(w)
}
