//! Tile sizing policy and launch grid calculation for CUDA Tile IR kernels.

use alloc::string::String;

use super::super::uop::{Dim, KernelSpec, MhcOp, Pattern, Shape, TileSchedule};
use super::wire::{ATTN_DTILE, MAP_TM, MAP_TN, TypeTag, ceil_div, mma_pair};

pub(super) fn gemm_tile(sc: TileSchedule) -> (u32, u32, u32) {
    let bm = sc.bm.clamp(16, 256).next_power_of_two();
    let bn = sc.bn.clamp(16, 256).next_power_of_two();
    let bk = sc.bk.clamp(16, 128).next_power_of_two();
    (bm, bn, bk)
}

pub(super) fn ragged_tile(sc: TileSchedule) -> (u32, u32, u32) {
    let bm = sc.bm.clamp(16, 64).next_power_of_two();
    let bn = sc.bn.clamp(16, 64).next_power_of_two();
    let bk = sc.bk.clamp(16, 32).next_power_of_two();
    (bm, bn, bk)
}

pub(super) fn red_blk(sc: TileSchedule) -> u32 {
    sc.threads.clamp(64, 1024).next_power_of_two()
}

fn map_tile(sc: TileSchedule) -> (u32, u32) {
    if sc.bm >= 16 && sc.bn >= 128 {
        (
            sc.bm.min(64).next_power_of_two(),
            sc.bn.min(256).next_power_of_two(),
        )
    } else if sc.bm == 16 && sc.bn == 64 {
        (16, 64)
    } else {
        (MAP_TM, MAP_TN)
    }
}

pub(super) fn map_dims(rows: Dim, cols: Dim, sc: TileSchedule) -> (u32, u32) {
    let (map_tm, map_tn) = map_tile(sc);
    let tm = match rows {
        Dim::Lit(1) => 1,
        Dim::Lit(k) if k <= map_tm => k.next_power_of_two(),
        _ => map_tm,
    };
    let tn = match cols {
        Dim::Lit(1) => 1,
        Dim::Lit(k) if k <= map_tn => k.next_power_of_two(),
        _ => map_tn,
    };
    (tm, tn)
}

pub(super) fn axis_blk(sc: TileSchedule) -> u32 {
    sc.threads.clamp(32, 256).next_power_of_two()
}

pub(super) fn attn_tile(sc: TileSchedule) -> (u32, u32, u32) {
    let bm = sc.bm.clamp(16, 64).next_power_of_two();
    let bn = sc.bn.clamp(16, 64).next_power_of_two();
    (bm, bn, ATTN_DTILE)
}

pub(super) fn sparse_tile(sc: TileSchedule) -> u32 {
    sc.bm.clamp(16, 32).next_power_of_two()
}

pub(super) fn sparse_outer(spec: &KernelSpec) -> u32 {
    let Pattern::BlockSparseAttn {
        q_buf,
        k_buf,
        v_buf,
        ..
    } = &spec.pattern
    else {
        return sparse_tile(spec.schedule);
    };
    let qk = mma_pair(spec.bufs[*q_buf].dtype, spec.bufs[*k_buf].dtype);
    let pv = mma_pair(spec.bufs[*v_buf].dtype, spec.bufs[*v_buf].dtype);
    if qk != TypeTag::TF32 && pv != TypeTag::TF32 {
        spec.schedule.bm.clamp(16, 64).next_power_of_two()
    } else {
        sparse_tile(spec.schedule)
    }
}

pub(super) fn pull_outer(spec: &KernelSpec) -> u32 {
    let Pattern::SparseAttnPull {
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        ..
    } = &spec.pattern
    else {
        return sparse_tile(spec.schedule);
    };
    let dense = *sel_buf == *cnt_buf && spec.bufs.len() >= 10;
    let has_lse = !dense && spec.bufs.len() >= 11;
    let qk = mma_pair(spec.bufs[*q_buf].dtype, spec.bufs[*k_buf].dtype);
    let dov = mma_pair(spec.bufs[*do_buf].dtype, spec.bufs[*v_buf].dtype);
    if (dense || has_lse) && qk != TypeTag::TF32 && dov != TypeTag::TF32 {
        spec.schedule.bm.clamp(16, 64).next_power_of_two()
    } else {
        sparse_tile(spec.schedule)
    }
}

fn grid_gemm(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    m: Dim,
    n: Dim,
    batch: Dim,
) -> Result<(u32, u32, u32), String> {
    let sc = spec.schedule;
    let (bm, bn, _) = gemm_tile(sc);
    let mv = m.resolve_in(&spec.dims, env)?;
    let nv = n.resolve_in(&spec.dims, env)?;
    let nb = batch.resolve_in(&spec.dims, env)?;
    let tm = ceil_div(mv, bm);
    let tn = ceil_div(nv, bn);
    if sc.swizzle_log == 0 {
        Ok((tn, tm, nb))
    } else {
        Ok((tm.saturating_mul(tn), 1, nb))
    }
}

fn grid_pull(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<(u32, u32, u32), String> {
    let Pattern::SparseAttnPull {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        dk_buf,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected SparseAttnPull");
    };
    let td = pull_outer(spec);
    let gx = ceil_div(seq_q.resolve_in(&spec.dims, env)?, td)
        .max(ceil_div(seq_kv.resolve_in(&spec.dims, env)?, td));
    let h = heads.resolve_in(&spec.dims, env)?;
    let kvh = kv_heads.resolve_in(&spec.dims, env)?;
    let split_q = match spec.bufs[*dk_buf].shape {
        Shape::BatchedMat(d0, _, _) => {
            let dkh = d0.resolve_in(&spec.dims, env)?;
            if dkh > h && h > 0 && dkh.is_multiple_of(h) {
                dkh / h
            } else {
                1
            }
        }
        _ => 1,
    };
    Ok((gx, h.max(kvh), 1 + split_q))
}

fn grid_mhc(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    tokens: Dim,
    dim: Dim,
    op: MhcOp,
) -> Result<(u32, u32, u32), String> {
    let t = tokens.resolve_in(&spec.dims, env)?;
    match op {
        MhcOp::Bwd => Ok((ceil_div(t, 8), 1, 1)),
        MhcOp::Pull => {
            let d = dim.resolve_in(&spec.dims, env)?;
            Ok((ceil_div(t, 16), ceil_div(d, 128), 4))
        }
        MhcOp::Fwd => {
            let d = dim.resolve_in(&spec.dims, env)?;
            Ok((ceil_div(t, 16), ceil_div(d, 128), 1))
        }
    }
}

fn grid_special(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<(u32, u32, u32), String> {
    let sc = spec.schedule;
    match &spec.pattern {
        Pattern::FlashAttn { seq_q, heads, .. } => {
            let (bm, _, _) = attn_tile(sc);
            Ok((
                ceil_div(seq_q.resolve_in(&spec.dims, env)?, bm),
                heads.resolve_in(&spec.dims, env)?,
                1,
            ))
        }
        Pattern::RaggedGemm {
            experts, tokens, n, ..
        } => {
            let (bm, bn, _) = ragged_tile(sc);
            let tv = tokens.resolve_in(&spec.dims, env)?;
            let ev = experts.resolve_in(&spec.dims, env)?;
            let gy = tv
                .min(ceil_div(tv, bm).saturating_add(ev.saturating_sub(1)))
                .max(1);
            Ok((ceil_div(n.resolve_in(&spec.dims, env)?, bn), gy, 1))
        }
        Pattern::BlockSparseAttn { seq_q, heads, .. } => {
            let td = sparse_outer(spec);
            Ok((
                ceil_div(seq_q.resolve_in(&spec.dims, env)?, td),
                heads.resolve_in(&spec.dims, env)?,
                1,
            ))
        }
        Pattern::SparseAttnPull { .. } => grid_pull(spec, env),
        Pattern::CsrAccum { slots, width, .. } => Ok((
            slots
                .resolve_in(&spec.dims, env)?
                .saturating_mul(ceil_div(width.resolve_in(&spec.dims, env)?, 128)),
            1,
            1,
        )),
        Pattern::SmallSpd { batch, .. } => Ok((batch.resolve_in(&spec.dims, env)?, 1, 1)),
        Pattern::Sink4 { tokens, .. } => {
            Ok((ceil_div(tokens.resolve_in(&spec.dims, env)?, 16), 1, 1))
        }
        Pattern::MhcUpd { tokens, dim, op } => grid_mhc(spec, env, *tokens, *dim, *op),
        Pattern::Map { .. }
        | Pattern::Gemm { .. }
        | Pattern::RowReduce { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. } => unreachable!("handled by tile_grid"),
    }
}

/// Compute the exact CUDA Tile IR launch grid `(gx, gy, gz)` matching the
/// lowered kernel emitted by [`super::emit_bytecode`].
pub fn tile_grid(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<(u32, u32, u32), String> {
    spec.validate()?;
    let sc = spec.schedule;
    match &spec.pattern {
        Pattern::Map { rows, cols, .. } => {
            let m = rows.resolve_in(&spec.dims, env)?;
            let n = cols.resolve_in(&spec.dims, env)?;
            let (tm, tn) = map_dims(*rows, *cols, sc);
            Ok((ceil_div(m, tm).saturating_mul(ceil_div(n, tn)), 1, 1))
        }
        Pattern::Gemm { m, n, batch, .. } => grid_gemm(spec, env, *m, *n, *batch),
        Pattern::RowReduce { rows, .. } => Ok((rows.resolve_in(&spec.dims, env)?, 1, 1)),
        Pattern::AxisReduce { outer, inner, .. } => {
            let blk = axis_blk(sc);
            let n_it = ceil_div(inner.resolve_in(&spec.dims, env)?, blk);
            Ok((
                outer.resolve_in(&spec.dims, env)?.saturating_mul(n_it),
                1,
                1,
            ))
        }
        Pattern::TopK { rows, .. } | Pattern::Scan { rows, .. } => {
            Ok((rows.resolve_in(&spec.dims, env)?, 1, 1))
        }
        Pattern::SegmentReduce { segments, .. } => {
            Ok((segments.resolve_in(&spec.dims, env)?, 1, 1))
        }
        _ => grid_special(spec, env),
    }
}
