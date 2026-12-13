//! Progressive `Pattern -> TileGraph` dialect lowering entry point.
//!
//! Routes high-level [`KernelSpec`] patterns (`Gemm`, `Map`, `FlashAttn`) into
//! the single target-polymorphic [`TileGraph`] IR (`ir/tile/`) so layout
//! inference, SRAM budgeting, and Metal 4 / CUDA / CPU codegen share one path.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::super::layout::MemorySpace;
use super::super::uop::{DType, Dim, Expr, KernelSpec, OpHint, Pattern, Shape, expr_bufs};
use super::TileTarget;
use super::graph::{TileGraph, TileOp, TileVal};
use super::graphs::{flash_graph, gemm_graph};
use super::target::GridPolicy;

fn resolve_dim(d: Dim, dims: &[&'static str], env: &[(&str, u32)]) -> Option<u32> {
    match d {
        Dim::Lit(v) => Some(v),
        Dim::Sym(name) => env.iter().find(|(k, _)| *k == name).map(|(_, v)| *v),
        Dim::Var(i) => dims
            .get(i as usize)
            .and_then(|name| env.iter().find(|(k, _)| k == name).map(|(_, v)| *v)),
    }
}

fn spec_graph(
    spec: &KernelSpec,
    rows: Dim,
    cols: Dim,
    env: &[(&str, u32)],
) -> Result<TileGraph, String> {
    let mut g = TileGraph::new(
        spec.name,
        GridPolicy::Tiled {
            x: rows,
            y: cols,
            z: Dim::Lit(1),
        },
    );
    g.dims = spec.dims.clone();
    g.scalars = spec.scalars.clone();
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    for b in &spec.bufs {
        let (sym, shape) = match b.shape {
            Shape::Scalar => (Vec::new(), Vec::new()),
            Shape::Vec(d) => (vec![d], vec![res(d)?]),
            Shape::Mat(a, c) => (vec![a, c], vec![res(a)?, res(c)?]),
            Shape::BatchedMat(a, c, d) => (vec![a, c, d], vec![res(a)?, res(c)?, res(d)?]),
        };
        g.sym_val(b.name, sym, shape, b.dtype, MemorySpace::Global);
    }
    Ok(g)
}

fn push_map(g: &mut TileGraph, dst: TileVal, expr: &Expr) {
    let mut reads = Vec::new();
    expr_bufs(expr, &mut reads);
    reads.sort_unstable();
    reads.dedup();
    g.ops.push(TileOp::Map {
        dst,
        inputs: reads.iter().map(|&i| TileVal(i as u32)).collect(),
        expr: expr.clone(),
    });
}

/// Lower a `Pattern::Map` [`KernelSpec`] to a [`TileGraph`].
pub fn map_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::Map { rows, cols, stores } = &spec.pattern else {
        return Err(format!("{}: map_graph requires Pattern::Map", spec.name));
    };
    let mut g = spec_graph(spec, *rows, *cols, env)?;
    for (dst, e) in stores {
        push_map(&mut g, TileVal(*dst as u32), e);
    }
    Ok(g)
}

/// Lower a `Pattern::RowReduce` [`KernelSpec`] to a [`TileGraph`].
pub fn red_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::RowReduce {
        rows,
        cols,
        op,
        map_in,
        out_buf,
        post,
    } = &spec.pattern
    else {
        return Err(format!(
            "{}: red_graph requires Pattern::RowReduce",
            spec.name
        ));
    };
    let mut g = spec_graph(spec, *rows, *cols, env)?;
    let mapped = g.val("map_in", Vec::new(), DType::F32, MemorySpace::Reg);
    push_map(&mut g, mapped, map_in);
    g.ops.push(TileOp::Reduce {
        dst: TileVal(*out_buf as u32),
        src: mapped,
        axis: 1,
        op: *op,
    });
    for (dst, e) in post {
        push_map(&mut g, TileVal(*dst as u32), e);
    }
    Ok(g)
}

/// Progressively lowers a [`KernelSpec`] into a composable [`TileGraph`] when
/// supported (`Pattern::Gemm`, `Pattern::Map`, `Pattern::FlashAttn`).
/// Returns `Ok(None)` for patterns not yet migrated off legacy emitters.
pub fn lower_spec(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    target: TileTarget,
) -> Result<Option<TileGraph>, String> {
    match &spec.pattern {
        Pattern::Gemm {
            trans_a,
            trans_b,
            a_buf,
            b_buf,
            c_buf,
            ..
        } if spec.schedule.hint != OpHint::SplitK => {
            let a_dt = spec.bufs[*a_buf].dtype;
            let b_dt = spec.bufs[*b_buf].dtype;
            let c_dt = spec.bufs[*c_buf].dtype;
            if a_dt != b_dt || !matches!(c_dt, DType::F16 | DType::Bf16 | DType::F32) {
                return Ok(None);
            }
            let sc = spec.schedule;
            let bm = super::super::metal::emit::tiles(sc.bm);
            let bn = super::super::metal::emit::tiles(sc.bn);
            let bk = if sc.bk == 0 { 8 } else { sc.bk };
            Ok(Some(gemm_graph(
                target, bm, bn, bk, a_dt, *trans_a, *trans_b,
            )))
        }
        Pattern::Map { .. } => Ok(Some(map_graph(spec, env)?)),
        Pattern::RowReduce { .. } => Ok(Some(red_graph(spec, env)?)),
        Pattern::FlashAttn {
            head_dim, q_buf, ..
        } => {
            let hd = if env.is_empty() {
                resolve_dim(*head_dim, &spec.dims, env).unwrap_or(64)
            } else {
                let Some(hd) = resolve_dim(*head_dim, &spec.dims, env) else {
                    return Ok(None);
                };
                hd
            };
            let dt = spec.bufs[*q_buf].dtype;
            let mut g = flash_graph(target, dt, hd);
            g.dims = spec.dims.clone();
            g.scalars = spec.scalars.clone();
            Ok(Some(g))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;
    use crate::uop::TileSchedule;

    #[test]
    fn test_tilelower() {
        let tgt = TileTarget::Metal4 {
            simdgroups: 8,
            sram_bytes: 32 * 1024,
        };
        let gemm = ops::bgemm_bf16(
            false,
            true,
            false,
            TileSchedule::metal4_tops(64, 64, 8, true),
        );
        let g = lower_spec(&gemm, &[("m", 128), ("n", 128), ("k", 128)], tgt)
            .unwrap()
            .expect("Gemm lowers to TileGraph");
        assert_eq!(g.name, "tile_gemm");
        let msl = super::super::emit_metal(&g, tgt, &[("m", 128), ("n", 128), ("k", 128)])
            .expect("TileGraph Gemm emits Metal 4 matmul2d");
        assert!(msl.msl.contains("matmul2d"));
        let flash = ops::flash_attn(true, TileSchedule::default());
        let fg = lower_spec(&flash, &[("head_dim", 64)], tgt)
            .unwrap()
            .expect("FlashAttn lowers to TileGraph");
        assert_eq!(fg.name, "tile_flash_attn");
        let fmsl = super::super::emit_metal(&fg, tgt, &[("seq_q", 64), ("heads", 4)])
            .expect("TileGraph FlashAttn emits Metal 4 MSL");
        assert!(fmsl.msl.contains("matmul2d"));
    }
}
