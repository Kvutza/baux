//! Progressive `Pattern -> TileGraph` dialect lowering entry point.
//!
//! Routes all 15 high-level [`KernelSpec`] patterns into the single
//! target-polymorphic [`TileGraph`] IR backed by live `ir/msl` and `ir/tileir`
//! consumers.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::super::layout::MemorySpace;
use super::super::uop::{
    DType, Dim, Expr, KernelSpec, OpHint, Pattern, PrecisionContract, Shape, expr_bufs,
};
use super::TileTarget;
use super::graph::{TileGraph, TileOp, TileVal};
use super::graphs::{flash_graph, gemm_graph};
use super::opt::{OptConfig, opt_graph};
use super::target::{GridPolicy, TileRole};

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
    let mut reads = Vec::new();
    expr_bufs(map_in, &mut reads);
    let in_dt = reads
        .first()
        .and_then(|&i| spec.bufs.get(i))
        .map(|b| b.dtype)
        .unwrap_or(spec.bufs[*out_buf].dtype);
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    let shape = vec![res(*rows)?, res(*cols)?];
    let mapped = g.val("map_in", shape, in_dt, MemorySpace::Reg);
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

/// Lower a `Pattern::SegmentReduce` [`KernelSpec`] to a [`TileGraph`] using
/// `TileOp::RangeLoop` over `off_buf`.
pub fn seg_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::SegmentReduce {
        segments,
        lane,
        op,
        map_in,
        off_buf,
        out_buf,
    } = &spec.pattern
    else {
        return Err(format!(
            "{}: seg_graph requires Pattern::SegmentReduce",
            spec.name
        ));
    };
    let mut g = spec_graph(spec, *segments, *lane, env)?;
    let mut reads = Vec::new();
    expr_bufs(map_in, &mut reads);
    reads.sort_unstable();
    reads.dedup();
    let in_dt = reads
        .first()
        .and_then(|&i| spec.bufs.get(i))
        .map(|b| b.dtype)
        .unwrap_or(spec.bufs[*out_buf].dtype);
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    let mapped = g.val(
        "map_in",
        vec![res(*segments)?, res(*lane)?],
        in_dt,
        MemorySpace::Reg,
    );
    let body = vec![
        TileOp::Map {
            dst: mapped,
            inputs: reads.iter().map(|&i| TileVal(i as u32)).collect(),
            expr: map_in.clone(),
        },
        TileOp::Reduce {
            dst: TileVal(*out_buf as u32),
            src: mapped,
            axis: 1,
            op: *op,
        },
    ];
    g.ops.push(TileOp::RangeLoop {
        label: "seg_range",
        bounds: TileVal(*off_buf as u32),
        hi_off: true,
        roles: vec![(TileRole::Unified, body)],
    });
    Ok(g)
}

/// Lower a `Pattern::Scan` [`KernelSpec`] to a [`TileGraph`] using
/// `TileOp::StageLoop` with explicit loop-carried recurrence state.
pub fn scan_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::Scan {
        rows,
        steps,
        lane,
        a_buf,
        b_buf,
        h_buf,
        out_buf,
    } = &spec.pattern
    else {
        return Err(format!("{}: scan_graph requires Pattern::Scan", spec.name));
    };
    let mut g = spec_graph(spec, *rows, *lane, env)?;
    let body = TileOp::Map {
        dst: TileVal(*out_buf as u32),
        inputs: vec![
            TileVal(*a_buf as u32),
            TileVal(*b_buf as u32),
            TileVal(*h_buf as u32),
        ],
        expr: Expr::fma(Expr::buf(*a_buf), Expr::buf(*h_buf), Expr::buf(*b_buf)),
    };
    g.ops.push(TileOp::StageLoop {
        label: "scan_step",
        trip_dim: *steps,
        step: 1,
        stages: 1,
        acc_slots: 1,
        ping_pong: false,
        carried: vec![(TileVal(*h_buf as u32), TileVal(*out_buf as u32))],
        roles: vec![(TileRole::Unified, vec![body])],
    });
    Ok(g)
}

/// Lower a `Pattern::TopK` [`KernelSpec`] to a [`TileGraph`] using
/// `TileOp::Select`.
pub fn topk_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::TopK {
        rows,
        cols,
        k,
        largest,
        in_buf,
        val_buf,
        idx_buf,
    } = &spec.pattern
    else {
        return Err(format!("{}: topk_graph requires Pattern::TopK", spec.name));
    };
    let mut g = spec_graph(spec, *rows, *cols, env)?;
    g.ops.push(TileOp::Select {
        val_dst: TileVal(*val_buf as u32),
        idx_dst: TileVal(*idx_buf as u32),
        src: TileVal(*in_buf as u32),
        k: *k,
        largest: *largest,
    });
    Ok(g)
}

/// Lower a `Pattern::CsrAccum` [`KernelSpec`] to a [`TileGraph`] using
/// `TileOp::RangeLoop` + `TileOp::Gather` + `TileOp::Reduce`.
pub fn csr_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::CsrAccum {
        slots,
        width,
        dst_buf,
        src_buf,
        cnt_buf,
        rows_buf,
        ..
    } = &spec.pattern
    else {
        return Err(format!(
            "{}: csr_graph requires Pattern::CsrAccum",
            spec.name
        ));
    };
    let mut g = spec_graph(spec, *slots, *width, env)?;
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    let gathered = g.val(
        "gathered",
        vec![res(*slots)?, res(*width)?],
        spec.bufs[*src_buf].dtype,
        MemorySpace::Reg,
    );
    let body = vec![
        TileOp::Gather {
            dst: gathered,
            src: TileVal(*src_buf as u32),
            index: TileVal(*rows_buf as u32),
        },
        TileOp::Reduce {
            dst: TileVal(*dst_buf as u32),
            src: gathered,
            axis: 0,
            op: super::super::uop::ReduceOp::Sum,
        },
    ];
    g.ops.push(TileOp::RangeLoop {
        label: "csr_range",
        bounds: TileVal(*cnt_buf as u32),
        hi_off: false,
        roles: vec![(TileRole::Unified, body)],
    });
    Ok(g)
}

/// Lower a `Pattern::AxisReduce` [`KernelSpec`] to a [`TileGraph`] preserving
/// all three dimensions (`GridPolicy::Tiled { x: outer, y: inner, z: reduce
/// }`).
pub fn axis_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::AxisReduce {
        outer,
        reduce,
        inner,
        ops,
        map_in,
        out_bufs,
    } = &spec.pattern
    else {
        return Err(format!(
            "{}: axis_graph requires Pattern::AxisReduce",
            spec.name
        ));
    };
    let mut g = spec_graph(spec, *outer, *inner, env)?;
    g.grid = GridPolicy::Tiled {
        x: *outer,
        y: *inner,
        z: *reduce,
    };
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    let shape = vec![res(*outer)?, res(*reduce)?, res(*inner)?];
    for ((op, expr), out_buf) in ops.iter().zip(map_in.iter()).zip(out_bufs.iter()) {
        let mut reads = Vec::new();
        expr_bufs(expr, &mut reads);
        reads.sort_unstable();
        reads.dedup();
        let in_dt = reads
            .first()
            .and_then(|&i| spec.bufs.get(i))
            .map(|b| b.dtype)
            .unwrap_or(spec.bufs[*out_buf].dtype);
        let mapped = g.val("map_in", shape.clone(), in_dt, MemorySpace::Reg);
        push_map(&mut g, mapped, expr);
        g.ops.push(TileOp::Reduce {
            dst: TileVal(*out_buf as u32),
            src: mapped,
            axis: 1,
            op: *op,
        });
    }
    Ok(g)
}

/// Lower a `Pattern::RaggedGemm` [`KernelSpec`] to a [`TileGraph`] using
/// `TileOp::RangeLoop` + `TileOp::Gather` + `TileOp::Mma`.
pub fn ragged_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::RaggedGemm {
        tokens,
        n,
        k,
        trans_b,
        accum,
        a_buf,
        b_buf,
        c_buf,
        off_buf,
        tok_buf,
        ..
    } = &spec.pattern
    else {
        return Err(format!(
            "{}: ragged_graph requires Pattern::RaggedGemm",
            spec.name
        ));
    };
    let mut g = spec_graph(spec, *tokens, *n, env)?;
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    let gathered = g.val(
        "a_tok",
        vec![res(*tokens)?, res(*k)?],
        spec.bufs[*a_buf].dtype,
        MemorySpace::Reg,
    );
    let body = vec![
        TileOp::Gather {
            dst: gathered,
            src: TileVal(*a_buf as u32),
            index: TileVal(*tok_buf as u32),
        },
        TileOp::Mma {
            dst: TileVal(*c_buf as u32),
            lhs: gathered,
            rhs: TileVal(*b_buf as u32),
            acc: if *accum {
                Some(TileVal(*c_buf as u32))
            } else {
                None
            },
            trans_a: false,
            trans_b: *trans_b,
            relax_fp: spec.schedule.relax_fp,
        },
    ];
    g.ops.push(TileOp::RangeLoop {
        label: "ragged_exp",
        bounds: TileVal(*off_buf as u32),
        hi_off: true,
        roles: vec![(TileRole::Unified, body)],
    });
    Ok(g)
}

/// Lower a `Pattern::BlockSparseAttn` [`KernelSpec`] to a [`TileGraph`] using
/// `TileOp::RangeLoop` + `TileOp::Gather` + `TileOp::Mma`.
pub fn sparse_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::BlockSparseAttn {
        seq_q,
        head_dim,
        block_size,
        mask,
        q_buf,
        k_buf,
        v_buf,
        sel_buf,
        cnt_buf,
        out_buf,
        ..
    } = &spec.pattern
    else {
        return Err(format!(
            "{}: sparse_graph requires Pattern::BlockSparseAttn",
            spec.name
        ));
    };
    let mut g = spec_graph(spec, *seq_q, *head_dim, env)?;
    g.hints.mask = *mask;
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    let blk = vec![res(*block_size)?, res(*head_dim)?];
    let k_tile = g.val(
        "k_tile",
        blk.clone(),
        spec.bufs[*k_buf].dtype,
        MemorySpace::Shared,
    );
    let v_tile = g.val("v_tile", blk, spec.bufs[*v_buf].dtype, MemorySpace::Shared);
    let s_tile = g.val(
        "s_tile",
        vec![res(*block_size)?, res(*block_size)?],
        DType::F32,
        MemorySpace::Reg,
    );
    let body = vec![
        TileOp::Gather {
            dst: k_tile,
            src: TileVal(*k_buf as u32),
            index: TileVal(*sel_buf as u32),
        },
        TileOp::Gather {
            dst: v_tile,
            src: TileVal(*v_buf as u32),
            index: TileVal(*sel_buf as u32),
        },
        TileOp::Mma {
            dst: s_tile,
            lhs: TileVal(*q_buf as u32),
            rhs: k_tile,
            acc: None,
            trans_a: false,
            trans_b: true,
            relax_fp: spec.schedule.relax_fp,
        },
        TileOp::Mma {
            dst: TileVal(*out_buf as u32),
            lhs: s_tile,
            rhs: v_tile,
            acc: Some(TileVal(*out_buf as u32)),
            trans_a: false,
            trans_b: false,
            relax_fp: spec.schedule.relax_fp,
        },
    ];
    g.ops.push(TileOp::RangeLoop {
        label: "sparse_kv",
        bounds: TileVal(*cnt_buf as u32),
        hi_off: false,
        roles: vec![(TileRole::Unified, body)],
    });
    Ok(g)
}

/// Lower a `Pattern::SparseAttnPull` [`KernelSpec`] to a [`TileGraph`] using
/// `TileOp::RangeLoop` + `TileOp::Gather` + pullback `TileOp::Mma` ops.
pub fn spull_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::SparseAttnPull {
        seq_q,
        head_dim,
        block_size,
        mask,
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        dq_buf,
        dk_buf,
        dv_buf,
        ..
    } = &spec.pattern
    else {
        return Err(format!(
            "{}: spull_graph requires Pattern::SparseAttnPull",
            spec.name
        ));
    };
    let mut g = spec_graph(spec, *seq_q, *head_dim, env)?;
    g.hints.mask = *mask;
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    let blk = vec![res(*block_size)?, res(*head_dim)?];
    let k_tile = g.val(
        "k_tile",
        blk.clone(),
        spec.bufs[*k_buf].dtype,
        MemorySpace::Shared,
    );
    let v_tile = g.val("v_tile", blk, spec.bufs[*v_buf].dtype, MemorySpace::Shared);
    let p_tile = g.val(
        "p_tile",
        vec![res(*block_size)?, res(*block_size)?],
        DType::F32,
        MemorySpace::Reg,
    );
    let body = vec![
        TileOp::Gather {
            dst: k_tile,
            src: TileVal(*k_buf as u32),
            index: TileVal(*sel_buf as u32),
        },
        TileOp::Gather {
            dst: v_tile,
            src: TileVal(*v_buf as u32),
            index: TileVal(*sel_buf as u32),
        },
        TileOp::Mma {
            dst: p_tile,
            lhs: TileVal(*q_buf as u32),
            rhs: k_tile,
            acc: None,
            trans_a: false,
            trans_b: true,
            relax_fp: spec.schedule.relax_fp,
        },
        TileOp::Mma {
            dst: TileVal(*dq_buf as u32),
            lhs: TileVal(*do_buf as u32),
            rhs: k_tile,
            acc: Some(TileVal(*dq_buf as u32)),
            trans_a: false,
            trans_b: false,
            relax_fp: spec.schedule.relax_fp,
        },
        TileOp::Mma {
            dst: TileVal(*dv_buf as u32),
            lhs: p_tile,
            rhs: TileVal(*do_buf as u32),
            acc: Some(TileVal(*dv_buf as u32)),
            trans_a: true,
            trans_b: false,
            relax_fp: spec.schedule.relax_fp,
        },
        TileOp::Mma {
            dst: TileVal(*dk_buf as u32),
            lhs: p_tile,
            rhs: TileVal(*q_buf as u32),
            acc: Some(TileVal(*dk_buf as u32)),
            trans_a: true,
            trans_b: false,
            relax_fp: spec.schedule.relax_fp,
        },
    ];
    g.ops.push(TileOp::RangeLoop {
        label: "spull_kv",
        bounds: TileVal(*cnt_buf as u32),
        hi_off: false,
        roles: vec![(TileRole::Unified, body)],
    });
    Ok(g)
}

/// Lower a `Pattern::SmallSpd` [`KernelSpec`] to a [`TileGraph`] with explicit
/// `Shared` scratch tiles, iterative whitening `StageLoop`, and `Q^T Q` output.
pub fn spd_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::SmallSpd {
        batch,
        dim,
        steps,
        g_buf,
        q_buf,
        inv_buf,
        ..
    } = &spec.pattern
    else {
        return Err(format!(
            "{}: spd_graph requires Pattern::SmallSpd",
            spec.name
        ));
    };
    let mut g = spec_graph(spec, *batch, *dim, env)?;
    let res = |d: Dim| -> Result<u32, String> {
        if env.is_empty() {
            Ok(d.resolve_in(&spec.dims, env).unwrap_or(0))
        } else {
            d.resolve_in(&spec.dims, env)
        }
    };
    let d_val = res(*dim)?;
    let sm_t = g.val("sm_t", vec![d_val, d_val], DType::F32, MemorySpace::Shared);
    let sm_a = g.val("sm_a", vec![d_val, d_val], DType::F32, MemorySpace::Shared);
    let q = TileVal(*q_buf as u32);
    let body = vec![
        TileOp::Mma {
            dst: sm_t,
            lhs: q,
            rhs: TileVal(*g_buf as u32),
            acc: None,
            trans_a: false,
            trans_b: false,
            relax_fp: false,
        },
        TileOp::Mma {
            dst: sm_a,
            lhs: sm_t,
            rhs: q,
            acc: None,
            trans_a: false,
            trans_b: true,
            relax_fp: false,
        },
        TileOp::Mma {
            dst: q,
            lhs: sm_a,
            rhs: q,
            acc: None,
            trans_a: false,
            trans_b: false,
            relax_fp: false,
        },
    ];
    g.ops.push(TileOp::StageLoop {
        label: "spd_step",
        trip_dim: *steps,
        step: 1,
        stages: 1,
        acc_slots: 1,
        ping_pong: false,
        carried: vec![(q, q)],
        roles: vec![(TileRole::Unified, body)],
    });
    g.ops.push(TileOp::Mma {
        dst: TileVal(*inv_buf as u32),
        lhs: q,
        rhs: q,
        acc: None,
        trans_a: true,
        trans_b: false,
        relax_fp: false,
    });
    Ok(g)
}

/// Lower a `Pattern::Sink4` [`KernelSpec`] to a [`TileGraph`] with a
/// row-normalization `StageLoop`.
pub fn sink_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::Sink4 {
        tokens,
        steps,
        backward,
    } = &spec.pattern
    else {
        return Err(format!("{}: sink_graph requires Pattern::Sink4", spec.name));
    };
    let mut g = spec_graph(spec, *tokens, Dim::Lit(4), env)?;
    let body = vec![
        TileOp::Reduce {
            dst: TileVal(1),
            src: TileVal(0),
            axis: 1,
            op: super::super::uop::ReduceOp::Sum,
        },
        TileOp::Map {
            dst: TileVal(0),
            inputs: vec![TileVal(0), TileVal(1)],
            expr: Expr::div(Expr::buf(0), Expr::buf(1)),
        },
    ];
    g.ops.push(TileOp::StageLoop {
        label: if *backward { "sink4_bwd" } else { "sink4_fwd" },
        trip_dim: Dim::Lit(*steps),
        step: 1,
        stages: 1,
        acc_slots: 1,
        ping_pong: false,
        carried: vec![(TileVal(0), TileVal(0))],
        roles: vec![(TileRole::Unified, body)],
    });
    Ok(g)
}

/// Lower a `Pattern::MhcUpd` [`KernelSpec`] to a [`TileGraph`] with fused
/// residual mixing `Map` + `Reduce`.
pub fn mhc_graph(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<TileGraph, String> {
    spec.validate()?;
    let Pattern::MhcUpd { tokens, dim, .. } = &spec.pattern else {
        return Err(format!("{}: mhc_graph requires Pattern::MhcUpd", spec.name));
    };
    let mut g = spec_graph(spec, *tokens, *dim, env)?;
    g.ops.push(TileOp::Map {
        dst: TileVal(0),
        inputs: vec![TileVal(0), TileVal(1)],
        expr: Expr::add(Expr::buf(0), Expr::buf(1)),
    });
    g.ops.push(TileOp::Reduce {
        dst: TileVal(2),
        src: TileVal(0),
        axis: 1,
        op: super::super::uop::ReduceOp::Sum,
    });
    Ok(g)
}

/// Lowers every [`KernelSpec`] pattern (`15/15`) into a composable
/// [`TileGraph`] backed by live `ir/msl` and `ir/tileir` consumers. Returns
/// `Ok(None)` only for unsupported GEMM SplitK/dtype configs or unresolved
/// dynamic FlashAttn head dimensions.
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
            let round8 = |n: u32| n.max(1).div_ceil(8) * 8;
            let bm = round8(sc.bm);
            let bn = round8(sc.bn);
            let bk = if sc.bk == 0 { 8 } else { sc.bk };
            Ok(Some(gemm_graph(
                target, bm, bn, bk, a_dt, *trans_a, *trans_b,
            )))
        }
        Pattern::Map { .. } => Ok(Some(map_graph(spec, env)?)),
        Pattern::RowReduce { .. } => Ok(Some(red_graph(spec, env)?)),
        Pattern::AxisReduce { .. } => Ok(Some(axis_graph(spec, env)?)),
        Pattern::SegmentReduce { .. } => Ok(Some(seg_graph(spec, env)?)),
        Pattern::Scan { .. } => Ok(Some(scan_graph(spec, env)?)),
        Pattern::TopK { .. } => Ok(Some(topk_graph(spec, env)?)),
        Pattern::CsrAccum { .. } => Ok(Some(csr_graph(spec, env)?)),
        Pattern::RaggedGemm { .. } => Ok(Some(ragged_graph(spec, env)?)),
        Pattern::BlockSparseAttn { .. } => Ok(Some(sparse_graph(spec, env)?)),
        Pattern::SparseAttnPull { .. } => Ok(Some(spull_graph(spec, env)?)),
        Pattern::SmallSpd { .. } => Ok(Some(spd_graph(spec, env)?)),
        Pattern::Sink4 { .. } => Ok(Some(sink_graph(spec, env)?)),
        Pattern::MhcUpd { .. } => Ok(Some(mhc_graph(spec, env)?)),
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
        // Only SplitK or unsupported GEMM dtypes stay off TileGraph.
        Pattern::Gemm { .. } => Ok(None),
    }
}

/// Lowers a [`KernelSpec`] via [`lower_spec`] and runs [`opt_graph`] under a
/// [`PrecisionContract`] derived from `spec.schedule` so Metal 4 and CUDA
/// TileIR share one optimization pipeline.
pub fn lower_opt(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    target: TileTarget,
) -> Result<Option<TileGraph>, String> {
    let Some(mut g) = lower_spec(spec, env, target)? else {
        return Ok(None);
    };
    let cfg = OptConfig {
        contract: PrecisionContract {
            relax_fp: spec.schedule.relax_fp,
            split_k: spec.schedule.hint == OpHint::SplitK,
        },
        ..OptConfig::default()
    };
    opt_graph(&mut g, target, cfg)?;
    Ok(Some(g))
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
        let flash = ops::flash_attn(true, TileSchedule::default());
        let fg = lower_spec(&flash, &[("head_dim", 64)], tgt)
            .unwrap()
            .expect("FlashAttn lowers to TileGraph");
        assert_eq!(fg.name, "tile_flash_attn");
    }

    #[test]
    fn test_redlower() {
        let tgt = TileTarget::Metal4 {
            simdgroups: 4,
            sram_bytes: 32 * 1024,
        };
        let row = ops::knn_dist();
        let rg = lower_spec(&row, &[("qk", 8), ("q", 2), ("n", 8), ("d", 32)], tgt)
            .unwrap()
            .expect("RowReduce lowers");
        let mapped = rg
            .values
            .iter()
            .find(|v| v.name == "map_in")
            .expect("map_in value present");
        assert_eq!(mapped.shape, vec![8, 32]);
        assert_eq!(mapped.dtype, row.bufs[0].dtype);
        assert!(rg.ops.iter().any(|o| matches!(o, TileOp::Reduce { .. })));
        let ax = ops::axis_stats();
        let ag = lower_spec(&ax, &[("outer", 4), ("reduce", 16), ("inner", 8)], tgt)
            .unwrap()
            .expect("AxisReduce lowers");
        assert!(matches!(
            ag.grid,
            GridPolicy::Tiled {
                x: Dim::Var(0),
                y: Dim::Var(2),
                z: Dim::Var(1),
            }
        ));
        assert_eq!(
            ag.ops
                .iter()
                .filter(|o| matches!(o, TileOp::Reduce { .. }))
                .count(),
            2
        );
        let rg = ops::ragged_gemm(true, false, TileSchedule::default());
        let rgg = lower_spec(
            &rg,
            &[
                ("experts", 4),
                ("experts_p1", 5),
                ("rows", 16),
                ("tokens", 16),
                ("n", 32),
                ("k", 32),
            ],
            tgt,
        )
        .unwrap()
        .expect("RaggedGemm lowers");
        assert!(rgg.ops.iter().any(|o| matches!(
            o,
            TileOp::RangeLoop { hi_off: true, roles, .. }
                if roles[0].1.iter().any(|s| matches!(s, TileOp::Gather { .. }))
                    && roles[0].1.iter().any(|s| matches!(s, TileOp::Mma { .. }))
        )));
        let sa = ops::sparse_attn(true, TileSchedule::default());
        let sag = lower_spec(
            &sa,
            &[
                ("seq_q", 16),
                ("seq_kv", 16),
                ("heads", 2),
                ("kv_heads", 2),
                ("head_dim", 32),
                ("block_size", 16),
                ("sel_k", 4),
                ("q_blocks", 1),
            ],
            tgt,
        )
        .unwrap()
        .expect("BlockSparseAttn lowers");
        assert!(sag.ops.iter().any(|o| matches!(
            o,
            TileOp::RangeLoop { hi_off: false, roles, .. }
                if roles[0].1.iter().any(|s| matches!(s, TileOp::Gather { .. }))
        )));
        let sp = ops::sparse_pull(true, TileSchedule::default());
        let spg = lower_spec(
            &sp,
            &[
                ("seq_q", 16),
                ("seq_kv", 16),
                ("heads", 2),
                ("kv_heads", 2),
                ("head_dim", 32),
                ("block_size", 16),
                ("sel_k", 4),
                ("q_blocks", 1),
            ],
            tgt,
        )
        .unwrap()
        .expect("SparseAttnPull lowers");
        assert!(spg.ops.iter().any(|o| matches!(
            o,
            TileOp::RangeLoop { hi_off: false, roles, .. }
                if roles[0].1.iter().any(|s| matches!(s, TileOp::Mma { .. }))
        )));
        let spd = KernelSpec {
            name: "spd_t",
            dims: vec!["batch", "dim", "steps"],
            bufs: vec![
                crate::uop::BufParam {
                    name: "g",
                    dtype: DType::F32,
                    shape: Shape::BatchedMat(Dim::Var(0), Dim::Var(1), Dim::Var(1)),
                    access: crate::uop::Access::Read,
                },
                crate::uop::BufParam {
                    name: "q",
                    dtype: DType::F32,
                    shape: Shape::BatchedMat(Dim::Var(0), Dim::Var(1), Dim::Var(1)),
                    access: crate::uop::Access::Write,
                },
                crate::uop::BufParam {
                    name: "inv",
                    dtype: DType::F32,
                    shape: Shape::BatchedMat(Dim::Var(0), Dim::Var(1), Dim::Var(1)),
                    access: crate::uop::Access::Write,
                },
            ],
            scalars: vec![
                crate::uop::ScalarParam {
                    name: "ridge",
                    dtype: DType::F32,
                },
                crate::uop::ScalarParam {
                    name: "tol",
                    dtype: DType::F32,
                },
            ],
            schedule: TileSchedule::default(),
            pattern: Pattern::SmallSpd {
                batch: Dim::Var(0),
                dim: Dim::Var(1),
                steps: Dim::Var(2),
                g_buf: 0,
                q_buf: 1,
                inv_buf: 2,
                ridge_param: 0,
                tol_param: 1,
            },
        };
        let spdg = lower_spec(&spd, &[("batch", 2), ("dim", 8), ("steps", 4)], tgt)
            .unwrap()
            .expect("SmallSpd lowers");
        assert!(spdg.ops.iter().any(|o| matches!(
            o,
            TileOp::StageLoop { carried, roles, .. }
                if carried.len() == 1 && roles[0].1.len() == 3
        )));
        let mk_buf = |name: &'static str, shape: Shape| crate::uop::BufParam {
            name,
            dtype: DType::F32,
            shape,
            access: crate::uop::Access::Read,
        };
        let sk = KernelSpec {
            name: "sink4_t",
            dims: vec!["tokens"],
            bufs: vec![
                mk_buf("b0", Shape::Vec(Dim::Var(0))),
                mk_buf("b1", Shape::Vec(Dim::Var(0))),
                mk_buf("b2", Shape::Vec(Dim::Var(0))),
                mk_buf("b3", Shape::Vec(Dim::Var(0))),
                mk_buf("b4", Shape::Vec(Dim::Var(0))),
            ],
            scalars: Vec::new(),
            schedule: TileSchedule::default(),
            pattern: Pattern::Sink4 {
                tokens: Dim::Var(0),
                steps: 4,
                backward: false,
            },
        };
        let skg = lower_spec(&sk, &[("tokens", 8)], tgt)
            .unwrap()
            .expect("Sink4 lowers");
        assert!(skg.ops.iter().any(|o| matches!(
            o,
            TileOp::StageLoop { roles, .. } if roles[0].1.len() == 2
        )));
        let mhc = KernelSpec {
            name: "mhc_t",
            dims: vec!["tokens", "dim"],
            bufs: vec![
                mk_buf("b0", Shape::Mat(Dim::Var(0), Dim::Var(1))),
                mk_buf("b1", Shape::Mat(Dim::Var(0), Dim::Var(1))),
                mk_buf("b2", Shape::Mat(Dim::Var(0), Dim::Var(1))),
                mk_buf("b3", Shape::Mat(Dim::Var(0), Dim::Var(1))),
                mk_buf("b4", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            ],
            scalars: Vec::new(),
            schedule: TileSchedule::default(),
            pattern: Pattern::MhcUpd {
                tokens: Dim::Var(0),
                dim: Dim::Var(1),
                op: crate::uop::MhcOp::Fwd,
            },
        };
        let mhcg = lower_spec(&mhc, &[("tokens", 8), ("dim", 16)], tgt)
            .unwrap()
            .expect("MhcUpd lowers");
        assert_eq!(mhcg.ops.len(), 2);
        let seg = ops::segment_reduce(crate::uop::ReduceOp::Sum);
        let sg = lower_spec(
            &seg,
            &[
                ("segments", 4),
                ("segments_p1", 5),
                ("lane", 16),
                ("total", 32),
            ],
            tgt,
        )
        .unwrap()
        .expect("SegmentReduce lowers");
        assert!(
            sg.ops
                .iter()
                .any(|o| matches!(o, TileOp::RangeLoop { hi_off: true, .. }))
        );
        let scan = ops::scan_lin();
        let scg = lower_spec(&scan, &[("rows", 4), ("steps", 16), ("lane", 8)], tgt)
            .unwrap()
            .expect("Scan lowers");
        assert!(scg.ops.iter().any(|o| matches!(
            o,
            TileOp::StageLoop { carried, .. } if carried.len() == 1
        )));
        let csr = ops::lbl_accum();
        let cg = lower_spec(
            &csr,
            &[
                ("width", 16),
                ("vocab", 64),
                ("slots", 8),
                ("tokens", 16),
                ("pairs", 8),
            ],
            tgt,
        )
        .unwrap()
        .expect("CsrAccum lowers");
        assert!(cg.ops.iter().any(|o| matches!(
            o,
            TileOp::RangeLoop { hi_off: false, roles, .. }
                if roles[0].1.iter().any(|s| matches!(s, TileOp::Gather { .. }))
        )));
        let tk = KernelSpec {
            name: "topk_t",
            dims: vec!["rows", "cols", "k"],
            bufs: vec![
                crate::uop::BufParam {
                    name: "inp",
                    dtype: DType::F32,
                    shape: Shape::Mat(Dim::Var(0), Dim::Var(1)),
                    access: crate::uop::Access::Read,
                },
                crate::uop::BufParam {
                    name: "val",
                    dtype: DType::F32,
                    shape: Shape::Mat(Dim::Var(0), Dim::Var(2)),
                    access: crate::uop::Access::Write,
                },
                crate::uop::BufParam {
                    name: "idx",
                    dtype: DType::U32,
                    shape: Shape::Mat(Dim::Var(0), Dim::Var(2)),
                    access: crate::uop::Access::Write,
                },
            ],
            scalars: Vec::new(),
            schedule: TileSchedule::default(),
            pattern: Pattern::TopK {
                rows: Dim::Var(0),
                cols: Dim::Var(1),
                k: Dim::Var(2),
                largest: true,
                in_buf: 0,
                val_buf: 1,
                idx_buf: 2,
            },
        };
        let tkg = lower_spec(&tk, &[("rows", 4), ("cols", 16), ("k", 4)], tgt)
            .unwrap()
            .expect("TopK lowers");
        assert!(
            tkg.ops
                .iter()
                .any(|o| matches!(o, TileOp::Select { largest: true, .. }))
        );
    }
}
