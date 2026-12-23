//! Canonical composable [`TileGraph`] builders (FlashAttention, Map bridge,
//! on-chip Polar Express, and multi-GPU collective GEMM).

use alloc::vec;
use alloc::vec::Vec;

use super::super::layout::{MemorySpace, SharedNode};
use super::super::uop::{DType, Dim, Expr, ReduceOp, UnOp};
use super::graph::{TileGraph, TileOp, TileVal};
use super::target::{GridPolicy, TileRole, TileTarget, WarpRole};

fn flash_stage(
    g: &mut TileGraph,
    dims: [u32; 4],
    dtype: DType,
    target: TileTarget,
    gmem: [TileVal; 3],
) -> [TileVal; 3] {
    let [bm, bn, head_dim, stages] = dims;
    if target.direct_mma() {
        g.shared_tree = SharedNode::Seq(Vec::new());
        return gmem;
    }
    let q_s = g.val("q_smem", vec![bm, head_dim], dtype, MemorySpace::Shared);
    let k_s = g.val("k_smem", vec![bn, head_dim], dtype, MemorySpace::Shared);
    let v_s = g.val("v_smem", vec![bn, head_dim], dtype, MemorySpace::Shared);
    let b = dtype.bytes();
    g.shared_tree = SharedNode::Seq(vec![
        SharedNode::Buffer {
            name: "q_smem",
            bytes: bm * head_dim * b,
            align: 128,
        },
        SharedNode::Buffer {
            name: "k_smem",
            bytes: stages * bn * head_dim * b,
            align: 128,
        },
        SharedNode::Buffer {
            name: "v_smem",
            bytes: stages * bn * head_dim * b,
            align: 128,
        },
        SharedNode::Barrier {
            name: "kv_mbar",
            count: stages * 2 + 2,
        },
    ]);
    [q_s, k_s, v_s]
}

fn flash_body(
    g: &mut TileGraph,
    bm: u32,
    bn: u32,
    head_dim: u32,
    dtype: DType,
    ops: [TileVal; 3],
) -> (Vec<TileOp>, [TileVal; 3]) {
    let [q_op, k_op, v_op] = ops;
    let s_reg = g.val("s_reg", vec![bm, bn], DType::F32, MemorySpace::Reg);
    let m_tile = g.val("m_tile", vec![bm], DType::F32, MemorySpace::Reg);
    let m_new = g.val("m_new", vec![bm], DType::F32, MemorySpace::Reg);
    let m_i = g.val("m_i", vec![bm], DType::F32, MemorySpace::Reg);
    let alpha = g.val("alpha", vec![bm], DType::F32, MemorySpace::Reg);
    let p_f32 = g.val("p_f32", vec![bm, bn], DType::F32, MemorySpace::Reg);
    let l_tile = g.val("l_tile", vec![bm], DType::F32, MemorySpace::Reg);
    let l_i = g.val("l_i", vec![bm], DType::F32, MemorySpace::Reg);
    let p_low = g.val("p_low", vec![bm, bn], dtype, MemorySpace::Reg);
    let o_acc = g.val("o_acc", vec![bm, head_dim], DType::F32, MemorySpace::Reg);
    let o_low = g.val("o_low", vec![bm, head_dim], dtype, MemorySpace::Reg);
    let body = vec![
        TileOp::ProfileRegion {
            name: "qk_mma",
            body: vec![TileOp::Mma {
                dst: s_reg,
                lhs: q_op,
                rhs: k_op,
                acc: None,
                trans_a: false,
                trans_b: true,
                relax_fp: true,
            }],
        },
        TileOp::ProfileRegion {
            name: "online_softmax",
            body: vec![
                TileOp::Map {
                    dst: s_reg,
                    inputs: vec![s_reg],
                    expr: Expr::mul(Expr::buf(0), Expr::param(0)),
                },
                TileOp::Reduce {
                    dst: m_tile,
                    src: s_reg,
                    axis: 1,
                    op: ReduceOp::Max,
                },
                TileOp::Map {
                    dst: m_new,
                    inputs: vec![m_i, m_tile],
                    expr: Expr::max(Expr::buf(0), Expr::buf(1)),
                },
                // `m_i` starts at -1e30 (finite), so `exp(m_old - m_new)` is
                // exactly 0 on the first tile with no `inf - inf` NaN.
                TileOp::Map {
                    dst: alpha,
                    inputs: vec![m_i, m_new],
                    expr: Expr::un(UnOp::Exp, Expr::sub(Expr::buf(0), Expr::buf(1))),
                },
                TileOp::Map {
                    dst: m_i,
                    inputs: vec![m_new],
                    expr: Expr::buf(0),
                },
                TileOp::Map {
                    dst: p_f32,
                    inputs: vec![s_reg, m_i],
                    expr: Expr::un(UnOp::Exp, Expr::sub(Expr::buf(0), Expr::buf(1))),
                },
                TileOp::Reduce {
                    dst: l_tile,
                    src: p_f32,
                    axis: 1,
                    op: ReduceOp::Sum,
                },
                TileOp::Map {
                    dst: l_i,
                    inputs: vec![l_i, alpha, l_tile],
                    expr: Expr::fma(Expr::buf(0), Expr::buf(1), Expr::buf(2)),
                },
                TileOp::Map {
                    dst: o_acc,
                    inputs: vec![o_acc, alpha],
                    expr: Expr::mul(Expr::buf(0), Expr::buf(1)),
                },
                TileOp::Cast {
                    dst: p_low,
                    src: p_f32,
                    to: dtype,
                },
            ],
        },
        TileOp::ProfileRegion {
            name: "pv_mma",
            body: vec![TileOp::Mma {
                dst: o_acc,
                lhs: p_low,
                rhs: v_op,
                acc: Some(o_acc),
                trans_a: false,
                trans_b: false,
                relax_fp: true,
            }],
        },
    ];
    (body, [o_acc, l_i, o_low])
}

/// Construct a composable, register-resident FlashAttention forward
/// [`TileGraph`] (`Q @ K^T -> reduce_rows(max) -> online softmax -> cast -> P @
/// V`).
///
/// Works identically for Apple Metal 4 (direct `device` operands + register
/// `cooperative_tensor` handoff) and NVIDIA Hopper/Blackwell (staged TMA +
/// ping-pong warp-group specialization + `setmaxregister`).
pub fn flash_graph(target: TileTarget, dtype: DType, head_dim: u32) -> TileGraph {
    let (bm, bn, stages) = match target {
        TileTarget::Metal4 { .. } => (32u32, 32u32, 1u32),
        TileTarget::AdaSm89 { .. } => (32u32, 32u32, 2u32),
        TileTarget::HopperSm90 { .. } => (64u32, 64u32, 2u32),
        TileTarget::BlackwellSm100 { .. } => (128u32, 64u32, 2u32),
    };
    let mut g = TileGraph::new(
        "tile_flash_attn",
        GridPolicy::Tiled {
            x: Dim::Sym("seq_q"),
            y: Dim::Sym("heads"),
            z: Dim::Lit(1),
        },
    );
    let q_g = g.val("q_gmem", vec![bm, head_dim], dtype, MemorySpace::Global);
    let k_g = g.val("k_gmem", vec![bn, head_dim], dtype, MemorySpace::Global);
    let v_g = g.val("v_gmem", vec![bn, head_dim], dtype, MemorySpace::Global);
    let o_g = g.val("o_gmem", vec![bm, head_dim], dtype, MemorySpace::Global);
    let ops = flash_stage(
        &mut g,
        [bm, bn, head_dim, stages],
        dtype,
        target,
        [q_g, k_g, v_g],
    );
    let (compute_body, [o_acc, l_i, o_low]) = flash_body(&mut g, bm, bn, head_dim, dtype, ops);

    let roles = if target.direct_mma() {
        vec![(TileRole::Unified, compute_body)]
    } else {
        vec![
            (
                TileRole::Transfer {
                    groups: 1,
                    max_regs: 40,
                },
                vec![
                    TileOp::AsyncCopy {
                        src: k_g,
                        dst: ops[1],
                        barrier: Some("kv_mbar"),
                        collective: false,
                    },
                    TileOp::AsyncCopy {
                        src: v_g,
                        dst: ops[2],
                        barrier: Some("kv_mbar"),
                        collective: false,
                    },
                ],
            ),
            (
                TileRole::Compute {
                    groups: 2,
                    max_regs: 232,
                },
                compute_body,
            ),
        ]
    };

    if !target.direct_mma() {
        g.ops.push(TileOp::AsyncCopy {
            src: q_g,
            dst: ops[0],
            barrier: Some("kv_mbar"),
            collective: false,
        });
    }
    g.ops.push(TileOp::StageLoop {
        label: "kv_loop",
        trip_dim: Dim::Sym("seq_kv"),
        step: bn,
        stages,
        acc_slots: 1,
        ping_pong: !target.direct_mma(),
        carried: Vec::new(),
        roles,
    });
    g.ops.push(TileOp::Map {
        dst: o_acc,
        inputs: vec![o_acc, l_i],
        expr: Expr::div(Expr::buf(0), Expr::buf(1)),
    });
    g.ops.push(TileOp::Cast {
        dst: o_low,
        src: o_acc,
        to: dtype,
    });
    g.ops.push(TileOp::AsyncCopy {
        src: o_low,
        dst: o_g,
        barrier: None,
        collective: false,
    });
    g
}

/// Construct a fused on-chip Newton-Schulz Polar Express [`TileGraph`]
/// (`A = X^T X`, `B = b A + c A^2`, `X = a X + X B`) executing multiple
/// iterations in registers / shared memory without global memory round-trips.
pub fn polar_graph(target: TileTarget, tile: u32, iters: u32, dtype: DType) -> TileGraph {
    let mut g = TileGraph::new(
        "tile_polar_express",
        GridPolicy::Persistent {
            sm_count: match target {
                TileTarget::BlackwellSm100 { .. } => 148,
                TileTarget::HopperSm90 { .. } => 132,
                TileTarget::AdaSm89 { .. } => 58,
                TileTarget::Metal4 { .. } => 10,
            },
            m_dim: Dim::Sym("m"),
            n_dim: Dim::Sym("n"),
            group_m: 2,
            cluster_x: match target {
                TileTarget::BlackwellSm100 {
                    collective: true, ..
                } => 2,
                _ => 1,
            },
        },
    );
    let x_g = g.val("x_gmem", vec![tile, tile], dtype, MemorySpace::Global);
    let x_reg = g.val("x_reg", vec![tile, tile], dtype, MemorySpace::Reg);
    let a_f32 = g.val("a_f32", vec![tile, tile], DType::F32, MemorySpace::Reg);
    let a_low = g.val("a_low", vec![tile, tile], dtype, MemorySpace::Reg);
    let a2_f32 = g.val("a2_f32", vec![tile, tile], DType::F32, MemorySpace::Reg);
    let b_f32 = g.val("b_f32", vec![tile, tile], DType::F32, MemorySpace::Reg);
    let b_low = g.val("b_low", vec![tile, tile], dtype, MemorySpace::Reg);
    let x_next = g.val("x_next", vec![tile, tile], DType::F32, MemorySpace::Reg);

    let b = dtype.bytes();
    g.shared_tree = SharedNode::Union(vec![
        SharedNode::Buffer {
            name: "x_stage",
            bytes: tile * tile * b,
            align: 128,
        },
        SharedNode::Buffer {
            name: "epilogue_stage",
            bytes: tile * tile * b,
            align: 128,
        },
    ]);

    g.ops.push(TileOp::AsyncCopy {
        src: x_g,
        dst: x_reg,
        barrier: None,
        collective: false,
    });
    let iter_body = vec![
        // A = X^T X
        TileOp::Mma {
            dst: a_f32,
            lhs: x_reg,
            rhs: x_reg,
            acc: None,
            trans_a: true,
            trans_b: false,
            relax_fp: true,
        },
        TileOp::Cast {
            dst: a_low,
            src: a_f32,
            to: dtype,
        },
        // A^2 = A @ A
        TileOp::Mma {
            dst: a2_f32,
            lhs: a_low,
            rhs: a_low,
            acc: None,
            trans_a: false,
            trans_b: false,
            relax_fp: true,
        },
        // B = b * A + c * A^2
        TileOp::Map {
            dst: b_f32,
            inputs: vec![a_f32, a2_f32],
            expr: Expr::fma(
                Expr::param(1),
                Expr::buf(0),
                Expr::mul(Expr::param(2), Expr::buf(1)),
            ),
        },
        TileOp::Cast {
            dst: b_low,
            src: b_f32,
            to: dtype,
        },
        // X_next = a * X + X @ B
        TileOp::Mma {
            dst: x_next,
            lhs: x_reg,
            rhs: b_low,
            acc: None,
            trans_a: false,
            trans_b: false,
            relax_fp: true,
        },
        TileOp::Map {
            dst: x_next,
            inputs: vec![x_reg, x_next],
            expr: Expr::fma(Expr::param(0), Expr::buf(0), Expr::buf(1)),
        },
        TileOp::Cast {
            dst: x_reg,
            src: x_next,
            to: dtype,
        },
    ];
    g.ops.push(TileOp::StageLoop {
        label: "polar_iters",
        trip_dim: Dim::Lit(iters),
        step: 1,
        stages: 1,
        acc_slots: 1,
        ping_pong: false,
        carried: Vec::new(),
        roles: vec![(TileRole::Unified, iter_body)],
    });
    g.ops.push(TileOp::AsyncCopy {
        src: x_reg,
        dst: x_g,
        barrier: None,
        collective: false,
    });
    g
}

/// Construct a composable tiled GEMM [`TileGraph`] (`C = A @ B`) shared
/// across CPU, Apple Metal 4, and NVIDIA Ada/Hopper/Blackwell.
pub fn gemm_graph(
    target: TileTarget,
    bm: u32,
    bn: u32,
    bk: u32,
    dtype: DType,
    trans_a: bool,
    trans_b: bool,
) -> TileGraph {
    let mut g = TileGraph::new(
        "tile_gemm",
        GridPolicy::Tiled {
            x: Dim::Sym("m"),
            y: Dim::Sym("n"),
            z: Dim::Lit(1),
        },
    );
    let a_sh = if trans_a { vec![bk, bm] } else { vec![bm, bk] };
    let b_sh = if trans_b { vec![bn, bk] } else { vec![bk, bn] };
    let a_g = g.val("a_gmem", a_sh.clone(), dtype, MemorySpace::Global);
    let b_g = g.val("b_gmem", b_sh.clone(), dtype, MemorySpace::Global);
    let c_g = g.val("c_gmem", vec![bm, bn], DType::F32, MemorySpace::Global);
    let c_acc = g.val("c_acc", vec![bm, bn], DType::F32, MemorySpace::Reg);

    let (lhs, rhs, mut loop_ops) = if target.direct_mma() {
        (a_g, b_g, Vec::new())
    } else {
        let a_s = g.val("a_smem", a_sh, dtype, MemorySpace::Shared);
        let b_s = g.val("b_smem", b_sh, dtype, MemorySpace::Shared);
        let eb = dtype.bytes();
        g.shared_tree = SharedNode::Seq(vec![
            SharedNode::Buffer {
                name: "a_smem",
                bytes: bm * bk * eb,
                align: 128,
            },
            SharedNode::Buffer {
                name: "b_smem",
                bytes: bk * bn * eb,
                align: 128,
            },
        ]);
        let ops = vec![
            TileOp::AsyncCopy {
                src: a_g,
                dst: a_s,
                barrier: Some("k_mbar"),
                collective: false,
            },
            TileOp::AsyncCopy {
                src: b_g,
                dst: b_s,
                barrier: Some("k_mbar"),
                collective: false,
            },
        ];
        (a_s, b_s, ops)
    };
    loop_ops.push(TileOp::Mma {
        dst: c_acc,
        lhs,
        rhs,
        acc: Some(c_acc),
        trans_a,
        trans_b,
        relax_fp: true,
    });
    g.ops.push(TileOp::StageLoop {
        label: "k_loop",
        trip_dim: Dim::Sym("k"),
        step: bk,
        stages: if target.direct_mma() { 1 } else { 2 },
        acc_slots: 1,
        ping_pong: false,
        carried: Vec::new(),
        roles: vec![(TileRole::Unified, loop_ops)],
    });
    g.ops.push(TileOp::AsyncCopy {
        src: c_acc,
        dst: c_g,
        barrier: None,
        collective: false,
    });
    g
}

/// Construct an overlapped multi-GPU collective matrix multiplication
/// [`TileGraph`] using `GridPolicy::Dynamic` (`planar_snake` traversal),
/// `MemorySpace::Remote`, `TileOp::RemoteSend` (`delay_release = 1`), and
/// `SharedNode::Union` lifetime overlay between staging and epilogue.
pub fn collective_graph(
    target: TileTarget,
    dtype: DType,
    bm: u32,
    bn: u32,
    bk: u32,
    stages: u32,
) -> TileGraph {
    let stages = stages.max(2);
    let cluster_x = match target {
        TileTarget::BlackwellSm100 {
            collective: true, ..
        } => 2,
        _ => 1,
    };
    let mut g = TileGraph::new(
        "tile_collective_gemm",
        GridPolicy::Dynamic {
            m_dim: Dim::Sym("m"),
            n_dim: Dim::Sym("n"),
            minor_m: false,
            snake_w: 4,
            cluster_x,
        },
    );
    let a_g = g.val("a_gmem", vec![bm, bk], dtype, MemorySpace::Global);
    let b_g = g.val("b_gmem", vec![bk, bn], dtype, MemorySpace::Global);
    let c_g = g.val("c_gmem", vec![bm, bn], dtype, MemorySpace::Global);
    let peer_r = g.val("a_remote", vec![bm, bk], dtype, MemorySpace::Remote);
    let acc = g.val("c_acc", vec![bm, bn], DType::F32, MemorySpace::Reg);
    let out_low = g.val("c_low", vec![bm, bn], dtype, MemorySpace::Reg);

    let (a_op, b_op) = if target.direct_mma() {
        g.shared_tree = SharedNode::Seq(Vec::new());
        (a_g, b_g)
    } else {
        let a_s = g.val("a_smem", vec![bm, bk], dtype, MemorySpace::Shared);
        let b_s = g.val("b_smem", vec![bk, bn], dtype, MemorySpace::Shared);
        let b = dtype.bytes();
        g.shared_tree = SharedNode::Seq(vec![
            SharedNode::Union(vec![
                SharedNode::Seq(vec![
                    SharedNode::Buffer {
                        name: "a_smem",
                        bytes: stages * bm * bk * b,
                        align: 128,
                    },
                    SharedNode::Buffer {
                        name: "b_smem",
                        bytes: stages * bk * bn * b,
                        align: 128,
                    },
                ]),
                SharedNode::Buffer {
                    name: "epi_smem",
                    bytes: bm * bn * b,
                    align: 128,
                },
            ]),
            SharedNode::Barrier {
                name: "ring_mbar",
                count: stages * 2 + 2,
            },
        ]);
        (a_s, b_s)
    };

    let mma_op = TileOp::Mma {
        dst: acc,
        lhs: a_op,
        rhs: b_op,
        acc: Some(acc),
        trans_a: false,
        trans_b: false,
        relax_fp: true,
    };
    let send_op = TileOp::RemoteSend {
        src: a_op,
        dst: peer_r,
        peer_axis: "tp",
        delay_release: 1,
    };
    let is_bw = matches!(target, TileTarget::BlackwellSm100 { .. });
    let roles = if target.direct_mma() {
        vec![(TileRole::Unified, vec![mma_op, send_op])]
    } else if is_bw {
        vec![(
            TileRole::Compute {
                groups: 2,
                max_regs: 232,
            },
            vec![TileOp::WarpMap(vec![
                (
                    WarpRole::Tma,
                    vec![
                        TileOp::AsyncCopy {
                            src: a_g,
                            dst: a_op,
                            barrier: Some("ring_mbar"),
                            collective: cluster_x > 1,
                        },
                        TileOp::AsyncCopy {
                            src: b_g,
                            dst: b_op,
                            barrier: Some("ring_mbar"),
                            collective: cluster_x > 1,
                        },
                        send_op,
                    ],
                ),
                (WarpRole::Mma, vec![mma_op]),
            ])],
        )]
    } else {
        vec![
            (
                TileRole::Transfer {
                    groups: 1,
                    max_regs: 40,
                },
                vec![
                    TileOp::AsyncCopy {
                        src: a_g,
                        dst: a_op,
                        barrier: Some("ring_mbar"),
                        collective: cluster_x > 1,
                    },
                    TileOp::AsyncCopy {
                        src: b_g,
                        dst: b_op,
                        barrier: Some("ring_mbar"),
                        collective: cluster_x > 1,
                    },
                    send_op,
                ],
            ),
            (
                TileRole::Compute {
                    groups: 2,
                    max_regs: 232,
                },
                vec![mma_op],
            ),
        ]
    };

    g.ops.push(TileOp::StageLoop {
        label: "ring_k",
        trip_dim: Dim::Sym("k"),
        step: bk,
        stages,
        acc_slots: if is_bw { 2 } else { 1 },
        ping_pong: !target.direct_mma(),
        carried: Vec::new(),
        roles,
    });
    g.ops.push(TileOp::Cast {
        dst: out_low,
        src: acc,
        to: dtype,
    });
    g.ops.push(TileOp::AsyncCopy {
        src: out_low,
        dst: c_g,
        barrier: None,
        collective: false,
    });
    g
}
