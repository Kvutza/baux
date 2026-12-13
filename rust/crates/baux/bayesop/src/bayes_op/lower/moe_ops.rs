//! Pure-functional (`#![no_std]`) Top-K normalized-sigmoid MoE routing and
//! ragged SwiGLU expert kernel specifications (`moe_ops`).

use alloc::vec;

use super::readout::sig_expr;
use baux_ir::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf,
};

fn c(v: f32) -> Expr {
    Expr::c(v)
}

pub(super) fn route_sig() -> KernelSpec {
    let (t, k) = (Dim::Sym("t"), Dim::Sym("k"));
    KernelSpec {
        name: "route_sig",
        dims: vec!["t", "k"],
        bufs: vec![
            buf("vals", DType::F32, Shape::Mat(t, k), Access::Read),
            buf("sum", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: t,
            cols: k,
            op: ReduceOp::Sum,
            map_in: sig_expr(Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

pub(super) fn route_norm() -> KernelSpec {
    let (t, k) = (Dim::Sym("t"), Dim::Sym("k"));
    let s = sig_expr(Expr::mat(0));
    let w = Expr::div(s.clone(), Expr::max(Expr::load(1, Expr::Row), c(1.0e-20)));
    KernelSpec {
        name: "route_norm",
        dims: vec!["t", "k"],
        bufs: vec![
            buf("vals", DType::F32, Shape::Mat(t, k), Access::Read),
            buf("sum", DType::F32, Shape::Vec(t), Access::Read),
            buf("sig", DType::F32, Shape::Mat(t, k), Access::Write),
            buf("wts", DType::F32, Shape::Mat(t, k), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: k,
            stores: vec![(2, s), (3, w)],
        },
    }
}

pub(super) fn route_mw(top_k: u32) -> KernelSpec {
    let (e, cb, t) = (Dim::Sym("e"), Dim::Sym("cb"), Dim::Sym("t"));
    let k_lit = Dim::Lit(top_k.max(1));
    let in_t = Expr::load(2, Expr::Col);
    let valid = Expr::load(3, Expr::Col);
    let mut mask_e = c(0.0);
    let mut wmat_e = c(0.0);
    for j in 0..top_k.max(1) {
        let tk = Expr::fma(
            in_t.clone(),
            Expr::ConstU32(top_k.max(1)),
            Expr::ConstU32(j),
        );
        let tid = Expr::load(0, tk.clone());
        let hit = Expr::sel(
            Expr::sub(c(0.5), Expr::un(UnOp::Abs, Expr::sub(tid, Expr::Row))),
            valid.clone(),
            c(0.0),
        );
        let wj = Expr::mul(hit.clone(), Expr::load(1, tk));
        if j == 0 {
            mask_e = hit;
            wmat_e = wj;
        } else {
            mask_e = Expr::add(mask_e, hit);
            wmat_e = Expr::add(wmat_e, wj);
        }
    }
    KernelSpec {
        name: "route_mw",
        dims: vec!["e", "cb", "t"],
        bufs: vec![
            buf("top_idx", DType::F32, Shape::Mat(t, k_lit), Access::Read),
            buf("wts", DType::F32, Shape::Mat(t, k_lit), Access::Read),
            buf("cb_t", DType::U32, Shape::Vec(cb), Access::Read),
            buf("cb_v", DType::F32, Shape::Vec(cb), Access::Read),
            buf("mask", DType::F32, Shape::Mat(e, cb), Access::Write),
            buf("wmat", DType::F32, Shape::Mat(e, cb), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: e,
            cols: cb,
            stores: vec![(4, mask_e), (5, wmat_e)],
        },
    }
}

pub(super) fn blk_tote() -> KernelSpec {
    let (bb, e, bc) = (Dim::Sym("blk_b"), Dim::Sym("e"), Dim::Sym("blk_c"));
    let last_c = Expr::max(Expr::sub(Expr::dim(bc), c(1.0)), c(0.0));
    let idx = Expr::fma(
        Expr::fma(Expr::Col, Expr::dim(bc), last_c),
        Expr::dim(bb),
        Expr::Row,
    );
    KernelSpec {
        name: "blk_tote",
        dims: vec!["blk_b", "e", "blk_c"],
        bufs: vec![
            buf(
                "lpos",
                DType::F32,
                Shape::BatchedMat(e, bc, bb),
                Access::Read,
            ),
            buf("bcnt", DType::F32, Shape::Mat(bb, e), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: bb,
            cols: e,
            stores: vec![(1, Expr::load(0, idx))],
        },
    }
}

fn bsearch_blk(mut lets: Vec<(u32, Expr)>, bb: Dim, e: Dim) -> Vec<(u32, Expr)> {
    lets.push((3, c(0.0)));
    for k in 0..10u32 {
        let step = (1u32 << (9 - k)) as f32;
        let prev = Expr::Var(3 + k);
        let mid = Expr::add(prev.clone(), c(step - 1.0));
        let in_b = Expr::sub(Expr::sub(Expr::dim(bb), c(0.5)), mid.clone());
        let cmid = Expr::bin(BinOp::Min, mid, Expr::Var(0));
        let v = Expr::load(0, Expr::fma(cmid, Expr::dim(e), Expr::Row));
        let go = Expr::sel(in_b, Expr::add(Expr::sub(Expr::Col, v), c(0.5)), c(-1.0));
        lets.push((4 + k, Expr::sel(go, Expr::add(prev.clone(), c(step)), prev)));
    }
    lets.push((14, Expr::bin(BinOp::Min, Expr::Var(13), Expr::Var(0))));
    lets.push((
        15,
        Expr::sel(
            Expr::sub(Expr::Var(14), c(0.5)),
            Expr::load(
                0,
                Expr::fma(
                    Expr::max(Expr::sub(Expr::Var(14), c(1.0)), c(0.0)),
                    Expr::dim(e),
                    Expr::Row,
                ),
            ),
            c(0.0),
        ),
    ));
    lets
}

fn bsearch_col(mut lets: Vec<(u32, Expr)>, bb: Dim, bc: Dim) -> Vec<(u32, Expr)> {
    lets.push((16, Expr::sub(Expr::Col, Expr::Var(15))));
    lets.push((17, Expr::mul(Expr::Row, Expr::dim(bc))));
    lets.push((18, c(0.0)));
    for k in 0..10u32 {
        let step = (1u32 << (9 - k)) as f32;
        let prev = Expr::Var(18 + k);
        let mid = Expr::add(prev.clone(), c(step - 1.0));
        let in_c = Expr::sub(Expr::sub(Expr::dim(bc), c(0.5)), mid.clone());
        let cmid = Expr::bin(BinOp::Min, mid, Expr::Var(1));
        let idx = Expr::fma(Expr::add(Expr::Var(17), cmid), Expr::dim(bb), Expr::Var(14));
        let v = Expr::load(1, idx);
        let go = Expr::sel(
            in_c,
            Expr::add(Expr::sub(Expr::Var(16), v), c(0.5)),
            c(-1.0),
        );
        lets.push((
            19 + k,
            Expr::sel(go, Expr::add(prev.clone(), c(step)), prev),
        ));
    }
    lets
}

/// Binary-search inversion of the 2-level MoE routing prefix scans (`boff`,
/// `lpos`) directly mapping each `(expert, slot)` in `[e, cap]` to `tok + 1`
/// (or `0` if unfilled) in `20` branchless probes covering `T <= 1,048,576`.
pub(super) fn slot_inv() -> KernelSpec {
    let (e, cap, bb, bc, ecb) = (
        Dim::Sym("e"),
        Dim::Sym("cap"),
        Dim::Sym("blk_b"),
        Dim::Sym("blk_c"),
        Dim::Sym("ecb"),
    );
    let mut lets: Vec<(u32, Expr)> = Vec::with_capacity(30);
    lets.push((0, Expr::max(Expr::sub(Expr::dim(bb), c(1.0)), c(0.0))));
    lets.push((1, Expr::max(Expr::sub(Expr::dim(bc), c(1.0)), c(0.0))));
    lets.push((
        2,
        Expr::load(0, Expr::fma(Expr::Var(0), Expr::dim(e), Expr::Row)),
    ));
    let lets = bsearch_blk(lets, bb, e);
    let lets = bsearch_col(lets, bb, bc);
    let c_idx = Expr::bin(BinOp::Min, Expr::Var(28), Expr::Var(1));
    let tok_p1 = Expr::add(Expr::fma(Expr::Var(14), Expr::dim(bc), c_idx), c(1.0));
    let mut body = Expr::sel(
        Expr::sub(Expr::sub(Expr::Var(2), Expr::Col), c(0.5)),
        tok_p1,
        c(0.0),
    );
    for (id, rhs) in lets.into_iter().rev() {
        body = Expr::let_in(id, rhs, body);
    }
    KernelSpec {
        name: "slot_inv",
        dims: vec!["e", "cap", "blk_b", "blk_c", "ecb"],
        bufs: vec![
            buf("boff", DType::F32, Shape::Mat(bb, e), Access::Read),
            buf("lpos", DType::F32, Shape::Vec(ecb), Access::Read),
            buf("tok_p1", DType::F32, Shape::Mat(e, cap), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: e,
            cols: cap,
            stores: vec![(2, body)],
        },
    }
}

pub(super) fn slot_wt() -> KernelSpec {
    let (e, cap, bb, bc, t, ecb) = (
        Dim::Sym("e"),
        Dim::Sym("cap"),
        Dim::Sym("blk_b"),
        Dim::Sym("blk_c"),
        Dim::Sym("t"),
        Dim::Sym("ecb"),
    );
    let tp1 = Expr::mat(0);
    let ti = Expr::max(Expr::sub(tp1.clone(), c(1.0)), c(0.0));
    let msk = Expr::sel(Expr::sub(tp1, c(0.5)), c(1.0), c(0.0));
    let bv = Expr::load(2, ti.clone());
    let cv = Expr::load(3, ti.clone());
    let w_idx = Expr::fma(Expr::fma(Expr::Row, Expr::dim(bc), cv), Expr::dim(bb), bv);
    let tw = Expr::mul(msk.clone(), Expr::load(1, w_idx));
    KernelSpec {
        name: "slot_wt",
        dims: vec!["e", "cap", "blk_b", "blk_c", "t", "ecb"],
        bufs: vec![
            buf("tok_p1", DType::F32, Shape::Mat(e, cap), Access::Read),
            buf("wmat", DType::F32, Shape::Vec(ecb), Access::Read),
            buf("tok_b", DType::U32, Shape::Vec(t), Access::Read),
            buf("tok_c", DType::U32, Shape::Vec(t), Access::Read),
            buf("t_idx", DType::F32, Shape::Mat(e, cap), Access::Write),
            buf("t_msk", DType::F32, Shape::Mat(e, cap), Access::Write),
            buf("t_w", DType::F32, Shape::Mat(e, cap), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: e,
            cols: cap,
            stores: vec![(4, ti), (5, msk), (6, tw)],
        },
    }
}

pub(super) fn tok_pos() -> KernelSpec {
    let (t, k, bb, bc, e, ecb) = (
        Dim::Sym("t"),
        Dim::Sym("k"),
        Dim::Sym("blk_b"),
        Dim::Sym("blk_c"),
        Dim::Sym("e"),
        Dim::Sym("ecb"),
    );
    let ev = Expr::mat(0);
    let bv = Expr::load(3, Expr::Row);
    let cv = Expr::load(4, Expr::Row);
    let b_prev = Expr::max(Expr::sub(bv.clone(), c(1.0)), c(0.0));
    let prev = Expr::sel(
        Expr::sub(bv.clone(), c(0.5)),
        Expr::load(2, Expr::fma(b_prev, Expr::dim(e), ev.clone())),
        c(0.0),
    );
    let idx_ecb = Expr::fma(Expr::fma(ev, Expr::dim(bc), cv), Expr::dim(bb), bv);
    let pos = Expr::sub(Expr::add(prev, Expr::load(1, idx_ecb)), c(1.0));
    KernelSpec {
        name: "tok_pos",
        dims: vec!["t", "k", "blk_b", "blk_c", "e", "ecb"],
        bufs: vec![
            buf("top_idx", DType::F32, Shape::Mat(t, k), Access::Read),
            buf("lpos", DType::F32, Shape::Vec(ecb), Access::Read),
            buf("boff", DType::F32, Shape::Mat(bb, e), Access::Read),
            buf("tok_b", DType::U32, Shape::Vec(t), Access::Read),
            buf("tok_c", DType::U32, Shape::Vec(t), Access::Read),
            buf("pos", DType::F32, Shape::Mat(t, k), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: k,
            stores: vec![(5, pos)],
        },
    }
}

pub(super) fn tile_gather() -> KernelSpec {
    let (ec, rows, cols) = (Dim::Sym("ec"), Dim::Sym("rows"), Dim::Sym("cols"));
    let src_r = Expr::load(1, Expr::Row);
    let scale = Expr::load(2, Expr::Row);
    let val = Expr::load(0, Expr::fma(src_r, Expr::dim(cols), Expr::Col));
    KernelSpec {
        name: "tile_gather",
        dims: vec!["ec", "rows", "cols"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(rows, cols), Access::Read),
            buf("t_idx", DType::F32, Shape::Vec(ec), Access::Read),
            buf("t_scale", DType::F32, Shape::Vec(ec), Access::Read),
            buf("dst", DType::F32, Shape::Mat(ec, cols), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: ec,
            cols,
            stores: vec![(3, Expr::mul(scale, val))],
        },
    }
}

pub(super) fn moe_gather() -> KernelSpec {
    let (r, d, cap, ec) = (
        Dim::Sym("r"),
        Dim::Sym("d"),
        Dim::Sym("cap"),
        Dim::Sym("ec"),
    );
    let pos = Expr::load(2, Expr::Row);
    let keep = Expr::sel(
        Expr::sub(Expr::sub(Expr::dim(cap), pos.clone()), c(0.5)),
        c(1.0),
        c(0.0),
    );
    let spos = Expr::bin(
        BinOp::Min,
        Expr::max(pos, c(0.0)),
        Expr::max(Expr::sub(Expr::dim(cap), c(1.0)), c(0.0)),
    );
    let slot = Expr::fma(Expr::load(1, Expr::Row), Expr::dim(cap), spos);
    let val = Expr::load(0, Expr::fma(slot, Expr::dim(d), Expr::Col));
    KernelSpec {
        name: "moe_gather",
        dims: vec!["r", "d", "cap", "ec"],
        bufs: vec![
            buf("y_tile", DType::F32, Shape::Mat(ec, d), Access::Read),
            buf("top_idx", DType::F32, Shape::Vec(r), Access::Read),
            buf("slot_pos", DType::F32, Shape::Vec(r), Access::Read),
            buf("wts", DType::F32, Shape::Vec(r), Access::Read),
            buf("out", DType::F32, Shape::Mat(r, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: d,
            stores: vec![(4, Expr::mul(Expr::mul(keep, Expr::load(3, Expr::Row)), val))],
        },
    }
}

pub(super) fn dx_gather() -> KernelSpec {
    let (r, d, cap, ec) = (
        Dim::Sym("r"),
        Dim::Sym("d"),
        Dim::Sym("cap"),
        Dim::Sym("ec"),
    );
    let pos = Expr::load(2, Expr::Row);
    let keep = Expr::sel(
        Expr::sub(Expr::sub(Expr::dim(cap), pos.clone()), c(0.5)),
        c(1.0),
        c(0.0),
    );
    let spos = Expr::bin(
        BinOp::Min,
        Expr::max(pos, c(0.0)),
        Expr::max(Expr::sub(Expr::dim(cap), c(1.0)), c(0.0)),
    );
    let slot = Expr::fma(Expr::load(1, Expr::Row), Expr::dim(cap), spos);
    let val = Expr::load(0, Expr::fma(slot, Expr::dim(d), Expr::Col));
    KernelSpec {
        name: "dx_gather",
        dims: vec!["r", "d", "cap", "ec"],
        bufs: vec![
            buf("dx_tile", DType::F32, Shape::Mat(ec, d), Access::Read),
            buf("top_idx", DType::F32, Shape::Vec(r), Access::Read),
            buf("slot_pos", DType::F32, Shape::Vec(r), Access::Read),
            buf("out", DType::F32, Shape::Mat(r, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: d,
            stores: vec![(3, Expr::mul(keep, val))],
        },
    }
}

pub(super) fn route_dw() -> KernelSpec {
    let (r, d, t, cap, ec) = (
        Dim::Sym("r"),
        Dim::Sym("d"),
        Dim::Sym("t"),
        Dim::Sym("cap"),
        Dim::Sym("ec"),
    );
    let pos = Expr::load(3, Expr::Row);
    let keep = Expr::sel(
        Expr::sub(Expr::sub(Expr::dim(cap), pos.clone()), c(0.5)),
        c(1.0),
        c(0.0),
    );
    let spos = Expr::bin(
        BinOp::Min,
        Expr::max(pos, c(0.0)),
        Expr::max(Expr::sub(Expr::dim(cap), c(1.0)), c(0.0)),
    );
    let slot = Expr::fma(Expr::load(2, Expr::Row), Expr::dim(cap), spos);
    let yv = Expr::load(1, Expr::fma(slot, Expr::dim(d), Expr::Col));
    let dy = Expr::load(
        0,
        Expr::fma(Expr::load(4, Expr::Row), Expr::dim(d), Expr::Col),
    );
    KernelSpec {
        name: "route_dw",
        dims: vec!["r", "d", "t", "cap", "ec"],
        bufs: vec![
            buf("dy", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("y_tile", DType::F32, Shape::Mat(ec, d), Access::Read),
            buf("top_idx", DType::F32, Shape::Vec(r), Access::Read),
            buf("slot_pos", DType::F32, Shape::Vec(r), Access::Read),
            buf("rt_t", DType::U32, Shape::Vec(r), Access::Read),
            buf("dw", DType::F32, Shape::Vec(r), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: r,
            cols: d,
            op: ReduceOp::Sum,
            map_in: Expr::mul(keep, Expr::mul(dy, yv)),
            out_buf: 5,
            post: vec![],
        },
    }
}

pub(super) fn route_wdot() -> KernelSpec {
    let (t, k) = (Dim::Sym("t"), Dim::Sym("k"));
    KernelSpec {
        name: "route_wdot",
        dims: vec!["t", "k"],
        bufs: vec![
            buf("wts", DType::F32, Shape::Mat(t, k), Access::Read),
            buf("dw", DType::F32, Shape::Mat(t, k), Access::Read),
            buf("wdot", DType::F32, Shape::Vec(t), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: t,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![],
        },
    }
}

pub(super) fn route_dtop() -> KernelSpec {
    let (t, k) = (Dim::Sym("t"), Dim::Sym("k"));
    let diff = Expr::sub(Expr::mat(1), Expr::load(3, Expr::Row));
    let dsig = Expr::mul(Expr::mat(0), Expr::sub(c(1.0), Expr::mat(2)));
    KernelSpec {
        name: "route_dtop",
        dims: vec!["t", "k"],
        bufs: vec![
            buf("wts", DType::F32, Shape::Mat(t, k), Access::Read),
            buf("dw", DType::F32, Shape::Mat(t, k), Access::Read),
            buf("sig", DType::F32, Shape::Mat(t, k), Access::Read),
            buf("wdot", DType::F32, Shape::Vec(t), Access::Read),
            buf("dtop", DType::F32, Shape::Mat(t, k), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: k,
            stores: vec![(4, Expr::mul(diff, dsig))],
        },
    }
}

pub(super) fn route_dscr(top_k: u32, out_dt: DType) -> KernelSpec {
    let (t, e) = (Dim::Sym("t"), Dim::Sym("e"));
    let k_lit = Dim::Lit(top_k.max(1));
    let mut acc = c(0.0);
    for j in 0..top_k.max(1) {
        let tk = Expr::fma(Expr::Row, Expr::ConstU32(top_k.max(1)), Expr::ConstU32(j));
        let hit = Expr::sel(
            Expr::sub(
                c(0.5),
                Expr::un(UnOp::Abs, Expr::sub(Expr::load(0, tk.clone()), Expr::Col)),
            ),
            Expr::load(1, tk),
            c(0.0),
        );
        acc = if j == 0 { hit } else { Expr::add(acc, hit) };
    }
    let name = match out_dt {
        DType::Bf16 => "rdscr_bf",
        DType::F16 => "rdscr_h16",
        _ => "route_dscr",
    };
    KernelSpec {
        name,
        dims: vec!["t", "e"],
        bufs: vec![
            buf("top_idx", DType::F32, Shape::Mat(t, k_lit), Access::Read),
            buf("dtop", DType::F32, Shape::Mat(t, k_lit), Access::Read),
            buf("dscr", out_dt, Shape::Mat(t, e), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: e,
            stores: vec![(2, acc)],
        },
    }
}

/// Reorders expert-packed MoE outputs `y_routed: [r, d]` into token-grouped
/// `[t, top_k, d]` (`r = t * top_k`) scaled by routing weights `moe_w[slot]`.
#[must_use]
pub fn moe_pack() -> KernelSpec {
    let (r, d) = (Dim::Sym("r"), Dim::Sym("d"));
    let slot = Expr::load(2, Expr::Row);
    let w = Expr::load(1, slot.clone());
    let val = Expr::load(0, Expr::fma(slot, Expr::dim(d), Expr::Col));
    KernelSpec {
        name: "moe_pack",
        dims: vec!["r", "d"],
        bufs: vec![
            buf("y_routed", DType::F32, Shape::Mat(r, d), Access::Read),
            buf("moe_w", DType::F32, Shape::Vec(r), Access::Read),
            buf("tok_slots", DType::U32, Shape::Vec(r), Access::Read),
            buf("out", DType::F32, Shape::Mat(r, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: d,
            stores: vec![(3, Expr::mul(w, val))],
        },
    }
}

/// Zero-atomic tree reduction summing `[outer = t, reduce = top_k, inner = d]`
/// into `[t, d]` for arbitrary `top_k >= 1`.
#[must_use]
pub fn moe_sum() -> KernelSpec {
    let (outer, reduce, inner) = (Dim::Sym("outer"), Dim::Sym("reduce"), Dim::Sym("inner"));
    KernelSpec {
        name: "moe_sum",
        dims: vec!["outer", "reduce", "inner"],
        bufs: vec![
            buf(
                "x",
                DType::F32,
                Shape::BatchedMat(outer, reduce, inner),
                Access::Read,
            ),
            buf("out", DType::F32, Shape::Mat(outer, inner), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default().with_hint(baux_ir::uop::OpHint::MoeSum),
        pattern: Pattern::AxisReduce {
            outer,
            reduce,
            inner,
            ops: vec![ReduceOp::Sum],
            map_in: vec![Expr::buf(0)],
            out_bufs: vec![1],
        },
    }
}

/// Broadcasts downstream token residuals `dx: [t, d]` to expert-packed slots
/// `dy_routed: [r, d]` scaled by `moe_w[p]`: `out[p, c] = moe_w[p] *
/// dx[moe_tok[p], c]`.
#[must_use]
pub fn moe_bcast() -> KernelSpec {
    let (r, t, d) = (Dim::Sym("r"), Dim::Sym("t"), Dim::Sym("d"));
    let tok = Expr::load(2, Expr::Row);
    let w = Expr::load(1, Expr::Row);
    let val = Expr::load(0, Expr::fma(tok, Expr::dim(d), Expr::Col));
    KernelSpec {
        name: "moe_bcast",
        dims: vec!["r", "t", "d"],
        bufs: vec![
            buf("dx", DType::F32, Shape::Mat(t, d), Access::Read),
            buf("moe_w", DType::F32, Shape::Vec(r), Access::Read),
            buf("moe_tok", DType::U32, Shape::Vec(r), Access::Read),
            buf("out", DType::F32, Shape::Mat(r, d), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: r,
            cols: d,
            stores: vec![(3, Expr::mul(w, val))],
        },
    }
}

/// Packs ragged `[rows, cols]` activations/credits into capacity-aligned expert
/// tiles `[ec, cols]` (`BatchedMat(E, cap, cols)`) for hardware Tensor-Core
/// batched GEMM weight cross-moments (`0` FP atomics).
#[must_use]
pub fn exp_tile() -> KernelSpec {
    let (ec, rows, cols) = (Dim::Sym("ec"), Dim::Sym("rows"), Dim::Sym("cols"));
    let src_r = Expr::load(1, Expr::Row);
    let msk = Expr::load(2, Expr::Row);
    let val = Expr::load(0, Expr::fma(src_r, Expr::dim(cols), Expr::Col));
    KernelSpec {
        name: "exp_tile",
        dims: vec!["ec", "rows", "cols"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(rows, cols), Access::Read),
            buf("t_idx", DType::U32, Shape::Vec(ec), Access::Read),
            buf("t_msk", DType::F32, Shape::Vec(ec), Access::Read),
            buf("dst", DType::F32, Shape::Mat(ec, cols), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: ec,
            cols: cols,
            stores: vec![(3, Expr::mul(msk, val))],
        },
    }
}
