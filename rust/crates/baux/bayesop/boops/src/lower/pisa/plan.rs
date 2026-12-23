//! Native unified-IR lowering of exact binary-pyramid PISA (`[TQP+26]`).
//!
//! Every stage of the host oracle in [`super::refine`] — native query-block
//! means, the key-summary pyramid, coarse-to-fine grouped-LogSumExp scoring
//! with forced `[0, previous, current]` blocks, stable `TopK` selection,
//! child expansion, and the `rev_off`/`rev_q` reverse index — is expressed
//! with existing `ir::uop` patterns (`AxisReduce`, `Map`, `RowReduce`,
//! `TopK`, `Scan`) so the same [`KernelSpec`]s execute on CPU and Apple
//! Metal 4 and emit CUDA Tile IR. Index-valued buffers are typed `U32`;
//! their values travel through `Expr` as exact f32 integers (< 2^24).
//!
//! Scope: single-chunk native routing (head-major `[heads * t, hd]` queries
//! and keys, full-valid power-of-two leaf pyramid) — the `pisa_native` /
//! `pisa_table` oracle path. The streaming window packing of `pisa_window`
//! remains host-side (see the PISA/DoSA report). Selection parity with the
//! oracle is exact on the `sel` sets and `cnt`; `sel` is emitted in TopK
//! rank order (the oracle sorts ascending) with zero padding beyond `cnt`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::ops::PisaBatch;
use super::refine::PisaCfg;
use crate::lower::emit::{CastCache, LowerCtx, SpecBag, make_view};
use ::executor::target::{State, Target};
use ::plan::plan::{PlanBuilder, Sharding, ValId};
use ::uop::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};
use semantics::arena::BlockLayout;

pub(super) fn cf(v: f32) -> Expr {
    Expr::c(v)
}

pub(super) fn dy(name: &'static str) -> Expr {
    Expr::dim(Dim::Sym(name))
}

/// `(floor(x / d), x % d)` for non-negative integral `x`. The quotient is
/// materialized through the identity buffer (`id[i] = i`): `Load` index
/// evaluation truncates toward zero on every backend, yielding the exact
/// integral quotient without tainting integer index expressions with float
/// constants.
pub(super) fn dm(x: Expr, d: u32, idb: usize) -> (Expr, Expr) {
    let du = Expr::ConstU32(d);
    let q = Expr::load(idb, Expr::div(x.clone(), du.clone()));
    let r = Expr::sub(x, Expr::mul(q.clone(), du));
    (q, r)
}

/// `(floor(x / dim), x % dim)` for a symbolic dimension divisor.
pub(super) fn dmy(x: Expr, name: &'static str, idb: usize) -> (Expr, Expr) {
    let q = Expr::load(idb, Expr::div(x.clone(), dy(name)));
    let r = Expr::sub(x, Expr::mul(q.clone(), dy(name)));
    (q, r)
}

/// 1.0 when integral `a == b`, else 0.0 (branchless via `Select`).
pub(super) fn eqi(a: Expr, b: Expr) -> Expr {
    Expr::sel(
        Expr::sub(cf(0.5), Expr::un(UnOp::Abs, Expr::sub(a, b))),
        cf(1.0),
        cf(0.0),
    )
}

/// 1.0 when integral `a < b`, else 0.0.
pub(super) fn lti(a: Expr, b: Expr) -> Expr {
    Expr::sel(Expr::sub(Expr::sub(b, a), cf(0.5)), cf(1.0), cf(0.0))
}

pub(super) fn spec(
    name: &'static str,
    dims: Vec<&'static str>,
    bufs: Vec<::uop::uop::BufParam>,
    scalars: Vec<::uop::uop::ScalarParam>,
    pattern: Pattern,
) -> KernelSpec {
    KernelSpec {
        name,
        dims,
        bufs,
        scalars,
        schedule: TileSchedule::default(),
        pattern,
    }
}

/// Per-head native query-block token means: `qmean[qb, h, d]` averaged over
/// the `bs` tokens of block `qb` in head-major `q[h * t + pos, d]`.
fn qmean_spec(idb: usize) -> KernelSpec {
    let (oi, j) = dmy(Expr::Row.clone(), "hd", idb);
    let (qb, h) = dmy(oi, "qh", idb);
    let idx = Expr::fma(
        Expr::fma(h, dy("t"), Expr::fma(qb, dy("bs"), Expr::Col)),
        dy("hd"),
        j,
    );
    let val = Expr::mul(Expr::load(0, idx), Expr::Param(0));
    spec(
        "pisa_qmean",
        vec!["outer", "bs", "hd", "ht", "qh", "t", "idn"],
        vec![
            buf(
                "q",
                DType::F32,
                Shape::Mat(Dim::Sym("ht"), Dim::Sym("hd")),
                Access::Read,
            ),
            buf(
                "qmean",
                DType::F32,
                Shape::Mat(Dim::Sym("outer"), Dim::Sym("hd")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![sp("inv_bs")],
        Pattern::AxisReduce {
            outer: Dim::Sym("outer"),
            reduce: Dim::Sym("bs"),
            inner: Dim::Sym("hd"),
            ops: vec![ReduceOp::Sum],
            map_in: vec![val],
            out_bufs: vec![1],
        },
    )
}

/// Leaf key summaries `s0[leaf, kh, d]`: mean of `bs` raw keys per
/// `(leaf, kv_head)` in head-major `k[kh * t + pos, d]`.
fn kmean_spec(idb: usize) -> KernelSpec {
    let (oi, j) = dmy(Expr::Row.clone(), "hd", idb);
    let (leaf, kh) = dmy(oi, "kvh", idb);
    let idx = Expr::fma(
        Expr::fma(kh, dy("t"), Expr::fma(leaf, dy("bs"), Expr::Col)),
        dy("hd"),
        j,
    );
    let val = Expr::mul(Expr::load(0, idx), Expr::Param(0));
    spec(
        "pisa_kmean",
        vec!["outer", "bs", "hd", "kvt", "kvh", "t", "idn"],
        vec![
            buf(
                "k",
                DType::F32,
                Shape::Mat(Dim::Sym("kvt"), Dim::Sym("hd")),
                Access::Read,
            ),
            buf(
                "s0",
                DType::F32,
                Shape::Mat(Dim::Sym("outer"), Dim::Sym("hd")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![sp("inv_bs")],
        Pattern::AxisReduce {
            outer: Dim::Sym("outer"),
            reduce: Dim::Sym("bs"),
            inner: Dim::Sym("hd"),
            ops: vec![ReduceOp::Sum],
            map_in: vec![val],
            out_bufs: vec![1],
        },
    )
}

/// Upper pyramid level: `0.5 * (prev[2n] + prev[2n + 1])` per `(node, kh)`.
fn upmean_spec(idb: usize) -> KernelSpec {
    let (node, kh) = dmy(Expr::Row.clone(), "kvh", idb);
    let two_n = Expr::mul(node, Expr::ConstU32(2));
    let base = Expr::fma(kh, dy("hd"), Expr::Col);
    let left = Expr::load(
        0,
        Expr::fma(two_n.clone(), Expr::mul(dy("kvh"), dy("hd")), base.clone()),
    );
    let right = Expr::load(
        0,
        Expr::fma(
            Expr::add(two_n, Expr::ConstU32(1)),
            Expr::mul(dy("kvh"), dy("hd")),
            base,
        ),
    );
    spec(
        "pisa_upmean",
        vec!["rows", "prows", "hd", "kvh", "idn"],
        vec![
            buf(
                "prev",
                DType::F32,
                Shape::Mat(Dim::Sym("prows"), Dim::Sym("hd")),
                Access::Read,
            ),
            buf(
                "cur",
                DType::F32,
                Shape::Mat(Dim::Sym("rows"), Dim::Sym("hd")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("rows"),
            cols: Dim::Sym("hd"),
            stores: vec![(1, Expr::mul(cf(0.5), Expr::add(left, right)))],
        },
    )
}

/// Initial top-level candidate ids `0..top` broadcast over query blocks.
fn cand0_spec() -> KernelSpec {
    spec(
        "pisa_cand0",
        vec!["qb", "top"],
        vec![buf(
            "cand",
            DType::U32,
            Shape::Mat(Dim::Sym("qb"), Dim::Sym("top")),
            Access::Write,
        )],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("qb"),
            cols: Dim::Sym("top"),
            stores: vec![(0, Expr::Col)],
        },
    )
}

/// Intermediate-level dots: `dot(qmean[row, h], summary[child, kh]) * scale`
/// for `child in {2 * node, 2 * node + 1}` of each candidate.
fn childot_spec(idb: usize) -> KernelSpec {
    let (r1, ch) = dm(Expr::Row.clone(), 2, idb);
    let (r2, h) = dmy(r1, "qh", idb);
    let (row, cand) = dmy(r2, "cc", idb);
    let node = Expr::load(2, Expr::fma(row.clone(), dy("cc"), cand));
    let (kh, _) = dmy(h.clone(), "grp", idb);
    let qidx = Expr::fma(Expr::fma(row, dy("qh"), h), dy("hd"), Expr::Col);
    let sidx = Expr::fma(
        Expr::fma(
            Expr::fma(node.clone(), Expr::ConstU32(2), ch),
            dy("kvh"),
            kh,
        ),
        dy("hd"),
        Expr::Col,
    );
    let val = Expr::mul(
        Expr::mul(Expr::load(0, qidx), Expr::load(1, sidx)),
        Expr::Param(0),
    );
    spec(
        "pisa_childot",
        vec![
            "rows", "hd", "qb", "qh", "kvh", "grp", "cc", "qkh", "srows", "idn",
        ],
        vec![
            buf(
                "qmean",
                DType::F32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("qkh")),
                Access::Read,
            ),
            buf(
                "summ",
                DType::F32,
                Shape::Mat(Dim::Sym("srows"), Dim::Sym("hd")),
                Access::Read,
            ),
            buf(
                "cand",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("cc")),
                Access::Read,
            ),
            buf(
                "dots",
                DType::F32,
                Shape::Vec(Dim::Sym("rows")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![sp("scale")],
        Pattern::RowReduce {
            rows: Dim::Sym("rows"),
            cols: Dim::Sym("hd"),
            op: ReduceOp::Sum,
            map_in: val,
            out_buf: 3,
            post: vec![],
        },
    )
}

/// Leaf-level dots against the `bs` raw keys of each candidate block.
fn leafdot_spec(idb: usize) -> KernelSpec {
    let (r1, off) = dmy(Expr::Row.clone(), "bs", idb);
    let (r2, h) = dmy(r1, "qh", idb);
    let (row, cand) = dmy(r2, "cc", idb);
    let node = Expr::load(2, Expr::fma(row.clone(), dy("cc"), cand));
    let (kh, _) = dmy(h.clone(), "grp", idb);
    let qidx = Expr::fma(Expr::fma(row, dy("qh"), h), dy("hd"), Expr::Col);
    let kidx = Expr::fma(
        Expr::fma(kh, dy("t"), Expr::fma(node, dy("bs"), off)),
        dy("hd"),
        Expr::Col,
    );
    let val = Expr::mul(
        Expr::mul(Expr::load(0, qidx), Expr::load(1, kidx)),
        Expr::Param(0),
    );
    spec(
        "pisa_leafdot",
        vec![
            "rows", "hd", "qb", "qh", "kvh", "grp", "cc", "qkh", "kvt", "bs", "t", "idn",
        ],
        vec![
            buf(
                "qmean",
                DType::F32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("qkh")),
                Access::Read,
            ),
            buf(
                "k",
                DType::F32,
                Shape::Mat(Dim::Sym("kvt"), Dim::Sym("hd")),
                Access::Read,
            ),
            buf(
                "cand",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("cc")),
                Access::Read,
            ),
            buf(
                "dots",
                DType::F32,
                Shape::Vec(Dim::Sym("rows")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![sp("scale")],
        Pattern::RowReduce {
            rows: Dim::Sym("rows"),
            cols: Dim::Sym("hd"),
            op: ReduceOp::Sum,
            map_in: val,
            out_buf: 3,
            post: vec![],
        },
    )
}

/// Per-(row, candidate, head) max logit for stabilized LogSumExp.
fn maxred_spec() -> KernelSpec {
    spec(
        "pisa_maxred",
        vec!["qhc", "fan", "dotsn"],
        vec![
            buf(
                "dots",
                DType::F32,
                Shape::Vec(Dim::Sym("dotsn")),
                Access::Read,
            ),
            buf("mx", DType::F32, Shape::Vec(Dim::Sym("qhc")), Access::Write),
        ],
        vec![],
        Pattern::RowReduce {
            rows: Dim::Sym("qhc"),
            cols: Dim::Sym("fan"),
            op: ReduceOp::Max,
            map_in: Expr::load(0, Expr::fma(Expr::Row, dy("fan"), Expr::Col)),
            out_buf: 1,
            post: vec![],
        },
    )
}

/// Per-(row, candidate, head) LogSumExp: `log(sum(exp(x - max))) + max`.
fn lseexp_spec() -> KernelSpec {
    let e = Expr::un(
        UnOp::Exp,
        Expr::sub(
            Expr::load(0, Expr::fma(Expr::Row.clone(), dy("fan"), Expr::Col)),
            Expr::load(1, Expr::Row.clone()),
        ),
    );
    let post = Expr::add(
        Expr::un(UnOp::Log, Expr::RedVal),
        Expr::load(1, Expr::Row.clone()),
    );
    spec(
        "pisa_lseexp",
        vec!["qhc", "fan", "dotsn"],
        vec![
            buf(
                "dots",
                DType::F32,
                Shape::Vec(Dim::Sym("dotsn")),
                Access::Read,
            ),
            buf("mx", DType::F32, Shape::Vec(Dim::Sym("qhc")), Access::Read),
            buf(
                "sums",
                DType::F32,
                Shape::Vec(Dim::Sym("qhc")),
                Access::Write,
            ),
            buf(
                "lse",
                DType::F32,
                Shape::Vec(Dim::Sym("qhc")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::RowReduce {
            rows: Dim::Sym("qhc"),
            cols: Dim::Sym("fan"),
            op: ReduceOp::Sum,
            map_in: e,
            out_buf: 2,
            post: vec![(3, post)],
        },
    )
}

/// Sum of per-head LogSumExp values into the unmasked candidate score.
fn headsum_spec() -> KernelSpec {
    spec(
        "pisa_headsum",
        vec!["qc", "qh", "qhc"],
        vec![
            buf("lse", DType::F32, Shape::Vec(Dim::Sym("qhc")), Access::Read),
            buf(
                "part",
                DType::F32,
                Shape::Vec(Dim::Sym("qc")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::RowReduce {
            rows: Dim::Sym("qc"),
            cols: Dim::Sym("qh"),
            op: ReduceOp::Sum,
            map_in: Expr::load(0, Expr::fma(Expr::Row, dy("qh"), Expr::Col)),
            out_buf: 1,
            post: vec![],
        },
    )
}

/// Apply forced/causal masking: forced ranges (`0`, previous, current leaf)
/// score `+MAX`, causal ranges (`end < current`) keep the grouped score,
/// everything else scores `-MAX`.
fn mask_spec(idb: usize) -> KernelSpec {
    let node = Expr::load(0, Expr::fma(Expr::Row.clone(), dy("cc"), Expr::Col.clone()));
    let part = Expr::load(1, Expr::fma(Expr::Row.clone(), dy("cc"), Expr::Col.clone()));
    let span = dy("span");
    let prev = Expr::max(Expr::sub(Expr::Row.clone(), cf(1.0)), cf(0.0));
    let qprev = Expr::load(idb, Expr::div(prev, span.clone()));
    let qcur = Expr::load(idb, Expr::div(Expr::Row.clone(), span.clone()));
    let forced = Expr::max(
        Expr::max(eqi(node.clone(), cf(0.0)), eqi(node.clone(), qprev)),
        eqi(node.clone(), qcur),
    );
    let diff = Expr::sub(Expr::Row.clone(), Expr::mul(Expr::add(node, cf(1.0)), span));
    let causal = Expr::sel(Expr::add(diff, cf(0.5)), cf(1.0), cf(0.0));
    let score = Expr::sel(forced, cf(f32::MAX), Expr::sel(causal, part, cf(-f32::MAX)));
    spec(
        "pisa_mask",
        vec!["qb", "cc", "qc", "span", "idn"],
        vec![
            buf(
                "cand",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("cc")),
                Access::Read,
            ),
            buf("part", DType::F32, Shape::Vec(Dim::Sym("qc")), Access::Read),
            buf(
                "score",
                DType::F32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("cc")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("qb"),
            cols: Dim::Sym("cc"),
            stores: vec![(2, score)],
        },
    )
}

/// Stable largest-TopK over candidate scores (lower column wins ties).
fn topk_spec() -> KernelSpec {
    spec(
        "pisa_topk",
        vec!["qb", "cc", "sk", "rows", "cols", "k"],
        vec![
            buf(
                "score",
                DType::F32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("cc")),
                Access::Read,
            ),
            buf(
                "vals",
                DType::F32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Write,
            ),
            buf(
                "idx",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::TopK {
            rows: Dim::Sym("rows"),
            cols: Dim::Sym("cols"),
            k: Dim::Sym("k"),
            largest: true,
            in_buf: 0,
            val_buf: 1,
            idx_buf: 2,
        },
    )
}

/// Expand winning candidate slots through `cand` to children `2 * node`
/// and `2 * node + 1`.
fn expand_spec(idb: usize) -> KernelSpec {
    let (half, child) = dm(Expr::Col.clone(), 2, idb);
    let slot = Expr::load(0, Expr::fma(Expr::Row.clone(), dy("sk"), half));
    let node = Expr::load(1, Expr::fma(Expr::Row.clone(), dy("cc"), slot));
    let val = Expr::fma(node, Expr::ConstU32(2), child);
    spec(
        "pisa_expand",
        vec!["qb", "sk", "ck", "cc", "idn"],
        vec![
            buf(
                "idx",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Read,
            ),
            buf(
                "cand",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("cc")),
                Access::Read,
            ),
            buf(
                "next",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("ck")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("qb"),
            cols: Dim::Sym("ck"),
            stores: vec![(2, val)],
        },
    )
}

/// Final leaf selection: winning ids for finite scores, zero pad otherwise
/// (slots at or beyond `cnt` are never read by sparse attention).
fn selfin_spec() -> KernelSpec {
    let at = Expr::fma(Expr::Row.clone(), dy("sk"), Expr::Col.clone());
    let valid = Expr::sel(
        Expr::add(Expr::load(0, at.clone()), cf(1.0e38)),
        cf(1.0),
        cf(0.0),
    );
    // TopK indices are candidate slots; gather the node id through `cand`.
    let node = Expr::load(3, Expr::fma(Expr::Row.clone(), dy("cc"), Expr::load(1, at)));
    let val = Expr::sel(valid, node, cf(0.0));
    spec(
        "pisa_selfin",
        vec!["qb", "sk", "cc"],
        vec![
            buf(
                "vals",
                DType::F32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Read,
            ),
            buf(
                "idx",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Read,
            ),
            buf(
                "sel",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Write,
            ),
            buf(
                "cand",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("cc")),
                Access::Read,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("qb"),
            cols: Dim::Sym("sk"),
            stores: vec![(2, val)],
        },
    )
}

/// Per-row valid selection count (`vals > -sentinel`).
fn cntfin_spec() -> KernelSpec {
    let valid = Expr::sel(
        Expr::add(
            Expr::load(0, Expr::fma(Expr::Row, dy("sk"), Expr::Col)),
            cf(1.0e38),
        ),
        cf(1.0),
        cf(0.0),
    );
    spec(
        "pisa_cntfin",
        vec!["qb", "sk"],
        vec![
            buf(
                "vals",
                DType::F32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Read,
            ),
            buf("cnt", DType::U32, Shape::Vec(Dim::Sym("qb")), Access::Write),
        ],
        vec![],
        Pattern::RowReduce {
            rows: Dim::Sym("qb"),
            cols: Dim::Sym("sk"),
            op: ReduceOp::Sum,
            map_in: valid,
            out_buf: 1,
            post: vec![],
        },
    )
}

/// Histogram of selected blocks: `counts[kv] = #{valid sel entries == kv}`.
fn revcount_spec(idb: usize) -> KernelSpec {
    let (qb2, slot) = dmy(Expr::Col.clone(), "sk", idb);
    let valid = lti(slot, Expr::load(1, qb2));
    let sel_e = Expr::load(0, Expr::Col.clone());
    let m = Expr::mul(valid, eqi(sel_e, Expr::Row.clone()));
    spec(
        "pisa_revcount",
        vec!["kv", "n", "one", "qb", "sk", "idn"],
        vec![
            buf(
                "sel",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Read,
            ),
            buf("cnt", DType::U32, Shape::Vec(Dim::Sym("qb")), Access::Read),
            buf(
                "counts",
                DType::U32,
                Shape::Vec(Dim::Sym("kv")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![],
        Pattern::AxisReduce {
            outer: Dim::Sym("kv"),
            reduce: Dim::Sym("n"),
            inner: Dim::Sym("one"),
            ops: vec![ReduceOp::Sum],
            map_in: vec![m],
            out_bufs: vec![2],
        },
    )
}

/// Inclusive-prefix inputs: `a = 1`, `b[i] = counts[i - 1]` (`b[0] = 0`) so
/// the following `Scan` emits `rev_off[i] = sum_{<i} counts`.
fn revb_spec() -> KernelSpec {
    let prev = Expr::max(Expr::sub(Expr::Row.clone(), cf(1.0)), cf(0.0));
    let b = Expr::sel(
        Expr::sub(Expr::Row.clone(), cf(0.5)),
        Expr::load(0, prev),
        cf(0.0),
    );
    spec(
        "pisa_revb",
        vec!["kvp1", "one", "kv"],
        vec![
            buf(
                "counts",
                DType::U32,
                Shape::Vec(Dim::Sym("kv")),
                Access::Read,
            ),
            buf(
                "bvec",
                DType::F32,
                Shape::Vec(Dim::Sym("kvp1")),
                Access::Write,
            ),
            buf(
                "avec",
                DType::F32,
                Shape::Vec(Dim::Sym("kvp1")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("kvp1"),
            cols: Dim::Sym("one"),
            stores: vec![(1, b), (2, cf(1.0))],
        },
    )
}

/// Constant-fill map (`1.0` scan multipliers / `0.0` initial states).
pub(super) fn fill_spec(name: &'static str, v: f32) -> KernelSpec {
    spec(
        name,
        vec!["r", "c"],
        vec![buf(
            "out",
            DType::F32,
            Shape::Mat(Dim::Sym("r"), Dim::Sym("c")),
            Access::Write,
        )],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("r"),
            cols: Dim::Sym("c"),
            stores: vec![(0, cf(v))],
        },
    )
}

/// Exclusive prefix sum over `counts` via unit-coefficient `Scan`.
fn revscan_spec() -> KernelSpec {
    spec(
        "pisa_revscan",
        vec!["one", "kvp1"],
        vec![
            buf(
                "a",
                DType::F32,
                Shape::BatchedMat(Dim::Sym("one"), Dim::Sym("kvp1"), Dim::Lit(1)),
                Access::Read,
            ),
            buf(
                "b",
                DType::F32,
                Shape::BatchedMat(Dim::Sym("one"), Dim::Sym("kvp1"), Dim::Lit(1)),
                Access::Read,
            ),
            buf(
                "h0",
                DType::F32,
                Shape::Mat(Dim::Sym("one"), Dim::Lit(1)),
                Access::Read,
            ),
            buf(
                "off",
                DType::U32,
                Shape::BatchedMat(Dim::Sym("one"), Dim::Sym("kvp1"), Dim::Lit(1)),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Scan {
            rows: Dim::Sym("one"),
            steps: Dim::Sym("kvp1"),
            lane: Dim::Lit(1),
            a_buf: 0,
            b_buf: 1,
            h_buf: 2,
            out_buf: 3,
        },
    )
}

/// Per-entry survival flags for the cumulative histogram scan:
/// `b[t, kv] = 1` iff entry `t` is valid and selects block `kv`.
fn survb_spec(idb: usize) -> KernelSpec {
    let (qb2, slot) = dmy(Expr::Row.clone(), "sk", idb);
    let valid = lti(slot, Expr::load(1, qb2));
    let sel_e = Expr::load(0, Expr::Row.clone());
    let m = Expr::mul(valid, eqi(sel_e, Expr::Col.clone()));
    spec(
        "pisa_survb",
        vec!["n", "kv", "qb", "sk", "idn"],
        vec![
            buf(
                "sel",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Read,
            ),
            buf("cnt", DType::U32, Shape::Vec(Dim::Sym("qb")), Access::Read),
            buf(
                "b",
                DType::F32,
                Shape::Mat(Dim::Sym("n"), Dim::Sym("kv")),
                Access::Write,
            ),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("n"),
            cols: Dim::Sym("kv"),
            stores: vec![(2, m)],
        },
    )
}

/// Cumulative per-block histogram `cum[t, kv] = #{t' <= t : sel[t'] == kv}`.
fn survscan_spec() -> KernelSpec {
    spec(
        "pisa_survscan",
        vec!["one", "n", "kv"],
        vec![
            buf(
                "a",
                DType::F32,
                Shape::BatchedMat(Dim::Sym("one"), Dim::Sym("n"), Dim::Sym("kv")),
                Access::Read,
            ),
            buf(
                "b",
                DType::F32,
                Shape::BatchedMat(Dim::Sym("one"), Dim::Sym("n"), Dim::Sym("kv")),
                Access::Read,
            ),
            buf(
                "h0",
                DType::F32,
                Shape::Mat(Dim::Sym("one"), Dim::Sym("kv")),
                Access::Read,
            ),
            buf(
                "cum",
                DType::F32,
                Shape::BatchedMat(Dim::Sym("one"), Dim::Sym("n"), Dim::Sym("kv")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Scan {
            rows: Dim::Sym("one"),
            steps: Dim::Sym("n"),
            lane: Dim::Sym("kv"),
            a_buf: 0,
            b_buf: 1,
            h_buf: 2,
            out_buf: 3,
        },
    )
}

/// Flat reverse position per entry: `rev_off[sel] + cum[t, sel] - 1`
/// (`-1` for invalid entries).
fn rankmap_spec(idb: usize) -> KernelSpec {
    let (qb2, slot) = dmy(Expr::Row.clone(), "sk", idb);
    let valid = lti(slot, Expr::load(1, qb2));
    let sel_e = Expr::load(0, Expr::Row.clone());
    let rank = Expr::sub(
        Expr::add(
            Expr::load(3, sel_e.clone()),
            Expr::load(2, Expr::fma(Expr::Row.clone(), dy("kv"), sel_e)),
        ),
        cf(1.0),
    );
    let val = Expr::sel(valid, rank, cf(-1.0));
    spec(
        "pisa_rankmap",
        vec!["n", "qb", "sk", "kv", "kvp1", "idn"],
        vec![
            buf(
                "sel",
                DType::U32,
                Shape::Mat(Dim::Sym("qb"), Dim::Sym("sk")),
                Access::Read,
            ),
            buf("cnt", DType::U32, Shape::Vec(Dim::Sym("qb")), Access::Read),
            buf(
                "cum",
                DType::F32,
                Shape::Mat(Dim::Sym("n"), Dim::Sym("kv")),
                Access::Read,
            ),
            buf(
                "off",
                DType::U32,
                Shape::Vec(Dim::Sym("kvp1")),
                Access::Read,
            ),
            buf("rank", DType::F32, Shape::Vec(Dim::Sym("n")), Access::Write),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("n"),
            cols: Dim::Lit(1),
            stores: vec![(4, val)],
        },
    )
}

/// Scatter query-block ids into reverse order: `rev_q[rank[t]] = qb[t]`
/// evaluated as a per-position reduction over entries.
fn revq_spec(idb: usize) -> KernelSpec {
    let (qb2, _) = dmy(Expr::Col.clone(), "sk", idb);
    let m = Expr::sel(
        eqi(Expr::load(0, Expr::Col.clone()), Expr::Row.clone()),
        qb2,
        cf(0.0),
    );
    spec(
        "pisa_revq",
        vec!["n", "sk", "idn"],
        vec![
            buf("rank", DType::F32, Shape::Vec(Dim::Sym("n")), Access::Read),
            buf("revq", DType::U32, Shape::Vec(Dim::Sym("n")), Access::Write),
            buf(
                "ident",
                DType::U32,
                Shape::Vec(Dim::Sym("idn")),
                Access::Read,
            ),
        ],
        vec![],
        Pattern::RowReduce {
            rows: Dim::Sym("n"),
            cols: Dim::Sym("n"),
            op: ReduceOp::Sum,
            map_in: m,
            out_buf: 1,
            post: vec![],
        },
    )
}

/// Identity table `id[i] = i` backing exact floored-division loads.
pub(super) fn ident_spec() -> KernelSpec {
    spec(
        "pisa_ident",
        vec!["n"],
        vec![buf(
            "id",
            DType::U32,
            Shape::Vec(Dim::Sym("n")),
            Access::Write,
        )],
        vec![],
        Pattern::Map {
            rows: Dim::Sym("n"),
            cols: Dim::Lit(1),
            stores: vec![(0, Expr::Row)],
        },
    )
}

/// True when [`emit_pisa`] accepts `(cfg, tokens)` — the exact precondition
/// callers use to choose the IR path over the host oracle fallback.
#[must_use]
pub fn pisa_ok(cfg: PisaCfg, tokens: u32) -> bool {
    cfg.block_size > 0
        && cfg.sel_k > 0
        && cfg.q_heads > 0
        && cfg.kv_heads > 0
        && cfg.head_dim > 0
        && cfg.q_heads.is_multiple_of(cfg.kv_heads)
        && tokens > 0
        && tokens.is_multiple_of(cfg.block_size)
        && (tokens / cfg.block_size).is_power_of_two()
}

/// Emits the full IR PISA selection (plus reverse index) into `ctx`,
/// reading head-major `q`/`k` (`[qh * t, hd]` / `[kvh * t, hd]`) and writing
/// `sel`/`cnt`/`rev_off`/`rev_q` in their existing plan slots. Returns an
/// error for configurations the host oracle also rejects.
#[allow(clippy::too_many_arguments)]
pub fn emit_pisa(
    ctx: LowerCtx,
    cfg: PisaCfg,
    tokens: u32,
    q: ValId,
    k: ValId,
    sel: ValId,
    cnt: ValId,
    rev_off: ValId,
    rev_q: ValId,
) -> Result<LowerCtx, String> {
    let (bs, sk, qh, kvh, hd) = (
        cfg.block_size,
        cfg.sel_k,
        cfg.q_heads,
        cfg.kv_heads,
        cfg.head_dim,
    );
    if bs == 0 || sk == 0 || qh == 0 || kvh == 0 || hd == 0 || !qh.is_multiple_of(kvh) {
        return Err(format!("invalid PISA configuration {cfg:?}"));
    }
    if tokens == 0 || !tokens.is_multiple_of(bs) {
        return Err("PISA token count must be a positive multiple of block_size".into());
    }
    let leaves = tokens / bs;
    if !leaves.is_power_of_two() {
        return Err(format!("PISA leaves {leaves} must be a power of two"));
    }
    let qb = leaves;
    let grp = qh / kvh;
    let scale = 1.0 / (hd as f32).sqrt();
    let inv_bs = 1.0 / (bs as f32);
    let mut depth = leaves.trailing_zeros();
    while depth > 0 && (leaves >> depth) < 2 * sk {
        depth -= 1;
    }
    let ht = qh * tokens;
    let kvt = kvh * tokens;
    // Identity table for exact floored division (see `dm`).
    let idn = (qb * (2 * sk).max(leaves) * qh * bs)
        .max(qb * sk)
        .max(leaves * kvh)
        + 2;
    let (ctx, idb) = ctx.scratch_vec(idn, "pident")?;
    let ctx = ctx.run(ident_spec(), vec![("n", idn)], vec![], vec![], vec![idb]);
    // Query-block means.
    let (mut ctx, qmean) = ctx.scratch_mat(qb * qh, hd, "pqmean")?;
    ctx = ctx.run(
        qmean_spec(2),
        vec![
            ("outer", qb * qh),
            ("bs", bs),
            ("hd", hd),
            ("ht", ht),
            ("qh", qh),
            ("t", tokens),
            ("idn", idn),
        ],
        vec![inv_bs],
        vec![q, idb],
        vec![qmean],
    );
    // Key-summary pyramid levels 0..depth (level l feeds scoring at l + 1).
    let mut summ: Vec<ValId> = Vec::new();
    if depth > 0 {
        let (c1, s0) = ctx.scratch_mat(leaves * kvh, hd, "ps0")?;
        ctx = c1.run(
            kmean_spec(2),
            vec![
                ("outer", leaves * kvh),
                ("bs", bs),
                ("hd", hd),
                ("kvt", kvt),
                ("kvh", kvh),
                ("t", tokens),
                ("idn", idn),
            ],
            vec![inv_bs],
            vec![k, idb],
            vec![s0],
        );
        summ.push(s0);
        let mut width = leaves;
        while (summ.len() as u32) < depth {
            let nodes = width / 2;
            let (c1, cur) = ctx.scratch_mat(nodes * kvh, hd, "psup")?;
            let prev = *summ.last().expect("pyramid level");
            ctx = c1.run(
                upmean_spec(2),
                vec![
                    ("rows", nodes * kvh),
                    ("prows", width * kvh),
                    ("hd", hd),
                    ("kvh", kvh),
                    ("idn", idn),
                ],
                vec![],
                vec![prev, idb],
                vec![cur],
            );
            summ.push(cur);
            width = nodes;
        }
    }
    emit_route(
        ctx, cfg, tokens, leaves, qb, grp, scale, depth, qmean, k, sel, cnt, rev_off, rev_q, summ,
        idb, idn,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_route(
    mut ctx: LowerCtx,
    cfg: PisaCfg,
    tokens: u32,
    leaves: u32,
    qb: u32,
    grp: u32,
    scale: f32,
    depth: u32,
    qmean: ValId,
    k: ValId,
    sel: ValId,
    cnt: ValId,
    rev_off: ValId,
    rev_q: ValId,
    summ: Vec<ValId>,
    idb: ValId,
    idn: u32,
) -> Result<LowerCtx, String> {
    let (bs, sk, qh, kvh, hd) = (
        cfg.block_size,
        cfg.sel_k,
        cfg.q_heads,
        cfg.kv_heads,
        cfg.head_dim,
    );
    let mut cand: Option<ValId> = None;
    let mut cand_cols: u32 = 0;
    for step in 0..=depth {
        let level = depth - step;
        let (cand_id, cc) = if level == depth {
            let top = leaves >> depth;
            let (c1, id) = ctx.scratch_mat(qb, top, "pcand")?;
            ctx = c1.run(
                cand0_spec(),
                vec![("qb", qb), ("top", top)],
                vec![],
                vec![],
                vec![id],
            );
            (id, top)
        } else {
            (cand.expect("expanded candidates"), cand_cols)
        };
        let fan = if level == 0 { bs } else { 2 };
        let rows_dot = qb * cc * qh * fan;
        let qhc = qb * cc * qh;
        let qc = qb * cc;
        let lbl = format!("pdot{level}");
        let (c1, dots) = ctx.scratch_vec(rows_dot, &lbl)?;
        ctx = c1;
        if level == 0 {
            ctx = ctx.run(
                leafdot_spec(4),
                vec![
                    ("rows", rows_dot),
                    ("hd", hd),
                    ("qb", qb),
                    ("qh", qh),
                    ("kvh", kvh),
                    ("grp", grp),
                    ("cc", cc),
                    ("qkh", qh * hd),
                    ("kvt", kvh * tokens),
                    ("bs", bs),
                    ("t", tokens),
                    ("idn", idn),
                ],
                vec![scale],
                vec![qmean, k, cand_id, idb],
                vec![dots],
            );
        } else {
            let s = summ[(level - 1) as usize];
            ctx = ctx.run(
                childot_spec(4),
                vec![
                    ("rows", rows_dot),
                    ("hd", hd),
                    ("qb", qb),
                    ("qh", qh),
                    ("kvh", kvh),
                    ("grp", grp),
                    ("cc", cc),
                    ("qkh", qh * hd),
                    ("srows", (leaves >> (level - 1)) * kvh),
                    ("idn", idn),
                ],
                vec![scale],
                vec![qmean, s, cand_id, idb],
                vec![dots],
            );
        }
        let (c1, mx) = ctx.scratch_vec(qhc, "pmx")?;
        ctx = c1.run(
            maxred_spec(),
            vec![("qhc", qhc), ("fan", fan), ("dotsn", rows_dot)],
            vec![],
            vec![dots],
            vec![mx],
        );
        let (c1, sums) = ctx.scratch_vec(qhc, "psum")?;
        let (c2, lse) = c1.scratch_vec(qhc, "plse")?;
        ctx = c2.run(
            lseexp_spec(),
            vec![("qhc", qhc), ("fan", fan), ("dotsn", rows_dot)],
            vec![],
            vec![dots, mx],
            vec![sums, lse],
        );
        let (c1, part) = ctx.scratch_vec(qc, "ppart")?;
        ctx = c1.run(
            headsum_spec(),
            vec![("qc", qc), ("qh", qh), ("qhc", qhc)],
            vec![],
            vec![lse],
            vec![part],
        );
        let (c1, score) = ctx.scratch_mat(qb, cc, "pscore")?;
        ctx = c1.run(
            mask_spec(3),
            vec![
                ("qb", qb),
                ("cc", cc),
                ("qc", qc),
                ("span", 1u32 << level),
                ("idn", idn),
            ],
            vec![],
            vec![cand_id, part, idb],
            vec![score],
        );
        let kk = sk.min(cc);
        let (c1, vals) = ctx.scratch_mat(qb, kk, "pvals")?;
        let (c2, idx) = c1.scratch_mat(qb, kk, "pidx")?;
        ctx = c2.run(
            topk_spec(),
            vec![
                ("qb", qb),
                ("cc", cc),
                ("sk", kk),
                ("rows", qb),
                ("cols", cc),
                ("k", kk),
            ],
            vec![],
            vec![score],
            vec![vals, idx],
        );
        if level == 0 {
            ctx = ctx.run(
                selfin_spec(),
                vec![("qb", qb), ("sk", kk), ("cc", cc)],
                vec![],
                vec![vals, idx, cand_id],
                vec![sel],
            );
            ctx = ctx.run(
                cntfin_spec(),
                vec![("qb", qb), ("sk", kk)],
                vec![],
                vec![vals],
                vec![cnt],
            );
        } else {
            let ck = 2 * kk;
            let (c1, next) = ctx.scratch_mat(qb, ck, "pcandx")?;
            ctx = c1.run(
                expand_spec(3),
                vec![("qb", qb), ("sk", kk), ("ck", ck), ("cc", cc), ("idn", idn)],
                vec![],
                vec![idx, cand_id, idb],
                vec![next],
            );
            cand = Some(next);
            cand_cols = ck;
        }
    }
    // Reverse index: counts -> exclusive prefix -> per-entry ranks -> rev_q.
    let n = qb * sk;
    let kvp1 = leaves + 1;
    let (c1, counts) = ctx.scratch_vec(leaves, "pcounts")?;
    ctx = c1.run(
        revcount_spec(3),
        vec![
            ("kv", leaves),
            ("n", n),
            ("one", 1),
            ("qb", qb),
            ("sk", sk),
            ("idn", idn),
        ],
        vec![],
        vec![sel, cnt, idb],
        vec![counts],
    );
    let (c1, bvec) = ctx.scratch_vec(kvp1, "prevb")?;
    let (c2, avec) = c1.scratch_vec(kvp1, "preva")?;
    ctx = c2.run(
        revb_spec(),
        vec![("kvp1", kvp1), ("one", 1), ("kv", leaves)],
        vec![],
        vec![counts],
        vec![bvec, avec],
    );
    let (c1, h0) = ctx.scratch_mat(1, 1, "ph0")?;
    ctx = c1.run(
        fill_spec("pisa_fillzero", 0.0),
        vec![("r", 1), ("c", 1)],
        vec![],
        vec![],
        vec![h0],
    );
    ctx = ctx.run(
        revscan_spec(),
        vec![("one", 1), ("kvp1", kvp1)],
        vec![],
        vec![avec, bvec, h0],
        vec![rev_off],
    );
    let (c1, b2) = ctx.scratch_mat(n, leaves, "psurvb")?;
    ctx = c1.run(
        survb_spec(3),
        vec![
            ("n", n),
            ("kv", leaves),
            ("qb", qb),
            ("sk", sk),
            ("idn", idn),
        ],
        vec![],
        vec![sel, cnt, idb],
        vec![b2],
    );
    let (c1, a2) = ctx.scratch_mat(n, leaves, "psurva")?;
    ctx = c1.run(
        fill_spec("pisa_fillone", 1.0),
        vec![("r", n), ("c", leaves)],
        vec![],
        vec![],
        vec![a2],
    );
    let (c1, h2) = ctx.scratch_mat(1, leaves, "psurvh")?;
    ctx = c1.run(
        fill_spec("pisa_fillzero", 0.0),
        vec![("r", 1), ("c", leaves)],
        vec![],
        vec![],
        vec![h2],
    );
    let (c1, cum) = ctx.scratch_mat(n, leaves, "pcum")?;
    ctx = c1.run(
        survscan_spec(),
        vec![("one", 1), ("n", n), ("kv", leaves)],
        vec![],
        vec![a2, b2, h2],
        vec![cum],
    );
    let (c1, rank) = ctx.scratch_vec(n, "prank")?;
    ctx = c1.run(
        rankmap_spec(5),
        vec![
            ("n", n),
            ("qb", qb),
            ("sk", sk),
            ("kv", leaves),
            ("kvp1", kvp1),
            ("idn", idn),
        ],
        vec![],
        vec![sel, cnt, cum, rev_off, idb],
        vec![rank],
    );
    ctx = ctx.run(
        revq_spec(2),
        vec![("n", n), ("sk", sk), ("idn", idn)],
        vec![],
        vec![rank, idb],
        vec![rev_q],
    );
    Ok(ctx)
}

/// Runs the IR-lowered PISA selection on any [`Target`] over head-major
/// `[qh * tokens, hd]` queries and `[kvh * tokens, hd]` keys, returning the
/// same [`PisaBatch`] shape as the host oracle (rank-ordered `sel` with
/// `u32::MAX` padding beyond `cnt`).
pub fn pisa_ir<T: Target>(
    target: T,
    cfg: PisaCfg,
    tokens: u32,
    query: &[f32],
    keys: &[f32],
) -> Result<PisaBatch, String>
where
    String: From<T::Err>,
{
    let (bs, sk, qh, kvh, hd) = (
        cfg.block_size,
        cfg.sel_k,
        cfg.q_heads,
        cfg.kv_heads,
        cfg.head_dim,
    );
    if (query.len() as u64) != u64::from(qh) * u64::from(tokens) * u64::from(hd)
        || (keys.len() as u64) != u64::from(kvh) * u64::from(tokens) * u64::from(hd)
    {
        return Err("PISA IR storage does not match cfg * tokens".into());
    }
    let leaves = tokens / bs.max(1);
    let qb = leaves;
    let b = PlanBuilder::new("pisa_ir");
    let v_q = make_view(&[u64::from(qh * tokens), u64::from(hd)], "pi_q")?;
    let v_k = make_view(&[u64::from(kvh * tokens), u64::from(hd)], "pi_k")?;
    let v_sel = make_view(&[u64::from(qb), u64::from(sk)], "pi_sel")?;
    let v_cnt = make_view(&[u64::from(qb)], "pi_cnt")?;
    let v_off = make_view(&[u64::from(leaves) + 1], "pi_off")?;
    let v_rq = make_view(&[u64::from(qb * sk)], "pi_rq")?;
    let (b, q) = b.persistent(BlockLayout::f32(), v_q, Sharding::Replicated);
    let (b, k) = b.persistent(BlockLayout::f32(), v_k, Sharding::Replicated);
    let (b, sel) = b.persistent(BlockLayout::f32(), v_sel, Sharding::Replicated);
    let (b, cnt) = b.persistent(BlockLayout::f32(), v_cnt, Sharding::Replicated);
    let (b, rev_off) = b.persistent(BlockLayout::f32(), v_off, Sharding::Replicated);
    let (b, rev_q) = b.persistent(BlockLayout::f32(), v_rq, Sharding::Replicated);
    let ctx = LowerCtx::new(
        b,
        SpecBag::new(),
        CastCache::new(),
        TileSchedule::default(),
        None,
    );
    let ctx = emit_pisa(ctx, cfg, tokens, q, k, sel, cnt, rev_off, rev_q)?;
    let (b, bag, _) = ctx.into_parts();
    let plan = b.compile()?;
    let mut st = State::new(target, plan, &bag.items, Vec::new()).map_err(String::from)?;
    st.write_f32(q, query).map_err(String::from)?;
    st.write_f32(k, keys).map_err(String::from)?;
    let st = st.run().map_err(String::from)?;
    let mut sel_v = st.read_u32(sel, (qb * sk) as usize).map_err(String::from)?;
    let cnt_v = st.read_u32(cnt, qb as usize).map_err(String::from)?;
    let rev_off_v = st
        .read_u32(rev_off, (leaves + 1) as usize)
        .map_err(String::from)?;
    let rev_q_v = st
        .read_u32(rev_q, (qb * sk) as usize)
        .map_err(String::from)?;
    for (row, &c) in cnt_v.iter().enumerate() {
        let lo = row * sk as usize;
        for slot in lo..lo + sk as usize {
            if (slot - lo) as u32 >= c {
                sel_v[slot] = u32::MAX;
            }
        }
    }
    Ok(PisaBatch {
        block_size: bs,
        sel_k: sk,
        q_blocks: qb,
        sel: sel_v,
        cnt: cnt_v,
        rev_off: rev_off_v,
        rev_q: rev_q_v,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::pisa::refine::pisa_table;
    use ::executor::target::Cpu;

    fn lcg(state: &mut u64, scale: f32) -> f32 {
        *state = state
            .wrapping_mul(6364136223801565427)
            .wrapping_add(1442695040888963407);
        let u = ((*state >> 40) as f32) / 16_777_216.0;
        (u - 0.5) * 2.0 * scale
    }

    /// Head-major -> token-major key layout for the oracle.
    fn token_major(keys_hm: &[f32], kvh: u32, t: u32, hd: u32) -> Vec<f32> {
        let mut out = vec![0.0f32; keys_hm.len()];
        for kh in 0..kvh {
            for pos in 0..t {
                let src = ((kh * t + pos) * hd) as usize;
                let dst = ((pos * kvh + kh) * hd) as usize;
                out[dst..dst + hd as usize].copy_from_slice(&keys_hm[src..src + hd as usize]);
            }
        }
        out
    }

    fn check_case(cfg: PisaCfg, tokens: u32, seed: u64, scale: f32) {
        let (qh, kvh, hd) = (cfg.q_heads, cfg.kv_heads, cfg.head_dim);
        let mut st = seed;
        // Integer-valued inputs keep every dot/sum exact in f32, isolating
        // selection logic from summation-order rounding.
        let query: Vec<f32> = (0..qh * tokens * hd)
            .map(|_| lcg(&mut st, scale).round())
            .collect();
        let keys: Vec<f32> = (0..kvh * tokens * hd)
            .map(|_| lcg(&mut st, scale).round())
            .collect();
        let currents: Vec<u32> = (0..tokens / cfg.block_size).collect();
        let (qmean_rows, _) = (currents.len() * qh as usize * hd as usize, 0usize);
        let mut qmean = vec![0.0f32; qmean_rows];
        for qb in 0..currents.len() {
            for h in 0..qh as usize {
                for off in 0..cfg.block_size as usize {
                    let src =
                        (h * tokens as usize + qb * cfg.block_size as usize + off) * hd as usize;
                    for d in 0..hd as usize {
                        qmean[(qb * qh as usize + h) * hd as usize + d] +=
                            query[src + d] / cfg.block_size as f32;
                    }
                }
            }
        }
        let keys_tm = token_major(&keys, kvh, tokens, hd);
        let expect = pisa_table(cfg, &qmean, &keys_tm, &currents).expect("oracle table");
        let got = pisa_ir::<Cpu>(Cpu, cfg, tokens, &query, &keys).expect("IR PISA");
        assert_eq!(got.q_blocks, expect.q_blocks);
        assert_eq!(got.cnt, expect.cnt, "cnt mismatch");
        for row in 0..expect.q_blocks as usize {
            let lo = row * expect.sel_k as usize;
            let hi = lo + expect.sel_k as usize;
            let mut a: Vec<u32> = got.sel[lo..hi].to_vec();
            let mut b: Vec<u32> = expect.sel[lo..hi].to_vec();
            a.retain(|&v| v != u32::MAX);
            b.retain(|&v| v != u32::MAX);
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "sel set row {row}: got {a:?} oracle {b:?}");
        }
        assert_eq!(got.rev_off, expect.rev_off, "rev_off mismatch");
        assert_eq!(got.rev_q, expect.rev_q, "rev_q mismatch");
    }

    #[test]
    fn test_pisair() {
        check_case(
            PisaCfg {
                block_size: 2,
                sel_k: 2,
                q_heads: 2,
                kv_heads: 1,
                head_dim: 2,
            },
            16,
            0x1111_2222,
            4.0,
        );
        check_case(
            PisaCfg {
                block_size: 2,
                sel_k: 4,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 4,
            },
            32,
            0x3333_4444,
            3.0,
        );
        check_case(
            PisaCfg {
                block_size: 4,
                sel_k: 3,
                q_heads: 8,
                kv_heads: 2,
                head_dim: 8,
            },
            64,
            0x5555_6666,
            2.0,
        );
        // Multi-level pyramids (depth = 2 and depth = 3) exercise candidate
        // gathering inside `expand_spec` and GQA head mapping across levels.
        check_case(
            PisaCfg {
                block_size: 8,
                sel_k: 2,
                q_heads: 2,
                kv_heads: 1,
                head_dim: 16,
            },
            128,
            0x7777_8888,
            2.0,
        );
        check_case(
            PisaCfg {
                block_size: 4,
                sel_k: 2,
                q_heads: 4,
                kv_heads: 2,
                head_dim: 4,
            },
            128,
            0x9999_aaaa,
            3.0,
        );
        // Zero inputs: exact ties, forced blocks only plus lower-id fills.
        let cfg = PisaCfg {
            block_size: 2,
            sel_k: 4,
            q_heads: 2,
            kv_heads: 1,
            head_dim: 2,
        };
        let got =
            pisa_ir::<Cpu>(Cpu, cfg, 32, &vec![0.0; 128], &vec![0.0; 64]).expect("zero IR PISA");
        assert!(got.sel[..4].contains(&0));
        assert!(got.cnt.iter().all(|&c| c >= 1));
    }

    #[test]
    fn test_maskdbg() {
        use ::cpu::cpu::eval_kernel;
        let spec = mask_spec(3);
        let env = [("qb", 2), ("cc", 4), ("qc", 8), ("span", 1), ("idn", 16)];
        let mut bufs = vec![Vec::new(), vec![5.0f32; 8], vec![0.0f32; 8], Vec::new()];
        let u32s = vec![
            vec![0u32, 1, 2, 3, 0, 1, 2, 3],
            Vec::new(),
            Vec::new(),
            (0..16).collect(),
        ];
        eval_kernel(&spec, &env, &[], &mut bufs, &u32s).expect("mask eval");
        assert_eq!(
            bufs[2],
            vec![
                f32::MAX,
                -f32::MAX,
                -f32::MAX,
                -f32::MAX,
                f32::MAX,
                f32::MAX,
                -f32::MAX,
                -f32::MAX
            ]
        );
    }

    #[test]
    fn test_pisaemit() {
        use ::msl::metal;
        use ::tileir::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_aligned};
        let cfg = PisaCfg {
            block_size: 4,
            sel_k: 3,
            q_heads: 8,
            kv_heads: 2,
            head_dim: 8,
        };
        let tokens = 64u32;
        let (qh, kvh, hd, bs, sk) = (
            cfg.q_heads,
            cfg.kv_heads,
            cfg.head_dim,
            cfg.block_size,
            cfg.sel_k,
        );
        let qb = tokens / bs;
        let b = PlanBuilder::new("pisa_emit");
        let v = |dims: &[u64]| make_view(dims, "pe").unwrap();
        let (b, q) = b.persistent(
            BlockLayout::f32(),
            v(&[u64::from(qh * tokens), u64::from(hd)]),
            Sharding::Replicated,
        );
        let (b, k) = b.persistent(
            BlockLayout::f32(),
            v(&[u64::from(kvh * tokens), u64::from(hd)]),
            Sharding::Replicated,
        );
        let (b, sel) = b.persistent(
            BlockLayout::f32(),
            v(&[u64::from(qb), u64::from(sk)]),
            Sharding::Replicated,
        );
        let (b, cnt) = b.persistent(
            BlockLayout::f32(),
            v(&[u64::from(qb)]),
            Sharding::Replicated,
        );
        let (b, ro) = b.persistent(
            BlockLayout::f32(),
            v(&[u64::from(qb + 1)]),
            Sharding::Replicated,
        );
        let (b, rq) = b.persistent(
            BlockLayout::f32(),
            v(&[u64::from(qb * sk)]),
            Sharding::Replicated,
        );
        let ctx = LowerCtx::new(
            b,
            SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let ctx = emit_pisa(ctx, cfg, tokens, q, k, sel, cnt, ro, rq).expect("emit_pisa");
        let (_, bag, _) = ctx.into_parts();
        assert!(!bag.items.is_empty());
        for (spec, sched) in &bag.items {
            let mut s = spec.clone();
            s.schedule = *sched;
            s.validate()
                .unwrap_or_else(|e| panic!("validate {}: {e}", s.name));
            let msl = metal::emit_metal(&s).unwrap_or_else(|e| panic!("MSL {}: {e}", s.name));
            assert!(
                msl.contains(&format!("kernel void {}", s.name)),
                "MSL missing {}",
                s.name
            );
            let bc = emit_aligned(&s, 90, TileIrVersion::V13_3, 16)
                .unwrap_or_else(|e| panic!("TileIR {}: {e}", s.name));
            assert_eq!(&bc[..8], &TILEIR_MAGIC);
            assert!(decode_header(&bc).is_ok(), "TileIR header {}", s.name);
        }
    }
}
