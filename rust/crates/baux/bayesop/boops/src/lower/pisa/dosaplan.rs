//! Native unified-IR lowering of certified lossless DoSA (`[MF26]`,
//! arXiv:2610.13990, `vllm#63381`).
//!
//! The four-stage certified pipeline of the host oracle in
//! [`super::dosa`] runs as `ir::uop` kernels (CPU / Apple Metal 4 / CUDA
//! Tile IR): key/query norms, batched-GEMM head dots, exact seed scores and
//! the `tau` cutoff, positive-head screening with the certified
//! Cauchy-Schwarz residual bound (inflated for f32 rounding), bounded
//! survivor compaction via `Scan`, exact refinement over the survivor pool,
//! and a final stable `TopK`. Capacity overflow or a non-finite bound marks
//! the row for exhaustive exact recovery, mirroring the oracle.
//!
//! Precision decision (documented in the PISA/DoSA report): the IR computes
//! in f32 (the IR has no F64 dtype) where the oracle uses f64. Selection is
//! exact against the f64 oracle on the test fixtures; scores agree to f32
//! rounding. The seed table is static window geometry derived host-side,
//! following the existing `blk_tables` precedent; all data-dependent stages
//! (screening, compaction, refinement, selection) are IR kernels.
//!
//! One simplification vs `vllm#63381`: head dots are computed for all heads
//! in a single batched GEMM (the screening stage then reads only the
//! screened heads' dots); exact *scores* are still only materialized for
//! seed and survivor keys, and `DosaStats` counts oracle-equivalent
//! `scored_full`/`pruned` work.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::dosa::{DosaCfg, DosaOut, DosaStats};
use super::plan::{cf, eqi, fill_spec, ident_spec, lti, spec};
use crate::lower::emit::{CastCache, LowerCtx, SpecBag, make_view};
use ::executor::target::{State, Target};
use ::plan::plan::{PlanBuilder, Sharding, ValId};
use ::uop::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};
use semantics::arena::BlockLayout;

/// Resolved DoSA shapes (budget/capacity already defaulted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DosaDims {
    pub rows: u32,
    pub heads: u32,
    pub dim: u32,
    pub nkeys: u32,
    pub topk: u32,
    pub budget: u32,
    pub capacity: u32,
    pub smax: u32,
}

/// Plan-slot handles consumed/produced by [`emit_dosa`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DosaSlots {
    pub q: ValId,
    pub k: ValId,
    pub w: ValId,
    pub starts: ValId,
    pub ends: ValId,
    pub seeds: ValId,
    pub svalid: ValId,
    pub out_ids: ValId,
    pub out_scores: ValId,
    pub stat_pruned: ValId,
    pub stat_scored: ValId,
    pub stat_fallback: ValId,
    pub stat_skip: ValId,
}

fn gei(a: Expr, b: Expr) -> Expr {
    Expr::sel(Expr::add(Expr::sub(a, b), cf(0.5)), cf(1.0), cf(0.0))
}

fn flat(name: &'static str) -> Dim {
    Dim::Sym(name)
}

/// Static seed geometry per row: stride-spaced keys from `start` plus the
/// most recent `top_k` keys, deduplicated in oracle order, zero-padded to a
/// common `smax` (at least `top_k`). Returns `(ids, valid, smax)` flattened
/// `[rows, smax]`.
#[must_use]
pub fn seed_table(starts: &[u32], ends: &[u32], top_k: u32) -> (Vec<u32>, Vec<u32>, u32) {
    let rows = starts.len();
    let mut per: Vec<Vec<u32>> = Vec::with_capacity(rows);
    let mut smax = top_k.max(1);
    for r in 0..rows {
        let (s, e) = (starts[r], ends[r]);
        let n = e.saturating_sub(s);
        let mut seeds: Vec<u32> = Vec::new();
        if n > 0 {
            let target = n.min((2 * top_k).max(16));
            let stride = n.div_ceil(target.max(1));
            let mut off = 0u32;
            while off < n {
                let j = s + off;
                if !seeds.contains(&j) {
                    seeds.push(j);
                }
                off += stride;
            }
            let recent_from = e.saturating_sub(top_k.min(n));
            for j in recent_from..e {
                if !seeds.contains(&j) {
                    seeds.push(j);
                }
            }
        }
        smax = smax.max(seeds.len() as u32);
        per.push(seeds);
    }
    let mut ids = vec![0u32; rows * smax as usize];
    let mut valid = vec![0u32; rows * smax as usize];
    for (r, seeds) in per.iter().enumerate() {
        for (i, &j) in seeds.iter().enumerate() {
            ids[r * smax as usize + i] = j;
            valid[r * smax as usize + i] = 1;
        }
    }
    (ids, valid, smax)
}

fn knorm_spec() -> KernelSpec {
    spec(
        "dosa_knorm",
        vec!["nk", "d"],
        vec![
            buf(
                "k",
                DType::F32,
                Shape::Mat(flat("nk"), flat("d")),
                Access::Read,
            ),
            buf("sq", DType::F32, Shape::Vec(flat("nk")), Access::Write),
            buf("kn", DType::F32, Shape::Vec(flat("nk")), Access::Write),
        ],
        vec![],
        Pattern::RowReduce {
            rows: flat("nk"),
            cols: flat("d"),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::BufRowCol(0), Expr::BufRowCol(0)),
            out_buf: 1,
            post: vec![(2, Expr::un(UnOp::Sqrt, Expr::RedVal))],
        },
    )
}

fn qnorm_spec() -> KernelSpec {
    spec(
        "dosa_qnorm",
        vec!["rh", "d"],
        vec![
            buf(
                "q",
                DType::F32,
                Shape::Mat(flat("rh"), flat("d")),
                Access::Read,
            ),
            buf("sq", DType::F32, Shape::Vec(flat("rh")), Access::Write),
            buf("qn", DType::F32, Shape::Vec(flat("rh")), Access::Write),
        ],
        vec![],
        Pattern::RowReduce {
            rows: flat("rh"),
            cols: flat("d"),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::BufRowCol(0), Expr::BufRowCol(0)),
            out_buf: 1,
            post: vec![(2, Expr::un(UnOp::Sqrt, Expr::RedVal))],
        },
    )
}

/// Transpose queries to per-head slabs `[h, r, d]` for the batched GEMM.
fn qrep_impl(idb: usize) -> KernelSpec {
    let (h, r) = super::plan::dmy(Expr::Row.clone(), "r", idb);
    let idx = Expr::fma(
        Expr::fma(r, Expr::dim(flat("h")), h),
        Expr::dim(flat("d")),
        Expr::Col,
    );
    spec(
        "dosa_qrep",
        vec!["hr", "d", "r", "h", "rhd", "idn"],
        vec![
            buf("q", DType::F32, Shape::Vec(flat("rhd")), Access::Read),
            buf(
                "qrep",
                DType::F32,
                Shape::Mat(flat("hr"), flat("d")),
                Access::Write,
            ),
            buf("ident", DType::U32, Shape::Vec(flat("idn")), Access::Read),
        ],
        vec![],
        Pattern::Map {
            rows: flat("hr"),
            cols: flat("d"),
            stores: vec![(1, Expr::load(0, idx))],
        },
    )
}

/// Replicate transposed keys per head slab `[h, d, nk]` for the batched GEMM.
fn ktrep_impl(idb: usize) -> KernelSpec {
    let (b, d) = super::plan::dmy(Expr::Row.clone(), "d", idb);
    let _ = b;
    let idx = Expr::fma(Expr::Col.clone(), Expr::dim(flat("d")), d);
    spec(
        "dosa_ktrep",
        vec!["hdn", "nk", "d", "idn"],
        vec![
            buf(
                "k",
                DType::F32,
                Shape::Mat(flat("nk"), flat("d")),
                Access::Read,
            ),
            buf(
                "krep",
                DType::F32,
                Shape::Mat(flat("hdn"), flat("nk")),
                Access::Write,
            ),
            buf("ident", DType::U32, Shape::Vec(flat("idn")), Access::Read),
        ],
        vec![],
        Pattern::Map {
            rows: flat("hdn"),
            cols: flat("nk"),
            stores: vec![(1, Expr::load(0, idx))],
        },
    )
}

fn exact_impl(idb: usize) -> KernelSpec {
    let (r, j) = super::plan::dmy(Expr::Row.clone(), "nk", idb);
    let dot = Expr::load(
        0,
        Expr::fma(
            Expr::fma(Expr::Col.clone(), Expr::dim(flat("r")), r.clone()),
            Expr::dim(flat("nk")),
            j,
        ),
    );
    let wi = Expr::load(1, Expr::fma(r, Expr::dim(flat("h")), Expr::Col.clone()));
    let val = Expr::mul(wi, Expr::max(dot, cf(0.0)));
    spec(
        "dosa_exact",
        vec!["rnk", "h", "nk", "r", "dotsn", "rh", "idn"],
        vec![
            buf("dots", DType::F32, Shape::Vec(flat("dotsn")), Access::Read),
            buf("w", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("exact", DType::F32, Shape::Vec(flat("rnk")), Access::Write),
            buf("ident", DType::U32, Shape::Vec(flat("idn")), Access::Read),
        ],
        vec![],
        Pattern::RowReduce {
            rows: flat("rnk"),
            cols: flat("h"),
            op: ReduceOp::Sum,
            map_in: val,
            out_buf: 2,
            post: vec![],
        },
    )
}

fn seedsc_spec() -> KernelSpec {
    let at = Expr::fma(
        Expr::Row.clone(),
        Expr::dim(flat("smax")),
        Expr::Col.clone(),
    );
    let sid = Expr::load(1, at.clone());
    let gathered = Expr::load(0, Expr::fma(Expr::Row.clone(), Expr::dim(flat("nk")), sid));
    let val = Expr::sel(
        Expr::sub(Expr::load(2, at), cf(0.5)),
        gathered,
        cf(-f32::MAX),
    );
    spec(
        "dosa_seedsc",
        vec!["r", "smax", "rnk", "nk", "rs"],
        vec![
            buf("exact", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("seeds", DType::U32, Shape::Vec(flat("rs")), Access::Read),
            buf("svalid", DType::U32, Shape::Vec(flat("rs")), Access::Read),
            buf(
                "ssc",
                DType::F32,
                Shape::Mat(flat("r"), flat("smax")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("smax"),
            stores: vec![(3, val)],
        },
    )
}

fn seedcnt_spec() -> KernelSpec {
    spec(
        "dosa_seedcnt",
        vec!["r", "smax", "rs"],
        vec![
            buf("svalid", DType::U32, Shape::Vec(flat("rs")), Access::Read),
            buf("cnt", DType::F32, Shape::Vec(flat("r")), Access::Write),
        ],
        vec![],
        Pattern::RowReduce {
            rows: flat("r"),
            cols: flat("smax"),
            op: ReduceOp::Sum,
            map_in: Expr::load(
                0,
                Expr::fma(Expr::Row, Expr::dim(flat("smax")), Expr::Col.clone()),
            ),
            out_buf: 1,
            post: vec![],
        },
    )
}

fn tau_spec(topk: u32) -> KernelSpec {
    let tau_v = Expr::load(
        0,
        Expr::fma(
            Expr::Row.clone(),
            Expr::dim(flat("kk")),
            cf(topk.saturating_sub(1) as f32),
        ),
    );
    let finite = Expr::sel(
        Expr::sub(
            cf(0.5),
            Expr::un(UnOp::Abs, Expr::sub(tau_v.clone(), tau_v.clone())),
        ),
        cf(1.0),
        cf(0.0),
    );
    let need = lti(Expr::load(1, Expr::Row.clone()), Expr::dim(flat("kk")));
    let fb = Expr::max(need, Expr::sub(cf(1.0), finite));
    spec(
        "dosa_tau",
        vec!["r", "rk", "kk", "one"],
        vec![
            buf("svals", DType::F32, Shape::Vec(flat("rk")), Access::Read),
            buf("seedcnt", DType::F32, Shape::Vec(flat("r")), Access::Read),
            buf("tau", DType::F32, Shape::Vec(flat("r")), Access::Write),
            buf("fb", DType::U32, Shape::Vec(flat("r")), Access::Write),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("one"),
            stores: vec![(2, tau_v), (3, fb)],
        },
    )
}

fn impact_spec() -> KernelSpec {
    let at = Expr::fma(Expr::Row.clone(), Expr::dim(flat("h")), Expr::Col.clone());
    let val = Expr::mul(
        Expr::un(UnOp::Abs, Expr::load(0, at.clone())),
        Expr::load(1, at),
    );
    spec(
        "dosa_impact",
        vec!["r", "h", "rh"],
        vec![
            buf("w", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("qn", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf(
                "imp",
                DType::F32,
                Shape::Mat(flat("r"), flat("h")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("h"),
            stores: vec![(2, val)],
        },
    )
}

fn scrhead_spec() -> KernelSpec {
    spec(
        "dosa_scrhead",
        vec!["r", "h", "rb", "rh", "bud", "rows", "cols", "k"],
        vec![
            buf("imp", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("vals", DType::F32, Shape::Vec(flat("rb")), Access::Write),
            buf("idx", DType::U32, Shape::Vec(flat("rb")), Access::Write),
        ],
        vec![],
        Pattern::TopK {
            rows: flat("rows"),
            cols: flat("cols"),
            k: flat("k"),
            largest: true,
            in_buf: 0,
            val_buf: 1,
            idx_buf: 2,
        },
    )
}

fn scrnmask_spec(idb: usize) -> KernelSpec {
    let (r, h) = super::plan::dmy(Expr::Row.clone(), "h", idb);
    let m = eqi(
        Expr::load(0, Expr::fma(r, Expr::dim(flat("bud")), Expr::Col.clone())),
        h,
    );
    spec(
        "dosa_scrnmask",
        vec!["rh", "rb", "one", "h", "idn", "bud"],
        vec![
            buf("sidx", DType::U32, Shape::Vec(flat("rb")), Access::Read),
            buf("out", DType::F32, Shape::Vec(flat("rh")), Access::Write),
            buf("ident", DType::U32, Shape::Vec(flat("idn")), Access::Read),
        ],
        vec![],
        Pattern::AxisReduce {
            outer: flat("rh"),
            reduce: flat("bud"),
            inner: flat("one"),
            ops: vec![ReduceOp::Sum],
            map_in: vec![m],
            out_bufs: vec![1],
        },
    )
}

fn resid_spec() -> KernelSpec {
    let at = Expr::fma(Expr::Row.clone(), Expr::dim(flat("h")), Expr::Col.clone());
    let val = Expr::sel(
        Expr::sub(Expr::load(0, at.clone()), cf(0.5)),
        cf(0.0),
        Expr::mul(
            Expr::max(Expr::load(1, at.clone()), cf(0.0)),
            Expr::load(2, at),
        ),
    );
    spec(
        "dosa_resid",
        vec!["r", "h", "rh"],
        vec![
            buf("scr", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("w", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("qn", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("resid", DType::F32, Shape::Vec(flat("r")), Access::Write),
        ],
        vec![],
        Pattern::RowReduce {
            rows: flat("r"),
            cols: flat("h"),
            op: ReduceOp::Sum,
            map_in: val,
            out_buf: 3,
            post: vec![],
        },
    )
}

fn part_spec(idb: usize) -> KernelSpec {
    let (r, j) = super::plan::dmy(Expr::Row.clone(), "nk", idb);
    let at_rh = Expr::fma(r.clone(), Expr::dim(flat("h")), Expr::Col.clone());
    let dot = Expr::load(
        0,
        Expr::fma(
            Expr::fma(Expr::Col.clone(), Expr::dim(flat("r")), r.clone()),
            Expr::dim(flat("nk")),
            j,
        ),
    );
    let term = Expr::sel(
        Expr::sub(Expr::load(2, at_rh.clone()), cf(0.5)),
        Expr::mul(Expr::load(1, at_rh.clone()), Expr::max(dot, cf(0.0))),
        cf(0.0),
    );
    spec(
        "dosa_part",
        vec!["rnk", "h", "one", "nk", "dotsn", "rh", "idn", "r"],
        vec![
            buf("dots", DType::F32, Shape::Vec(flat("dotsn")), Access::Read),
            buf("w", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("scr", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("part", DType::F32, Shape::Vec(flat("rnk")), Access::Write),
            buf("pabs", DType::F32, Shape::Vec(flat("rnk")), Access::Write),
            buf("ident", DType::U32, Shape::Vec(flat("idn")), Access::Read),
        ],
        vec![],
        Pattern::AxisReduce {
            outer: flat("rnk"),
            reduce: flat("h"),
            inner: flat("one"),
            ops: vec![ReduceOp::Sum, ReduceOp::Sum],
            map_in: vec![term.clone(), Expr::un(UnOp::Abs, term)],
            out_bufs: vec![3, 4],
        },
    )
}

fn seedmask_spec(idb: usize) -> KernelSpec {
    let (r, j) = super::plan::dmy(Expr::Row.clone(), "nk", idb);
    let at = Expr::fma(r, Expr::dim(flat("smax")), Expr::Col.clone());
    let m = Expr::mul(eqi(Expr::load(0, at.clone()), j), Expr::load(1, at));
    spec(
        "dosa_seedmask",
        vec!["rnk", "smax", "one", "nk", "idn", "rs"],
        vec![
            buf("seeds", DType::U32, Shape::Vec(flat("rs")), Access::Read),
            buf("svalid", DType::U32, Shape::Vec(flat("rs")), Access::Read),
            buf("smask", DType::F32, Shape::Vec(flat("rnk")), Access::Write),
            buf("ident", DType::U32, Shape::Vec(flat("idn")), Access::Read),
        ],
        vec![],
        Pattern::AxisReduce {
            outer: flat("rnk"),
            reduce: flat("smax"),
            inner: flat("one"),
            ops: vec![ReduceOp::Sum],
            map_in: vec![m],
            out_bufs: vec![2],
        },
    )
}

fn screen_spec() -> KernelSpec {
    let at = Expr::fma(Expr::Row.clone(), Expr::dim(flat("nk")), Expr::Col.clone());
    let start = Expr::load(7, Expr::Row.clone());
    let end = Expr::load(8, Expr::Row.clone());
    let inwin = Expr::mul(gei(Expr::Col.clone(), start), lti(Expr::Col.clone(), end));
    let sm = Expr::load(4, at.clone());
    let notseed = Expr::sel(Expr::sub(sm, cf(0.5)), cf(0.0), cf(1.0));
    let rk = Expr::mul(
        Expr::load(2, Expr::Row.clone()),
        Expr::load(3, Expr::Col.clone()),
    );
    let ub = Expr::add(Expr::load(0, at.clone()), rk.clone());
    let infl = Expr::add(
        ub,
        Expr::mul(
            Expr::add(Expr::load(1, at.clone()), Expr::un(UnOp::Abs, rk)),
            Expr::Param(0),
        ),
    );
    let survcore = gei(infl, Expr::load(5, Expr::Row.clone()));
    let fb = Expr::load(6, Expr::Row.clone());
    let base = Expr::mul(inwin.clone(), notseed);
    let survive = Expr::mul(base.clone(), Expr::max(survcore.clone(), fb));
    let pruned = Expr::mul(base.clone(), Expr::sub(cf(1.0), survcore));
    spec(
        "dosa_screen",
        vec!["r", "nk", "rnk"],
        vec![
            buf("part", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("pabs", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("resid", DType::F32, Shape::Vec(flat("r")), Access::Read),
            buf("kn", DType::F32, Shape::Vec(flat("nk")), Access::Read),
            buf("smask", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("tau", DType::F32, Shape::Vec(flat("r")), Access::Read),
            buf("fb1", DType::U32, Shape::Vec(flat("r")), Access::Read),
            buf("starts", DType::U32, Shape::Vec(flat("r")), Access::Read),
            buf("ends", DType::U32, Shape::Vec(flat("r")), Access::Read),
            buf(
                "survive",
                DType::F32,
                Shape::Mat(flat("r"), flat("nk")),
                Access::Write,
            ),
            buf(
                "pruned",
                DType::F32,
                Shape::Mat(flat("r"), flat("nk")),
                Access::Write,
            ),
            buf(
                "considered",
                DType::F32,
                Shape::Mat(flat("r"), flat("nk")),
                Access::Write,
            ),
        ],
        vec![sp("gamma")],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("nk"),
            stores: vec![(9, survive), (10, pruned), (11, base)],
        },
    )
}

fn sumred_spec(name: &'static str, dt: DType) -> KernelSpec {
    spec(
        name,
        vec!["one", "n"],
        vec![
            buf("inp", dt, Shape::Vec(flat("n")), Access::Read),
            buf("out", DType::F32, Shape::Vec(flat("one")), Access::Write),
        ],
        vec![],
        Pattern::RowReduce {
            rows: flat("one"),
            cols: flat("n"),
            op: ReduceOp::Sum,
            map_in: Expr::load(0, Expr::Col),
            out_buf: 1,
            post: vec![],
        },
    )
}

fn survcnt_spec() -> KernelSpec {
    spec(
        "dosa_survcnt",
        vec!["r", "nk", "rnk"],
        vec![
            buf("surv", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("cnt", DType::F32, Shape::Vec(flat("r")), Access::Write),
        ],
        vec![],
        Pattern::RowReduce {
            rows: flat("r"),
            cols: flat("nk"),
            op: ReduceOp::Sum,
            map_in: Expr::load(
                0,
                Expr::fma(Expr::Row, Expr::dim(flat("nk")), Expr::Col.clone()),
            ),
            out_buf: 1,
            post: vec![],
        },
    )
}

fn capfb_spec() -> KernelSpec {
    let over = lti(Expr::Param(0), Expr::load(0, Expr::Row.clone()));
    let val = Expr::max(over, Expr::load(1, Expr::Row.clone()));
    spec(
        "dosa_capfb",
        vec!["r"],
        vec![
            buf("cnt", DType::F32, Shape::Vec(flat("r")), Access::Read),
            buf("fb1", DType::U32, Shape::Vec(flat("r")), Access::Read),
            buf("fb", DType::U32, Shape::Vec(flat("r")), Access::Write),
        ],
        vec![sp("cap")],
        Pattern::Map {
            rows: flat("r"),
            cols: Dim::Lit(1),
            stores: vec![(2, val)],
        },
    )
}

fn surv2_spec() -> KernelSpec {
    let at = Expr::fma(Expr::Row.clone(), Expr::dim(flat("nk")), Expr::Col.clone());
    let start = Expr::load(2, Expr::Row.clone());
    let end = Expr::load(3, Expr::Row.clone());
    let inwin = Expr::mul(gei(Expr::Col.clone(), start), lti(Expr::Col.clone(), end));
    let notseed = Expr::sel(
        Expr::sub(Expr::load(1, at.clone()), cf(0.5)),
        cf(0.0),
        cf(1.0),
    );
    let dense = Expr::mul(inwin, notseed);
    let val = Expr::sel(
        Expr::sub(Expr::load(4, Expr::Row.clone()), cf(0.5)),
        dense,
        Expr::load(0, at),
    );
    spec(
        "dosa_surv2",
        vec!["r", "nk", "rnk"],
        vec![
            buf("surv", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("smask", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("starts", DType::U32, Shape::Vec(flat("r")), Access::Read),
            buf("ends", DType::U32, Shape::Vec(flat("r")), Access::Read),
            buf("fb", DType::U32, Shape::Vec(flat("r")), Access::Read),
            buf(
                "surv2",
                DType::F32,
                Shape::Mat(flat("r"), flat("nk")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("nk"),
            stores: vec![(5, val)],
        },
    )
}

fn cumscan_spec() -> KernelSpec {
    spec(
        "dosa_cumscan",
        vec!["r", "nk"],
        vec![
            buf(
                "a",
                DType::F32,
                Shape::BatchedMat(flat("r"), flat("nk"), Dim::Lit(1)),
                Access::Read,
            ),
            buf(
                "b",
                DType::F32,
                Shape::BatchedMat(flat("r"), flat("nk"), Dim::Lit(1)),
                Access::Read,
            ),
            buf(
                "h0",
                DType::F32,
                Shape::Mat(flat("r"), Dim::Lit(1)),
                Access::Read,
            ),
            buf(
                "cum",
                DType::F32,
                Shape::BatchedMat(flat("r"), flat("nk"), Dim::Lit(1)),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Scan {
            rows: flat("r"),
            steps: flat("nk"),
            lane: Dim::Lit(1),
            a_buf: 0,
            b_buf: 1,
            h_buf: 2,
            out_buf: 3,
        },
    )
}

fn compact_impl(idb: usize) -> KernelSpec {
    let (r, slot) = super::plan::dmy(Expr::Row.clone(), "nk", idb);
    let at = Expr::fma(r.clone(), Expr::dim(flat("nk")), Expr::Col.clone());
    let ind = Expr::mul(
        eqi(Expr::sub(Expr::load(0, at.clone()), cf(1.0)), slot.clone()),
        Expr::sel(Expr::sub(Expr::load(1, at), cf(0.5)), cf(1.0), cf(0.0)),
    );
    let _ = r;
    spec(
        "dosa_compact",
        vec!["rnk", "nk", "idn"],
        vec![
            buf("cum", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("surv2", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("ident", DType::U32, Shape::Vec(flat("idn")), Access::Read),
            buf(
                "compact",
                DType::U32,
                Shape::Vec(flat("rnk")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::RowReduce {
            rows: flat("rnk"),
            cols: flat("nk"),
            op: ReduceOp::Sum,
            map_in: Expr::mul(ind, Expr::Col.clone()),
            out_buf: 3,
            post: vec![],
        },
    )
}

fn compvalid_spec() -> KernelSpec {
    let val = lti(Expr::Col.clone(), Expr::load(0, Expr::Row.clone()));
    spec(
        "dosa_compvalid",
        vec!["r", "nk", "rnk"],
        vec![
            buf("cnt2", DType::F32, Shape::Vec(flat("r")), Access::Read),
            buf(
                "cvalid",
                DType::U32,
                Shape::Mat(flat("r"), flat("nk")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("nk"),
            stores: vec![(1, val)],
        },
    )
}

fn seedpool_spec() -> KernelSpec {
    let at = Expr::fma(
        Expr::Row.clone(),
        Expr::dim(flat("smax")),
        Expr::Col.clone(),
    );
    let sid = Expr::load(1, at.clone());
    let valid = Expr::sub(Expr::load(2, at.clone()), cf(0.5));
    let score = Expr::sel(
        valid.clone(),
        Expr::load(
            0,
            Expr::fma(Expr::Row.clone(), Expr::dim(flat("nk")), sid.clone()),
        ),
        cf(-f32::MAX),
    );
    let id = Expr::sel(valid, sid, cf(0.0));
    spec(
        "dosa_seedpool",
        vec!["r", "smax", "rnk", "rs", "nk"],
        vec![
            buf("exact", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("seeds", DType::U32, Shape::Vec(flat("rs")), Access::Read),
            buf("svalid", DType::U32, Shape::Vec(flat("rs")), Access::Read),
            buf(
                "pid",
                DType::U32,
                Shape::Mat(flat("r"), flat("smax")),
                Access::Write,
            ),
            buf(
                "psc",
                DType::F32,
                Shape::Mat(flat("r"), flat("smax")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("smax"),
            stores: vec![(3, id), (4, score)],
        },
    )
}

fn survpool_spec() -> KernelSpec {
    let at = Expr::fma(Expr::Row.clone(), Expr::dim(flat("nk")), Expr::Col.clone());
    let cid = Expr::load(1, at.clone());
    let valid = Expr::sub(Expr::load(2, at.clone()), cf(0.5));
    let score = Expr::sel(
        valid,
        Expr::load(
            0,
            Expr::fma(Expr::Row.clone(), Expr::dim(flat("nk")), cid.clone()),
        ),
        cf(-f32::MAX),
    );
    spec(
        "dosa_survpool",
        vec!["r", "nk", "rnk"],
        vec![
            buf("exact", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("compact", DType::U32, Shape::Vec(flat("rnk")), Access::Read),
            buf("cvalid", DType::U32, Shape::Vec(flat("rnk")), Access::Read),
            buf(
                "pid",
                DType::U32,
                Shape::Mat(flat("r"), flat("nk")),
                Access::Write,
            ),
            buf(
                "psc",
                DType::F32,
                Shape::Mat(flat("r"), flat("nk")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("nk"),
            stores: vec![(3, cid), (4, score)],
        },
    )
}

fn pool_impl(_idb: usize) -> KernelSpec {
    // Pool layout is `[seeds (smax) | survivors (nk)]`: the survivor slot is
    // `Col - smax`, not `Col % smax`.
    let which = gei(Expr::Col.clone(), Expr::dim(flat("smax")));
    let slot = Expr::sub(
        Expr::Col.clone(),
        Expr::mul(which.clone(), Expr::dim(flat("smax"))),
    );
    let second = Expr::sub(which, cf(0.5));
    let sc = Expr::sel(
        second.clone(),
        Expr::load(
            2,
            Expr::fma(Expr::Row.clone(), Expr::dim(flat("nk")), slot.clone()),
        ),
        Expr::load(
            0,
            Expr::fma(Expr::Row.clone(), Expr::dim(flat("smax")), slot.clone()),
        ),
    );
    let id = Expr::sel(
        second,
        Expr::load(
            3,
            Expr::fma(Expr::Row.clone(), Expr::dim(flat("nk")), slot.clone()),
        ),
        Expr::load(
            1,
            Expr::fma(Expr::Row.clone(), Expr::dim(flat("smax")), slot),
        ),
    );
    spec(
        "dosa_pool",
        vec!["r", "p", "smax", "nk", "idn", "rs", "rnk", "rp"],
        vec![
            buf("ssc", DType::F32, Shape::Vec(flat("rs")), Access::Read),
            buf("sid", DType::U32, Shape::Vec(flat("rs")), Access::Read),
            buf("vsc", DType::F32, Shape::Vec(flat("rnk")), Access::Read),
            buf("vid", DType::U32, Shape::Vec(flat("rnk")), Access::Read),
            buf("ident", DType::U32, Shape::Vec(flat("idn")), Access::Read),
            buf(
                "psc",
                DType::F32,
                Shape::Mat(flat("r"), flat("p")),
                Access::Write,
            ),
            buf(
                "pid",
                DType::U32,
                Shape::Mat(flat("r"), flat("p")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("p"),
            stores: vec![(5, sc), (6, id)],
        },
    )
}

fn finaltk_spec() -> KernelSpec {
    spec(
        "dosa_finaltk",
        vec!["r", "p", "rk", "kk", "rp", "rows", "cols", "k"],
        vec![
            buf("psc", DType::F32, Shape::Vec(flat("rp")), Access::Read),
            buf("vals", DType::F32, Shape::Vec(flat("rk")), Access::Write),
            buf("pidx", DType::U32, Shape::Vec(flat("rk")), Access::Write),
        ],
        vec![],
        Pattern::TopK {
            rows: flat("rows"),
            cols: flat("cols"),
            k: flat("k"),
            largest: true,
            in_buf: 0,
            val_buf: 1,
            idx_buf: 2,
        },
    )
}

fn outmap_spec() -> KernelSpec {
    let at = Expr::fma(Expr::Row.clone(), Expr::dim(flat("kk")), Expr::Col.clone());
    let pos = Expr::load(0, at.clone());
    let v = Expr::load(2, at);
    let valid = Expr::sel(Expr::add(v.clone(), cf(1.0e38)), cf(1.0), cf(0.0));
    let id = Expr::sel(
        valid,
        Expr::load(1, Expr::fma(Expr::Row.clone(), Expr::dim(flat("p")), pos)),
        cf(0.0),
    );
    spec(
        "dosa_outmap",
        vec!["r", "kk", "rk", "rp", "p"],
        vec![
            buf("pidx", DType::U32, Shape::Vec(flat("rk")), Access::Read),
            buf("pid", DType::U32, Shape::Vec(flat("rp")), Access::Read),
            buf("vals", DType::F32, Shape::Vec(flat("rk")), Access::Read),
            buf(
                "oid",
                DType::U32,
                Shape::Mat(flat("r"), flat("kk")),
                Access::Write,
            ),
            buf(
                "osc",
                DType::F32,
                Shape::Mat(flat("r"), flat("kk")),
                Access::Write,
            ),
        ],
        vec![],
        Pattern::Map {
            rows: flat("r"),
            cols: flat("kk"),
            stores: vec![(3, id), (4, v)],
        },
    )
}

fn addone_spec() -> KernelSpec {
    spec(
        "dosa_addone",
        vec!["one"],
        vec![
            buf("a", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Read),
            buf("b", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Read),
            buf("out", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Write),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Lit(1),
            stores: vec![(2, Expr::add(Expr::load(0, cf(0.0)), Expr::load(1, cf(0.0))))],
        },
    )
}

fn copyone_spec() -> KernelSpec {
    spec(
        "dosa_copyone",
        vec!["one"],
        vec![
            buf("a", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Read),
            buf("out", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Write),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Lit(1),
            stores: vec![(1, Expr::load(0, cf(0.0)))],
        },
    )
}

fn skiprate_spec() -> KernelSpec {
    let cons = Expr::load(1, cf(0.0));
    let val = Expr::sel(
        Expr::sub(cons.clone(), cf(0.5)),
        Expr::div(Expr::load(0, cf(0.0)), cons),
        cf(0.0),
    );
    spec(
        "dosa_skiprate",
        vec!["one"],
        vec![
            buf("pruned", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Read),
            buf(
                "considered",
                DType::F32,
                Shape::Vec(Dim::Lit(1)),
                Access::Read,
            ),
            buf("rate", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Write),
        ],
        vec![],
        Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Lit(1),
            stores: vec![(2, val)],
        },
    )
}

/// Emits the full IR DoSA pipeline into `ctx` over the given slots.
pub fn emit_dosa(ctx: LowerCtx, d: DosaDims, sl: DosaSlots) -> Result<LowerCtx, String> {
    let (r, h, dim, nk, kk, budget, cap, smax) = (
        d.rows, d.heads, d.dim, d.nkeys, d.topk, d.budget, d.capacity, d.smax,
    );
    if r == 0 || h == 0 || dim == 0 || kk == 0 || budget == 0 || cap == 0 || smax < kk {
        return Err("invalid DoSA IR dimensions".into());
    }
    let (rh, rnk, rs, rk, rb, rp, p) = (
        r * h,
        r * nk,
        r * smax,
        r * kk,
        r * budget,
        r * (nk + smax),
        nk + smax,
    );
    let idn = rnk + rs + nk + p + 16;
    let gamma = 64.0 * ((dim * h + dim + h) as f32) * f32::EPSILON;
    let mut ctx = ctx;
    // Identity table for exact floored division.
    let (c1, idb) = ctx.scratch_vec(idn, "dident")?;
    ctx = c1.run(ident_spec(), vec![("n", idn)], vec![], vec![], vec![idb]);
    // Norms.
    let (c1, kn) = ctx.scratch_vec(nk, "dkn")?;
    let (c2, ksq) = c1.scratch_vec(nk, "dksq")?;
    ctx = c2.run(
        knorm_spec(),
        vec![("nk", nk), ("d", dim)],
        vec![],
        vec![sl.k],
        vec![ksq, kn],
    );
    let (c1, qn) = ctx.scratch_vec(rh, "dqn")?;
    let (c2, qsq) = c1.scratch_vec(rh, "dqsq")?;
    ctx = c2.run(
        qnorm_spec(),
        vec![("rh", rh), ("d", dim)],
        vec![],
        vec![sl.q],
        vec![qsq, qn],
    );
    // Head dots: transpose Q per head, replicate K^T per head, batched GEMM.
    let (c1, qrep) = ctx.scratch_mat(h * r, dim, "dqrep")?;
    ctx = c1.run(
        qrep_impl(2),
        vec![
            ("hr", h * r),
            ("d", dim),
            ("r", r),
            ("h", h),
            ("rhd", rh * dim),
            ("idn", idn),
        ],
        vec![],
        vec![sl.q, idb],
        vec![qrep],
    );
    let (c1, krep) = ctx.scratch_mat(h * dim, nk, "dkrep")?;
    ctx = c1.run(
        ktrep_impl(2),
        vec![("hdn", h * dim), ("nk", nk), ("d", dim), ("idn", idn)],
        vec![],
        vec![sl.k, idb],
        vec![krep],
    );
    let dots_view = make_view(&[u64::from(h), u64::from(r), u64::from(nk)], "ddots")?;
    let (c1, dots) = ctx.scratch(BlockLayout::f32(), dots_view);
    ctx = c1.gemm_raw(false, false, h, r, nk, dim, qrep, krep, dots);
    // Exact scores for all keys (materialized once; refinement reads only
    // seed/survivor columns).
    let (c1, exact) = ctx.scratch_mat(r, nk, "dexact")?;
    ctx = c1.run(
        exact_impl(3),
        vec![
            ("rnk", rnk),
            ("h", h),
            ("nk", nk),
            ("r", r),
            ("dotsn", h * rnk),
            ("rh", rh),
            ("idn", idn),
        ],
        vec![],
        vec![dots, sl.w, idb],
        vec![exact],
    );
    // Seed scores, tau, first fallback flag.
    let (c1, ssc) = ctx.scratch_mat(r, smax, "dssc")?;
    ctx = c1.run(
        seedsc_spec(),
        vec![
            ("r", r),
            ("smax", smax),
            ("rnk", rnk),
            ("rs", rs),
            ("nk", nk),
        ],
        vec![],
        vec![exact, sl.seeds, sl.svalid],
        vec![ssc],
    );
    let (c1, svals) = ctx.scratch_mat(r, kk, "dsvals")?;
    let (c2, _sidx) = c1.scratch_mat(r, smax, "dsidx")?;
    ctx = c2.run(
        scrhead_seed(),
        vec![
            ("r", r),
            ("smax", smax),
            ("rh", rs),
            ("rk2", rk),
            ("rs2", rs),
            ("kk", kk),
            ("rows", r),
            ("cols", smax),
            ("k", kk),
        ],
        vec![],
        vec![ssc],
        vec![svals, _sidx],
    );
    let (c1, seedcnt) = ctx.scratch_vec(r, "dseedcnt")?;
    ctx = c1.run(
        seedcnt_spec(),
        vec![("r", r), ("smax", smax), ("rs", rs)],
        vec![],
        vec![sl.svalid],
        vec![seedcnt],
    );
    let (c1, tau) = ctx.scratch_vec(r, "dtau")?;
    let (c2, fb1) = c1.scratch_vec(r, "dfb1")?;
    ctx = c2.run(
        tau_spec(kk),
        vec![("r", r), ("rk", rk), ("kk", kk), ("one", 1)],
        vec![],
        vec![svals, seedcnt],
        vec![tau, fb1],
    );
    // Screening heads and certified residual coefficient.
    let (c1, imp) = ctx.scratch_mat(r, h, "dimp")?;
    ctx = c1.run(
        impact_spec(),
        vec![("r", r), ("h", h), ("rh", rh)],
        vec![],
        vec![sl.w, qn],
        vec![imp],
    );
    let (c1, scrvals) = ctx.scratch_mat(r, budget, "dscrvals")?;
    let (c2, scr_now) = c1.scratch_mat(r, budget, "dscridx")?;
    ctx = c2.run(
        scrhead_spec(),
        vec![
            ("r", r),
            ("h", h),
            ("rb", rb),
            ("rh", rh),
            ("bud", budget),
            ("rows", r),
            ("cols", h),
            ("k", budget),
        ],
        vec![],
        vec![imp],
        vec![scrvals, scr_now],
    );
    let (c1, scrn) = ctx.scratch_vec(rh, "dscrn")?;
    ctx = c1.run(
        scrnmask_spec(2),
        vec![
            ("rh", rh),
            ("rb", rb),
            ("one", 1),
            ("h", h),
            ("idn", idn),
            ("bud", budget),
        ],
        vec![],
        vec![scr_now, idb],
        vec![scrn],
    );
    let (c1, resid) = ctx.scratch_vec(r, "dresid")?;
    ctx = c1.run(
        resid_spec(),
        vec![("r", r), ("h", h), ("rh", rh)],
        vec![],
        vec![scrn, sl.w, qn],
        vec![resid],
    );
    let (c1, part) = ctx.scratch_mat(r, nk, "dpart")?;
    let (c2, pabs) = c1.scratch_mat(r, nk, "dpabs")?;
    ctx = c2.run(
        part_spec(5),
        vec![
            ("rnk", rnk),
            ("h", h),
            ("one", 1),
            ("nk", nk),
            ("dotsn", h * rnk),
            ("rh", rh),
            ("idn", idn),
            ("r", r),
        ],
        vec![],
        vec![dots, sl.w, scrn, idb],
        vec![part, pabs],
    );
    let (c1, smask) = ctx.scratch_mat(r, nk, "dsmask")?;
    ctx = c1.run(
        seedmask_spec(3),
        vec![
            ("rnk", rnk),
            ("smax", smax),
            ("one", 1),
            ("nk", nk),
            ("idn", idn),
            ("rs", rs),
        ],
        vec![],
        vec![sl.seeds, sl.svalid, idb],
        vec![smask],
    );
    // Certified screening.
    let (c1, survive) = ctx.scratch_mat(r, nk, "dsurv")?;
    let (c2, pruned) = c1.scratch_mat(r, nk, "dpruned")?;
    let (c3, considered) = c2.scratch_mat(r, nk, "dcons")?;
    ctx = c3.run(
        screen_spec(),
        vec![("r", r), ("nk", nk), ("rnk", rnk)],
        vec![gamma],
        vec![part, pabs, resid, kn, smask, tau, fb1, sl.starts, sl.ends],
        vec![survive, pruned, considered],
    );
    let (c1, cnt1) = ctx.scratch_vec(r, "dcnt1")?;
    ctx = c1.run(
        survcnt_spec(),
        vec![("r", r), ("nk", nk), ("rnk", rnk)],
        vec![],
        vec![survive],
        vec![cnt1],
    );
    let (c1, fb) = ctx.scratch_vec(r, "dfb")?;
    ctx = c1.run(
        capfb_spec(),
        vec![("r", r)],
        vec![cap as f32],
        vec![cnt1, fb1],
        vec![fb],
    );
    let (c1, surv2) = ctx.scratch_mat(r, nk, "dsurv2")?;
    ctx = c1.run(
        surv2_spec(),
        vec![("r", r), ("nk", nk), ("rnk", rnk)],
        vec![],
        vec![survive, smask, sl.starts, sl.ends, fb],
        vec![surv2],
    );
    let (c1, cnt2) = ctx.scratch_vec(r, "dcnt2")?;
    ctx = c1.run(
        survcnt_spec(),
        vec![("r", r), ("nk", nk), ("rnk", rnk)],
        vec![],
        vec![surv2],
        vec![cnt2],
    );
    // Survivor compaction via cumulative scan.
    let (c1, aones) = ctx.scratch_mat(r, nk, "daones")?;
    ctx = c1.run(
        fill_spec("dosa_fillone", 1.0),
        vec![("r", r), ("c", nk)],
        vec![],
        vec![],
        vec![aones],
    );
    let (c1, h0) = ctx.scratch_mat(r, 1, "dh0")?;
    ctx = c1.run(
        fill_spec("dosa_fillzero", 0.0),
        vec![("r", r), ("c", 1)],
        vec![],
        vec![],
        vec![h0],
    );
    let (c1, cum) = ctx.scratch_mat(r, nk, "dcum")?;
    ctx = c1.run(
        cumscan_spec(),
        vec![("r", r), ("nk", nk)],
        vec![],
        vec![aones, surv2, h0],
        vec![cum],
    );
    let (c1, compact) = ctx.scratch_mat(r, nk, "dcompact")?;
    ctx = c1.run(
        compact_impl(2),
        vec![("rnk", rnk), ("nk", nk), ("idn", idn)],
        vec![],
        vec![cum, surv2, idb],
        vec![compact],
    );
    let (c1, cvalid) = ctx.scratch_mat(r, nk, "dcvalid")?;
    ctx = c1.run(
        compvalid_spec(),
        vec![("r", r), ("nk", nk), ("rnk", rnk)],
        vec![],
        vec![cnt2],
        vec![cvalid],
    );
    // Refinement pool = seeds + survivors; final exact TopK.
    let (c1, sps) = ctx.scratch_mat(r, smax, "dsps")?;
    let (c2, spi) = c1.scratch_mat(r, smax, "dspi")?;
    ctx = c2.run(
        seedpool_spec(),
        vec![
            ("r", r),
            ("smax", smax),
            ("rnk", rnk),
            ("rs", rs),
            ("nk", nk),
        ],
        vec![],
        vec![exact, sl.seeds, sl.svalid],
        vec![spi, sps],
    );
    let (c1, vps) = ctx.scratch_mat(r, nk, "dvps")?;
    let (c2, vpi) = c1.scratch_mat(r, nk, "dvpi")?;
    ctx = c2.run(
        survpool_spec(),
        vec![("r", r), ("nk", nk), ("rnk", rnk)],
        vec![],
        vec![exact, compact, cvalid],
        vec![vpi, vps],
    );
    let (c1, psc) = ctx.scratch_mat(r, p, "dpsc")?;
    let (c2, pid) = c1.scratch_mat(r, p, "dpid")?;
    ctx = c2.run(
        pool_impl(4),
        vec![
            ("r", r),
            ("p", p),
            ("smax", smax),
            ("nk", nk),
            ("idn", idn),
            ("rs", rs),
            ("rnk", rnk),
            ("rp", rp),
        ],
        vec![],
        vec![sps, spi, vps, vpi, idb],
        vec![psc, pid],
    );
    let (c1, vals) = ctx.scratch_mat(r, kk, "dvals")?;
    let (c2, pidx) = c1.scratch_mat(r, kk, "dpidx")?;
    ctx = c2.run(
        finaltk_spec(),
        vec![
            ("r", r),
            ("p", p),
            ("rk", rk),
            ("kk", kk),
            ("rp", rp),
            ("rows", r),
            ("cols", p),
            ("k", kk),
        ],
        vec![],
        vec![psc],
        vec![vals, pidx],
    );
    ctx = ctx.run(
        outmap_spec(),
        vec![("r", r), ("kk", kk), ("rk", rk), ("rp", rp), ("p", p)],
        vec![],
        vec![pidx, pid, vals],
        vec![sl.out_ids, sl.out_scores],
    );
    // Telemetry.
    let (c1, seedtot) = ctx.scratch_vec(1, "dseedtot")?;
    ctx = c1.run(
        sumred_spec("dosa_sumu", DType::U32),
        vec![("one", 1), ("n", rs)],
        vec![],
        vec![sl.svalid],
        vec![seedtot],
    );
    let (c1, survtot) = ctx.scratch_vec(1, "dsurvtot")?;
    ctx = c1.run(
        sumred_spec("dosa_sumf", DType::F32),
        vec![("one", 1), ("n", rnk)],
        vec![],
        vec![surv2],
        vec![survtot],
    );
    ctx = ctx.run(
        addone_spec(),
        vec![("one", 1)],
        vec![],
        vec![seedtot, survtot],
        vec![sl.stat_scored],
    );
    let (c1, pruntot) = ctx.scratch_vec(1, "dpruntot")?;
    ctx = c1.run(
        sumred_spec("dosa_sumf", DType::F32),
        vec![("one", 1), ("n", rnk)],
        vec![],
        vec![pruned],
        vec![pruntot],
    );
    ctx = ctx.run(
        copyone_spec(),
        vec![("one", 1)],
        vec![],
        vec![pruntot],
        vec![sl.stat_pruned],
    );
    let (c1, constot) = ctx.scratch_vec(1, "dconstot")?;
    ctx = c1.run(
        sumred_spec("dosa_sumf", DType::F32),
        vec![("one", 1), ("n", rnk)],
        vec![],
        vec![considered],
        vec![constot],
    );
    ctx = ctx.run(
        skiprate_spec(),
        vec![("one", 1)],
        vec![],
        vec![pruntot, constot],
        vec![sl.stat_skip],
    );
    ctx = ctx.run(
        sumred_spec("dosa_sumu", DType::U32),
        vec![("one", 1), ("n", r)],
        vec![],
        vec![fb],
        vec![sl.stat_fallback],
    );
    Ok(ctx)
}

fn scrhead_seed() -> KernelSpec {
    spec(
        "dosa_seedtk",
        vec!["r", "smax", "rh", "rk2", "rs2", "kk", "rows", "cols", "k"],
        vec![
            buf("ssc", DType::F32, Shape::Vec(flat("rh")), Access::Read),
            buf("vals", DType::F32, Shape::Vec(flat("rk2")), Access::Write),
            buf("idx", DType::U32, Shape::Vec(flat("rs2")), Access::Write),
        ],
        vec![],
        Pattern::TopK {
            rows: flat("rows"),
            cols: flat("cols"),
            k: flat("k"),
            largest: true,
            in_buf: 0,
            val_buf: 1,
            idx_buf: 2,
        },
    )
}

/// Runs the IR-lowered certified DoSA indexer on any [`Target`] over f32
/// `[rows, heads, dim]` queries, `[keys, dim]` keys, and `[rows, heads]`
/// weights with per-row windows `[starts, ends)`. Returns the same
/// [`DosaOut`] shape as the f64 host oracle (scores rounded to f32).
pub fn dosa_ir<T: Target>(
    target: T,
    q: &[f32],
    k: &[f32],
    w: &[f32],
    starts: &[u32],
    ends: &[u32],
    top_k: usize,
    heads: usize,
    dim: usize,
    cfg: DosaCfg,
) -> Result<DosaOut, String>
where
    String: From<T::Err>,
{
    if starts.len() != ends.len() {
        return Err("DoSA starts/ends length mismatch".into());
    }
    if heads == 0 || dim == 0 {
        return Err("DoSA heads/dim must be positive".into());
    }
    let rows = starts.len();
    if q.len() != rows * heads * dim || w.len() != rows * heads {
        return Err("DoSA query/weight storage mismatch".into());
    }
    if !k.len().is_multiple_of(dim) {
        return Err("DoSA key storage mismatch".into());
    }
    let nkeys = k.len() / dim;
    if starts
        .iter()
        .zip(ends)
        .any(|(&s, &e)| s > e || e > nkeys as u32)
    {
        return Err("DoSA window outside key range".into());
    }
    if rows == 0 || top_k == 0 {
        let mut out = DosaOut::default();
        for _ in 0..rows {
            out.indices.push(Vec::new());
            out.scores.push(Vec::new());
        }
        return Ok(out);
    }
    let budget = if cfg.budget == 0 {
        (heads / 2).max(1)
    } else {
        cfg.budget.min(heads)
    };
    let capacity = if cfg.capacity == 0 {
        nkeys.max(1)
    } else {
        cfg.capacity
    };
    let (seed_ids, seed_valid, smax) = seed_table(starts, ends, top_k as u32);
    let d = DosaDims {
        rows: rows as u32,
        heads: heads as u32,
        dim: dim as u32,
        nkeys: nkeys as u32,
        topk: top_k as u32,
        budget: budget as u32,
        capacity: capacity as u32,
        smax,
    };
    let b = PlanBuilder::new("dosa_ir");
    let view = |dims: &[u64], label: &str| make_view(dims, label);
    let (b, qv) = b.persistent(
        BlockLayout::f32(),
        view(&[rows as u64, (heads * dim) as u64], "dq")?,
        Sharding::Replicated,
    );
    let (b, kv) = b.persistent(
        BlockLayout::f32(),
        view(&[nkeys as u64, dim as u64], "dk")?,
        Sharding::Replicated,
    );
    let (b, wv) = b.persistent(
        BlockLayout::f32(),
        view(&[rows as u64, heads as u64], "dw")?,
        Sharding::Replicated,
    );
    let (b, sv) = b.persistent(
        BlockLayout::f32(),
        view(&[rows as u64], "dst")?,
        Sharding::Replicated,
    );
    let (b, ev) = b.persistent(
        BlockLayout::f32(),
        view(&[rows as u64], "den")?,
        Sharding::Replicated,
    );
    let (b, seeds) = b.persistent(
        BlockLayout::f32(),
        view(&[rows as u64, u64::from(smax)], "dseeds")?,
        Sharding::Replicated,
    );
    let (b, svalid) = b.persistent(
        BlockLayout::f32(),
        view(&[rows as u64, u64::from(smax)], "dsvalid")?,
        Sharding::Replicated,
    );
    let (b, oid) = b.persistent(
        BlockLayout::f32(),
        view(&[rows as u64, top_k as u64], "doid")?,
        Sharding::Replicated,
    );
    let (b, osc) = b.persistent(
        BlockLayout::f32(),
        view(&[rows as u64, top_k as u64], "dosc")?,
        Sharding::Replicated,
    );
    let (b, stp) = b.persistent(
        BlockLayout::f32(),
        view(&[1], "dstp")?,
        Sharding::Replicated,
    );
    let (b, sts) = b.persistent(
        BlockLayout::f32(),
        view(&[1], "dsts")?,
        Sharding::Replicated,
    );
    let (b, stf) = b.persistent(
        BlockLayout::f32(),
        view(&[1], "dstf")?,
        Sharding::Replicated,
    );
    let (b, stsk) = b.persistent(
        BlockLayout::f32(),
        view(&[1], "dstsk")?,
        Sharding::Replicated,
    );
    let sl = DosaSlots {
        q: qv,
        k: kv,
        w: wv,
        starts: sv,
        ends: ev,
        seeds,
        svalid,
        out_ids: oid,
        out_scores: osc,
        stat_pruned: stp,
        stat_scored: sts,
        stat_fallback: stf,
        stat_skip: stsk,
    };
    let ctx = LowerCtx::new(
        b,
        SpecBag::new(),
        CastCache::new(),
        TileSchedule::default(),
        None,
    );
    let ctx = emit_dosa(ctx, d, sl)?;
    let (b, bag, _) = ctx.into_parts();
    let plan = b.compile()?;
    let mut st = State::new(target, plan, &bag.items, Vec::new()).map_err(String::from)?;
    st.write_f32(sl.q, q).map_err(String::from)?;
    st.write_f32(sl.k, k).map_err(String::from)?;
    st.write_f32(sl.w, w).map_err(String::from)?;
    st.write_u32(sl.starts, starts).map_err(String::from)?;
    st.write_u32(sl.ends, ends).map_err(String::from)?;
    st.write_u32(sl.seeds, &seed_ids).map_err(String::from)?;
    st.write_u32(sl.svalid, &seed_valid).map_err(String::from)?;
    let st = st.run().map_err(String::from)?;
    let ids = st
        .read_u32(sl.out_ids, rows * top_k)
        .map_err(String::from)?;
    let scs = st
        .read_f32(sl.out_scores, rows * top_k)
        .map_err(String::from)?;
    let pruned = st.read_f32(sl.stat_pruned, 1).map_err(String::from)?[0];
    let scored = st.read_f32(sl.stat_scored, 1).map_err(String::from)?[0];
    let fb = st.read_f32(sl.stat_fallback, 1).map_err(String::from)?[0];
    let skip = st.read_f32(sl.stat_skip, 1).map_err(String::from)?[0];
    let mut out = DosaOut::default();
    for r in 0..rows {
        let mut ri: Vec<u32> = Vec::new();
        let mut rs: Vec<f64> = Vec::new();
        for c in 0..top_k {
            let at = r * top_k + c;
            let v = scs[at];
            if v > -1.0e37 {
                ri.push(ids[at]);
                rs.push(f64::from(v));
            }
        }
        out.indices.push(ri);
        out.scores.push(rs);
    }
    out.stats = DosaStats {
        scored_full: scored as usize,
        pruned: pruned as usize,
        fallback_rows: fb as usize,
        skip_rate: f64::from(skip),
    };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::pisa::dosa::dosa_topk;
    use ::executor::target::Cpu;

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn fixture(
        rows: usize,
        heads: usize,
        dim: usize,
        n_keys: usize,
        seed: u64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<u32>, Vec<u32>) {
        let mut state = seed;
        let q: Vec<f64> = (0..rows * heads * dim).map(|_| lcg(&mut state)).collect();
        let k: Vec<f64> = (0..n_keys * dim).map(|_| lcg(&mut state)).collect();
        let w: Vec<f64> = (0..rows * heads).map(|_| lcg(&mut state) * 2.0).collect();
        let starts: Vec<u32> = (0..rows).map(|r| (r * 7 % 5) as u32).collect();
        let ends: Vec<u32> = (0..rows).map(|r| (n_keys - (r * 3) % 11) as u32).collect();
        (q, k, w, starts, ends)
    }

    fn check(
        rows: usize,
        heads: usize,
        dim: usize,
        n_keys: usize,
        top_k: usize,
        seed: u64,
        cfg: DosaCfg,
    ) -> DosaOut {
        let (q64, k64, w64, starts, ends) = fixture(rows, heads, dim, n_keys, seed);
        let s_usize: Vec<usize> = starts.iter().map(|&v| v as usize).collect();
        let e_usize: Vec<usize> = ends.iter().map(|&v| v as usize).collect();
        let oracle = dosa_topk(&q64, &k64, &w64, &s_usize, &e_usize, top_k, heads, dim, cfg)
            .expect("oracle DoSA");
        let to32 = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let got = dosa_ir::<Cpu>(
            Cpu,
            &to32(&q64),
            &to32(&k64),
            &to32(&w64),
            &starts,
            &ends,
            top_k,
            heads,
            dim,
            cfg,
        )
        .expect("IR DoSA");
        assert_eq!(got.indices.len(), oracle.indices.len());
        for r in 0..rows {
            assert_eq!(
                got.indices[r], oracle.indices[r],
                "indices row {r} cfg={cfg:?}"
            );
            assert_eq!(got.scores[r].len(), oracle.scores[r].len());
            for (a, b) in got.scores[r].iter().zip(&oracle.scores[r]) {
                let tol = 1.0e-4 * (1.0 + b.abs());
                assert!((a - b).abs() <= tol, "score row {r}: got {a} oracle {b}");
            }
        }
        got
    }

    #[test]
    fn test_dosair() {
        // Mixed-sign weights, several head/dim shapes.
        check(3, 8, 4, 97, 7, 12345, DosaCfg::default());
        check(2, 32, 8, 97, 7, 28445, DosaCfg::default());
        check(2, 4, 3, 20, 5, 777, DosaCfg::default());
    }

    #[test]
    fn test_dosahot() {
        let (heads, dim, n_keys) = (8usize, 8usize, 128usize);
        let mut state = 99u64;
        let mut q = vec![0.0f64; 2 * heads * dim];
        let mut w = vec![-0.05f64; 2 * heads];
        for r in 0..2 {
            q[r * heads * dim] = 3.0;
            w[r * heads] = 2.0;
            w[r * heads + 1] = 0.01;
            for h in 1..heads {
                for dd in 0..dim {
                    q[(r * heads + h) * dim + dd] = lcg(&mut state) * 0.1;
                }
            }
        }
        let mut k: Vec<f64> = (0..n_keys * dim).map(|_| lcg(&mut state) * 0.1).collect();
        for j in n_keys - 8..n_keys {
            k[j * dim] = 2.0;
        }
        let oracle = dosa_topk(
            &q,
            &k,
            &w,
            &[0usize, 0],
            &[n_keys, n_keys],
            4,
            heads,
            dim,
            DosaCfg::default(),
        )
        .expect("oracle hot");
        let to32 = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let got = dosa_ir::<Cpu>(
            Cpu,
            &to32(&q),
            &to32(&k),
            &to32(&w),
            &[0, 0],
            &[n_keys as u32, n_keys as u32],
            4,
            heads,
            dim,
            DosaCfg::default(),
        )
        .expect("IR hot");
        assert_eq!(got.indices, oracle.indices);
        assert!(
            got.stats.skip_rate > 0.3,
            "skip_rate={}",
            got.stats.skip_rate
        );
        assert!(got.stats.pruned > 0);
    }

    #[test]
    fn test_dosaedge() {
        // Ties at zero: exact index equality with the oracle.
        let got = check(2, 4, 3, 20, 5, 42, DosaCfg::default());
        assert_eq!(got.indices[0].len(), 5);
        // Empty window and n <= top_k rows.
        let (q64, k64, w64, _, _) = fixture(2, 8, 4, 16, 7);
        let to32 = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let oracle = dosa_topk(
            &q64,
            &k64,
            &w64,
            &[0usize, 2],
            &[0usize, 3],
            10,
            8,
            4,
            DosaCfg::default(),
        )
        .expect("oracle empty");
        let got = dosa_ir::<Cpu>(
            Cpu,
            &to32(&q64),
            &to32(&k64),
            &to32(&w64),
            &[0, 2],
            &[0, 3],
            10,
            8,
            4,
            DosaCfg::default(),
        )
        .expect("IR empty");
        assert_eq!(got.indices, oracle.indices);
        assert!(got.indices[0].is_empty());
        // Tight capacity forces exhaustive recovery on at least one row.
        let got = check(
            2,
            8,
            4,
            64,
            6,
            4242,
            DosaCfg {
                budget: 2,
                capacity: 1,
            },
        );
        assert!(got.stats.fallback_rows > 0, "stats={:?}", got.stats);
    }

    #[test]
    fn test_cumcompact() {
        use ::cpu::cpu::eval_kernel;
        // Scan: cumulative survival counts.
        let spec = cumscan_spec();
        let env = [("r", 1), ("nk", 8)];
        let surv = vec![1.0f32, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
        let mut bufs = vec![
            vec![1.0f32; 8],
            surv.clone(),
            vec![0.0f32; 1],
            vec![0.0f32; 8],
        ];
        let u32s = vec![Vec::new(); 4];
        eval_kernel(&spec, &env, &[], &mut bufs, &u32s).expect("cumscan");
        assert_eq!(bufs[3], vec![1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0]);
        // Compact: inverse of the cumulative positions.
        let spec = compact_impl(2);
        let env = [("rnk", 8), ("nk", 8), ("idn", 64)];
        let mut bufs = vec![
            vec![1.0f32, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0],
            surv,
            Vec::new(),
            vec![0.0f32; 8],
        ];
        let u32s = vec![Vec::new(), Vec::new(), (0..64).collect(), vec![0u32; 8]];
        eval_kernel(&spec, &env, &[], &mut bufs, &u32s).expect("compact");
        assert_eq!(bufs[3], vec![0.0, 2.0, 3.0, 6.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_poolmap() {
        use ::cpu::cpu::eval_kernel;
        let spec = pool_impl(4);
        let env = [
            ("r", 1),
            ("p", 12),
            ("smax", 4),
            ("nk", 8),
            ("idn", 64),
            ("rs", 4),
            ("rnk", 8),
            ("rp", 12),
        ];
        let mut bufs = vec![
            vec![10.0f32, 20.0, 30.0, 40.0],
            Vec::new(),
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            Vec::new(),
            Vec::new(),
            vec![0.0f32; 12],
            vec![0.0f32; 12],
        ];
        let u32s = vec![
            Vec::new(),
            vec![5u32, 6, 7, 8],
            Vec::new(),
            (100..108).collect(),
            (0..64).collect(),
            vec![0u32; 12],
            vec![0u32; 12],
        ];
        eval_kernel(&spec, &env, &[], &mut bufs, &u32s).expect("pool");
        assert_eq!(
            bufs[5],
            vec![
                10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0
            ]
        );
        assert_eq!(bufs[4].len(), 64);
        assert_eq!(u32s[4].len(), 64);
        // pid materializes in the f32 working slot (see eval_kernel docs).
        assert_eq!(
            bufs[6],
            vec![
                5.0, 6.0, 7.0, 8.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0
            ]
        );
    }

    #[test]
    fn test_dosaemit() {
        use ::msl::metal;
        use ::tileir::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_aligned};
        let starts = vec![0u32, 3];
        let ends = vec![64u32, 61];
        let (seed_ids, seed_valid, smax) = seed_table(&starts, &ends, 6);
        let d = DosaDims {
            rows: 2,
            heads: 8,
            dim: 4,
            nkeys: 64,
            topk: 6,
            budget: 4,
            capacity: 64,
            smax,
        };
        let b = PlanBuilder::new("dosa_emit");
        let view = |dims: &[u64]| make_view(dims, "de").unwrap();
        let pers = |b: PlanBuilder, dims: &[u64]| {
            b.persistent(BlockLayout::f32(), view(dims), Sharding::Replicated)
        };
        let (b, q) = pers(b, &[16, 32]);
        let (b, k) = pers(b, &[64, 4]);
        let (b, w) = pers(b, &[2, 8]);
        let (b, st) = pers(b, &[2]);
        let (b, en) = pers(b, &[2]);
        let (b, seeds) = pers(b, &[2, u64::from(smax)]);
        let (b, svalid) = pers(b, &[2, u64::from(smax)]);
        let (b, oid) = pers(b, &[2, 6]);
        let (b, osc) = pers(b, &[2, 6]);
        let (b, stp) = pers(b, &[1]);
        let (b, sts) = pers(b, &[1]);
        let (b, stf) = pers(b, &[1]);
        let (b, stsk) = pers(b, &[1]);
        let _ = (seed_ids, seed_valid);
        let sl = DosaSlots {
            q,
            k,
            w,
            starts: st,
            ends: en,
            seeds,
            svalid,
            out_ids: oid,
            out_scores: osc,
            stat_pruned: stp,
            stat_scored: sts,
            stat_fallback: stf,
            stat_skip: stsk,
        };
        let ctx = LowerCtx::new(
            b,
            SpecBag::new(),
            CastCache::new(),
            TileSchedule::default(),
            None,
        );
        let ctx = emit_dosa(ctx, d, sl).expect("emit_dosa");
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
