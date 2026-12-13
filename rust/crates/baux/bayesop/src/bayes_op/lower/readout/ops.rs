use crate::lower::emit::make_view;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::target as target_m;
use baux_ir::uop;
use baux_ir::uop::{Access, BinOp, DType, Dim, Expr, Shape, UnOp};
use baux_semantics::arena::BlockLayout;

pub(crate) fn c(v: f32) -> Expr {
    Expr::c(v)
}

pub(crate) const PAD_LOGQ: f32 = 1.0e30;

pub(crate) const ADAM_B1: f32 = 0.8;

pub(crate) const ADAM_B2: f32 = 0.99;

pub(crate) const ADAM_EPS: f32 = 1.0e-8;

fn fin_mask(x: Expr) -> Expr {
    Expr::add(Expr::sub(x.clone(), x), c(1.0))
}

pub(crate) fn sig_expr(x: Expr) -> Expr {
    Expr::div(
        c(1.0),
        Expr::add(c(1.0), Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, x))),
    )
}

pub(crate) fn sphere_cols(mut vals: Vec<f32>, rows: usize, cols: usize, norm: f32) -> Vec<f32> {
    let size = rows * cols;
    for chunk in vals.chunks_exact_mut(size) {
        for col in 0..cols {
            let mut ssq = 0.0f64;
            for row in 0..rows {
                let v = f64::from(chunk[row * cols + col]);
                ssq += v * v;
            }
            let scale = f64::from(norm) / ssq.sqrt().max(1.0e-12);
            for row in 0..rows {
                chunk[row * cols + col] = (f64::from(chunk[row * cols + col]) * scale) as f32;
            }
        }
    }
    vals
}

pub(crate) fn sphere_rows(mut vals: Vec<f32>, rows: usize, cols: usize, norm: f32) -> Vec<f32> {
    for row in 0..rows {
        let base = row * cols;
        let mut ssq = 0.0f64;
        for col in 0..cols {
            let v = f64::from(vals[base + col]);
            ssq += v * v;
        }
        let scale = f64::from(norm) / ssq.sqrt().max(1.0e-12);
        for col in 0..cols {
            vals[base + col] = (f64::from(vals[base + col]) * scale) as f32;
        }
    }
    vals
}

/// Advances bias-correction powers `bc1 *= b1`, `bc2 *= b2` when `elr * gscale
/// > 0`.
#[must_use]
pub fn adam_tick() -> uop::KernelSpec {
    let one = Dim::Lit(1);
    let clen = Dim::Lit(target_m::CTRL_LEN as u32);
    let active = Expr::mul(
        Expr::load(3, Expr::ConstU32(target_m::CTRL_ELR as u32)),
        Expr::load(2, Expr::ConstU32(0)),
    );
    let p1 = Expr::load(0, Expr::ConstU32(0));
    let p2 = Expr::load(1, Expr::ConstU32(0));
    let n1 = Expr::sel(active.clone(), Expr::mul(p1.clone(), Expr::Param(0)), p1);
    let n2 = Expr::sel(active, Expr::mul(p2.clone(), Expr::Param(1)), p2);
    uop::KernelSpec {
        name: "adam_tick",
        dims: vec![],
        bufs: vec![
            uop::buf("bc1", DType::F32, Shape::Vec(one), Access::ReadWrite),
            uop::buf("bc2", DType::F32, Shape::Vec(one), Access::ReadWrite),
            uop::buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            uop::buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
        ],
        scalars: vec![uop::sp("b1"), uop::sp("b2")],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: one,
            cols: one,
            stores: vec![(0, n1), (1, n2)],
        },
    }
}

fn adam_moments() -> (Expr, Expr, Expr, Expr, Expr) {
    let (b1, b2, lrm) = (Expr::Param(0), Expr::Param(1), Expr::Param(2));
    let lr_e = Expr::mul(
        Expr::mul(
            Expr::load(4, Expr::ConstU32(target_m::CTRL_ELR as u32)),
            lrm,
        ),
        Expr::load(5, Expr::ConstU32(0)),
    );
    let g_in = Expr::mat(3);
    let ok_e = Expr::sel(lr_e.clone(), fin_mask(g_in.clone()), c(0.0));
    let m_new = Expr::fma(
        b1.clone(),
        Expr::mat(1),
        Expr::mul(Expr::sub(c(1.0), b1), Expr::var(0)),
    );
    let v_new = Expr::fma(
        b2.clone(),
        Expr::mat(2),
        Expr::mul(Expr::sub(c(1.0), b2), Expr::mul(Expr::var(0), Expr::var(0))),
    );
    (g_in, lr_e, ok_e, m_new, v_new)
}

fn adam_exprs() -> (Expr, Expr, Expr) {
    let (wd, eps) = (Expr::Param(3), Expr::Param(4));
    let (g_in, lr_e, ok_e, m_new, v_new) = adam_moments();
    let m_store = Expr::let_in(
        0,
        g_in.clone(),
        Expr::sel(ok_e.clone(), m_new.clone(), Expr::mat(1)),
    );
    let v_store = Expr::let_in(
        0,
        g_in.clone(),
        Expr::sel(ok_e.clone(), v_new.clone(), Expr::mat(2)),
    );
    let ib1 = Expr::div(
        c(1.0),
        Expr::max(
            Expr::sub(c(1.0), Expr::load(6, Expr::ConstU32(0))),
            c(1.0e-6),
        ),
    );
    let ib2 = Expr::div(
        c(1.0),
        Expr::max(
            Expr::sub(c(1.0), Expr::load(7, Expr::ConstU32(0))),
            c(1.0e-6),
        ),
    );
    let step = Expr::div(
        Expr::mul(Expr::var(1), ib1),
        Expr::add(
            Expr::un(UnOp::Sqrt, Expr::max(Expr::mul(Expr::var(2), ib2), c(0.0))),
            eps,
        ),
    );
    let w_cand = Expr::sub(
        Expr::mul(Expr::mat(0), Expr::sub(c(1.0), Expr::mul(Expr::var(3), wd))),
        Expr::mul(Expr::var(3), step),
    );
    let w_store = Expr::let_in(
        0,
        g_in,
        Expr::let_in(
            1,
            m_new,
            Expr::let_in(
                2,
                v_new,
                Expr::let_in(
                    3,
                    lr_e,
                    Expr::sel(
                        ok_e,
                        Expr::sel(fin_mask(w_cand.clone()), w_cand, Expr::mat(0)),
                        Expr::mat(0),
                    ),
                ),
            ),
        ),
    );
    (w_store, m_store, v_store)
}

/// Device-gated bias-corrected AdamW update (`m = b1*m + (1-b1)*g`,
/// `v = b2*v + (1-b2)*g^2`, `w = w*(1 - lr*wd) - lr * mh / (sqrt(vh) + eps)`).
#[must_use]
pub fn gated_adam() -> uop::KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let clen = Dim::Lit(target_m::CTRL_LEN as u32);
    let (w_store, m_store, v_store) = adam_exprs();
    uop::KernelSpec {
        name: "gated_adam",
        dims: vec!["m", "n"],
        bufs: vec![
            uop::buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            uop::buf("mom", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            uop::buf("var", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            uop::buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            uop::buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            uop::buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            uop::buf("bc1", DType::F32, Shape::Vec(one), Access::Read),
            uop::buf("bc2", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![
            uop::sp("b1"),
            uop::sp("b2"),
            uop::sp("lrm"),
            uop::sp("wd"),
            uop::sp("eps"),
        ],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_store), (1, m_store), (2, v_store)],
        },
    }
}

/// Persistent CSR slots for zero-atomic tied input-embedding gradient scatter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokCsr {
    pub uniq: ValId,
    pub off: ValId,
    pub cnt: ValId,
    pub rows: ValId,
}

pub(crate) fn alloc_tokcsr(b: PlanBuilder, rows: u32) -> Result<(PlanBuilder, TokCsr), String> {
    let vt = make_view(&[u64::from(rows)], "tc_t")?;
    let (b, uniq) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, off) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, cnt) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, r_ids) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    Ok((
        b,
        TokCsr {
            uniq,
            off,
            cnt,
            rows: r_ids,
        },
    ))
}

pub(crate) fn write_tokcsr<T: target_m::Target>(
    st: &mut target_m::State<T>,
    csr: TokCsr,
    tokens: &[u32],
    vocab: u32,
) -> Result<(), T::Err> {
    let t = tokens.len();
    let v = vocab as usize;
    let mut slot_of = vec![u32::MAX; v];
    let mut uniq = Vec::with_capacity(t);
    let mut counts = Vec::with_capacity(t);
    for &tok in tokens {
        let ti = (tok as usize).min(v.saturating_sub(1));
        if slot_of[ti] == u32::MAX {
            slot_of[ti] = uniq.len() as u32;
            uniq.push(ti as u32);
            counts.push(1u32);
        } else {
            counts[slot_of[ti] as usize] += 1;
        }
    }
    let u = uniq.len();
    let mut off = vec![0u32; t];
    let mut cur = 0u32;
    for i in 0..u {
        off[i] = cur;
        cur += counts[i];
    }
    let mut rows = vec![0u32; t];
    let mut cursor = off[..u].to_vec();
    for (pos, &tok) in tokens.iter().enumerate() {
        let ti = (tok as usize).min(v.saturating_sub(1));
        let s = slot_of[ti] as usize;
        rows[cursor[s] as usize] = pos as u32;
        cursor[s] += 1;
    }
    uniq.resize(t, 0);
    counts.resize(t, 0);
    st.write_u32(csr.uniq, &uniq)?;
    st.write_u32(csr.off, &off)?;
    st.write_u32(csr.cnt, &counts)?;
    st.write_u32(csr.rows, &rows)
}

/// Zero-pads `[v, d]` rows into 64-aligned `[sp, d]` (optionally directly into
/// `BF16`/`FP16`) for Hopper TMA/WGMMA exact-softmax GEMMs without changing
/// checkpoint or embedding shapes.
pub(crate) fn pad_rows(out_dt: DType) -> uop::KernelSpec {
    let (sp, d, v) = (Dim::Sym("sp"), Dim::Sym("d"), Dim::Sym("v"));
    let ok = Expr::sub(Expr::sub(Expr::dim(v), c(0.5)), Expr::Row);
    let row_c = Expr::bin(BinOp::Min, Expr::Row, Expr::sub(Expr::dim(v), c(1.0)));
    let idx = Expr::fma(row_c, Expr::dim(d), Expr::Col);
    let name = match out_dt {
        DType::Bf16 => "pad_bf16",
        DType::F16 => "pad_f16",
        _ => "pad_rows",
    };
    uop::KernelSpec {
        name,
        dims: vec!["sp", "d", "v"],
        bufs: vec![
            uop::buf("src", DType::F32, Shape::Mat(v, d), Access::Read),
            uop::buf("dst", out_dt, Shape::Mat(sp, d), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: sp,
            cols: d,
            stores: vec![(1, Expr::sel(ok, Expr::load(0, idx), c(0.0)))],
        },
    }
}

/// Padded-vocab row max (`col < v` only, `red_blk = 1024`) avoiding a full
/// `[t, sp]` mask materialization pass.
pub(crate) fn lse_maxp(in_dt: DType) -> uop::KernelSpec {
    let (m, n, v) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("v"));
    let ok = Expr::sub(Expr::sub(Expr::dim(v), c(0.5)), Expr::Col);
    let name = match in_dt {
        DType::Bf16 => "lse_maxpbf",
        DType::F16 => "lse_maxph",
        _ => "lse_maxp",
    };
    uop::KernelSpec {
        name,
        dims: vec!["m", "n", "v"],
        bufs: vec![
            uop::buf("x", in_dt, Shape::Mat(m, n), Access::Read),
            uop::buf("rowmax", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule {
            threads: 1024,
            ..uop::TileSchedule::default()
        },
        pattern: uop::Pattern::RowReduce {
            rows: m,
            cols: n,
            op: uop::ReduceOp::Max,
            map_in: Expr::sel(ok, Expr::mat(0), c(-1.0e30)),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Padded-vocab row log-sum-exp (`col < v` only, `red_blk = 1024`).
pub(crate) fn lse_rowp(in_dt: DType) -> uop::KernelSpec {
    let (m, n, v) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("v"));
    let ok = Expr::sub(Expr::sub(Expr::dim(v), c(0.5)), Expr::Col);
    let shifted = Expr::sub(Expr::mat(0), Expr::mat(1));
    let lse = Expr::add(Expr::mat(1), Expr::un(UnOp::Log, Expr::RedVal));
    let name = match in_dt {
        DType::Bf16 => "lse_rowpbf",
        DType::F16 => "lse_rowph",
        _ => "lse_rowp",
    };
    uop::KernelSpec {
        name,
        dims: vec!["m", "n", "v"],
        bufs: vec![
            uop::buf("x", in_dt, Shape::Mat(m, n), Access::Read),
            uop::buf("rowmax", DType::F32, Shape::Vec(m), Access::Read),
            uop::buf("sum", DType::F32, Shape::Vec(m), Access::Write),
            uop::buf("lse", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule {
            threads: 1024,
            ..uop::TileSchedule::default()
        },
        pattern: uop::Pattern::RowReduce {
            rows: m,
            cols: n,
            op: uop::ReduceOp::Sum,
            map_in: Expr::sel(ok, Expr::un(UnOp::Exp, shifted), c(0.0)),
            out_buf: 2,
            post: vec![(3, lse)],
        },
    }
}

fn smax_name(pad: bool, f32_lbl: bool, in_dt: DType, out_dt: DType) -> &'static str {
    const NAMES: [[&str; 5]; 4] = [
        [
            "smax_bbf",
            "smax_bf16",
            "smax_hh",
            "smax_f16",
            "softmax_delta",
        ],
        [
            "smax_cbbf",
            "smax_cbf",
            "smax_chh",
            "smax_cf16",
            "smax_cf32",
        ],
        ["smax_pbf", "smax_pfb", "smax_pf16", "smax_pfh", "smax_p32"],
        [
            "smax_cpbf",
            "smax_cpfb",
            "smax_cpf16",
            "smax_cpfh",
            "smax_cp32",
        ],
    ];
    let row = (usize::from(pad) << 1) | usize::from(f32_lbl);
    let col = match (in_dt, out_dt) {
        (DType::Bf16, DType::Bf16) => 0,
        (_, DType::Bf16) => 1,
        (DType::F16, DType::F16) => 2,
        (_, DType::F16) => 3,
        _ => 4,
    };
    NAMES[row][col]
}

/// Softmax gradient `(exp(x - lse) - 1_{c=y}) * scale`, optionally masking
/// padded columns `col >= v`, accepting `BF16`/`FP16`/`F32` logits and writing
/// directly to `BF16`/`FP16`/`F32`.
pub(crate) fn smax_del(in_dt: DType, out_dt: DType, lbl_dt: DType, pad: bool) -> uop::KernelSpec {
    let (m, n, v) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("v"));
    let prob = Expr::un(UnOp::Exp, Expr::sub(Expr::mat(0), Expr::mat(1)));
    let diff = Expr::un(UnOp::Abs, Expr::sub(Expr::Col, Expr::mat(2)));
    let is_tgt = Expr::sel(Expr::sub(c(0.5), diff), c(1.0), c(0.0));
    let raw = Expr::mul(Expr::Param(0), Expr::sub(prob, is_tgt));
    let val = if pad {
        let ok = Expr::sub(Expr::sub(Expr::dim(v), c(0.5)), Expr::Col);
        Expr::sel(ok, raw, c(0.0))
    } else {
        raw
    };
    let name = smax_name(pad, lbl_dt == DType::F32, in_dt, out_dt);
    let dims = if pad {
        vec!["m", "n", "v"]
    } else {
        vec!["m", "n"]
    };
    uop::KernelSpec {
        name,
        dims,
        bufs: vec![
            uop::buf("logits", in_dt, Shape::Mat(m, n), Access::Read),
            uop::buf("lse", DType::F32, Shape::Vec(m), Access::Read),
            uop::buf("labels", lbl_dt, Shape::Vec(m), Access::Read),
            uop::buf("delta", out_dt, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![uop::sp("scale")],
        schedule: uop::TileSchedule::wide_map(),
        pattern: uop::Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, val)],
        },
    }
}

/// Extracts the unpadded `[v, d]` prefix from `[sp, d]` readout gradients.
pub(crate) fn cut_rows() -> uop::KernelSpec {
    let (v, d, sp) = (Dim::Sym("v"), Dim::Sym("d"), Dim::Sym("sp"));
    uop::KernelSpec {
        name: "cut_rows",
        dims: vec!["v", "d", "sp"],
        bufs: vec![
            uop::buf("src", DType::F32, Shape::Mat(sp, d), Access::Read),
            uop::buf("dst", DType::F32, Shape::Mat(v, d), Access::Write),
        ],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: v,
            cols: d,
            stores: vec![(1, Expr::mat(0))],
        },
    }
}

/// Initializes a 2D scratch matrix `dst: [m, n]` to `0.0` before zero-atomic
/// `Pattern::CsrAccum` (`ops::lbl_accum`) scatter-accumulation.
#[must_use]
pub fn zero_mat() -> uop::KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    uop::KernelSpec {
        name: "zero_mat",
        dims: vec!["m", "n"],
        bufs: vec![uop::buf("dst", DType::F32, Shape::Mat(m, n), Access::Write)],
        scalars: vec![],
        schedule: uop::TileSchedule::default(),
        pattern: uop::Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, c(0.0))],
        },
    }
}
