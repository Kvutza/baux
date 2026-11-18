//! Single-source (`no_std`) SSA IR lowering for shortlist / Gumbel-Top-K
//! (`K = 8`) unbiased softmax readouts (`ReadoutPlan`, `lower_readout`) and
//! full declarative [`ModelConfig`] `mHC4` training (`MhcPlan`, `lower_mhc`:
//! YaRN + PISA `BlockSparseAttn` / `SparseAttnPull` + Top-K routed SwiGLU MoE
//! `RaggedGemm` + optional composite Moreau `belief::prox_step`).
//!
//! Academic grounding:
//! - Kool, van Hoof, & Welling (2019), "Stochastic Beams and Where to Find
//!   Them: The Gumbel-Top-k Trick for Sampling Sequences Without Replacement,"
//!   ICML, PMLR 97:3499-3508, arXiv:1903.06059 (Sec. 2 & Sec. 4.1 Eq. 14-15:
//!   without-replacement Gumbel-Top-K negative shortlist + self-normalized
//!   Horvitz-Thompson log-inclusion offset `logit - log_q`).
//! - Bengio & Senécal (2008), "Adaptive Importance Sampling to Accelerate
//!   Training of a Neural Probabilistic Language Model," IEEE TNN
//!   19(4):713-722.
//! - Peng, Quesnelle, Fan, & Shippole (2024), "YaRN: Efficient Context Window
//!   Extension of Large Language Models," ICLR 2024, arXiv:2309.00071.
//! - Polson, Scott, & Windle (2013), "Bayesian Inference for Logistic Models
//!   Using Pólya-Gamma Latent Variables," JASA 108(504):1339-1349.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
use crate::semantics::bayes_op::exec::DUAL_RIDGE;
use crate::semantics::bayes_op::lower::lower_ir::{
    CastCache, OptMode, PullMode, RmtSlots, SpikeSlots, alloc_rmt, alloc_spike, attn_pack,
    attn_unpack, col_mean, col_sqema, dqkv_join, gated_add, gated_mom, gated_norm, gated_polya,
    gated_step, init_rmt, init_spike, mhc_gemm, mnd_apply, mnd_gcols, mnd_grows, norm_grad,
    prox_fwd, rmt_polar, row_gather, row_ssq, spike_pull, sub_mean, swiglu_fwd, swiglu_pull,
    vec_sum,
};
use crate::semantics::bayes_op::model::{HeadKind, ModelConfig, YarnConfig};
use crate::semantics::ir::belief::{self, ProxKind};
use crate::semantics::ir::ops;
use crate::semantics::ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, buf,
};
use crate::semantics::muon::{MEQ_FLOOR, POLAR};
use crate::semantics::plan::{CompiledPlan, PlanBuilder, PlanOp, PlanStep, Sharding, ValId};
use crate::semantics::real::Real;
use crate::semantics::target::{
    CTRL_ACC, CTRL_BETA, CTRL_DECAY, CTRL_ELR, CTRL_LEN, CTRL_LR, CTRL_RIDGE, CTRL_SCALE, State,
    Target,
};

pub(super) const RMS_EPS: f32 = 1.0e-5;
pub(super) const PAD_LOGQ: f32 = 1.0e30;
const MND_EPS: f32 = 1.0e-2;

fn c(v: f32) -> Expr {
    Expr::c(v)
}

pub(super) fn make_view(dims: &[u64], label: &str) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, 4)
        .ok_or_else(|| format!("invalid f32/u32 view for {label}: dims={dims:?}"))
}

pub(super) fn kstep(
    name: &'static str,
    spec_idx: usize,
    dims: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    reads: Vec<ValId>,
    writes: Vec<ValId>,
    barrier: bool,
) -> PlanStep {
    PlanStep {
        op: PlanOp::Kernel {
            name,
            spec_idx,
            dims,
            scalars,
        },
        reads,
        writes,
        lane: ArenaLane::Compute,
        barrier,
    }
}

// =========================================================================
// Shape-Polymorphic Shortlist, PISA-GQA, and Routed-MoE Kernel Specs
// =========================================================================

/// Subtracts Horvitz-Thompson / Gumbel-Top-K log-inclusion offset `log_q[c]`
/// from shortlist logits `raw[r, c]`: `out[r, c] = raw[r, c] - log_q[c]`.
#[must_use]
pub fn logit_offset() -> KernelSpec {
    let (t, s) = (Dim::Sym("t"), Dim::Sym("s"));
    KernelSpec {
        name: "logit_offset",
        dims: vec!["t", "s"],
        bufs: vec![
            buf("raw", DType::F32, Shape::Mat(t, s), Access::Read),
            buf("log_q", DType::F32, Shape::Vec(s), Access::Read),
            buf("out", DType::F32, Shape::Mat(t, s), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: s,
            stores: vec![(2, Expr::sub(Expr::mat(0), Expr::load(1, Expr::Col)))],
        },
    }
}

/// Initializes a 2D scratch matrix `dst: [m, n]` to `0.0` before zero-atomic
/// `Pattern::CsrAccum` (`ops::lbl_accum`) scatter-accumulation.
#[must_use]
pub fn zero_mat() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    KernelSpec {
        name: "zero_mat",
        dims: vec!["m", "n"],
        bufs: vec![buf("dst", DType::F32, Shape::Mat(m, n), Access::Write)],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, c(0.0))],
        },
    }
}

/// Transposes `src: [m, n]` (`[D, V]` from `ops::lbl_accum`) into `dst: [n, m]`
/// (`[V, D]` matching `embed` for `col_sqema` + `gated_polya`).
#[must_use]
pub fn mat_flip() -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    KernelSpec {
        name: "mat_flip",
        dims: vec!["n", "m"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("dst", DType::F32, Shape::Mat(n, m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: n,
            cols: m,
            stores: vec![(1, Expr::load(0, idx))],
        },
    }
}

/// Extracts `q: [qh * t, hd]` (`BatchedMat(qh, t, hd)`) with exact YaRN rotary
/// embeddings from fused `qkv: [t, qc]`.
#[must_use]
pub fn q_split() -> KernelSpec {
    let (ht, t, qc, hd) = (
        Dim::Sym("ht"),
        Dim::Sym("t"),
        Dim::Sym("qc"),
        Dim::Sym("hd"),
    );
    let h_i = Expr::load(1, Expr::Row);
    let t_i = Expr::load(2, Expr::Row);
    let pc = Expr::load(3, Expr::Col);
    let sgn = Expr::load(4, Expr::Col);
    let r_idx = Expr::fma(t_i.clone(), Expr::dim(hd), Expr::Col);
    let cs = Expr::load(5, r_idx.clone());
    let sn = Expr::load(6, r_idx);
    let q_off = Expr::fma(t_i, Expr::dim(qc), Expr::mul(h_i, Expr::dim(hd)));
    let qx = Expr::load(0, Expr::add(q_off.clone(), Expr::Col));
    let qp = Expr::load(0, Expr::add(q_off, pc));
    let q_rot = Expr::fma(qx, cs, Expr::mul(sgn, Expr::mul(qp, sn)));
    KernelSpec {
        name: "q_split",
        dims: vec!["ht", "t", "qc", "hd"],
        bufs: vec![
            buf("qkv", DType::F32, Shape::Mat(t, qc), Access::Read),
            buf("ht_h", DType::U32, Shape::Vec(ht), Access::Read),
            buf("ht_t", DType::U32, Shape::Vec(ht), Access::Read),
            buf("pair_c", DType::U32, Shape::Vec(hd), Access::Read),
            buf("pair_s", DType::F32, Shape::Vec(hd), Access::Read),
            buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("q", DType::F32, Shape::Mat(ht, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: ht,
            cols: hd,
            stores: vec![(7, q_rot)],
        },
    }
}

/// Extracts native-GQA `(k, v): [kvh * t, hd]` (`BatchedMat(kvh, t, hd)`) with
/// exact YaRN rotary embeddings on `k` from fused `qkv: [t, qc]`.
#[must_use]
pub fn kv_split() -> KernelSpec {
    let (kvt, t, qc, qh, kvh, hd) = (
        Dim::Sym("kvt"),
        Dim::Sym("t"),
        Dim::Sym("qc"),
        Dim::Sym("qh"),
        Dim::Sym("kvh"),
        Dim::Sym("hd"),
    );
    let kh_i = Expr::load(1, Expr::Row);
    let t_i = Expr::load(2, Expr::Row);
    let pc = Expr::load(3, Expr::Col);
    let sgn = Expr::load(4, Expr::Col);
    let r_idx = Expr::fma(t_i.clone(), Expr::dim(hd), Expr::Col);
    let cs = Expr::load(5, r_idx.clone());
    let sn = Expr::load(6, r_idx);
    let row_off = Expr::mul(t_i, Expr::dim(qc));
    let k_h = Expr::add(Expr::dim(qh), kh_i.clone());
    let k_off = Expr::add(row_off.clone(), Expr::mul(k_h, Expr::dim(hd)));
    let kx = Expr::load(0, Expr::add(k_off.clone(), Expr::Col));
    let kp = Expr::load(0, Expr::add(k_off, pc));
    let k_rot = Expr::fma(kx, cs, Expr::mul(sgn, Expr::mul(kp, sn)));
    let v_h = Expr::add(Expr::add(Expr::dim(qh), Expr::dim(kvh)), kh_i);
    let v_off = Expr::add(row_off, Expr::mul(v_h, Expr::dim(hd)));
    let vx = Expr::load(0, Expr::add(v_off, Expr::Col));
    KernelSpec {
        name: "kv_split",
        dims: vec!["kvt", "t", "qc", "qh", "kvh", "hd"],
        bufs: vec![
            buf("qkv", DType::F32, Shape::Mat(t, qc), Access::Read),
            buf("kv_h", DType::U32, Shape::Vec(kvt), Access::Read),
            buf("kv_t", DType::U32, Shape::Vec(kvt), Access::Read),
            buf("pair_c", DType::U32, Shape::Vec(hd), Access::Read),
            buf("pair_s", DType::F32, Shape::Vec(hd), Access::Read),
            buf("rcos", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("rsin", DType::F32, Shape::Mat(t, hd), Access::Read),
            buf("k", DType::F32, Shape::Mat(kvt, hd), Access::Write),
            buf("v", DType::F32, Shape::Mat(kvt, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: kvt,
            cols: hd,
            stores: vec![(7, k_rot), (8, vx)],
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
        schedule: TileSchedule::default(),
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

// =========================================================================
// Shared Spec Registry, Deterministic PRNG, Shortlist, PISA & Routing Tables
// =========================================================================

pub(super) struct SpecSet {
    pub(super) items: Vec<(KernelSpec, TileSchedule)>,
}

impl SpecSet {
    pub(super) fn new() -> Self {
        Self { items: Vec::new() }
    }

    #[must_use]
    pub(super) fn sched(mut self, mut spec: KernelSpec, sc: TileSchedule) -> (Self, usize) {
        spec.schedule = sc;
        if let Some(pos) = self
            .items
            .iter()
            .position(|(s, prev)| s.name == spec.name && *prev == sc)
        {
            return (self, pos);
        }
        let idx = self.items.len();
        self.items.push((spec, sc));
        (self, idx)
    }

    #[must_use]
    pub(super) fn def(self, spec: KernelSpec) -> (Self, usize) {
        let sc = spec.schedule;
        self.sched(spec, sc)
    }

    #[must_use]
    pub(super) fn gemm(self, ta: bool, tb: bool, acc: bool, sc: TileSchedule) -> (Self, usize) {
        self.sched(ops::bgemm(ta, tb, acc, sc), sc)
    }
}

#[derive(Clone, Copy)]
pub(super) struct SplitRng(pub(super) u64);

impl SplitRng {
    #[must_use]
    pub(super) fn step(self) -> (Self, u64) {
        let st = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (Self(st), z ^ (z >> 31))
    }

    #[must_use]
    pub(super) fn unit(self) -> (Self, f64) {
        let (nxt, raw) = self.step();
        let bits = (raw >> 11) as f64;
        (nxt, (bits + 0.5) / 9_007_199_254_740_992.0)
    }

    #[must_use]
    pub(super) fn normal(self, std: f32) -> (Self, f32) {
        let (s1, u1_raw) = self.unit();
        let (s2, u2) = s1.unit();
        let u1 = u1_raw.max(1.0e-12);
        let r = Real::sqrt(-2.0 * Real::ln(u1));
        let th = core::f64::consts::TAU * u2;
        (s2, (r * Real::cos(th)) as f32 * std)
    }

    #[must_use]
    pub(super) fn normals(mut self, len: usize, std: f32) -> (Self, Vec<f32>) {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let (nxt, v) = self.normal(std);
            self = nxt;
            out.push(v);
        }
        (self, out)
    }
}

/// Active candidate shortlist, Horvitz-Thompson / Gumbel-Top-K log-inclusion
/// offsets, local target indices, and padded CSR scatter tables for one batch.
#[derive(Clone, Debug, PartialEq)]
pub struct ShortlistBatch {
    pub cand_ids: Vec<u32>,
    pub log_q: Vec<f32>,
    pub local_labels: Vec<u32>,
    pub csr_uniq: Vec<u32>,
    pub csr_off: Vec<u32>,
    pub csr_cnt: Vec<u32>,
    pub csr_rows: Vec<u32>,
}

/// Resolves `(vocab, shortlist_cols)` for discrete softmax terminal heads,
/// guaranteeing `shortlist_cols <= vocab` and zero `[T, V]` allocations when
/// `shortlist_cols < vocab`.
pub fn shortlist_dims(head: HeadKind, rows: u32) -> Result<(u32, u32), String> {
    match head {
        HeadKind::GumbelSoftmax { vocab, k } => {
            if vocab < 2 || k == 0 || rows == 0 {
                return Err(format!(
                    "invalid GumbelSoftmax shortlist: vocab={vocab} k={k} rows={rows}"
                ));
            }
            Ok((vocab, rows.saturating_add(k).min(vocab)))
        }
        HeadKind::SampledSoftmax { vocab, shortlist } => {
            if vocab < 2 || shortlist == 0 || rows == 0 {
                return Err(format!(
                    "invalid SampledSoftmax shortlist: vocab={vocab} shortlist={shortlist} rows={rows}"
                ));
            }
            Ok((vocab, shortlist.max(rows).min(vocab)))
        }
        HeadKind::ExactSoftmax { vocab } => {
            if vocab < 2 || rows == 0 {
                return Err(format!(
                    "invalid ExactSoftmax head: vocab={vocab} rows={rows}"
                ));
            }
            Ok((vocab, vocab))
        }
        other => Err(format!(
            "shortlist readout requires discrete softmax HeadKind, got {other:?}"
        )),
    }
}

/// Samples a `shortlist`-column active candidate table (`cand_ids: [S]`,
/// `log_q: [S]`, `local_labels: [T]`, and fixed-`S` zero-atomic CSR buffers)
/// implementing Kool, van Hoof, & Welling (2019, ICML, arXiv:1903.06059, Sec.
/// 4.1 Eq. 14-15) self-normalized Horvitz-Thompson Gumbel-Top-K without
/// replacement.
pub fn sample_shortlist(
    head: HeadKind,
    labels: &[u32],
    shortlist: u32,
    seed: u64,
) -> Result<ShortlistBatch, String> {
    let vocab = head.out_dim() as usize;
    let s_cap = shortlist as usize;
    if vocab < 2 || s_cap == 0 || s_cap > vocab || labels.is_empty() {
        return Err(format!(
            "invalid sample_shortlist args: vocab={vocab} shortlist={shortlist} t={}",
            labels.len()
        ));
    }
    if matches!(head, HeadKind::ExactSoftmax { .. }) && s_cap == vocab {
        let cand_ids: Vec<u32> = (0..vocab as u32).collect();
        let log_q = vec![0.0f32; vocab];
        for &y in labels {
            if (y as usize) >= vocab {
                return Err(format!("label {y} >= vocab {vocab}"));
            }
        }
        let local_labels = labels.to_vec();
        let csr_off: Vec<u32> = (0..vocab as u32).collect();
        let csr_cnt = vec![1u32; vocab];
        let csr_rows = csr_off.clone();
        return Ok(ShortlistBatch {
            csr_uniq: cand_ids.clone(),
            cand_ids,
            log_q,
            local_labels,
            csr_off,
            csr_cnt,
            csr_rows,
        });
    }

    let mut pos_in_cand = vec![u32::MAX; vocab];
    let mut cand_ids = Vec::with_capacity(s_cap);
    let mut local_labels = Vec::with_capacity(labels.len());
    for &y in labels {
        let yi = y as usize;
        if yi >= vocab {
            return Err(format!("label {y} >= vocab {vocab}"));
        }
        let loc = if pos_in_cand[yi] != u32::MAX {
            pos_in_cand[yi]
        } else {
            if cand_ids.len() >= s_cap {
                return Err(format!(
                    "unique batch targets exceed shortlist capacity {s_cap}"
                ));
            }
            let idx = cand_ids.len() as u32;
            pos_in_cand[yi] = idx;
            cand_ids.push(y);
            idx
        };
        local_labels.push(loc);
    }

    let n_pos = cand_ids.len();
    let v_neg = vocab.saturating_sub(n_pos);
    let want_neg = match head {
        HeadKind::GumbelSoftmax { k, .. } => (k as usize).min(s_cap.saturating_sub(n_pos)),
        _ => s_cap.saturating_sub(n_pos),
    }
    .min(v_neg);

    let mut log_q = vec![0.0f32; n_pos];
    let mut rng = SplitRng(seed ^ 0x6a09_e667_f3bc_c908);

    if want_neg > 0 {
        // Under uniform non-target log-proposal `phi_v = -ln(v_neg)`,
        // Gumbel-Top-K without replacement (Kool, van Hoof, & Welling 2019,
        // Sec. 2) is identically distributed to uniform sampling without
        // replacement of `want_neg` distinct non-target items, and the
        // self-normalized Hajek Horvitz-Thompson inclusion offset (Sec. 4.1
        // Eq. 14-15) simplifies analytically to `ln(want_neg / v_neg)` (or
        // `0.0` when `want_neg >= v_neg`).
        if want_neg >= v_neg {
            for v in 0..vocab {
                if pos_in_cand[v] == u32::MAX {
                    pos_in_cand[v] = cand_ids.len() as u32;
                    cand_ids.push(v as u32);
                    log_q.push(0.0);
                }
            }
        } else {
            let lq = Real::ln((want_neg as f64) / (v_neg as f64)) as f32;
            if want_neg.saturating_mul(2) <= v_neg {
                let mut picked = 0usize;
                while picked < want_neg {
                    let (nrng, raw) = rng.step();
                    rng = nrng;
                    let v = (raw % (vocab as u64)) as usize;
                    if pos_in_cand[v] == u32::MAX {
                        pos_in_cand[v] = cand_ids.len() as u32;
                        cand_ids.push(v as u32);
                        log_q.push(lq);
                        picked += 1;
                    }
                }
            } else {
                let mut rem = Vec::with_capacity(v_neg);
                for v in 0..vocab {
                    if pos_in_cand[v] == u32::MAX {
                        rem.push(v as u32);
                    }
                }
                for i in 0..want_neg {
                    let span = rem.len() - i;
                    let (nrng, raw) = rng.step();
                    rng = nrng;
                    let j = i + ((raw % (span as u64)) as usize);
                    rem.swap(i, j);
                    cand_ids.push(rem[i]);
                    log_q.push(lq);
                }
            }
        }
    }

    let active_s = cand_ids.len();
    let mut csr_uniq = Vec::with_capacity(s_cap);
    let mut csr_off = Vec::with_capacity(s_cap);
    let mut csr_cnt = Vec::with_capacity(s_cap);
    let mut csr_rows = Vec::with_capacity(s_cap);
    for (i, &cid) in cand_ids.iter().enumerate() {
        csr_uniq.push(cid);
        csr_off.push(i as u32);
        csr_cnt.push(1);
        csr_rows.push(i as u32);
    }

    // Mask any unused padding shortlist columns (`active_s .. s_cap`) with
    // `+PAD_LOGQ` (`logit - 1e30 -> exp == 0`) and `csr_cnt = 0` so static `[T,
    // S]` plans stay exact even when duplicate targets yield `U + K < S`.
    while cand_ids.len() < s_cap {
        cand_ids.push(0);
        log_q.push(PAD_LOGQ);
    }
    while csr_uniq.len() < s_cap {
        csr_uniq.push(0);
        csr_off.push(0);
        csr_cnt.push(0);
    }
    while csr_rows.len() < s_cap {
        csr_rows.push(active_s.saturating_sub(1) as u32);
    }

    Ok(ShortlistBatch {
        cand_ids,
        log_q,
        local_labels,
        csr_uniq,
        csr_off,
        csr_cnt,
        csr_rows,
    })
}

/// PISA causal block-selection tables (`sel: [q_blocks, sel_k]`,
/// `cnt: [q_blocks]`) for single-chunk `BlockSparseAttn` / `SparseAttnPull`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PisaBatch {
    pub block_size: u32,
    pub sel_k: u32,
    pub q_blocks: u32,
    pub sel: Vec<u32>,
    pub cnt: Vec<u32>,
}

/// Synthesizes distinct causal PISA block indices (`anchor 0` + strided
/// hierarchical landmarks + local causal neighborhood ending at `qb`).
#[must_use]
pub fn local_pisa(seq: u32, raw_bs: u32, raw_selk: u32) -> PisaBatch {
    let bs = raw_bs.min(seq.div_ceil(2).max(1)).max(1);
    let q_blocks = seq.div_ceil(bs).max(1);
    let sel_k = raw_selk.min(q_blocks).max(1);
    let mut sel = vec![0u32; (q_blocks * sel_k) as usize];
    let mut cnt = Vec::with_capacity(q_blocks as usize);

    for qb in 0..q_blocks {
        let mut chosen: Vec<u32> = Vec::with_capacity(sel_k as usize);
        // Always include local causal block `qb` and global sink block `0`.
        chosen.push(qb);
        if qb > 0 && (chosen.len() as u32) < sel_k {
            chosen.push(0);
        }
        // Fill remaining slots with most-recent causal blocks + strided PISA
        // landmarks without duplicates.
        let mut b = qb;
        while b > 0 && (chosen.len() as u32) < sel_k {
            b -= 1;
            if !chosen.contains(&b) {
                chosen.push(b);
            }
        }
        chosen.sort_unstable();
        cnt.push(chosen.len() as u32);
        let row_off = (qb * sel_k) as usize;
        for (i, &blk) in chosen.iter().enumerate() {
            sel[row_off + i] = blk;
        }
    }

    PisaBatch {
        block_size: bs,
        sel_k,
        q_blocks,
        sel,
        cnt,
    }
}

/// Packed Top-K MoE expert routing & capacity-aligned tile tables for one
/// chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteBatch {
    pub off: Vec<u32>,
    pub tok: Vec<u32>,
    pub weights: Vec<f32>,
    pub tok_slots: Vec<u32>,
    pub x_tidx: Vec<u32>,
    pub r_tidx: Vec<u32>,
    pub t_msk: Vec<f32>,
}

/// Computes capacity-safe Top-K expert assignments (`0` dropped tokens) and CSR
/// expert offsets for `Pattern::RaggedGemm` + `exp_tile` weight cross-moments.
#[must_use]
pub fn build_route(tokens: &[u32], experts: u32, top_k: u32, cap: u32, layer: u32) -> RouteBatch {
    let t = tokens.len();
    let e_cnt = experts.max(1) as usize;
    let k_cnt = (top_k.max(1) as usize).min(e_cnt);
    let r_cnt = t * k_cnt;
    let cap_u = (cap as usize).max(r_cnt.div_ceil(e_cnt));

    let mut exp_counts = vec![0usize; e_cnt];
    let mut assign_exp = vec![0usize; r_cnt];
    let mut assign_w = vec![0.0f32; r_cnt];

    let mut picked = Vec::with_capacity(k_cnt);
    let mut raw_w = Vec::with_capacity(k_cnt);
    for (row, &tok_id) in tokens.iter().enumerate() {
        picked.clear();
        raw_w.clear();
        let mut w_sum = 0.0f32;
        let h_base = (tok_id as usize)
            .wrapping_mul(2654435761)
            .wrapping_add(row.wrapping_mul(40503))
            .wrapping_add((layer as usize).wrapping_mul(97));

        for m in 0..k_cnt {
            let mut cand = (h_base.wrapping_add(m.wrapping_mul(7919))) % e_cnt;
            for step in 0..e_cnt {
                let probe = (cand + step) % e_cnt;
                if !picked.contains(&probe) && exp_counts[probe] < cap_u {
                    cand = probe;
                    break;
                }
            }
            if picked.contains(&cand) || exp_counts[cand] >= cap_u {
                // Fallback: pick least-loaded expert not yet in `picked`.
                let mut best = 0usize;
                let mut best_c = usize::MAX;
                for e in 0..e_cnt {
                    if !picked.contains(&e) && exp_counts[e] < best_c {
                        best = e;
                        best_c = exp_counts[e];
                    }
                }
                cand = best;
            }
            exp_counts[cand] += 1;
            picked.push(cand);
            // Smooth positive sigmoid-like affinity score per routed slot.
            let score = 1.0f32 / (1.0f32 + 0.35f32 * (m as f32));
            raw_w.push(score);
            w_sum += score;
        }

        let inv = 1.0f32 / w_sum.max(1.0e-6);
        for m in 0..k_cnt {
            assign_exp[row * k_cnt + m] = picked[m];
            assign_w[row * k_cnt + m] = raw_w[m] * inv;
        }
    }

    let mut off = vec![0u32; e_cnt + 1];
    for e in 0..e_cnt {
        off[e + 1] = off[e] + (exp_counts[e] as u32);
    }

    let mut cur = off[..e_cnt].to_vec();
    let mut tok = vec![0u32; r_cnt];
    let mut weights = vec![0.0f32; r_cnt];
    let mut tok_slots = vec![0u32; r_cnt];

    for row in 0..t {
        for m in 0..k_cnt {
            let idx = row * k_cnt + m;
            let e = assign_exp[idx];
            let slot = cur[e] as usize;
            cur[e] += 1;
            tok[slot] = row as u32;
            weights[slot] = assign_w[idx];
            tok_slots[idx] = slot as u32;
        }
    }

    let ec = e_cnt * cap_u;
    let mut x_tidx = vec![0u32; ec];
    let mut r_tidx = vec![0u32; ec];
    let mut t_msk = vec![0.0f32; ec];
    for e in 0..e_cnt {
        let st = off[e] as usize;
        let en = off[e + 1] as usize;
        let cnt = (en - st).min(cap_u);
        for l in 0..cnt {
            let at = e * cap_u + l;
            let p = st + l;
            r_tidx[at] = p as u32;
            x_tidx[at] = tok[p];
            t_msk[at] = 1.0;
        }
    }

    RouteBatch {
        off,
        tok,
        weights,
        tok_slots,
        x_tidx,
        r_tidx,
        t_msk,
    }
}

/// Expert capacity per tile `ceil(2 * routed_rows / E)` clamped to `[1, R]`,
/// keeping `E * cap = O(chunk_rows)` independent of total expert count `E`.
#[must_use]
pub(super) const fn expert_cap(routed_rows: u32, experts: u32) -> u32 {
    let e = if experts == 0 { 1 } else { experts };
    let base = routed_rows.div_ceil(e).saturating_mul(2);
    if base > routed_rows {
        routed_rows
    } else if base == 0 {
        1
    } else {
        base
    }
}

// =========================================================================
// Optimization & Architecture Lowering Helpers
// =========================================================================

/// Hyperparameters for [`lower_readout`], [`lower_mhc`], and `lower_stream`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MhcCfg {
    pub mode: OptMode,
    pub pull: PullMode,
    pub prox: Option<ProxKind>,
    pub prox_gamma: f32,
    pub prox_gp: f32,
    pub prox_tau: f32,
    pub kacz_rows: u32,
    pub kacz_iters: u32,
    pub polar_steps: u32,
    pub kron_rank: u32,
    pub spd_steps: u32,
    pub ridge: f32,
    pub momentum: f32,
    pub mnd_beta: f32,
    pub decay: f32,
    pub gh_sigma: f32,
    pub embed_beta: f32,
    pub embed_ridge: f32,
    pub guard_beta: f32,
    pub guard_spike: f32,
    pub guard_floor: f32,
    pub gemm_dtype: Option<DType>,
}

impl Default for MhcCfg {
    fn default() -> Self {
        Self {
            mode: OptMode::Polya,
            pull: PullMode::Expect,
            prox: Some(ProxKind::Clamp),
            prox_gamma: 1.0,
            prox_gp: 4.0,
            prox_tau: 0.15,
            kacz_rows: 16,
            kacz_iters: 2,
            polar_steps: 5,
            kron_rank: 8,
            spd_steps: 12,
            ridge: DUAL_RIDGE,
            momentum: 0.9,
            mnd_beta: 0.9,
            decay: 0.0,
            gh_sigma: 0.05,
            embed_beta: 0.9,
            embed_ridge: 1.0e-2,
            guard_beta: 0.9,
            guard_spike: 2.5,
            guard_floor: 0.5,
            gemm_dtype: None,
        }
    }
}

impl MhcCfg {
    #[must_use]
    pub const fn with_prox(mut self, kind: ProxKind) -> Self {
        self.prox = Some(kind);
        self
    }
}

/// Persistent SSA handles for one dense linear operator (`W_qkv`, `W_out`) or
/// flattened expert stack (`W_gu`, `W_dn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseSlots {
    /// Effective update rule for this parameter group.
    pub mode: OptMode,
    /// Number of independently conditioned matrices in this weight buffer.
    pub matrices: u32,
    pub in_dim: u32,
    pub out_dim: u32,
    pub residual: bool,
    pub w: ValId,
    pub mom: ValId,
    pub prec: Option<ValId>,
    pub row_v: Option<ValId>,
    pub col_v: Option<ValId>,
    pub spike_l: Option<SpikeSlots>,
    pub spike_r: Option<SpikeSlots>,
    pub rmt: Option<RmtSlots>,
    pub kacz: Option<ValId>,
}

/// Persistent SSA handles for shortlist / Gumbel-Top-K readout tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortSlots {
    pub vocab: u32,
    pub shortlist: u32,
    pub cand_ids: ValId,
    pub log_q: ValId,
    pub local_labels: ValId,
    pub csr_uniq: ValId,
    pub csr_off: ValId,
    pub csr_cnt: ValId,
    pub csr_rows: ValId,
}

/// Persistent SSA handles for YaRN RoPE and PISA block-sparse index tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PisaSlots {
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub block_size: u32,
    pub sel_k: u32,
    pub q_blocks: u32,
    pub ht_h: ValId,
    pub ht_t: ValId,
    pub kv_h: ValId,
    pub kv_t: ValId,
    pub pair_c: ValId,
    pub pair_s: ValId,
    pub rcos: ValId,
    pub rsin: ValId,
    pub d_h: ValId,
    pub d_c: ValId,
    pub ckind: ValId,
    pub chead: ValId,
    pub cdim: ValId,
    pub cpair: ValId,
    pub cisgn: ValId,
    pub sel: ValId,
    pub cnt: ValId,
}

/// Persistent SSA handles for one routed Top-K SwiGLU MoE block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeSlots {
    pub experts: u32,
    pub top_k: u32,
    pub ffn: u32,
    pub cap: u32,
    pub off: ValId,
    pub tok: ValId,
    pub id_tok: ValId,
    pub weights: ValId,
    pub tok_slots: ValId,
    pub x_tidx: ValId,
    pub r_tidx: ValId,
    pub t_msk: ValId,
    pub w_gu: DenseSlots,
    pub w_dn: DenseSlots,
}

/// Persistent SSA handles for one `mHC4` layer (PISA Attention + Routed MoE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSlots {
    pub attn_norm: ValId,
    pub qkv: DenseSlots,
    pub out: DenseSlots,
    pub moe_norm: ValId,
    pub moe: MoeSlots,
}

pub(super) fn alloc_dense(
    b: PlanBuilder,
    matrices: u32,
    in_dim: u32,
    out_dim: u32,
    residual: bool,
    mode: OptMode,
    with_kacz: bool,
    kron_rank: u32,
) -> Result<(PlanBuilder, DenseSlots), String> {
    let vw = make_view(&[u64::from(in_dim), u64::from(out_dim)], "dn_w")?;
    let vr = make_view(&[u64::from(in_dim)], "dn_r")?;
    let vc = make_view(&[u64::from(out_dim)], "dn_c")?;
    let (b, w) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, mom) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, prec) = if matches!(mode, OptMode::Polya) {
        let (b, p) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        (b, Some(p))
    } else {
        (b, None)
    };
    let (b, row_v, col_v) = if matches!(mode, OptMode::MndDiag | OptMode::MndPolar) {
        let (b, rv) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let (b, cv) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        (b, Some(rv), Some(cv))
    } else {
        (b, None, None)
    };
    let (b, spike_l, spike_r) = if matches!(mode, OptMode::KronPolar) {
        let (b, sl) = alloc_spike(b, in_dim, kron_rank)?;
        let (b, sr) = alloc_spike(b, out_dim, kron_rank)?;
        (b, Some(sl), Some(sr))
    } else if matches!(mode, OptMode::NewtonPolar) {
        let (b, sl) = alloc_spike(b, in_dim, kron_rank)?;
        (b, Some(sl), None)
    } else {
        (b, None, None)
    };
    let (b, rmt) = if matches!(mode, OptMode::RmtPolar) {
        let (b, slot) = alloc_rmt(b, matrices, in_dim / matrices, out_dim, kron_rank)?;
        (b, Some(slot))
    } else {
        (b, None)
    };
    let (b, kacz) = if with_kacz {
        let vb = make_view(&[u64::from(out_dim), u64::from(in_dim)], "dn_kz")?;
        let (b, kz) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
        (b, Some(kz))
    } else {
        (b, None)
    };
    Ok((
        b,
        DenseSlots {
            mode,
            matrices,
            in_dim,
            out_dim,
            residual,
            w,
            mom,
            prec,
            row_v,
            col_v,
            spike_l,
            spike_r,
            rmt,
            kacz,
        },
    ))
}

pub(super) fn init_dense<T: Target>(
    st: &mut State<T>,
    rng: SplitRng,
    slot: DenseSlots,
    layers: u32,
) -> Result<SplitRng, T::Err> {
    let base = (1.0 / Real::sqrt(f64::from(slot.in_dim.max(1)))) as f32;
    let res_scale = (1.0 / Real::sqrt(2.0 * f64::from(layers.max(1)))) as f32;
    let std = if slot.residual {
        base * res_scale
    } else {
        base
    };
    let (nrng, w) = rng.normals((slot.in_dim as usize) * (slot.out_dim as usize), std);
    st.write_f32(slot.w, &w)?;
    if let Some(p) = slot.prec {
        st.write_f32(p, &vec![1.0f32; slot.out_dim as usize])?;
    }
    if let Some(rv) = slot.row_v {
        st.write_f32(rv, &vec![0.0f32; slot.in_dim as usize])?;
    }
    if let Some(cv) = slot.col_v {
        st.write_f32(cv, &vec![0.0f32; slot.out_dim as usize])?;
    }
    if let Some(sl) = slot.spike_l {
        init_spike(st, sl)?;
    }
    if let Some(sr) = slot.spike_r {
        init_spike(st, sr)?;
    }
    if let Some(rmt) = slot.rmt {
        init_rmt(st, rmt)?;
    }
    Ok(nrng)
}

pub(super) fn alloc_shortlist(
    b: PlanBuilder,
    rows: u32,
    vocab: u32,
    shortlist: u32,
) -> Result<(PlanBuilder, ShortSlots), String> {
    let vs = make_view(&[u64::from(shortlist)], "sh_s")?;
    let vt = make_view(&[u64::from(rows)], "sh_t")?;
    let (b, cand_ids) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, log_q) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, local_labels) = b.persistent(BlockLayout::f32(), vt, Sharding::Replicated);
    let (b, csr_uniq) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, csr_off) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, csr_cnt) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    let (b, csr_rows) = b.persistent(BlockLayout::f32(), vs, Sharding::Replicated);
    Ok((
        b,
        ShortSlots {
            vocab,
            shortlist,
            cand_ids,
            log_q,
            local_labels,
            csr_uniq,
            csr_off,
            csr_cnt,
            csr_rows,
        },
    ))
}

pub(super) fn write_shortlist<T: Target>(
    st: &mut State<T>,
    slots: ShortSlots,
    batch: &ShortlistBatch,
) -> Result<(), T::Err> {
    st.write_u32(slots.cand_ids, &batch.cand_ids)?;
    st.write_f32(slots.log_q, &batch.log_q)?;
    st.write_u32(slots.local_labels, &batch.local_labels)?;
    st.write_u32(slots.csr_uniq, &batch.csr_uniq)?;
    st.write_u32(slots.csr_off, &batch.csr_off)?;
    st.write_u32(slots.csr_cnt, &batch.csr_cnt)?;
    st.write_u32(slots.csr_rows, &batch.csr_rows)
}

/// Sum the row energies within each independent matrix.
pub(super) fn block_sum() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    KernelSpec {
        name: "block_sum",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    }
}

fn block_rnorm() -> KernelSpec {
    use crate::semantics::ir::uop::{UnOp, sp};
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let inv = Expr::un(
        UnOp::Rsqrt,
        Expr::add(Expr::load(1, Expr::Row), Expr::Param(0)),
    );
    KernelSpec {
        name: "block_rnorm",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, Expr::mul(Expr::mat(0), inv))],
        },
    }
}

pub(super) fn emit_frob(
    b: PlanBuilder,
    bag: SpecSet,
    batch: u32,
    m: u32,
    n: u32,
    eps: f32,
    src: ValId,
) -> Result<(PlanBuilder, SpecSet, ValId), String> {
    let (bag, s_rssq) = bag.def(row_ssq());
    let (bag, s_vsum) = bag.def(block_sum());
    let (bag, s_rn) = bag.def(block_rnorm());
    let rows = batch.checked_mul(m).ok_or("polar row count overflow")?;
    let elements = m.checked_mul(n).ok_or("polar matrix size overflow")?;
    let vr = make_view(&[u64::from(rows)], "fn_r")?;
    let v1 = make_view(&[u64::from(batch)], "fn_1")?;
    let vm = make_view(&[u64::from(rows), u64::from(n)], "fn_m")?;
    let (nb, r_ssq) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
    let (nb, ssq) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
    let (nb, dst) = nb.scratch(BlockLayout::f32(), vm, ArenaLane::Compute);
    let nb = nb
        .step(kstep(
            "row_ssq",
            s_rssq,
            vec![("m", rows), ("n", n)],
            vec![],
            vec![src],
            vec![r_ssq],
            true,
        ))
        .step(kstep(
            "block_sum",
            s_vsum,
            vec![("m", batch), ("n", m)],
            vec![],
            vec![r_ssq],
            vec![ssq],
            true,
        ))
        .step(kstep(
            "block_rnorm",
            s_rn,
            vec![("m", batch), ("n", elements)],
            vec![eps],
            vec![src, ssq],
            vec![dst],
            true,
        ));
    Ok((nb, bag, dst))
}

#[allow(clippy::too_many_arguments)]
fn emit_polar(
    b: PlanBuilder,
    mut bag: SpecSet,
    casts: &mut CastCache,
    sched: TileSchedule,
    gemm_dt: Option<DType>,
    batch: u32,
    m: u32,
    n: u32,
    src: ValId,
    steps: u32,
) -> Result<(PlanBuilder, SpecSet, ValId), String> {
    let (mut b, nbag, mut x) = emit_frob(b, bag, batch, m, n, MEQ_FLOOR, src)?;
    bag = nbag;
    let (nbag, s_ax) = bag.def(ops::axpby());
    bag = nbag;

    let rows = batch.checked_mul(m).ok_or("polar row count overflow")?;
    let v_x = make_view(&[u64::from(rows), u64::from(n)], "pl_x")?;
    let tall = m > n;
    let g_dim = if tall { n } else { m };
    let gram_rows = batch.checked_mul(g_dim).ok_or("polar Gram size overflow")?;
    let v_g = make_view(&[u64::from(gram_rows), u64::from(g_dim)], "pl_g")?;

    for poly in POLAR
        .iter()
        .take(steps.clamp(1, POLAR.len() as u32) as usize)
    {
        let (ca, cb, cc) = (poly.a, poly.b, poly.c);
        let (nb, a_mat) = b.scratch(BlockLayout::f32(), v_g, ArenaLane::Compute);
        let (nb, a2_mat) = nb.scratch(BlockLayout::f32(), v_g, ArenaLane::Compute);
        let (nb, b_mat) = nb.scratch(BlockLayout::f32(), v_g, ArenaLane::Compute);
        let (nb, bx) = nb.scratch(BlockLayout::f32(), v_x, ArenaLane::Compute);
        let (nb, x_nxt) = nb.scratch(BlockLayout::f32(), v_x, ArenaLane::Compute);
        let (nb, items) = if tall {
            mhc_gemm(
                nb, bag.items, casts, sched, gemm_dt, true, false, 1.0, batch, n, n, m, x, x, a_mat,
            )?
        } else {
            mhc_gemm(
                nb, bag.items, casts, sched, gemm_dt, false, true, 1.0, batch, m, m, n, x, x, a_mat,
            )?
        };
        let (nb, items) = mhc_gemm(
            nb, items, casts, sched, gemm_dt, false, false, 1.0, batch, g_dim, g_dim, g_dim, a_mat,
            a_mat, a2_mat,
        )?;
        let nb = nb.step(kstep(
            "axpby",
            s_ax,
            vec![("m", gram_rows), ("n", g_dim)],
            vec![cb, cc, 0.0],
            vec![a_mat, a2_mat],
            vec![b_mat],
            true,
        ));
        let (nb, items) = if tall {
            mhc_gemm(
                nb, items, casts, sched, gemm_dt, false, false, 1.0, batch, m, n, n, x, b_mat, bx,
            )?
        } else {
            mhc_gemm(
                nb, items, casts, sched, gemm_dt, false, false, 1.0, batch, m, n, m, b_mat, x, bx,
            )?
        };
        bag = SpecSet { items };
        b = nb.step(kstep(
            "axpby",
            s_ax,
            vec![("m", rows), ("n", n)],
            vec![ca, 1.0, 0.0],
            vec![x, bx],
            vec![x_nxt],
            true,
        ));
        x = x_nxt;
    }
    Ok((b, bag, x))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dense_step(
    mut b: PlanBuilder,
    mut bag: SpecSet,
    casts: &mut CastCache,
    sched: TileSchedule,
    slot: DenseSlots,
    grad: ValId,
    acts: Option<(ValId, ValId, u32)>,
    cfg: MhcCfg,
    ctrl: ValId,
    gscale: ValId,
) -> Result<(PlanBuilder, SpecSet), String> {
    let (m, n) = (slot.in_dim, slot.out_dim);
    let vw = make_view(&[u64::from(m), u64::from(n)], "ds_w")?;
    let vr = make_view(&[u64::from(m)], "ds_r")?;
    let vc = make_view(&[u64::from(n)], "ds_c")?;
    let v1 = make_view(&[1], "ds_1")?;

    if slot.mode == OptMode::Polya {
        let p0 = slot.prec.ok_or("Polya update requires precision state")?;
        let (nbag, s_csq) = bag.def(col_sqema());
        let (nbag, s_gp) = nbag.def(gated_polya());
        let (nb, bp) = b.scratch(BlockLayout::f32(), vc, ArenaLane::Compute);
        let (nb, p1) = nb.linear(p0)?;
        let (nb, w1) = nb.linear(slot.w)?;
        let (nb, m1) = nb.linear(slot.mom)?;
        return Ok((
            nb.step(kstep(
                "col_sqema",
                s_csq,
                vec![("n", n), ("m", m)],
                vec![cfg.mnd_beta],
                vec![grad, p0, gscale],
                vec![bp, p1],
                true,
            ))
            .step(kstep(
                "gated_polya",
                s_gp,
                vec![("m", m), ("n", n)],
                vec![
                    cfg.momentum,
                    cfg.ridge.max(1.0e-4),
                    CTRL_LR as f32,
                    cfg.decay,
                ],
                vec![slot.w, slot.mom, grad, p1, ctrl, gscale],
                vec![w1, m1],
                true,
            )),
            nbag,
        ));
    }

    let mnd_state = if let (Some(rv0), Some(cv0)) = (slot.row_v, slot.col_v) {
        let (nbag, s_mr) = bag.def(mnd_grows());
        let (nbag, s_mc) = nbag.def(mnd_gcols());
        let (nbag, s_vs) = nbag.def(vec_sum());
        bag = nbag;
        let mscale = (1.0 - cfg.momentum).max(0.0);
        let (nb, brv) = b.scratch(BlockLayout::f32(), vr, ArenaLane::Compute);
        let (nb, bcv) = nb.scratch(BlockLayout::f32(), vc, ArenaLane::Compute);
        let (nb, rv1) = nb.linear(rv0)?;
        let (nb, cv1) = nb.linear(cv0)?;
        let (nb, rm) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
        let (nb, cm) = nb.scratch(BlockLayout::f32(), v1, ArenaLane::Compute);
        b = nb
            .step(kstep(
                "mnd_grows",
                s_mr,
                vec![("m", m), ("n", n)],
                vec![cfg.mnd_beta, mscale],
                vec![grad, slot.mom, rv0, gscale],
                vec![brv, rv1],
                true,
            ))
            .step(kstep(
                "mnd_gcols",
                s_mc,
                vec![("n", n), ("m", m)],
                vec![cfg.mnd_beta, mscale],
                vec![grad, slot.mom, cv0, gscale],
                vec![bcv, cv1],
                true,
            ))
            .step(kstep(
                "vec_sum",
                s_vs,
                vec![("n", m)],
                vec![1.0 / (m as f32)],
                vec![rv1],
                vec![rm],
                true,
            ))
            .step(kstep(
                "vec_sum",
                s_vs,
                vec![("n", n)],
                vec![1.0 / (n as f32)],
                vec![cv1],
                vec![cm],
                true,
            ));
        Some((rv1, cv1, rm, cm))
    } else {
        None
    };

    let (nbag, s_mom) = bag.def(gated_mom());
    bag = nbag;
    let (nb, m1) = b.linear(slot.mom)?;
    let (nb, upd0) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
    b = nb.step(kstep(
        "gated_mom",
        s_mom,
        vec![("m", m), ("n", n)],
        vec![cfg.momentum],
        vec![grad, slot.mom, gscale],
        vec![m1, upd0],
        true,
    ));

    let matrix_rows = m / slot.matrices;
    let aspect = Real::sqrt(f64::from(n) / f64::from(matrix_rows.max(1))) as f32;
    let (final_upd, gain) = match (slot.mode, mnd_state) {
        (OptMode::MndPolar, Some((rv1, cv1, rm, cm))) => {
            let (nbag, s_ma) = bag.def(mnd_apply());
            let (nb, pre) = b.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            let nb = nb.step(kstep(
                "mnd_apply",
                s_ma,
                vec![("m", m), ("n", n)],
                vec![MND_EPS],
                vec![upd0, rv1, cv1, rm, cm],
                vec![pre],
                true,
            ));
            let (nb, nbag, pol) = emit_polar(
                nb,
                nbag,
                casts,
                sched,
                cfg.gemm_dtype,
                1,
                m,
                n,
                pre,
                cfg.polar_steps,
            )?;
            let (nb, post) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            b = nb.step(kstep(
                "mnd_apply",
                s_ma,
                vec![("m", m), ("n", n)],
                vec![MND_EPS],
                vec![pol, rv1, cv1, rm, cm],
                vec![post],
                true,
            ));
            bag = nbag;
            (post, aspect)
        }
        (OptMode::MndDiag, Some((rv1, cv1, rm, cm))) => {
            let (nbag, s_ma) = bag.def(mnd_apply());
            let (nb, s1) = b.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            let (nb, s2) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            let nb = nb
                .step(kstep(
                    "mnd_apply",
                    s_ma,
                    vec![("m", m), ("n", n)],
                    vec![MND_EPS],
                    vec![upd0, rv1, cv1, rm, cm],
                    vec![s1],
                    true,
                ))
                .step(kstep(
                    "mnd_apply",
                    s_ma,
                    vec![("m", m), ("n", n)],
                    vec![MND_EPS],
                    vec![s1, rv1, cv1, rm, cm],
                    vec![s2],
                    true,
                ));
            let rms_gain = Real::sqrt(f64::from(m.min(n).max(1))) as f32;
            let (nbag, s_ax) = nbag.def(ops::axpby());
            let (nb, nbag, u_unit) = emit_frob(nb, nbag, 1, m, n, MEQ_FLOOR, s2)?;
            let (nb, scaled) = nb.scratch(BlockLayout::f32(), vw, ArenaLane::Compute);
            b = nb.step(kstep(
                "axpby",
                s_ax,
                vec![("m", m), ("n", n)],
                vec![rms_gain, 0.0, 0.0],
                vec![u_unit, u_unit],
                vec![scaled],
                true,
            ));
            bag = nbag;
            (scaled, aspect)
        }
        (OptMode::RmtPolar, _) if slot.rmt.is_some() => {
            let rmt = slot.rmt.unwrap();
            let (nb, items, u_out) = rmt_polar(
                b,
                bag.items,
                sched,
                cfg.gemm_dtype,
                matrix_rows,
                n,
                rmt,
                upd0,
                gscale,
            )?;
            b = nb;
            bag = SpecSet { items };
            (u_out, aspect)
        }
        (OptMode::KronPolar | OptMode::NewtonPolar, _)
            if slot.spike_l.is_some() && acts.is_some() =>
        {
            let sp_l = slot.spike_l.unwrap();
            let (x_act, dy, seq) = acts.unwrap();
            let (nb, items, unit) = spike_pull(
                b,
                bag.items,
                sched,
                m,
                n,
                seq,
                sp_l,
                slot.spike_r,
                x_act,
                dy,
                upd0,
                cfg.mnd_beta,
                cfg.ridge,
                gscale,
            )?;
            b = nb;
            bag = SpecSet { items };
            let frob_gain = aspect * (Real::sqrt(f64::from(m.min(n).max(1))) as f32);
            (unit, frob_gain)
        }
        (OptMode::Polar, _) => {
            let (nb, nbag, pol) = emit_polar(
                b,
                bag,
                casts,
                sched,
                cfg.gemm_dtype,
                slot.matrices,
                matrix_rows,
                n,
                upd0,
                cfg.polar_steps,
            )?;
            b = nb;
            bag = nbag;
            (pol, aspect)
        }
        (OptMode::KronDiag, _) => return Err("kron-diag is unsupported for mHC4".into()),
        (mode, _) => {
            return Err(format!(
                "missing optimizer state or activations for {mode:?}"
            ));
        }
    };

    let (bag, s_gs) = bag.def(gated_step());
    let (nb, w1) = b.linear(slot.w)?;
    Ok((
        nb.step(kstep(
            "gated_step",
            s_gs,
            vec![("m", m), ("n", n)],
            vec![CTRL_LR as f32, cfg.decay, gain],
            vec![slot.w, final_upd, ctrl, gscale],
            vec![w1],
            true,
        )),
        bag,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn kacz_pull(
    mut b: PlanBuilder,
    mut bag: SpecSet,
    sched: TileSchedule,
    seq: u32,
    in_dim: u32,
    out_dim: u32,
    r: u32,
    iters: u32,
    spd_steps: u32,
    ridge: f32,
    x_act: ValId,
    y_act: ValId,
    dy: ValId,
    b_root: ValId,
    ridx: &[ValId],
    gscale: ValId,
) -> Result<(PlanBuilder, SpecSet, ValId), String> {
    let (nbag, s_gather) = bag.def(row_gather());
    let (nbag, s_cmean) = nbag.def(col_mean());
    let (nbag, s_smean) = nbag.def(sub_mean());
    let (nbag, s_ax) = nbag.def(ops::axpby());
    let (nbag, s_spd) = nbag.def(ops::spd_tiny(TileSchedule::default()));
    let (nbag, s_gadd) = nbag.def(gated_add());
    let (nbag, s_nn) = nbag.gemm(false, false, false, sched);
    let (nbag, s_nt) = nbag.gemm(false, true, false, sched);
    let (nbag, s_tn) = nbag.gemm(true, false, false, sched);
    bag = nbag;

    let v_xr = make_view(&[u64::from(r), u64::from(in_dim)], "kz_xr")?;
    let v_yr = make_view(&[u64::from(r), u64::from(out_dim)], "kz_yr")?;
    let v_rr = make_view(&[u64::from(r), u64::from(r)], "kz_rr")?;
    let v_in = make_view(&[u64::from(in_dim)], "kz_in")?;
    let v_out = make_view(&[u64::from(out_dim)], "kz_out")?;
    let v_db = make_view(&[u64::from(out_dim), u64::from(in_dim)], "kz_db")?;
    let v_dx = make_view(&[u64::from(seq), u64::from(in_dim)], "kz_dx")?;
    let inv_r = 1.0 / (r.max(1) as f32);

    let mut b_cur = b_root;
    for it in 0..iters.max(1) as usize {
        let ri = ridx[it % ridx.len()];
        let (nb, xs_raw) = b.scratch(BlockLayout::f32(), v_xr, ArenaLane::Compute);
        let (nb, ys_raw) = nb.scratch(BlockLayout::f32(), v_yr, ArenaLane::Compute);
        let mut nb = nb
            .step(kstep(
                "row_gather",
                s_gather,
                vec![("r", r), ("t", seq), ("n", in_dim)],
                vec![],
                vec![x_act, ri],
                vec![xs_raw],
                true,
            ))
            .step(kstep(
                "row_gather",
                s_gather,
                vec![("r", r), ("t", seq), ("n", out_dim)],
                vec![],
                vec![y_act, ri],
                vec![ys_raw],
                true,
            ));
        let (xs, ys) = if it > 0 && r >= 2 {
            let (t0, xm) = nb.scratch(BlockLayout::f32(), v_in, ArenaLane::Compute);
            let (t0, ym) = t0.scratch(BlockLayout::f32(), v_out, ArenaLane::Compute);
            let (t0, xc) = t0.scratch(BlockLayout::f32(), v_xr, ArenaLane::Compute);
            let (t0, yc) = t0.scratch(BlockLayout::f32(), v_yr, ArenaLane::Compute);
            nb = t0
                .step(kstep(
                    "col_mean",
                    s_cmean,
                    vec![("n", in_dim), ("r", r)],
                    vec![inv_r],
                    vec![xs_raw],
                    vec![xm],
                    true,
                ))
                .step(kstep(
                    "col_mean",
                    s_cmean,
                    vec![("n", out_dim), ("r", r)],
                    vec![inv_r],
                    vec![ys_raw],
                    vec![ym],
                    true,
                ))
                .step(kstep(
                    "sub_mean",
                    s_smean,
                    vec![("r", r), ("n", in_dim)],
                    vec![],
                    vec![xs_raw, xm],
                    vec![xc],
                    true,
                ))
                .step(kstep(
                    "sub_mean",
                    s_smean,
                    vec![("r", r), ("n", out_dim)],
                    vec![],
                    vec![ys_raw, ym],
                    vec![yc],
                    true,
                ));
            (xc, yc)
        } else {
            (xs_raw, ys_raw)
        };
        let (nb, u_sub) = nb.scratch(BlockLayout::f32(), v_yr, ArenaLane::Compute);
        let (nb, res) = nb.scratch(BlockLayout::f32(), v_yr, ArenaLane::Compute);
        let (nb, grr) = nb.scratch(BlockLayout::f32(), v_rr, ArenaLane::Compute);
        let (nb, qrr) = nb.scratch(BlockLayout::f32(), v_rr, ArenaLane::Compute);
        let (nb, kinv) = nb.scratch(BlockLayout::f32(), v_rr, ArenaLane::Compute);
        let (nb, w_sol) = nb.scratch(BlockLayout::f32(), v_xr, ArenaLane::Compute);
        let (nb, db) = nb.scratch(BlockLayout::f32(), v_db, ArenaLane::Compute);
        let (nb, b_next) = nb.linear(b_cur)?;
        b = nb
            .step(kstep(
                "bgemm_nt",
                s_nt,
                vec![("batch", 1), ("m", r), ("n", out_dim), ("k", in_dim)],
                vec![1.0],
                vec![xs, b_cur],
                vec![u_sub],
                true,
            ))
            .step(kstep(
                "bgemm_nt",
                s_nt,
                vec![("batch", 1), ("m", r), ("n", r), ("k", in_dim)],
                vec![1.0],
                vec![xs, xs],
                vec![grr],
                true,
            ))
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", r), ("n", out_dim)],
                vec![1.0, -1.0, 0.0],
                vec![ys, u_sub],
                vec![res],
                true,
            ))
            .step(kstep(
                "spd_tiny",
                s_spd,
                vec![("batch", 1), ("dim", r), ("steps", spd_steps.max(1))],
                vec![ridge, 1.0e-5],
                vec![grr],
                vec![qrr, kinv],
                true,
            ))
            .step(kstep(
                "bgemm_nn",
                s_nn,
                vec![("batch", 1), ("m", r), ("n", in_dim), ("k", r)],
                vec![1.0],
                vec![kinv, xs],
                vec![w_sol],
                true,
            ))
            .step(kstep(
                "bgemm_tn",
                s_tn,
                vec![("batch", 1), ("m", out_dim), ("n", in_dim), ("k", r)],
                vec![1.0],
                vec![res, w_sol],
                vec![db],
                true,
            ))
            .step(kstep(
                "gated_add",
                s_gadd,
                vec![("m", out_dim), ("n", in_dim)],
                vec![],
                vec![b_cur, db, gscale],
                vec![b_next],
                true,
            ));
        b_cur = b_next;
    }

    let (nb, dx) = b.scratch(BlockLayout::f32(), v_dx, ArenaLane::Compute);
    let nb = nb.step(kstep(
        "bgemm_nn",
        s_nn,
        vec![("batch", 1), ("m", seq), ("n", in_dim), ("k", out_dim)],
        vec![1.0],
        vec![dy, b_cur],
        vec![dx],
        true,
    ));
    Ok((nb, bag, dx))
}

// =========================================================================
// Standalone Shortlist / Gumbel-Top-K Readout Plan (`ReadoutPlan`)
// =========================================================================

/// Persistent SSA handles exposed by [`lower_readout`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadoutSlots {
    pub x_in: ValId,
    pub ctrl: ValId,
    pub g_ema: ValId,
    pub g_bk: ValId,
    pub g_scale: ValId,
    pub g_acc: ValId,
    pub nll: ValId,
    pub dh_out: ValId,
    pub norm_w: ValId,
    pub embed: ValId,
    pub emb_mom: ValId,
    pub emb_prec: ValId,
    pub short: ShortSlots,
}

/// Compiled shortlist / Gumbel-Top-K (`K = 8`) readout training plan with
/// strictly `0` `[T, V]` allocations.
#[derive(Clone, Debug)]
pub struct ReadoutPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: ReadoutSlots,
    pub eval_steps: usize,
    pub rows: u32,
    pub dim: u32,
    pub head: HeadKind,
}

/// Lowers a trainable RMSNorm + shortlist / `GumbelSoftmax { vocab, k }`
/// readout (`embed_gather` -> `h_fin @ sub_emb^T - log_q` -> `lse_max` +
/// `lse_row` + `nll_loss` + `softmax_delta` -> `dh` & `g_sub` -> zero-atomic
/// `ops::lbl_accum` -> `col_sqema` + `gated_polya`) into one pure SSA
/// [`CompiledPlan`].
pub fn lower_readout(
    rows: u32,
    dim: u32,
    head: HeadKind,
    cfg: MhcCfg,
    sched: TileSchedule,
) -> Result<ReadoutPlan, String> {
    if rows == 0 || dim == 0 {
        return Err(format!("lower_readout invalid dims: rows={rows} dim={dim}"));
    }
    let (vocab, s) = shortlist_dims(head, rows)?;
    let (t, d, v) = (rows, dim, vocab);
    let inv_t = 1.0 / (t as f32);
    let inv_d = 1.0 / (d as f32);

    let v_td = make_view(&[u64::from(t), u64::from(d)], "ro_td")?;
    let v_sd = make_view(&[u64::from(s), u64::from(d)], "ro_sd")?;
    let v_ts = make_view(&[u64::from(t), u64::from(s)], "ro_ts")?;
    let v_vd = make_view(&[u64::from(v), u64::from(d)], "ro_vd")?;
    let v_dv = make_view(&[u64::from(d), u64::from(v)], "ro_dv")?;
    let v_t = make_view(&[u64::from(t)], "ro_t")?;
    let v_d = make_view(&[u64::from(d)], "ro_d")?;
    let v_1 = make_view(&[1], "ro_1")?;
    let v_c = make_view(&[CTRL_LEN as u64], "ro_ctrl")?;

    let (b, x_in) = PlanBuilder::new("gumbel_readout").persistent(
        BlockLayout::f32(),
        v_td,
        Sharding::Replicated,
    );
    let (b, ctrl) = b.persistent(BlockLayout::f32(), v_c, Sharding::Replicated);
    let (b, g_ema0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_bk0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_scale0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_acc0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, nll0) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, dh_out0) = b.persistent(BlockLayout::f32(), v_td, Sharding::Replicated);
    let (b, norm_w0) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, embed0) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, emb_mom0) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, emb_prec0) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, short) = alloc_shortlist(b, t, v, s)?;

    let bag = SpecSet::new();
    let (bag, s_eg) = bag.def(ops::embed_gather());
    let (bag, s_rms) = bag.def(ops::rms_norm());
    let (bag, s_nt) = bag.gemm(false, true, false, sched);
    let (bag, s_nn) = bag.gemm(false, false, false, sched);
    let (bag, s_tn) = bag.gemm(true, false, false, sched);
    let (bag, s_loff) = bag.def(logit_offset());
    let (bag, s_lmax) = bag.def(ops::lse_max());
    let (bag, s_lrow) = bag.def(ops::lse_row());
    let (bag, s_nll) = bag.def(ops::nll_loss());
    let (bag, s_vsum) = bag.def(vec_sum());
    let (bag, s_guard) = bag.def(belief::ctrl_guard("ctrl_guard"));
    let (bag, s_sdel) = bag.def(ops::softmax_delta());
    let (bag, s_zero) = bag.def(zero_mat());
    let (bag, s_csr) = bag.def(ops::lbl_accum());
    let (bag, s_flip) = bag.def(mat_flip());
    let (bag, s_csq) = bag.def(col_sqema());
    let (bag, s_gp) = bag.def(gated_polya());
    let (bag, s_rmst) = bag.def(ops::rms_tangent());
    let (bag, s_ng) = bag.def(norm_grad());
    let (bag, s_gn) = bag.def(gated_norm());

    let (b, f_ss) = b.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (b, h_fin) = b.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (b, sub_emb) = b.scratch(BlockLayout::f32(), v_sd, ArenaLane::Compute);
    let (b, raw_s) = b.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (b, logits_s) = b.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (b, lmax) = b.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (b, lsum) = b.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (b, lse) = b.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (b, nll1) = b.linear(nll0)?;

    let b = b
        .step(kstep(
            "rms_norm",
            s_rms,
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![x_in, norm_w0],
            vec![f_ss, h_fin],
            false,
        ))
        .step(kstep(
            "embed_gather",
            s_eg,
            vec![("rows", s), ("dim", d), ("vocab", v)],
            vec![],
            vec![embed0, short.cand_ids],
            vec![sub_emb],
            true,
        ))
        .step(kstep(
            "bgemm_nt",
            s_nt,
            vec![("batch", 1), ("m", t), ("n", s), ("k", d)],
            vec![1.0],
            vec![h_fin, sub_emb],
            vec![raw_s],
            true,
        ))
        .step(kstep(
            "logit_offset",
            s_loff,
            vec![("t", t), ("s", s)],
            vec![],
            vec![raw_s, short.log_q],
            vec![logits_s],
            true,
        ))
        .step(kstep(
            "lse_max",
            s_lmax,
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s],
            vec![lmax],
            true,
        ))
        .step(kstep(
            "lse_row",
            s_lrow,
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s, lmax],
            vec![lsum, lse],
            true,
        ))
        .step(kstep(
            "nll_loss",
            s_nll,
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s, lse, short.local_labels],
            vec![nll1],
            true,
        ));

    let eval_steps = b.step_count();

    let (b, loss_sum) = b.scratch(BlockLayout::f32(), v_1, ArenaLane::Compute);
    let (b, g_ema1) = b.linear(g_ema0)?;
    let (b, g_bk1) = b.linear(g_bk0)?;
    let (b, g_scale1) = b.linear(g_scale0)?;
    let (b, g_acc1) = b.linear(g_acc0)?;
    let (b, delta_s) = b.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (b, dh_fin) = b.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (b, g_sub) = b.scratch(BlockLayout::f32(), v_sd, ArenaLane::Compute);
    let (b, g_emb_t) = b.scratch(BlockLayout::f32(), v_dv, ArenaLane::Compute);
    let (b, g_emb) = b.scratch(BlockLayout::f32(), v_vd, ArenaLane::Compute);
    let (b, emb_bp) = b.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
    let (b, emb_prec1) = b.linear(emb_prec0)?;
    let (b, embed1) = b.linear(embed0)?;
    let (b, emb_mom1) = b.linear(emb_mom0)?;
    let (b, fn_dot) = b.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (b, dh_out1) = b.linear(dh_out0)?;
    let (b, fn_gw) = b.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
    let (b, norm_w1) = b.linear(norm_w0)?;

    let b = b
        .step(kstep(
            "vec_sum",
            s_vsum,
            vec![("n", t)],
            vec![1.0],
            vec![nll1],
            vec![loss_sum],
            true,
        ))
        .step(kstep(
            "ctrl_guard",
            s_guard,
            vec![],
            vec![inv_t, cfg.guard_beta, cfg.guard_spike, cfg.guard_floor],
            vec![loss_sum, g_ema0, g_bk0, g_acc0],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
            true,
        ))
        .step(kstep(
            "softmax_delta",
            s_sdel,
            vec![("m", t), ("n", s)],
            vec![inv_t],
            vec![logits_s, lse, short.local_labels],
            vec![delta_s],
            true,
        ))
        .step(kstep(
            "bgemm_nn",
            s_nn,
            vec![("batch", 1), ("m", t), ("n", d), ("k", s)],
            vec![1.0],
            vec![delta_s, sub_emb],
            vec![dh_fin],
            true,
        ))
        .step(kstep(
            "bgemm_tn",
            s_tn,
            vec![("batch", 1), ("m", s), ("n", d), ("k", t)],
            vec![1.0],
            vec![delta_s, h_fin],
            vec![g_sub],
            true,
        ))
        .step(kstep(
            "zero_mat",
            s_zero,
            vec![("m", d), ("n", v)],
            vec![],
            vec![],
            vec![g_emb_t],
            true,
        ))
        .step(kstep(
            "lbl_accum",
            s_csr,
            vec![
                ("width", d),
                ("vocab", v),
                ("slots", s),
                ("tokens", s),
                ("pairs", s),
            ],
            vec![1.0],
            vec![
                g_emb_t,
                short.csr_uniq,
                g_sub,
                short.csr_off,
                short.csr_cnt,
                short.csr_rows,
            ],
            vec![g_emb_t],
            true,
        ))
        .step(kstep(
            "mat_flip",
            s_flip,
            vec![("n", v), ("m", d)],
            vec![],
            vec![g_emb_t],
            vec![g_emb],
            true,
        ))
        .step(kstep(
            "col_sqema",
            s_csq,
            vec![("n", d), ("m", v)],
            vec![cfg.embed_beta],
            vec![g_emb, emb_prec0, g_scale1],
            vec![emb_bp, emb_prec1],
            true,
        ))
        .step(kstep(
            "gated_polya",
            s_gp,
            vec![("m", v), ("n", d)],
            vec![cfg.embed_beta, cfg.embed_ridge, CTRL_ELR as f32, cfg.decay],
            vec![embed0, emb_mom0, g_emb, emb_prec1, ctrl, g_scale1],
            vec![embed1, emb_mom1],
            true,
        ))
        .step(kstep(
            "rms_tangent",
            s_rmst,
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![x_in, norm_w0, dh_fin, f_ss],
            vec![fn_dot, dh_out1],
            true,
        ))
        .step(kstep(
            "norm_grad",
            s_ng,
            vec![("d", d), ("t", t)],
            vec![inv_d, RMS_EPS],
            vec![x_in, dh_fin, f_ss],
            vec![fn_gw],
            true,
        ))
        .step(kstep(
            "gated_norm",
            s_gn,
            vec![("d", d)],
            vec![],
            vec![norm_w0, fn_gw, ctrl, g_scale1],
            vec![norm_w1],
            true,
        ));

    let plan = b.compile()?;
    Ok(ReadoutPlan {
        plan,
        specs: bag.items,
        slots: ReadoutSlots {
            x_in,
            ctrl,
            g_ema: g_ema0,
            g_bk: g_bk0,
            g_scale: g_scale0,
            g_acc: g_acc0,
            nll: nll0,
            dh_out: dh_out0,
            norm_w: norm_w0,
            embed: embed0,
            emb_mom: emb_mom0,
            emb_prec: emb_prec0,
            short,
        },
        eval_steps,
        rows: t,
        dim: d,
        head,
    })
}

impl ReadoutPlan {
    /// Seeds embedding weights, RMSNorm gain, and Pólya-Gamma precision state.
    pub fn init_readout<T: Target>(
        &self,
        st: &mut State<T>,
        seed: u64,
        elr: f32,
    ) -> Result<(), T::Err> {
        let rng = SplitRng(seed ^ 0x517c_c1b7_2722_0a95);
        let (_, emb) = rng.normals(
            (self.slots.short.vocab as usize) * (self.dim as usize),
            0.05,
        );
        st.write_f32(self.slots.embed, &emb)?;
        st.write_f32(self.slots.emb_prec, &vec![1.0f32; self.dim as usize])?;
        st.write_f32(self.slots.norm_w, &vec![1.0f32; self.dim as usize])?;
        st.write_f32(self.slots.g_scale, &[1.0])?;
        let mut cvec = [0.0f32; CTRL_LEN];
        cvec[CTRL_LR] = elr;
        cvec[CTRL_ELR] = elr;
        cvec[CTRL_ACC] = 1.0;
        cvec[CTRL_SCALE] = 1.0;
        cvec[CTRL_BETA] = 0.9;
        cvec[CTRL_RIDGE] = DUAL_RIDGE;
        st.write_f32(self.slots.ctrl, &cvec)
    }

    /// Runs one shortlist / Gumbel-Top-K training step on any [`Target`].
    pub fn step_readout<T: Target>(
        &self,
        mut st: State<T>,
        x_in: &[f32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(State<T>, f64), T::Err> {
        let batch = sample_shortlist(self.head, labels, self.slots.short.shortlist, seed)
            .map_err(T::Err::from)?;
        st.write_f32(self.slots.x_in, x_in)?;
        write_shortlist(&mut st, self.slots.short, &batch)?;
        st = st.run()?;
        let nll = st.read_f32(self.slots.nll, self.rows as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(self.rows.max(1));
        Ok((st, mean))
    }
}

// =========================================================================
// Full `mHC4` Lowering (`MhcPlan`, `lower_mhc`)
// =========================================================================

/// Persistent SSA handles exposed by [`lower_mhc`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MhcSlots {
    pub tokens: ValId,
    pub ctrl: ValId,
    pub g_ema: ValId,
    pub g_bk: ValId,
    pub g_scale: ValId,
    pub g_acc: ValId,
    pub nll: ValId,
    pub embed: ValId,
    pub emb_mom: ValId,
    pub emb_prec: ValId,
    pub final_norm: ValId,
    pub short: ShortSlots,
    pub pisa: PisaSlots,
    pub layers: Vec<LayerSlots>,
    pub ridx: Vec<ValId>,
}

/// Target-polymorphic `mHC4` training plan (`BlockSparseAttn` +
/// `SparseAttnPull`
/// + `RaggedGemm` Routed SwiGLU MoE + Moreau `prox_step` + Shortlist /
/// `GumbelSoftmax` readout) executable identically on `Cpu`, `Metal`, and
/// `Cuda`.
#[derive(Clone, Debug)]
pub struct MhcPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: MhcSlots,
    pub eval_steps: usize,
    pub model: ModelConfig,
    pub cfg: MhcCfg,
    pub kacz_rows: u32,
}

pub(super) fn alloc_pisa(
    b: PlanBuilder,
    seq: u32,
    width: u32,
    qh: u32,
    kvh: u32,
    hd: u32,
    bs: u32,
    sel_k: u32,
) -> Result<(PlanBuilder, PisaSlots), String> {
    let ht = qh.saturating_mul(seq);
    let kvt = kvh.saturating_mul(seq);
    let qc = (qh + 2 * kvh).saturating_mul(hd);
    let q_blocks = seq.div_ceil(bs.max(1)).max(1);

    let v_ht = make_view(&[u64::from(ht)], "ps_ht")?;
    let v_kvt = make_view(&[u64::from(kvt)], "ps_kvt")?;
    let v_hd = make_view(&[u64::from(hd)], "ps_hd")?;
    let v_thd = make_view(&[u64::from(seq), u64::from(hd)], "ps_thd")?;
    let v_d = make_view(&[u64::from(width)], "ps_d")?;
    let v_qc = make_view(&[u64::from(qc)], "ps_qc")?;
    let v_sel = make_view(&[u64::from(q_blocks), u64::from(sel_k)], "ps_sel")?;
    let v_cnt = make_view(&[u64::from(q_blocks)], "ps_cnt")?;

    let (b, ht_h) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, ht_t) = b.persistent(BlockLayout::f32(), v_ht, Sharding::Replicated);
    let (b, kv_h) = b.persistent(BlockLayout::f32(), v_kvt, Sharding::Replicated);
    let (b, kv_t) = b.persistent(BlockLayout::f32(), v_kvt, Sharding::Replicated);
    let (b, pair_c) = b.persistent(BlockLayout::f32(), v_hd, Sharding::Replicated);
    let (b, pair_s) = b.persistent(BlockLayout::f32(), v_hd, Sharding::Replicated);
    let (b, rcos) = b.persistent(BlockLayout::f32(), v_thd, Sharding::Replicated);
    let (b, rsin) = b.persistent(BlockLayout::f32(), v_thd, Sharding::Replicated);
    let (b, d_h) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, d_c) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, ckind) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, chead) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cdim) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cpair) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, cisgn) = b.persistent(BlockLayout::f32(), v_qc, Sharding::Replicated);
    let (b, sel) = b.persistent(BlockLayout::f32(), v_sel, Sharding::Replicated);
    let (b, cnt) = b.persistent(BlockLayout::f32(), v_cnt, Sharding::Replicated);

    Ok((
        b,
        PisaSlots {
            q_heads: qh,
            kv_heads: kvh,
            head_dim: hd,
            block_size: bs,
            sel_k,
            q_blocks,
            ht_h,
            ht_t,
            kv_h,
            kv_t,
            pair_c,
            pair_s,
            rcos,
            rsin,
            d_h,
            d_c,
            ckind,
            chead,
            cdim,
            cpair,
            cisgn,
            sel,
            cnt,
        },
    ))
}

/// Writes YaRN (`[PQP+24]`) rotary cos/sin tables for token offsets
/// `[pos_base .. pos_base + seq)`.
pub(super) fn write_yarn<T: Target>(
    st: &mut State<T>,
    rcos_id: ValId,
    rsin_id: ValId,
    yarn: YarnConfig,
    seq: u32,
    hd: u32,
    pos_base: u32,
) -> Result<(), T::Err> {
    let mut rcos = Vec::with_capacity((seq * hd) as usize);
    let mut rsin = Vec::with_capacity((seq * hd) as usize);
    for ti in 0..seq {
        let pos = f64::from(pos_base.saturating_add(ti));
        for c_i in 0..hd {
            let inv_f = yarn.inv_freq(c_i / 2, hd);
            let ang = pos * inv_f;
            rcos.push(Real::cos(ang) as f32);
            rsin.push(Real::sin(ang) as f32);
        }
    }
    st.write_f32(rcos_id, &rcos)?;
    st.write_f32(rsin_id, &rsin)
}

pub(super) fn write_pisa<T: Target>(
    st: &mut State<T>,
    ps: PisaSlots,
    seq: u32,
    width: u32,
    yarn: YarnConfig,
) -> Result<(), T::Err> {
    let (qh, kvh, hd) = (ps.q_heads, ps.kv_heads, ps.head_dim);
    let mut ht_h = Vec::with_capacity((qh * seq) as usize);
    let mut ht_t = Vec::with_capacity((qh * seq) as usize);
    for h in 0..qh {
        for ti in 0..seq {
            ht_h.push(h);
            ht_t.push(ti);
        }
    }
    let mut kv_h = Vec::with_capacity((kvh * seq) as usize);
    let mut kv_t = Vec::with_capacity((kvh * seq) as usize);
    for kh in 0..kvh {
        for ti in 0..seq {
            kv_h.push(kh);
            kv_t.push(ti);
        }
    }
    let mut pair_c = Vec::with_capacity(hd as usize);
    let mut pair_s = Vec::with_capacity(hd as usize);
    for c_i in 0..hd {
        pair_c.push(if c_i % 2 == 0 {
            (c_i + 1).min(hd - 1)
        } else {
            c_i - 1
        });
        pair_s.push(if c_i % 2 == 0 { -1.0f32 } else { 1.0f32 });
    }
    let mut d_h = Vec::with_capacity(width as usize);
    let mut d_c = Vec::with_capacity(width as usize);
    for col in 0..width {
        d_h.push(col / hd.max(1));
        d_c.push(col % hd.max(1));
    }
    let qc = ((qh + 2 * kvh) * hd) as usize;
    let mut ckind = Vec::with_capacity(qc);
    let mut chead = Vec::with_capacity(qc);
    let mut cdim = Vec::with_capacity(qc);
    let mut cpair = Vec::with_capacity(qc);
    let mut cisgn = Vec::with_capacity(qc);
    for h in 0..qh {
        for c_i in 0..hd {
            ckind.push(0);
            chead.push(h);
            cdim.push(c_i);
            cpair.push(pair_c[c_i as usize]);
            cisgn.push(-pair_s[c_i as usize]);
        }
    }
    for kind in 1..=2u32 {
        for kh in 0..kvh {
            for c_i in 0..hd {
                ckind.push(kind);
                chead.push(kh);
                cdim.push(c_i);
                cpair.push(pair_c[c_i as usize]);
                cisgn.push(-pair_s[c_i as usize]);
            }
        }
    }

    st.write_u32(ps.ht_h, &ht_h)?;
    st.write_u32(ps.ht_t, &ht_t)?;
    st.write_u32(ps.kv_h, &kv_h)?;
    st.write_u32(ps.kv_t, &kv_t)?;
    st.write_u32(ps.pair_c, &pair_c)?;
    st.write_f32(ps.pair_s, &pair_s)?;
    st.write_u32(ps.d_h, &d_h)?;
    st.write_u32(ps.d_c, &d_c)?;
    st.write_u32(ps.ckind, &ckind)?;
    st.write_u32(ps.chead, &chead)?;
    st.write_u32(ps.cdim, &cdim)?;
    st.write_u32(ps.cpair, &cpair)?;
    st.write_f32(ps.cisgn, &cisgn)?;
    write_yarn(st, ps.rcos, ps.rsin, yarn, seq, hd, 0)
}

pub(super) fn alloc_moe(
    b: PlanBuilder,
    seq: u32,
    d_model: u32,
    ffn: u32,
    experts: u32,
    top_k: u32,
    mode: OptMode,
    kron_rank: u32,
) -> Result<(PlanBuilder, MoeSlots), String> {
    let e = experts.max(1);
    let k = top_k.max(1).min(e);
    let r = seq.saturating_mul(k);
    let cap = expert_cap(r, e);
    let ec = e.saturating_mul(cap);

    let v_ep1 = make_view(&[u64::from(e + 1)], "moe_off")?;
    let v_r = make_view(&[u64::from(r)], "moe_r")?;
    let v_ec = make_view(&[u64::from(ec)], "moe_ec")?;

    let (b, off) = b.persistent(BlockLayout::f32(), v_ep1, Sharding::Replicated);
    let (b, tok) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    let (b, id_tok) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    let (b, weights) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    let (b, tok_slots) = b.persistent(BlockLayout::f32(), v_r, Sharding::Replicated);
    let (b, x_tidx) = b.persistent(BlockLayout::f32(), v_ec, Sharding::Replicated);
    let (b, r_tidx) = b.persistent(BlockLayout::f32(), v_ec, Sharding::Replicated);
    let (b, t_msk) = b.persistent(BlockLayout::f32(), v_ec, Sharding::Replicated);

    let exp_mode = match mode {
        OptMode::Polar | OptMode::RmtPolar | OptMode::MndDiag => mode,
        OptMode::MndPolar | OptMode::NewtonPolar | OptMode::KronPolar | OptMode::Polya => {
            OptMode::Polya
        }
        OptMode::KronDiag => return Err("kron-diag is unsupported for mHC4".into()),
    };
    let matrices = if matches!(exp_mode, OptMode::Polar | OptMode::RmtPolar) {
        e
    } else {
        1
    };
    let (b, w_gu) = alloc_dense(
        b,
        matrices,
        e.checked_mul(d_model).ok_or("expert stack size overflow")?,
        ffn.saturating_mul(2),
        false,
        exp_mode,
        false,
        kron_rank,
    )?;
    let (b, w_dn) = alloc_dense(
        b,
        matrices,
        e.checked_mul(ffn).ok_or("expert stack size overflow")?,
        d_model,
        true,
        exp_mode,
        false,
        kron_rank,
    )?;

    Ok((
        b,
        MoeSlots {
            experts: e,
            top_k: k,
            ffn,
            cap,
            off,
            tok,
            id_tok,
            weights,
            tok_slots,
            x_tidx,
            r_tidx,
            t_msk,
            w_gu,
            w_dn,
        },
    ))
}

pub(super) fn init_moe<T: Target>(
    st: &mut State<T>,
    rng: SplitRng,
    moe: MoeSlots,
    seq: u32,
    d_model: u32,
    layers: u32,
) -> Result<SplitRng, T::Err> {
    let r = (seq * moe.top_k) as usize;
    let ids: Vec<u32> = (0..r as u32).collect();
    st.write_u32(moe.id_tok, &ids)?;

    let gu_std = (1.0 / Real::sqrt(f64::from(d_model.max(1)))) as f32;
    let res_scale = (1.0 / Real::sqrt(2.0 * f64::from(layers.max(1)))) as f32;
    let dn_std = ((1.0 / Real::sqrt(f64::from(moe.ffn.max(1)))) as f32) * res_scale;

    let (rng, gu_w) = rng.normals(
        (moe.w_gu.in_dim as usize) * (moe.w_gu.out_dim as usize),
        gu_std,
    );
    let (rng, dn_w) = rng.normals(
        (moe.w_dn.in_dim as usize) * (moe.w_dn.out_dim as usize),
        dn_std,
    );
    for slot in [moe.w_gu, moe.w_dn] {
        if let Some(rmt) = slot.rmt {
            init_rmt(st, rmt)?;
        }
    }
    st.write_f32(moe.w_gu.w, &gu_w)?;
    st.write_f32(moe.w_dn.w, &dn_w)?;
    if let Some(p) = moe.w_gu.prec {
        st.write_f32(p, &vec![1.0f32; moe.w_gu.out_dim as usize])?;
    }
    if let Some(p) = moe.w_dn.prec {
        st.write_f32(p, &vec![1.0f32; moe.w_dn.out_dim as usize])?;
    }
    Ok(rng)
}

pub(super) fn write_route<T: Target>(
    st: &mut State<T>,
    moe: MoeSlots,
    route: &RouteBatch,
) -> Result<(), T::Err> {
    st.write_u32(moe.off, &route.off)?;
    st.write_u32(moe.tok, &route.tok)?;
    st.write_f32(moe.weights, &route.weights)?;
    st.write_u32(moe.tok_slots, &route.tok_slots)?;
    st.write_u32(moe.x_tidx, &route.x_tidx)?;
    st.write_u32(moe.r_tidx, &route.r_tidx)?;
    st.write_f32(moe.t_msk, &route.t_msk)
}

struct SavedMhc {
    x_in0: ValId,
    ss_a: ValId,
    xn_a: ValId,
    y_qkv: ValId,
    q: ValId,
    k: ValId,
    v: ValId,
    out_ht: ValId,
    lse: ValId,
    x_attn: ValId,
    y_out: ValId,
    x_mid: ValId,
    ss_m: ValId,
    xn_m: ValId,
    pre_gu: ValId,
    act_ff: ValId,
    y_moe: ValId,
    z_moe: ValId,
}

/// Lowers a declarative [`ModelConfig`] `mHC4` stack (PISA `BlockSparseAttn` +
/// `SparseAttnPull` + Top-K routed SwiGLU MoE `RaggedGemm` + optional Moreau
/// `belief::prox_step` + Shortlist / `GumbelSoftmax` readout) into one verified
/// pure-functional SSA [`CompiledPlan`].
pub fn lower_mhc(model: &ModelConfig, cfg: MhcCfg, sched: TileSchedule) -> Result<MhcPlan, String> {
    if model.d_model == 0
        || model.layers == 0
        || model.q_heads == 0
        || model.kv_heads == 0
        || model.head_dim == 0
        || !model.head_dim.is_multiple_of(2)
        || model.q_heads * model.head_dim != model.d_model
        || model.ffn_width == 0
        || model.chunk_rows == 0
    {
        return Err(format!("lower_mhc invalid ModelConfig: {model:?}"));
    }
    let t = model.chunk_rows;
    let d = model.d_model;
    let (qh, kvh, hd) = (model.q_heads, model.kv_heads, model.head_dim);
    let qc = (qh + 2 * kvh).saturating_mul(hd);
    let ffn = model.ffn_width;
    let gu = ffn.saturating_mul(2);
    let e = model.experts.max(1);
    let top_k = model.top_k.max(1).min(e);
    let routed = t.saturating_mul(top_k);
    let (vocab, s) = shortlist_dims(model.head, t)?;
    let use_kacz = matches!(cfg.pull, PullMode::Kacz);
    let kacz_r = cfg.kacz_rows.clamp(1, 32).min(t);

    let tree = model.pisa_tree();
    let pisa_init = local_pisa(t, tree.block_size, tree.sel_leaf);

    let v_t = make_view(&[u64::from(t)], "mc_t")?;
    let v_d = make_view(&[u64::from(d)], "mc_d")?;
    let v_1 = make_view(&[1], "mc_1")?;
    let v_c = make_view(&[CTRL_LEN as u64], "mc_ctrl")?;
    let v_td = make_view(&[u64::from(t), u64::from(d)], "mc_td")?;
    let v_vd = make_view(&[u64::from(vocab), u64::from(d)], "mc_vd")?;
    let v_dv = make_view(&[u64::from(d), u64::from(vocab)], "mc_dv")?;
    let v_sd = make_view(&[u64::from(s), u64::from(d)], "mc_sd")?;
    let v_ts = make_view(&[u64::from(t), u64::from(s)], "mc_ts")?;
    let v_qc = make_view(&[u64::from(t), u64::from(qc)], "mc_qc")?;
    let v_htd = make_view(&[u64::from(qh * t), u64::from(hd)], "mc_htd")?;
    let v_ht = make_view(&[u64::from(qh * t)], "mc_ht")?;
    let v_kvtd = make_view(&[u64::from(kvh * t), u64::from(hd)], "mc_kvtd")?;
    let v_rgu = make_view(&[u64::from(routed), u64::from(gu)], "mc_rgu")?;
    let v_rff = make_view(&[u64::from(routed), u64::from(ffn)], "mc_rff")?;
    let v_rd = make_view(&[u64::from(routed), u64::from(d)], "mc_rd")?;

    let (b, tokens) =
        PlanBuilder::new("mhc_train").persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, ctrl) = b.persistent(BlockLayout::f32(), v_c, Sharding::Replicated);
    let (b, g_ema0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_bk0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_scale0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_acc0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, nll0) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, embed0) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, emb_mom0) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, emb_prec0) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, final_norm) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, short) = alloc_shortlist(b, t, vocab, s)?;
    let (mut b, pisa) = alloc_pisa(b, t, d, qh, kvh, hd, pisa_init.block_size, pisa_init.sel_k)?;

    let mut ridx = Vec::new();
    if use_kacz {
        let vr = make_view(&[u64::from(kacz_r)], "mc_kr")?;
        for _ in 0..cfg.kacz_iters.max(1) {
            let (nb, ri) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
            b = nb;
            ridx.push(ri);
        }
    }

    let mut layers = Vec::with_capacity(model.layers as usize);
    for _ in 0..model.layers {
        let (nb, attn_norm) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
        let (nb, qkv) = alloc_dense(nb, 1, d, qc, false, cfg.mode, use_kacz, cfg.kron_rank)?;
        let (nb, out) = alloc_dense(nb, 1, d, d, true, cfg.mode, use_kacz, cfg.kron_rank)?;
        let (nb, moe_norm) = nb.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
        let (nb, moe) = alloc_moe(nb, t, d, ffn, e, top_k, cfg.mode, cfg.kron_rank)?;
        b = nb;
        layers.push(LayerSlots {
            attn_norm,
            qkv,
            out,
            moe_norm,
            moe,
        });
    }

    let bag = SpecSet::new();
    let mut casts = CastCache::new();
    let (bag, s_eg) = bag.def(ops::embed_gather());
    let (bag, s_rms) = bag.def(ops::rms_norm());
    let (bag, s_ax) = bag.def(ops::axpby());
    let attn_dt = cfg
        .gemm_dtype
        .filter(|dt| matches!(dt, DType::F16 | DType::Bf16));
    let attn_lay = if attn_dt.is_some() {
        BlockLayout::f16()
    } else {
        BlockLayout::f32()
    };
    let qs_spec = {
        let mut s = q_split();
        if let Some(dt) = attn_dt {
            s.name = if dt == DType::Bf16 {
                "q_split_bf16"
            } else {
                "q_split_h16"
            };
            s.bufs[7].dtype = dt;
        }
        s
    };
    let kvs_spec = {
        let mut s = kv_split();
        if let Some(dt) = attn_dt {
            s.name = if dt == DType::Bf16 {
                "kv_split_bf16"
            } else {
                "kv_split_h16"
            };
            s.bufs[7].dtype = dt;
            s.bufs[8].dtype = dt;
        }
        s
    };
    let slse_spec = {
        let mut s = ops::sparse_lse(true, sched);
        if let Some(dt) = attn_dt {
            s.name = if dt == DType::Bf16 {
                "sparse_lse_bf16"
            } else {
                "sparse_lse_h16"
            };
            for idx in [0usize, 1, 2, 5] {
                s.bufs[idx].dtype = dt;
            }
        }
        s
    };
    let split_gqa = qh > kvh && qh.is_multiple_of(kvh);
    let sbwd_spec = {
        let mut s = if split_gqa {
            ops::sparse_hbwd(true, sched)
        } else {
            ops::sparse_bwd(true, sched)
        };
        if let Some(dt) = attn_dt {
            s.name = if split_gqa {
                if dt == DType::Bf16 {
                    "sparse_hbwd_bf16"
                } else {
                    "sparse_hbwd_h16"
                }
            } else if dt == DType::Bf16 {
                "sparse_bwd_bf16"
            } else {
                "sparse_bwd_h16"
            };
            for idx in [0usize, 1, 2, 3, 6, 7, 8] {
                s.bufs[idx].dtype = dt;
            }
        }
        s
    };
    let gsum_spec = {
        let mut s = ops::gqa_sum();
        if let Some(dt) = attn_dt {
            s.name = if dt == DType::Bf16 {
                "gqa_sum_bf16"
            } else {
                "gqa_sum_h16"
            };
            for b in &mut s.bufs {
                b.dtype = dt;
            }
        }
        s
    };
    let apack_spec = {
        let mut s = attn_pack();
        if let Some(dt) = attn_dt {
            s.name = if dt == DType::Bf16 {
                "attn_pack_bf16"
            } else {
                "attn_pack_h16"
            };
            s.bufs[0].dtype = dt;
        }
        s
    };
    let aunp_spec = {
        let mut s = attn_unpack();
        if let Some(dt) = attn_dt {
            s.name = if dt == DType::Bf16 {
                "attn_unpack_bf16"
            } else {
                "attn_unpack_h16"
            };
            s.bufs[3].dtype = dt;
        }
        s
    };
    let fdot_spec = {
        let mut s = ops::flash_dot();
        if let Some(dt) = attn_dt {
            s.name = if dt == DType::Bf16 {
                "flash_dot_bf16"
            } else {
                "flash_dot_h16"
            };
            s.bufs[0].dtype = dt;
            s.bufs[1].dtype = dt;
        }
        s
    };
    let djoin_spec = {
        let mut s = dqkv_join();
        if let Some(dt) = attn_dt {
            s.name = if dt == DType::Bf16 {
                "dqkv_join_bf16"
            } else {
                "dqkv_join_h16"
            };
            for idx in [0usize, 1, 2] {
                s.bufs[idx].dtype = dt;
            }
        }
        s
    };
    let (qs_nm, kvs_nm, slse_nm, sbwd_nm, gsum_nm, apack_nm, aunp_nm, fdot_nm, djoin_nm) = (
        qs_spec.name,
        kvs_spec.name,
        slse_spec.name,
        sbwd_spec.name,
        gsum_spec.name,
        apack_spec.name,
        aunp_spec.name,
        fdot_spec.name,
        djoin_spec.name,
    );
    let (bag, s_qs) = bag.def(qs_spec);
    let (bag, s_kvs) = bag.def(kvs_spec);
    let (bag, s_sattn) = bag.sched(slse_spec, sched);
    let (bag, s_spull) = bag.sched(sbwd_spec, sched);
    let (bag, s_gsum) = if split_gqa {
        let (nb, idx) = bag.def(gsum_spec);
        (nb, Some(idx))
    } else {
        (bag, None)
    };
    let (bag, s_fdot) = bag.def(fdot_spec);
    let (bag, s_apack) = bag.def(apack_spec);
    let (bag, s_aunp) = bag.def(aunp_spec);
    let (bag, s_djoin) = bag.def(djoin_spec);
    let rg_sched = TileSchedule {
        bk: if sched.bk == 0 { 16 } else { sched.bk },
        ..sched
    };
    let (bag, s_rgnn) = bag.sched(ops::ragged_gemm(false, false, rg_sched), rg_sched);
    let (bag, s_rgnt) = bag.sched(ops::ragged_gemm(true, false, rg_sched), rg_sched);
    let (bag, s_swfwd) = bag.def(swiglu_fwd());
    let (bag, s_swbwd) = bag.def(swiglu_pull());
    let (bag, s_mpack) = bag.def(moe_pack());
    let (bag, s_msum) = bag.def(moe_sum());
    let (bag, s_mbcast) = bag.def(moe_bcast());
    let (bag, s_rgath) = bag.def(row_gather());
    let (bag, s_etile) = bag.def(exp_tile());
    let (bag, s_loff) = bag.def(logit_offset());
    let (bag, s_lmax) = bag.def(ops::lse_max());
    let (bag, s_lrow) = bag.def(ops::lse_row());
    let (bag, s_nll) = bag.def(ops::nll_loss());
    let (bag, s_vsum) = bag.def(vec_sum());
    let (bag, s_guard) = bag.def(belief::ctrl_guard("ctrl_guard"));
    let (bag, s_sdel) = bag.def(ops::softmax_delta());
    let (bag, s_zero) = bag.def(zero_mat());
    let (bag, s_csr) = bag.def(ops::lbl_accum());
    let (bag, s_flip) = bag.def(mat_flip());
    let (bag, s_csq) = bag.def(col_sqema());
    let (bag, s_gp) = bag.def(gated_polya());
    let (bag, s_rmst) = bag.def(ops::rms_tangent());
    let (bag, s_ng) = bag.def(norm_grad());
    let (mut bag, s_gn) = bag.def(gated_norm());

    let prox_pair = if let Some(kind) = cfg.prox {
        let (fnm, bnm) = match kind {
            ProxKind::Sign => ("prox_fwd_s", "prox_step_s"),
            ProxKind::Relu => ("prox_fwd_r", "prox_step_r"),
            ProxKind::Clamp => ("prox_fwd_c", "prox_step_c"),
        };
        let (nbag, sf) = bag.def(prox_fwd(kind, fnm));
        let (nbag, sb) = nbag.def(belief::prox_step(kind, bnm));
        bag = nbag;
        Some((fnm, sf, bnm, sb))
    } else {
        None
    };

    let inv_d = 1.0 / (d as f32);
    let inv_t = 1.0 / (t as f32);
    let attn_scale = model.yarn.logit_scale(hd) as f32;
    let ht = qh * t;
    let kvt = kvh * t;

    // ---- Forward Pass ----
    let (nb, mut cur_x) = b.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    b = nb.step(kstep(
        "embed_gather",
        s_eg,
        vec![("rows", t), ("dim", d), ("vocab", vocab)],
        vec![],
        vec![embed0, tokens],
        vec![cur_x],
        false,
    ));

    let mut saved = Vec::with_capacity(layers.len());
    for lyr in &layers {
        let (nb, ss_a) = b.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
        let (nb, xn_a) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, y_qkv) = nb.scratch(BlockLayout::f32(), v_qc, ArenaLane::Compute);
        let (nb, q) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
        let (nb, k) = nb.scratch(attn_lay, v_kvtd, ArenaLane::Compute);
        let (nb, v) = nb.scratch(attn_lay, v_kvtd, ArenaLane::Compute);
        let (nb, out_ht) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
        let (nb, lse) = nb.scratch(BlockLayout::f32(), v_ht, ArenaLane::Compute);
        let (nb, x_attn) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, y_out) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, x_mid) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);

        let nb = nb.step(kstep(
            "rms_norm",
            s_rms,
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![cur_x, lyr.attn_norm],
            vec![ss_a, xn_a],
            true,
        ));
        let (nb, items) = mhc_gemm(
            nb,
            bag.items,
            &mut casts,
            sched,
            cfg.gemm_dtype,
            false,
            false,
            1.0,
            1,
            t,
            qc,
            d,
            xn_a,
            lyr.qkv.w,
            y_qkv,
        )?;
        bag = SpecSet { items };
        let nb = nb
            .step(kstep(
                qs_nm,
                s_qs,
                vec![("ht", ht), ("t", t), ("qc", qc), ("hd", hd)],
                vec![],
                vec![
                    y_qkv,
                    pisa.ht_h,
                    pisa.ht_t,
                    pisa.pair_c,
                    pisa.pair_s,
                    pisa.rcos,
                    pisa.rsin,
                ],
                vec![q],
                true,
            ))
            .step(kstep(
                kvs_nm,
                s_kvs,
                vec![
                    ("kvt", kvt),
                    ("t", t),
                    ("qc", qc),
                    ("qh", qh),
                    ("kvh", kvh),
                    ("hd", hd),
                ],
                vec![],
                vec![
                    y_qkv,
                    pisa.kv_h,
                    pisa.kv_t,
                    pisa.pair_c,
                    pisa.pair_s,
                    pisa.rcos,
                    pisa.rsin,
                ],
                vec![k, v],
                true,
            ))
            .step(kstep(
                slse_nm,
                s_sattn,
                vec![
                    ("heads", qh),
                    ("kv_heads", kvh),
                    ("seq_q", t),
                    ("seq_kv", t),
                    ("head_dim", hd),
                    ("block_size", pisa.block_size),
                    ("sel_k", pisa.sel_k),
                    ("q_blocks", pisa.q_blocks),
                ],
                vec![attn_scale],
                vec![q, k, v, pisa.sel, pisa.cnt],
                vec![out_ht, lse],
                true,
            ))
            .step(kstep(
                apack_nm,
                s_apack,
                vec![("t", t), ("d", d), ("ht", ht), ("hd", hd)],
                vec![],
                vec![out_ht, pisa.d_h, pisa.d_c],
                vec![x_attn],
                true,
            ));
        let (nb, items) = mhc_gemm(
            nb,
            bag.items,
            &mut casts,
            sched,
            cfg.gemm_dtype,
            false,
            false,
            1.0,
            1,
            t,
            d,
            d,
            x_attn,
            lyr.out.w,
            y_out,
        )?;
        bag = SpecSet { items };
        let nb = nb.step(kstep(
            "axpby",
            s_ax,
            vec![("m", t), ("n", d)],
            vec![1.0, 1.0, 0.0],
            vec![cur_x, y_out],
            vec![x_mid],
            true,
        ));

        // Top-K Routed SwiGLU MoE + optional Moreau non-smooth post-activation.
        let moe = lyr.moe;
        let (nb, ss_m) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
        let (nb, xn_m) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, pre_gu) = nb.scratch(BlockLayout::f32(), v_rgu, ArenaLane::Compute);
        let (nb, act_ff) = nb.scratch(BlockLayout::f32(), v_rff, ArenaLane::Compute);
        let (nb, y_routed) = nb.scratch(BlockLayout::f32(), v_rd, ArenaLane::Compute);
        let (nb, y_packed) = nb.scratch(BlockLayout::f32(), v_rd, ArenaLane::Compute);
        let (nb, y_moe) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);

        let mut nb = nb
            .step(kstep(
                "rms_norm",
                s_rms,
                vec![("m", t), ("n", d)],
                vec![inv_d, RMS_EPS],
                vec![x_mid, lyr.moe_norm],
                vec![ss_m, xn_m],
                true,
            ))
            .step(kstep(
                "ragged_gemm_nn",
                s_rgnn,
                vec![
                    ("experts", e),
                    ("experts_p1", e + 1),
                    ("rows", t),
                    ("tokens", routed),
                    ("n", gu),
                    ("k", d),
                ],
                vec![1.0],
                vec![xn_m, moe.w_gu.w, moe.off, moe.tok],
                vec![pre_gu],
                true,
            ))
            .step(kstep(
                "swiglu_fwd",
                s_swfwd,
                vec![("t", routed), ("ff", ffn), ("gu", gu)],
                vec![],
                vec![pre_gu],
                vec![act_ff],
                true,
            ))
            .step(kstep(
                "ragged_gemm_nn",
                s_rgnn,
                vec![
                    ("experts", e),
                    ("experts_p1", e + 1),
                    ("rows", routed),
                    ("tokens", routed),
                    ("n", d),
                    ("k", ffn),
                ],
                vec![1.0],
                vec![act_ff, moe.w_dn.w, moe.off, moe.id_tok],
                vec![y_routed],
                true,
            ))
            .step(kstep(
                "moe_pack",
                s_mpack,
                vec![("r", routed), ("d", d)],
                vec![],
                vec![y_routed, moe.weights, moe.tok_slots],
                vec![y_packed],
                true,
            ))
            .step(kstep(
                "moe_sum",
                s_msum,
                vec![("outer", t), ("reduce", top_k), ("inner", d)],
                vec![],
                vec![y_packed],
                vec![y_moe],
                true,
            ));

        let z_moe = if let Some((fnm, sf, _, _)) = prox_pair {
            let (t0, z) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            nb = t0.step(kstep(
                fnm,
                sf,
                vec![("m", t), ("n", d)],
                vec![],
                vec![y_moe],
                vec![z],
                true,
            ));
            z
        } else {
            y_moe
        };

        let (nb, x_next) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        b = nb.step(kstep(
            "axpby",
            s_ax,
            vec![("m", t), ("n", d)],
            vec![1.0, 1.0, 0.0],
            vec![x_mid, z_moe],
            vec![x_next],
            true,
        ));

        saved.push(SavedMhc {
            x_in0: cur_x,
            ss_a,
            xn_a,
            y_qkv,
            q,
            k,
            v,
            out_ht,
            lse,
            x_attn,
            y_out,
            x_mid,
            ss_m,
            xn_m,
            pre_gu,
            act_ff,
            y_moe,
            z_moe,
        });
        cur_x = x_next;
    }

    // ---- Shortlist / Gumbel-Top-K Readout Forward ----
    let (nb, f_ss) = b.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, h_fin) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, sub_emb) = nb.scratch(BlockLayout::f32(), v_sd, ArenaLane::Compute);
    let (nb, raw_s) = nb.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (nb, logits_s) = nb.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (nb, lmax) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, lsum) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, lse) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, nll1) = nb.linear(nll0)?;

    let nb = nb
        .step(kstep(
            "rms_norm",
            s_rms,
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![cur_x, final_norm],
            vec![f_ss, h_fin],
            true,
        ))
        .step(kstep(
            "embed_gather",
            s_eg,
            vec![("rows", s), ("dim", d), ("vocab", vocab)],
            vec![],
            vec![embed0, short.cand_ids],
            vec![sub_emb],
            true,
        ));
    let (nb, items) = mhc_gemm(
        nb,
        bag.items,
        &mut casts,
        sched,
        cfg.gemm_dtype,
        false,
        true,
        1.0,
        1,
        t,
        s,
        d,
        h_fin,
        sub_emb,
        raw_s,
    )?;
    bag = SpecSet { items };
    b = nb
        .step(kstep(
            "logit_offset",
            s_loff,
            vec![("t", t), ("s", s)],
            vec![],
            vec![raw_s, short.log_q],
            vec![logits_s],
            true,
        ))
        .step(kstep(
            "lse_max",
            s_lmax,
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s],
            vec![lmax],
            true,
        ))
        .step(kstep(
            "lse_row",
            s_lrow,
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s, lmax],
            vec![lsum, lse],
            true,
        ))
        .step(kstep(
            "nll_loss",
            s_nll,
            vec![("m", t), ("n", s)],
            vec![],
            vec![logits_s, lse, short.local_labels],
            vec![nll1],
            true,
        ));

    let eval_steps = b.step_count();

    // ---- Shortlist Readout Backward + Pólya-Gamma Embedding Update ----
    let (nb, loss_sum) = b.scratch(BlockLayout::f32(), v_1, ArenaLane::Compute);
    let (nb, g_ema1) = nb.linear(g_ema0)?;
    let (nb, g_bk1) = nb.linear(g_bk0)?;
    let (nb, g_scale1) = nb.linear(g_scale0)?;
    let (nb, g_acc1) = nb.linear(g_acc0)?;
    let (nb, delta_s) = nb.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (nb, dh_fin) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, g_sub) = nb.scratch(BlockLayout::f32(), v_sd, ArenaLane::Compute);
    let (nb, g_emb_t) = nb.scratch(BlockLayout::f32(), v_dv, ArenaLane::Compute);
    let (nb, g_emb) = nb.scratch(BlockLayout::f32(), v_vd, ArenaLane::Compute);
    let (nb, emb_bp) = nb.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
    let (nb, emb_prec1) = nb.linear(emb_prec0)?;
    let (nb, embed1) = nb.linear(embed0)?;
    let (nb, emb_mom1) = nb.linear(emb_mom0)?;
    let (nb, fn_dot) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, mut dx_cur) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, fn_gw) = nb.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
    let (nb, fn_w1) = nb.linear(final_norm)?;

    let nb = nb
        .step(kstep(
            "vec_sum",
            s_vsum,
            vec![("n", t)],
            vec![1.0],
            vec![nll1],
            vec![loss_sum],
            true,
        ))
        .step(kstep(
            "ctrl_guard",
            s_guard,
            vec![],
            vec![inv_t, cfg.guard_beta, cfg.guard_spike, cfg.guard_floor],
            vec![loss_sum, g_ema0, g_bk0, g_acc0],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
            true,
        ))
        .step(kstep(
            "softmax_delta",
            s_sdel,
            vec![("m", t), ("n", s)],
            vec![inv_t],
            vec![logits_s, lse, short.local_labels],
            vec![delta_s],
            true,
        ));
    let (nb, items) = mhc_gemm(
        nb,
        bag.items,
        &mut casts,
        sched,
        cfg.gemm_dtype,
        false,
        false,
        1.0,
        1,
        t,
        d,
        s,
        delta_s,
        sub_emb,
        dh_fin,
    )?;
    let (nb, items) = mhc_gemm(
        nb,
        items,
        &mut casts,
        sched,
        cfg.gemm_dtype,
        true,
        false,
        1.0,
        1,
        s,
        d,
        t,
        delta_s,
        h_fin,
        g_sub,
    )?;
    bag = SpecSet { items };
    b = nb
        .step(kstep(
            "zero_mat",
            s_zero,
            vec![("m", d), ("n", vocab)],
            vec![],
            vec![],
            vec![g_emb_t],
            true,
        ))
        .step(kstep(
            "lbl_accum",
            s_csr,
            vec![
                ("width", d),
                ("vocab", vocab),
                ("slots", s),
                ("tokens", s),
                ("pairs", s),
            ],
            vec![1.0],
            vec![
                g_emb_t,
                short.csr_uniq,
                g_sub,
                short.csr_off,
                short.csr_cnt,
                short.csr_rows,
            ],
            vec![g_emb_t],
            true,
        ))
        .step(kstep(
            "mat_flip",
            s_flip,
            vec![("n", vocab), ("m", d)],
            vec![],
            vec![g_emb_t],
            vec![g_emb],
            true,
        ))
        .step(kstep(
            "col_sqema",
            s_csq,
            vec![("n", d), ("m", vocab)],
            vec![cfg.embed_beta],
            vec![g_emb, emb_prec0, g_scale1],
            vec![emb_bp, emb_prec1],
            true,
        ))
        .step(kstep(
            "gated_polya",
            s_gp,
            vec![("m", vocab), ("n", d)],
            vec![cfg.embed_beta, cfg.embed_ridge, CTRL_ELR as f32, cfg.decay],
            vec![embed0, emb_mom0, g_emb, emb_prec1, ctrl, g_scale1],
            vec![embed1, emb_mom1],
            true,
        ))
        .step(kstep(
            "rms_tangent",
            s_rmst,
            vec![("m", t), ("n", d)],
            vec![inv_d, RMS_EPS],
            vec![cur_x, final_norm, dh_fin, f_ss],
            vec![fn_dot, dx_cur],
            true,
        ))
        .step(kstep(
            "norm_grad",
            s_ng,
            vec![("d", d), ("t", t)],
            vec![inv_d, RMS_EPS],
            vec![cur_x, dh_fin, f_ss],
            vec![fn_gw],
            true,
        ))
        .step(kstep(
            "gated_norm",
            s_gn,
            vec![("d", d)],
            vec![],
            vec![final_norm, fn_gw, ctrl, g_scale1],
            vec![fn_w1],
            true,
        ));

    // ---- Reverse Layer Pullback (Moreau + Routed MoE + SparseAttnPull) ----
    let tau = cfg.prox_tau.max(1.0e-3);
    let gp = cfg.prox_gp.max(1.0e-3);
    let gm = cfg.prox_gamma.max(1.0e-4);
    let prox_scale = -((gm + gp) / (gp * tau));

    for (idx, sv) in saved.into_iter().enumerate().rev() {
        let lyr = layers[idx];
        let moe = lyr.moe;
        let ec = e.saturating_mul(moe.cap);

        // 1. Optional composite Moreau `belief::prox_step` pullback.
        let dy_moe = if let Some((_, _, bnm, sb)) = prox_pair {
            let (nb, z_star) = b.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, y_star) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, move_y) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, dy_m) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            b = nb
                .step(kstep(
                    "axpby",
                    s_ax,
                    vec![("m", t), ("n", d)],
                    vec![1.0, -tau, 0.0],
                    vec![sv.z_moe, dx_cur],
                    vec![z_star],
                    true,
                ))
                .step(kstep(
                    bnm,
                    sb,
                    vec![("m", t), ("n", d)],
                    vec![gm, gp],
                    vec![sv.y_moe, z_star],
                    vec![y_star, move_y],
                    true,
                ))
                .step(kstep(
                    "axpby",
                    s_ax,
                    vec![("m", t), ("n", d)],
                    vec![prox_scale, 0.0, 0.0],
                    vec![move_y, move_y],
                    vec![dy_m],
                    true,
                ));
            dy_m
        } else {
            dx_cur
        };

        // 2. Top-K Routed SwiGLU MoE 0-BP Parseval + `RaggedGemm` pullback.
        let v_ec_d = make_view(&[u64::from(ec), u64::from(d)], "mc_ecd")?;
        let v_ec_ff = make_view(&[u64::from(ec), u64::from(ffn)], "mc_ecff")?;
        let v_ec_gu = make_view(&[u64::from(ec), u64::from(gu)], "mc_ecgu")?;
        let v_gdn = make_view(
            &[u64::from(moe.w_dn.in_dim), u64::from(moe.w_dn.out_dim)],
            "mc_gdn",
        )?;
        let v_ggu = make_view(
            &[u64::from(moe.w_gu.in_dim), u64::from(moe.w_gu.out_dim)],
            "mc_ggu",
        )?;

        let (nb, dy_routed) = b.scratch(BlockLayout::f32(), v_rd, ArenaLane::Compute);
        let (nb, d_act) = nb.scratch(BlockLayout::f32(), v_rff, ArenaLane::Compute);
        let (nb, d_gu) = nb.scratch(BlockLayout::f32(), v_rgu, ArenaLane::Compute);
        let (nb, dx_routed) = nb.scratch(BlockLayout::f32(), v_rd, ArenaLane::Compute);
        let (nb, dx_tok) = nb.scratch(BlockLayout::f32(), v_rd, ArenaLane::Compute);
        let (nb, dx_nm) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);

        let (nb, act_tile) = nb.scratch(BlockLayout::f32(), v_ec_ff, ArenaLane::Compute);
        let (nb, dy_tile) = nb.scratch(BlockLayout::f32(), v_ec_d, ArenaLane::Compute);
        let (nb, g_dn) = nb.scratch(BlockLayout::f32(), v_gdn, ArenaLane::Compute);
        let (nb, x_tile) = nb.scratch(BlockLayout::f32(), v_ec_d, ArenaLane::Compute);
        let (nb, dgu_tile) = nb.scratch(BlockLayout::f32(), v_ec_gu, ArenaLane::Compute);
        let (nb, g_gu) = nb.scratch(BlockLayout::f32(), v_ggu, ArenaLane::Compute);

        let nb = nb
            .step(kstep(
                "moe_bcast",
                s_mbcast,
                vec![("r", routed), ("t", t), ("d", d)],
                vec![],
                vec![dy_moe, moe.weights, moe.tok],
                vec![dy_routed],
                true,
            ))
            .step(kstep(
                "ragged_gemm_nt",
                s_rgnt,
                vec![
                    ("experts", e),
                    ("experts_p1", e + 1),
                    ("rows", routed),
                    ("tokens", routed),
                    ("n", ffn),
                    ("k", d),
                ],
                vec![1.0],
                vec![dy_routed, moe.w_dn.w, moe.off, moe.id_tok],
                vec![d_act],
                true,
            ))
            .step(kstep(
                "swiglu_gh3",
                s_swbwd,
                vec![("t", routed), ("ff", ffn), ("gu", gu)],
                vec![cfg.gh_sigma],
                vec![sv.pre_gu, d_act],
                vec![d_gu],
                true,
            ))
            .step(kstep(
                "ragged_gemm_nt",
                s_rgnt,
                vec![
                    ("experts", e),
                    ("experts_p1", e + 1),
                    ("rows", routed),
                    ("tokens", routed),
                    ("n", d),
                    ("k", gu),
                ],
                vec![1.0],
                vec![d_gu, moe.w_gu.w, moe.off, moe.id_tok],
                vec![dx_routed],
                true,
            ))
            .step(kstep(
                "row_gather",
                s_rgath,
                vec![("r", routed), ("t", routed), ("n", d)],
                vec![],
                vec![dx_routed, moe.tok_slots],
                vec![dx_tok],
                true,
            ))
            .step(kstep(
                "moe_sum",
                s_msum,
                vec![("outer", t), ("reduce", top_k), ("inner", d)],
                vec![],
                vec![dx_tok],
                vec![dx_nm],
                true,
            ))
            .step(kstep(
                "exp_tile",
                s_etile,
                vec![("ec", ec), ("rows", routed), ("cols", ffn)],
                vec![],
                vec![sv.act_ff, moe.r_tidx, moe.t_msk],
                vec![act_tile],
                true,
            ))
            .step(kstep(
                "exp_tile",
                s_etile,
                vec![("ec", ec), ("rows", routed), ("cols", d)],
                vec![],
                vec![dy_routed, moe.r_tidx, moe.t_msk],
                vec![dy_tile],
                true,
            ));
        let (nb, items) = mhc_gemm(
            nb,
            bag.items,
            &mut casts,
            sched,
            cfg.gemm_dtype,
            true,
            false,
            1.0,
            e,
            ffn,
            d,
            moe.cap,
            act_tile,
            dy_tile,
            g_dn,
        )?;
        let nb = nb
            .step(kstep(
                "exp_tile",
                s_etile,
                vec![("ec", ec), ("rows", t), ("cols", d)],
                vec![],
                vec![sv.xn_m, moe.x_tidx, moe.t_msk],
                vec![x_tile],
                true,
            ))
            .step(kstep(
                "exp_tile",
                s_etile,
                vec![("ec", ec), ("rows", routed), ("cols", gu)],
                vec![],
                vec![d_gu, moe.r_tidx, moe.t_msk],
                vec![dgu_tile],
                true,
            ));
        let (nb, items) = mhc_gemm(
            nb,
            items,
            &mut casts,
            sched,
            cfg.gemm_dtype,
            true,
            false,
            1.0,
            e,
            d,
            gu,
            moe.cap,
            x_tile,
            dgu_tile,
            g_gu,
        )?;
        bag = SpecSet { items };

        let (nb, nbag) = dense_step(
            nb, bag, &mut casts, sched, moe.w_dn, g_dn, None, cfg, ctrl, g_scale1,
        )?;
        let (nb, nbag) = dense_step(
            nb, nbag, &mut casts, sched, moe.w_gu, g_gu, None, cfg, ctrl, g_scale1,
        )?;
        bag = nbag;

        let (nb, m_dot) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
        let (nb, dm_m) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, gw_m) = nb.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
        let (nb, mn_w1) = nb.linear(lyr.moe_norm)?;
        let (nb, dx_mid) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);

        b = nb
            .step(kstep(
                "rms_tangent",
                s_rmst,
                vec![("m", t), ("n", d)],
                vec![inv_d, RMS_EPS],
                vec![sv.x_mid, lyr.moe_norm, dx_nm, sv.ss_m],
                vec![m_dot, dm_m],
                true,
            ))
            .step(kstep(
                "norm_grad",
                s_ng,
                vec![("d", d), ("t", t)],
                vec![inv_d, RMS_EPS],
                vec![sv.x_mid, dx_nm, sv.ss_m],
                vec![gw_m],
                true,
            ))
            .step(kstep(
                "gated_norm",
                s_gn,
                vec![("d", d)],
                vec![],
                vec![lyr.moe_norm, gw_m, ctrl, g_scale1],
                vec![mn_w1],
                true,
            ))
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", t), ("n", d)],
                vec![1.0, 1.0, 0.0],
                vec![dx_cur, dm_m],
                vec![dx_mid],
                true,
            ));

        // 3. Zero-atomic PISA `SparseAttnPull` + YaRN inverse RoPE pullback.
        let v_go = make_view(&[u64::from(d), u64::from(d)], "mc_go")?;
        let v_gqkv = make_view(&[u64::from(d), u64::from(qc)], "mc_gq")?;
        let (nb, g_out) = b.scratch(BlockLayout::f32(), v_go, ArenaLane::Compute);
        let (nb, items) = mhc_gemm(
            nb,
            bag.items,
            &mut casts,
            sched,
            cfg.gemm_dtype,
            true,
            false,
            1.0,
            1,
            d,
            d,
            t,
            sv.x_attn,
            dx_mid,
            g_out,
        )?;
        bag = SpecSet { items };
        let (nb, d_attn) = if let Some(kz) = lyr.out.kacz {
            let (nb, nbag, da) = kacz_pull(
                nb,
                bag,
                sched,
                t,
                d,
                d,
                kacz_r,
                cfg.kacz_iters,
                cfg.spd_steps,
                cfg.ridge,
                sv.x_attn,
                sv.y_out,
                dx_mid,
                kz,
                &ridx,
                g_scale1,
            )?;
            bag = nbag;
            (nb, da)
        } else {
            let (nb, da) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, items) = mhc_gemm(
                nb,
                bag.items,
                &mut casts,
                sched,
                cfg.gemm_dtype,
                false,
                true,
                1.0,
                1,
                t,
                d,
                d,
                dx_mid,
                lyr.out.w,
                da,
            )?;
            bag = SpecSet { items };
            (nb, da)
        };
        let (nb, nbag) = dense_step(
            nb,
            bag,
            &mut casts,
            sched,
            lyr.out,
            g_out,
            Some((sv.x_attn, dx_mid, t)),
            cfg,
            ctrl,
            g_scale1,
        )?;
        bag = nbag;

        let (nb, d_o) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
        let (nb, d_dot) = nb.scratch(BlockLayout::f32(), v_ht, ArenaLane::Compute);
        let (nb, dq) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
        let (nb, dk) = nb.scratch(attn_lay, v_kvtd, ArenaLane::Compute);
        let (nb, dv) = nb.scratch(attn_lay, v_kvtd, ArenaLane::Compute);
        let (nb, dqkv) = nb.scratch(BlockLayout::f32(), v_qc, ArenaLane::Compute);
        let (nb, g_qkv) = nb.scratch(BlockLayout::f32(), v_gqkv, ArenaLane::Compute);

        let nb = nb
            .step(kstep(
                aunp_nm,
                s_aunp,
                vec![("ht", ht), ("t", t), ("d", d), ("hd", hd)],
                vec![],
                vec![d_attn, pisa.ht_h, pisa.ht_t],
                vec![d_o],
                true,
            ))
            .step(kstep(
                fdot_nm,
                s_fdot,
                vec![("ht", ht), ("hd", hd)],
                vec![],
                vec![sv.out_ht, d_o],
                vec![d_dot],
                true,
            ));
        let nb = if let Some(sg) = s_gsum {
            let (nb, dk_h) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
            let (nb, dv_h) = nb.scratch(attn_lay, v_htd, ArenaLane::Compute);
            nb.step(kstep(
                sbwd_nm,
                s_spull,
                vec![
                    ("heads", qh),
                    ("kv_heads", kvh),
                    ("seq_q", t),
                    ("seq_kv", t),
                    ("head_dim", hd),
                    ("block_size", pisa.block_size),
                    ("sel_k", pisa.sel_k),
                    ("q_blocks", pisa.q_blocks),
                ],
                vec![attn_scale],
                vec![sv.q, sv.k, sv.v, d_o, pisa.sel, pisa.cnt, sv.lse, d_dot],
                vec![dq, dk_h, dv_h],
                true,
            ))
            .step(kstep(
                gsum_nm,
                sg,
                vec![("outer", kvh), ("reduce", qh / kvh), ("inner", t * hd)],
                vec![],
                vec![dk_h, dv_h],
                vec![dk, dv],
                true,
            ))
        } else {
            nb.step(kstep(
                sbwd_nm,
                s_spull,
                vec![
                    ("heads", qh),
                    ("kv_heads", kvh),
                    ("seq_q", t),
                    ("seq_kv", t),
                    ("head_dim", hd),
                    ("block_size", pisa.block_size),
                    ("sel_k", pisa.sel_k),
                    ("q_blocks", pisa.q_blocks),
                ],
                vec![attn_scale],
                vec![sv.q, sv.k, sv.v, d_o, pisa.sel, pisa.cnt, sv.lse, d_dot],
                vec![dq, dk, dv],
                true,
            ))
        };
        let nb = nb.step(kstep(
            djoin_nm,
            s_djoin,
            vec![("t", t), ("qc", qc), ("ht", ht), ("kvt", kvt), ("hd", hd)],
            vec![],
            vec![
                dq, dk, dv, pisa.ckind, pisa.chead, pisa.cdim, pisa.cpair, pisa.cisgn, pisa.rcos,
                pisa.rsin,
            ],
            vec![dqkv],
            true,
        ));
        let (nb, items) = mhc_gemm(
            nb,
            bag.items,
            &mut casts,
            sched,
            cfg.gemm_dtype,
            true,
            false,
            1.0,
            1,
            d,
            qc,
            t,
            sv.xn_a,
            dqkv,
            g_qkv,
        )?;
        bag = SpecSet { items };

        let (nb, dx_na) = if let Some(kz) = lyr.qkv.kacz {
            let (nb, nbag, dxn) = kacz_pull(
                nb,
                bag,
                sched,
                t,
                d,
                qc,
                kacz_r,
                cfg.kacz_iters,
                cfg.spd_steps,
                cfg.ridge,
                sv.xn_a,
                sv.y_qkv,
                dqkv,
                kz,
                &ridx,
                g_scale1,
            )?;
            bag = nbag;
            (nb, dxn)
        } else {
            let (nb, dxn) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
            let (nb, items) = mhc_gemm(
                nb,
                bag.items,
                &mut casts,
                sched,
                cfg.gemm_dtype,
                false,
                true,
                1.0,
                1,
                t,
                d,
                qc,
                dqkv,
                lyr.qkv.w,
                dxn,
            )?;
            bag = SpecSet { items };
            (nb, dxn)
        };
        let (nb, nbag) = dense_step(
            nb,
            bag,
            &mut casts,
            sched,
            lyr.qkv,
            g_qkv,
            Some((sv.xn_a, dqkv, t)),
            cfg,
            ctrl,
            g_scale1,
        )?;
        bag = nbag;

        let (nb, a_dot) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
        let (nb, dm_a) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, gw_a) = nb.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
        let (nb, an_w1) = nb.linear(lyr.attn_norm)?;
        let (nb, dx_prev) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);

        b = nb
            .step(kstep(
                "rms_tangent",
                s_rmst,
                vec![("m", t), ("n", d)],
                vec![inv_d, RMS_EPS],
                vec![sv.x_in0, lyr.attn_norm, dx_na, sv.ss_a],
                vec![a_dot, dm_a],
                true,
            ))
            .step(kstep(
                "norm_grad",
                s_ng,
                vec![("d", d), ("t", t)],
                vec![inv_d, RMS_EPS],
                vec![sv.x_in0, dx_na, sv.ss_a],
                vec![gw_a],
                true,
            ))
            .step(kstep(
                "gated_norm",
                s_gn,
                vec![("d", d)],
                vec![],
                vec![lyr.attn_norm, gw_a, ctrl, g_scale1],
                vec![an_w1],
                true,
            ))
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", t), ("n", d)],
                vec![1.0, 1.0, 0.0],
                vec![dx_mid, dm_a],
                vec![dx_prev],
                true,
            ));
        dx_cur = dx_prev;
    }

    let plan = b.compile()?;
    Ok(MhcPlan {
        plan,
        specs: bag.items,
        slots: MhcSlots {
            tokens,
            ctrl,
            g_ema: g_ema0,
            g_bk: g_bk0,
            g_scale: g_scale0,
            g_acc: g_acc0,
            nll: nll0,
            embed: embed0,
            emb_mom: emb_mom0,
            emb_prec: emb_prec0,
            final_norm,
            short,
            pisa,
            layers,
            ridx,
        },
        eval_steps,
        model: *model,
        cfg,
        kacz_rows: kacz_r,
    })
}

impl MhcPlan {
    /// Seeds all `mHC4` embeddings, RMSNorm gains, dense attention projections,
    /// routed MoE experts, YaRN rotary tables, and PISA causal block tables on
    /// any [`Target`] (`Cpu`, `Metal`, `Cuda`).
    pub fn init_mhc<T: Target>(
        &self,
        st: &mut State<T>,
        seed: u64,
        lr: f32,
        elr: f32,
    ) -> Result<(), T::Err> {
        let d = self.model.d_model;
        let t = self.model.chunk_rows;
        let vocab = self.slots.short.vocab;
        let n_layers = self.model.layers;

        let rng = SplitRng(seed ^ 0x517c_c1b7_2722_0a95);
        let (mut rng, emb) = rng.normals((vocab as usize) * (d as usize), 0.04);
        st.write_f32(self.slots.embed, &emb)?;
        st.write_f32(self.slots.emb_prec, &vec![1.0f32; d as usize])?;
        st.write_f32(self.slots.final_norm, &vec![1.0f32; d as usize])?;

        for lyr in &self.slots.layers {
            st.write_f32(lyr.attn_norm, &vec![1.0f32; d as usize])?;
            st.write_f32(lyr.moe_norm, &vec![1.0f32; d as usize])?;
            rng = init_dense(st, rng, lyr.qkv, n_layers)?;
            rng = init_dense(st, rng, lyr.out, n_layers)?;
            rng = init_moe(st, rng, lyr.moe, t, d, n_layers)?;
        }

        write_pisa(st, self.slots.pisa, t, d, self.model.yarn)?;
        let tree = self.model.pisa_tree();
        let pisa_b = local_pisa(t, tree.block_size, tree.sel_leaf);
        st.write_u32(self.slots.pisa.sel, &pisa_b.sel)?;
        st.write_u32(self.slots.pisa.cnt, &pisa_b.cnt)?;

        st.write_f32(self.slots.g_scale, &[1.0])?;
        self.set_lr(st, lr, elr)?;
        self.rotate_kacz(st, 0)
    }

    /// Updates device-resident `ctrl` learning rates (`32 B` write).
    pub fn set_lr<T: Target>(&self, st: &mut State<T>, lr: f32, elr: f32) -> Result<(), T::Err> {
        let mut cvec = [0.0f32; CTRL_LEN];
        cvec[CTRL_LR] = lr;
        cvec[CTRL_ELR] = elr;
        cvec[CTRL_ACC] = 1.0;
        cvec[CTRL_SCALE] = 1.0;
        cvec[CTRL_BETA] = self.cfg.momentum;
        cvec[CTRL_DECAY] = self.cfg.decay;
        cvec[CTRL_RIDGE] = self.cfg.ridge;
        st.write_f32(self.slots.ctrl, &cvec)
    }

    fn rotate_kacz<T: Target>(&self, st: &mut State<T>, step: u64) -> Result<(), T::Err> {
        if self.slots.ridx.is_empty() {
            return Ok(());
        }
        let r = self.kacz_rows;
        let t = self.model.chunk_rows.max(1);
        let n_blk = self.slots.ridx.len() as u64;
        for (bi, &slot) in self.slots.ridx.iter().enumerate() {
            let base = ((step.wrapping_mul(n_blk) + bi as u64) * u64::from(r)) % u64::from(t);
            let rows: Vec<u32> = (0..r)
                .map(|i| ((base + u64::from(i)) % u64::from(t)) as u32)
                .collect();
            st.write_u32(slot, &rows)?;
        }
        Ok(())
    }

    fn bind_batch<T: Target>(
        &self,
        st: &mut State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(), T::Err> {
        let t = self.model.chunk_rows as usize;
        if tokens.len() != t || labels.len() != t {
            return Err(T::Err::from(format!(
                "step_mhc expected {t} tokens/labels, got {}/{}",
                tokens.len(),
                labels.len()
            )));
        }
        st.write_u32(self.slots.tokens, tokens)?;
        let short_b = sample_shortlist(self.model.head, labels, self.slots.short.shortlist, seed)
            .map_err(T::Err::from)?;
        write_shortlist(st, self.slots.short, &short_b)?;
        for (li, lyr) in self.slots.layers.iter().enumerate() {
            let route = build_route(
                tokens,
                lyr.moe.experts,
                lyr.moe.top_k,
                lyr.moe.cap,
                li as u32,
            );
            write_route(st, lyr.moe, &route)?;
        }
        Ok(())
    }

    /// Executes one full `mHC4` forward + backward + device-gated update step
    /// on any [`Target`] (`Cpu`, `Metal`, `Cuda`) and returns mean shortlist
    /// NLL.
    pub fn step_mhc<T: Target>(
        &self,
        mut st: State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(State<T>, f64), T::Err> {
        let step_no = st.step();
        self.bind_batch(&mut st, tokens, labels, seed)?;
        self.rotate_kacz(&mut st, step_no)?;
        st = st.run()?;
        let nll = st.read_f32(self.slots.nll, self.model.chunk_rows as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>()
            / f64::from(self.model.chunk_rows.max(1));
        Ok((st, mean))
    }

    /// Evaluates forward-only mean shortlist NLL via `run_prefix(eval_steps)`
    /// without mutating weights, momentum, or guard state.
    pub fn eval_mhc<T: Target>(
        &self,
        mut st: State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(State<T>, f64), T::Err> {
        self.bind_batch(&mut st, tokens, labels, seed)?;
        st = st.run_prefix(self.eval_steps)?;
        let nll = st.read_f32(self.slots.nll, self.model.chunk_rows as usize)?;
        let mean = nll.iter().map(|&v| f64::from(v)).sum::<f64>()
            / f64::from(self.model.chunk_rows.max(1));
        Ok((st, mean))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::ir::metal;
    use crate::semantics::ir::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_aligned};
    use crate::semantics::plan::Ownership;
    use crate::semantics::target::Cpu;

    fn verify_emit(specs: &[(KernelSpec, TileSchedule)]) {
        for (base_spec, sched) in specs {
            let mut spec = base_spec.clone();
            spec.schedule = *sched;
            spec.validate().expect(spec.name);

            let msl = metal::emit_metal(&spec).unwrap();
            assert!(
                msl.contains(&format!("kernel void {}", spec.name)),
                "Metal MSL missing entry for {}",
                spec.name
            );

            let bc = emit_aligned(&spec, 90, TileIrVersion::V13_3, 16)
                .unwrap_or_else(|e| panic!("TileIR sm_90 V13_3 failed on {}: {e}", spec.name));
            assert_eq!(&bc[..8], &TILEIR_MAGIC);
            assert_eq!(bc.last().copied(), Some(0x00));
            let hdr = decode_header(&bc)
                .unwrap_or_else(|e| panic!("TileIR decode_header failed on {}: {e}", spec.name));
            assert_eq!((hdr.major, hdr.minor, hdr.tag), (13, 3, 0));
            assert!(hdr.sections >= 5);
        }
    }

    #[test]
    fn gumbel_train() {
        let rows = 12u32;
        let dim = 16u32;
        let vocab = 256u32;
        let head = HeadKind::GumbelSoftmax { vocab, k: 8 };
        let rp = lower_readout(rows, dim, head, MhcCfg::default(), TileSchedule::default())
            .expect("lower_readout");

        // Verify strictly 0 `[T, V]` (`12 * 256`) allocations: active shortlist
        // is `S = 12 + 8 = 20 << 256`.
        let full_tv_bytes = u64::from(rows) * u64::from(vocab) * 4;
        for val in &rp.plan.values {
            let dims = &val.view.dims[..usize::from(val.view.rank)];
            assert_ne!(
                dims,
                &[u64::from(rows), u64::from(vocab)],
                "forbidden [T, V] tensor allocated: {val:?}"
            );
            assert_ne!(
                dims,
                &[u64::from(vocab), u64::from(rows)],
                "forbidden [V, T] tensor allocated: {val:?}"
            );
        }
        assert_eq!(rp.slots.short.shortlist, 20);
        assert!(u64::from(rows) * u64::from(rp.slots.short.shortlist) * 4 < full_tv_bytes / 10);
        assert!(matches!(rp.plan.values[0].ownership, Ownership::Persistent));

        verify_emit(&rp.specs);

        let mut st = State::new(Cpu, rp.plan.clone(), &rp.specs, Vec::new()).expect("state");
        rp.init_readout(&mut st, 17, 0.25).expect("init_readout");

        let mut x_in = vec![0.0f32; (rows * dim) as usize];
        let mut labels = vec![0u32; rows as usize];
        for r in 0..rows as usize {
            let cls = ((r * 13 + 5) % (vocab as usize)) as u32;
            labels[r] = cls;
            for c_i in 0..dim as usize {
                let phase = ((r + 1) * (c_i + 3)) as f64 * 0.37;
                x_in[r * (dim as usize) + c_i] = Real::sin(phase) as f32;
            }
        }

        let mut losses = Vec::with_capacity(6);
        for step in 0..6u64 {
            let (ns, loss) = rp
                .step_readout(st, &x_in, &labels, 100 + step)
                .expect("step_readout");
            st = ns;
            assert!(
                loss.is_finite(),
                "non-finite Gumbel readout loss at {step}: {loss}"
            );
            losses.push(loss);
        }
        assert!(
            losses[5] < losses[0] - 0.5,
            "expected GumbelSoftmax (K=8) loss decrease over 6 steps: {losses:?}"
        );
        for w in losses.windows(2) {
            assert!(
                w[1] < w[0],
                "expected strictly decreasing GumbelSoftmax loss across 6 steps: {losses:?}"
            );
        }
    }

    #[test]
    fn expert_batched() {
        fn update(mode: OptMode, experts: u32, down: bool, grad: &[f32]) -> Vec<f32> {
            let cfg = MhcCfg {
                mode,
                ..MhcCfg::default()
            };
            let (b, moe) = alloc_moe(
                PlanBuilder::new("expert_muon"),
                8,
                5,
                2,
                experts,
                1,
                cfg.mode,
                cfg.kron_rank,
            )
            .unwrap();
            let slot = if down { moe.w_dn } else { moe.w_gu };
            assert!(slot.prec.is_none());
            assert_eq!(slot.matrices, experts);
            let alloc = |b: PlanBuilder, size: usize| {
                b.persistent(
                    BlockLayout::f32(),
                    make_view(&[size as u64], "test").unwrap(),
                    Sharding::Replicated,
                )
            };
            let (b, g) = alloc(b, grad.len());
            let (b, ctrl) = alloc(b, CTRL_LEN as usize);
            let (b, scale) = alloc(b, 1);
            let (b, specs) = dense_step(
                b,
                SpecSet::new(),
                &mut CastCache::new(),
                TileSchedule::default(),
                slot,
                g,
                None,
                cfg,
                ctrl,
                scale,
            )
            .unwrap();
            verify_emit(&specs.items);
            let mut st = State::new(Cpu, b.compile().unwrap(), &specs.items, Vec::new()).unwrap();
            let mut control = vec![0.; CTRL_LEN as usize];
            control[CTRL_LR as usize] = 0.1;
            st.write_f32(ctrl, &control).unwrap();
            st.write_f32(scale, &[1.]).unwrap();
            assert_eq!(slot.rmt.is_some(), mode == OptMode::RmtPolar);
            if let Some(rmt) = slot.rmt {
                init_rmt(&mut st, rmt).unwrap();
            }
            st.write_f32(g, grad).unwrap();
            st = st.run().unwrap();
            st.run().unwrap().read_f32(slot.w, grad.len()).unwrap()
        }
        for mode in [OptMode::Polar, OptMode::RmtPolar] {
            for (down, size) in [(false, 20), (true, 10)] {
                let grad: Vec<_> = (0..3 * size)
                    .map(|i| {
                        let scale = [0.0, 0.01, 10.0][i / size];
                        scale * (((i * 13 + 5) % 17) as f32 - 8.)
                    })
                    .collect();
                let batched = update(mode, 3, down, &grad);
                for (g, actual) in grad.chunks(size).zip(batched.chunks(size)) {
                    let expected = update(mode, 1, down, g);
                    if g.iter().any(|x| *x != 0.) {
                        assert!(expected.iter().any(|x| x.abs() > 1e-4));
                    }
                    for (x, y) in actual.iter().zip(expected) {
                        assert!((x - y).abs() < 1e-5, "{x} vs {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn expert_policy() {
        for (requested, effective) in [
            (OptMode::Polar, OptMode::Polar),
            (OptMode::RmtPolar, OptMode::RmtPolar),
            (OptMode::MndDiag, OptMode::MndDiag),
            (OptMode::Polya, OptMode::Polya),
            (OptMode::MndPolar, OptMode::Polya),
            (OptMode::NewtonPolar, OptMode::Polya),
            (OptMode::KronPolar, OptMode::Polya),
        ] {
            let (_, moe) =
                alloc_moe(PlanBuilder::new("policy"), 8, 5, 2, 3, 1, requested, 8).unwrap();
            assert_eq!((moe.w_gu.mode, moe.w_dn.mode), (effective, effective));
        }
        assert!(
            alloc_moe(
                PlanBuilder::new("policy"),
                8,
                5,
                2,
                3,
                1,
                OptMode::KronDiag,
                8
            )
            .is_err()
        );
    }

    #[test]
    fn mhc_train() {
        let model = ModelConfig {
            d_model: 16,
            layers: 2,
            kv_anchors: 2,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            ffn_width: 16,
            experts: 4,
            top_k: 2,
            context: 16,
            chunk_rows: 16,
            yarn: YarnConfig::default(),
            head: HeadKind::GumbelSoftmax { vocab: 256, k: 8 },
        };
        let cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
        let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc");

        // Verify all required IR patterns are present in the compiled spec set
        // and compile cleanly through Metal 4 MSL and Hopper sm_90 TileIR
        // V13.3.
        assert!(
            mp.specs
                .iter()
                .any(|(s, _)| matches!(s.pattern, Pattern::BlockSparseAttn { .. }))
        );
        assert!(
            mp.specs
                .iter()
                .any(|(s, _)| matches!(s.pattern, Pattern::SparseAttnPull { .. }))
        );
        assert!(
            mp.specs
                .iter()
                .any(|(s, _)| matches!(s.pattern, Pattern::RaggedGemm { trans_b: false, .. }))
        );
        assert!(
            mp.specs
                .iter()
                .any(|(s, _)| matches!(s.pattern, Pattern::RaggedGemm { trans_b: true, .. }))
        );
        assert!(
            mp.specs
                .iter()
                .any(|(s, _)| matches!(s.pattern, Pattern::CsrAccum { .. }))
        );
        assert!(mp.specs.iter().any(|(s, _)| s.name == "prox_step_c"));
        verify_emit(&mp.specs);

        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
        mp.init_mhc(&mut st, 42, 0.08, 0.22).expect("init_mhc");

        let tokens: Vec<u32> = (0..16).map(|i| (i * 11 + 3) % 256).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 11 + 7) % 256).collect();

        let mut losses = Vec::with_capacity(6);
        for step in 0..6u64 {
            let (ns, loss) = mp
                .step_mhc(st, &tokens, &labels, 500 + step)
                .expect("step_mhc");
            assert!(
                loss.is_finite(),
                "non-finite mHC4 loss at step {step}: {loss}"
            );
            let (ns, eval_loss) = mp.eval_mhc(ns, &tokens, &labels, 500).expect("eval_mhc");
            st = ns;
            losses.push(eval_loss);
        }
        assert!(
            losses[5] < losses[0] - 0.5,
            "expected mHC4 loss drop over 6 steps: {losses:?}"
        );
        for w in losses.windows(2) {
            assert!(
                w[1] < w[0],
                "expected strictly decreasing mHC4 loss across 6 steps: {losses:?}"
            );
        }
    }

    #[test]
    fn mhc_pullback() {
        let model = ModelConfig {
            d_model: 16,
            layers: 1,
            kv_anchors: 2,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            ffn_width: 16,
            experts: 4,
            top_k: 2,
            context: 16,
            chunk_rows: 16,
            yarn: YarnConfig::default(),
            head: HeadKind::GumbelSoftmax { vocab: 64, k: 8 },
        };
        let tokens: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
        let labels: Vec<u32> = (0..16).map(|i| (i * 7 + 5) % 64).collect();
        let mut finals = Vec::new();
        for mode in [OptMode::NewtonPolar, OptMode::KronPolar, OptMode::RmtPolar] {
            let mut cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
            cfg.mode = mode;
            let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc");
            verify_emit(&mp.specs);
            let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
            mp.init_mhc(&mut st, 42, 0.08, 0.22).expect("init_mhc");
            let mut l0 = 0.0;
            let mut l_end = 0.0;
            for step in 0..4u64 {
                let (ns, loss) = mp
                    .step_mhc(st, &tokens, &labels, 700 + step)
                    .expect("step_mhc");
                st = ns;
                assert!(
                    loss.is_finite(),
                    "non-finite {mode:?} loss at {step}: {loss}"
                );
                if step == 0 {
                    l0 = loss;
                }
                l_end = loss;
            }
            assert!(
                l_end < l0 - 0.1,
                "{mode:?} failed to descend on mHC4: {l0:.4} -> {l_end:.4}"
            );
            finals.push(l_end);
        }
        assert!(
            (finals[0] - finals[1]).abs() > 1.0e-5,
            "KronPolar collapsed to NewtonPolar on mHC4: {finals:?}"
        );
    }
}
