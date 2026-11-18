//! Single-source (`no_std`) SSA IR lowering for `1M`-context (`chunk_rows`,
//! e.g. `256 x 4,096 = 1,048,576` tokens) streaming `mHC4` forward & reverse
//! cross-chunk `dK, dV` pullback (`StreamPlan`, `lower_stream`) with strictly
//! bounded `O(chunk_rows * d_model)` TLSF scratch arena memory.
//!
//! Grounded 1-to-1 in Lean 4 kernel-verified theorems
//! (`BauxResearch.Optimization.BayesOp.chunk_exact`, `chunk_fact`) and
//! Kool, van Hoof, & Welling (2019, ICML, arXiv:1903.06059) self-normalized
//! Horvitz-Thompson Gumbel-Top-K shortlist readouts:
//! - Forward sweep (`c in 0..num_chunks`, `run_prefix(fwd_steps)`): writes each
//!   chunk's YaRN-rotated `(K_c, V_c)` into persistent `(k_cache, v_cache)` via
//!   zero-atomic `ops::lbl_accum`, gathers `O(chunk_rows)` hierarchical PISA
//!   anchor blocks from `0..c*chunk_rows`, runs causal `ops::sparse_attn`,
//!   Top-K routed SwiGLU MoE (`ops::ragged_gemm`), optional composite Moreau
//!   `prox_fwd`, and shortlist NLL accumulation.
//! - Reverse sweep (`c in (0..num_chunks).rev()`, `run()`): rematerializes
//!   chunk `c`'s activations in `O(chunk_rows * d_model)` scratch with frozen
//!   weights, runs `ops::sparse_pull(true, ...)` over the `[chunk_rows, 2 *
//!   chunk_rows]` PISA window, merges cross-chunk `(dK, dV)` credits from
//!   future chunks `> c`, scatters past-window `(dK, dV)` credits to `< c` via
//!   `ops::lbl_accum`, accumulates parameter gradients on-device, and commits
//!   all updates on-device at `c == 0` (`0` host math in the chunk loop).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::semantics::arena::{ArenaLane, BlockLayout};
use crate::semantics::bayes_op::lower::lower_ir::{
    PullMode, attn_pack, attn_unpack, col_sqema, dqkv_join, gated_norm, gated_polya, norm_grad,
    prox_fwd, row_gather, swiglu_fwd, swiglu_pull, vec_sum,
};
use crate::semantics::bayes_op::lower::lower_mhc::{
    DenseSlots, MhcCfg, MoeSlots, PisaSlots, RMS_EPS, ShortSlots, SpecSet, SplitRng, alloc_dense,
    alloc_moe, alloc_pisa, alloc_shortlist, build_route, dense_step, exp_tile, init_dense,
    init_moe, kacz_pull, kstep, kv_split, logit_offset, make_view, mat_flip, moe_bcast, moe_pack,
    moe_sum, q_split, sample_shortlist, shortlist_dims, write_pisa, write_route, write_shortlist,
    write_yarn,
};
use crate::semantics::bayes_op::model::ModelConfig;
use crate::semantics::ir::belief::{self, ProxKind};
use crate::semantics::ir::ops;
use crate::semantics::ir::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf, sp,
};
use crate::semantics::plan::{CompiledPlan, PlanBuilder, Sharding, ValId};
use crate::semantics::target::{
    CTRL_ACC, CTRL_BETA, CTRL_DECAY, CTRL_ELR, CTRL_LEN, CTRL_LR, CTRL_PHASE, CTRL_RIDGE,
    CTRL_SCALE, State, Target,
};

fn c(v: f32) -> Expr {
    Expr::c(v)
}

// =========================================================================
// `O(chunk_rows)` Streaming KV / dKV & On-Device Accumulation Kernel Specs
// =========================================================================

/// Gathers `rows` token columns from transposed persistent cache
/// `table: Mat(width, vocab)` (`[kvh * hd, context]`) into token-major
/// `out: Mat(rows, width)` (`[chunk_rows, kvh * hd]`) using exact 64-bit
/// integer indexing across CPU, Metal 4, and CUDA TileIR.
#[must_use]
pub fn col_gather() -> KernelSpec {
    let (rows, width, vocab) = (Dim::Sym("rows"), Dim::Sym("width"), Dim::Sym("vocab"));
    let tok = Expr::load(1, Expr::Row);
    let idx = Expr::fma(Expr::Col, Expr::dim(vocab), tok);
    KernelSpec {
        name: "col_gather",
        dims: vec!["rows", "width", "vocab"],
        bufs: vec![
            buf("table", DType::F32, Shape::Mat(width, vocab), Access::Read),
            buf("ids", DType::U32, Shape::Vec(rows), Access::Read),
            buf("out", DType::F32, Shape::Mat(rows, width), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols: width,
            stores: vec![(2, Expr::load(0, idx))],
        },
    }
}

/// Phase-gated cache overwrite delta `out = ctrl[CTRL_PHASE] * (new_v -
/// old_v)`: overwrites `(k_cache, v_cache)` via `ops::lbl_accum` when
/// `CTRL_PHASE == 1` (forward sweep) and leaves `(k_cache, v_cache)`
/// bit-identical when `CTRL_PHASE == 0` (reverse rematerialization).
#[must_use]
pub fn phase_diff() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let phase = Expr::load(2, Expr::ConstU32(CTRL_PHASE as u32));
    let delta = Expr::mul(phase, Expr::sub(Expr::mat(0), Expr::mat(1)));
    KernelSpec {
        name: "phase_diff",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("new_v", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("old_v", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("out", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, delta)],
        },
    }
}

/// Packs gathered past PISA tokens `past_tok: [t, kvh * hd]` (`0..t`) and
/// current-chunk tokens `cur_h: [kvh * t, hd]` (`t..2*t`) into native-GQA
/// window `win_out: [kvh * 2 * t, hd]` with both `Select` branches strictly
/// bounds-safe on `[0..t)`.
#[must_use]
pub fn win_pack() -> KernelSpec {
    let (wkvt, t, kw, kvt, hd) = (
        Dim::Sym("wkvt"),
        Dim::Sym("t"),
        Dim::Sym("kw"),
        Dim::Sym("kvt"),
        Dim::Sym("hd"),
    );
    let kh = Expr::load(2, Expr::Row);
    let ti = Expr::load(3, Expr::Row);
    let is_cur = Expr::load(4, Expr::Row);
    let p_col = Expr::fma(kh.clone(), Expr::dim(hd), Expr::Col);
    let p_idx = Expr::fma(ti.clone(), Expr::dim(kw), p_col);
    let c_row = Expr::fma(kh, Expr::dim(t), ti);
    let c_idx = Expr::fma(c_row, Expr::dim(hd), Expr::Col);
    let val = Expr::sel(is_cur, Expr::load(1, c_idx), Expr::load(0, p_idx));
    KernelSpec {
        name: "win_pack",
        dims: vec!["wkvt", "t", "kw", "kvt", "hd"],
        bufs: vec![
            buf("past_tok", DType::F32, Shape::Mat(t, kw), Access::Read),
            buf("cur_h", DType::F32, Shape::Mat(kvt, hd), Access::Read),
            buf("w_kh", DType::U32, Shape::Vec(wkvt), Access::Read),
            buf("w_ti", DType::U32, Shape::Vec(wkvt), Access::Read),
            buf("w_cur", DType::F32, Shape::Vec(wkvt), Access::Read),
            buf("win_out", DType::F32, Shape::Mat(wkvt, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: wkvt,
            cols: hd,
            stores: vec![(5, val)],
        },
    }
}

/// Extracts past-window credits `dk_past: [t, kvh * hd]` (`0..t` per KV head)
/// from `dk_win: [kvh * 2 * t, hd]` for zero-atomic `ops::lbl_accum` scatter
/// into persistent `(dk_cache, dv_cache)`.
#[must_use]
pub fn dkv_past() -> KernelSpec {
    let (t, kw, wkvt, wseq, hd) = (
        Dim::Sym("t"),
        Dim::Sym("kw"),
        Dim::Sym("wkvt"),
        Dim::Sym("wseq"),
        Dim::Sym("hd"),
    );
    let kh = Expr::load(1, Expr::Col);
    let cd = Expr::load(2, Expr::Col);
    let w_row = Expr::fma(kh, Expr::dim(wseq), Expr::Row);
    let w_idx = Expr::fma(w_row, Expr::dim(hd), cd);
    KernelSpec {
        name: "dkv_past",
        dims: vec!["t", "kw", "wkvt", "wseq", "hd"],
        bufs: vec![
            buf("dk_win", DType::F32, Shape::Mat(wkvt, hd), Access::Read),
            buf("kw_h", DType::U32, Shape::Vec(kw), Access::Read),
            buf("kw_d", DType::U32, Shape::Vec(kw), Access::Read),
            buf("dk_past", DType::F32, Shape::Mat(t, kw), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: t,
            cols: kw,
            stores: vec![(3, Expr::load(0, w_idx))],
        },
    }
}

/// Merges intra-chunk credit `dk_win[kh, t + ti, c]` with accumulated future
/// cross-chunk credit `ctrl[CTRL_ACC] * dk_cross[ti, kh * hd + c]` into
/// `dk_cur: [kvh * t, hd]` for `dqkv_join`.
#[must_use]
pub fn dkv_cur() -> KernelSpec {
    let (kvt, hd, wkvt, wseq, t, kw) = (
        Dim::Sym("kvt"),
        Dim::Sym("hd"),
        Dim::Sym("wkvt"),
        Dim::Sym("wseq"),
        Dim::Sym("t"),
        Dim::Sym("kw"),
    );
    let clen = Dim::Lit(CTRL_LEN as u32);
    let kh = Expr::load(2, Expr::Row);
    let ti = Expr::load(3, Expr::Row);
    let acc = Expr::load(4, Expr::ConstU32(CTRL_ACC as u32));
    let w_row = Expr::add(
        Expr::fma(kh.clone(), Expr::dim(wseq), Expr::dim(t)),
        ti.clone(),
    );
    let w_idx = Expr::fma(w_row, Expr::dim(hd), Expr::Col);
    let intra = Expr::load(0, w_idx);
    let cr_col = Expr::fma(kh, Expr::dim(hd), Expr::Col);
    let cr_idx = Expr::fma(ti, Expr::dim(kw), cr_col);
    let cross = Expr::load(1, cr_idx);
    KernelSpec {
        name: "dkv_cur",
        dims: vec!["kvt", "hd", "wkvt", "wseq", "t", "kw"],
        bufs: vec![
            buf("dk_win", DType::F32, Shape::Mat(wkvt, hd), Access::Read),
            buf("dk_cross", DType::F32, Shape::Mat(t, kw), Access::Read),
            buf("kv_h", DType::U32, Shape::Vec(kvt), Access::Read),
            buf("kv_t", DType::U32, Shape::Vec(kvt), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("dk_cur", DType::F32, Shape::Mat(kvt, hd), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: kvt,
            cols: hd,
            stores: vec![(5, Expr::fma(acc, cross, intra))],
        },
    }
}

/// On-device chunk gradient / scalar loss accumulator:
/// `acc = ctrl[CTRL_ACC] * acc + grad` (`CTRL_ACC == 0` initializes on first
/// chunk; `CTRL_ACC == 1` accumulates across subsequent chunks).
#[must_use]
pub fn grad_accum() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let af = Expr::load(2, Expr::ConstU32(CTRL_ACC as u32));
    KernelSpec {
        name: "grad_accum",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("acc", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, Expr::fma(af, Expr::mat(0), Expr::mat(1)))],
        },
    }
}

/// Scales a persistent gradient accumulator `dst = ctrl[CTRL_ACC] * dst` prior
/// to sparse `ops::lbl_accum` scatter across streaming chunks.
#[must_use]
pub fn scale_mat() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let clen = Dim::Lit(CTRL_LEN as u32);
    let af = Expr::load(1, Expr::ConstU32(CTRL_ACC as u32));
    KernelSpec {
        name: "scale_mat",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("dst", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, Expr::mul(af, Expr::mat(0)))],
        },
    }
}

/// Streaming pre-commit spike guard gated by `ctrl[CTRL_SCALE]`:
/// when `ctrl[CTRL_SCALE] > 0` (final reverse chunk `c == 0`), evaluates the
/// spike guard over accumulated full-sequence mean NLL `loss_acc * inv_ctx` and
/// emits `scale in {0, 1}`; on intermediate reverse chunks (`c > 0`), preserves
/// `(ema, bk, acc)` bit-identically and writes `scale = 0.0` so weights stay
/// invariant during activation rematerialization.
#[must_use]
pub fn stream_guard() -> KernelSpec {
    let one = Dim::Lit(1);
    let clen = Dim::Lit(CTRL_LEN as u32);
    let inv_ctx = Expr::Param(0);
    let beta = Expr::Param(1);
    let spike = Expr::Param(2);
    let floor = Expr::Param(3);

    let loss = Expr::mul(Expr::BufElem(0), inv_ctx);
    let ema = Expr::BufElem(1);
    let bk = Expr::BufElem(2);
    let acc = Expr::BufElem(4);
    let commit = Expr::load(5, Expr::ConstU32(CTRL_SCALE as u32));

    let limit = Expr::mul(spike, Expr::max(ema.clone(), floor));
    let is_warm = Expr::sel(acc.clone(), c(1.0), c(0.0));
    let is_fin = Expr::sel(
        Expr::add(Expr::sub(loss.clone(), loss.clone()), c(1.0)),
        c(1.0),
        c(0.0),
    );
    let is_hi = Expr::mul(
        is_warm,
        Expr::sel(Expr::sub(loss.clone(), limit), c(1.0), c(0.0)),
    );
    let is_spike = Expr::sub(c(1.0), Expr::mul(is_fin.clone(), Expr::sub(c(1.0), is_hi)));
    let cand_ema = Expr::sel(
        is_fin.clone(),
        Expr::sel(
            acc.clone(),
            Expr::sel(
                is_spike.clone(),
                ema.clone(),
                Expr::fma(
                    beta.clone(),
                    ema.clone(),
                    Expr::mul(Expr::sub(c(1.0), beta), loss.clone()),
                ),
            ),
            loss,
        ),
        ema.clone(),
    );
    let cand_bk = Expr::add(bk.clone(), is_spike.clone());
    let cand_scale = Expr::sub(c(1.0), is_spike);
    let cand_acc = Expr::sel(is_fin, c(1.0), acc.clone());

    let next_ema = Expr::sel(commit.clone(), cand_ema, ema);
    let next_bk = Expr::sel(commit.clone(), cand_bk, bk);
    let next_scale = Expr::sel(commit.clone(), cand_scale, c(0.0));
    let next_acc = Expr::sel(commit, cand_acc, acc);

    KernelSpec {
        name: "stream_guard",
        dims: vec![],
        bufs: vec![
            buf("loss_sum", DType::F32, Shape::Vec(one), Access::Read),
            buf("ema", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("bk", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("scale", DType::F32, Shape::Vec(one), Access::Write),
            buf("acc", DType::F32, Shape::Vec(one), Access::ReadWrite),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
        ],
        scalars: vec![sp("inv_ctx"), sp("beta"), sp("spike"), sp("floor")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: one,
            cols: one,
            stores: vec![(1, next_ema), (2, next_bk), (3, next_scale), (4, next_acc)],
        },
    }
}

// =========================================================================
// Cross-Chunk PISA Window & Block Selection (`WinPisa`, `stream_pisa`)
// =========================================================================

/// Per-chunk `O(chunk_rows)` PISA past-window token positions (`win_ids: [t]`,
/// `win_cnt: [t]`) and causal block-selection tables (`sel: [q_blocks, sel_k]`,
/// `cnt: [q_blocks]`) over the `[t, 2 * t]` KV window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WinPisa {
    pub win_ids: Vec<u32>,
    pub win_cnt: Vec<u32>,
    pub sel: Vec<u32>,
    pub cnt: Vec<u32>,
}

const fn chunk_bs(chunk_rows: u32, raw_bs: u32) -> u32 {
    let half = chunk_rows.div_ceil(2);
    let cap = if half == 0 { 1 } else { half };
    let mut bs = if raw_bs < cap { raw_bs } else { cap };
    if bs == 0 {
        bs = 1;
    }
    while bs > 1 && !chunk_rows.is_multiple_of(bs) {
        bs /= 2;
    }
    bs
}

/// Builds distinct past-chunk PISA anchor/landmark token indices in
/// `[0 .. chunk_idx * chunk_rows)` plus `[q_blocks, sel_k]` block tables over
/// the `2 * q_blocks` window (`0..q_blocks` = past PISA anchors,
/// `q_blocks..2*q_blocks` = current chunk).
#[must_use]
pub fn stream_pisa(chunk_idx: u32, chunk_rows: u32, bs: u32, sel_k: u32) -> WinPisa {
    let q_blocks = (chunk_rows / bs.max(1)).max(1);
    let past_total = chunk_idx.saturating_mul(q_blocks);
    let mut past_blks: Vec<u32> = Vec::with_capacity(q_blocks as usize);

    if past_total > 0 {
        // Always include global sink block `0` and immediate causal boundary
        // block `past_total - 1`, then fill with strided hierarchical PISA
        // landmarks across `0 .. past_total`.
        past_blks.push(0);
        if past_total > 1 && (past_blks.len() as u32) < q_blocks {
            past_blks.push(past_total - 1);
        }
        let want = q_blocks.min(past_total) as usize;
        if past_blks.len() < want {
            let stride = ((past_total as usize) / (want - past_blks.len() + 1)).max(1);
            let mut cursor = past_total as usize;
            while cursor > 0 && past_blks.len() < want {
                cursor = cursor.saturating_sub(stride);
                let cand = cursor as u32;
                if !past_blks.contains(&cand) {
                    past_blks.push(cand);
                }
            }
            let mut b = past_total;
            while b > 0 && past_blks.len() < want {
                b -= 1;
                if !past_blks.contains(&b) {
                    past_blks.push(b);
                }
            }
        }
        past_blks.sort_unstable();
    }

    let valid_past = past_blks.len() as u32;
    let mut win_ids = vec![0u32; chunk_rows as usize];
    let mut win_cnt = vec![0u32; chunk_rows as usize];
    for (bi, &pblk) in past_blks.iter().enumerate() {
        let base_dst = (bi as u32) * bs;
        let base_pos = pblk * bs;
        for off in 0..bs {
            let at = (base_dst + off) as usize;
            if at < win_ids.len() {
                win_ids[at] = base_pos + off;
                win_cnt[at] = 1;
            }
        }
    }

    let mut sel = vec![0u32; (q_blocks * sel_k) as usize];
    let mut cnt = Vec::with_capacity(q_blocks as usize);
    let past_quota = if valid_past > 0 && sel_k >= 2 {
        (sel_k / 2).max(1).min(valid_past)
    } else {
        0
    };

    for qb in 0..q_blocks {
        let mut chosen: Vec<u32> = Vec::with_capacity(sel_k as usize);
        // Always include local causal block `q_blocks + qb`.
        chosen.push(q_blocks + qb);

        // Include past PISA window blocks (`0` = global sink, `valid_past - 1`
        // = recent cross-chunk boundary, plus intermediate landmarks).
        if past_quota > 0 {
            chosen.push(0);
            let mut p = valid_past;
            while p > 0 && (chosen.len() as u32) < 1 + past_quota {
                p -= 1;
                if !chosen.contains(&p) {
                    chosen.push(p);
                }
            }
        }

        // Fill remaining capacity with intra-chunk causal blocks `q_blocks ..
        // q_blocks + qb`, then any remaining valid past blocks.
        let mut lb = qb;
        while lb > 0 && (chosen.len() as u32) < sel_k {
            lb -= 1;
            let wblk = q_blocks + lb;
            if !chosen.contains(&wblk) {
                chosen.push(wblk);
            }
        }
        let mut p = valid_past;
        while p > 0 && (chosen.len() as u32) < sel_k {
            p -= 1;
            if !chosen.contains(&p) {
                chosen.push(p);
            }
        }

        chosen.sort_unstable();
        cnt.push(chosen.len() as u32);
        let row_off = (qb * sel_k) as usize;
        for (i, &blk) in chosen.iter().enumerate() {
            sel[row_off + i] = blk;
        }
    }

    WinPisa {
        win_ids,
        win_cnt,
        sel,
        cnt,
    }
}

// =========================================================================
// `1M`-Context Streaming Plan (`StreamLayer`, `StreamSlots`, `StreamPlan`)
// =========================================================================

/// Persistent SSA handles for one streaming `mHC4` layer (parameters, gradient
/// accumulators, full-context KV cache, and reverse cross-chunk `dK, dV`
/// cache).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamLayer {
    pub attn_norm: ValId,
    pub an_acc: ValId,
    pub qkv: DenseSlots,
    pub qkv_acc: ValId,
    pub out: DenseSlots,
    pub out_acc: ValId,
    pub moe_norm: ValId,
    pub mn_acc: ValId,
    pub moe: MoeSlots,
    pub gu_acc: ValId,
    pub dn_acc: ValId,
    pub k_cache: ValId,
    pub v_cache: ValId,
    pub dk_cache: ValId,
    pub dv_cache: ValId,
}

/// Persistent SSA handles exposed by [`lower_stream`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSlots {
    pub tokens: ValId,
    pub chunk_ids: ValId,
    pub win_ids: ValId,
    pub win_cnt: ValId,
    pub id_seq: ValId,
    pub one_cnt: ValId,
    pub kw_h: ValId,
    pub kw_d: ValId,
    pub w_kh: ValId,
    pub w_ti: ValId,
    pub w_cur: ValId,
    pub ctrl: ValId,
    pub loss_acc: ValId,
    pub g_ema: ValId,
    pub g_bk: ValId,
    pub g_scale: ValId,
    pub g_acc: ValId,
    pub nll: ValId,
    pub embed: ValId,
    pub emb_mom: ValId,
    pub emb_prec: ValId,
    pub emb_acct: ValId,
    pub emb_grad: ValId,
    pub final_norm: ValId,
    pub fn_acc: ValId,
    pub short: ShortSlots,
    pub pisa: PisaSlots,
    pub layers: Vec<StreamLayer>,
    pub ridx: Vec<ValId>,
}

/// Chunk-reusable `1M`-context streaming SSA training plan with strictly
/// `O(chunk_rows * d_model)` TLSF scratch arena footprint across `Cpu`,
/// `Metal`, and `Cuda`.
#[derive(Clone, Debug)]
pub struct StreamPlan {
    pub plan: CompiledPlan,
    pub specs: Vec<(KernelSpec, TileSchedule)>,
    pub slots: StreamSlots,
    pub fwd_steps: usize,
    pub model: ModelConfig,
    pub cfg: MhcCfg,
    pub kacz_rows: u32,
}

struct SavedChunk {
    x_in0: ValId,
    ss_a: ValId,
    xn_a: ValId,
    y_qkv: ValId,
    q: ValId,
    k_win: ValId,
    v_win: ValId,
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

/// Lowers a declarative [`ModelConfig`] (`chunk_rows` streaming up to
/// `context = 1_048_576` across `num_chunks = context / chunk_rows`) into a
/// single chunk-reusable SSA [`CompiledPlan`] whose scratch arena depends only
/// on `chunk_rows` (`0` `O(context)` scratch allocations).
pub fn lower_stream(
    model: &ModelConfig,
    cfg: MhcCfg,
    sched: TileSchedule,
) -> Result<StreamPlan, String> {
    if model.d_model == 0
        || model.layers == 0
        || model.q_heads == 0
        || model.kv_heads == 0
        || model.head_dim == 0
        || !model.head_dim.is_multiple_of(2)
        || model.q_heads * model.head_dim != model.d_model
        || model.ffn_width == 0
        || model.chunk_rows == 0
        || model.context < model.chunk_rows
        || !model.context.is_multiple_of(model.chunk_rows)
    {
        return Err(format!("lower_stream invalid ModelConfig: {model:?}"));
    }

    let t = model.chunk_rows;
    let ctx = model.context;
    let wseq = t
        .checked_mul(2)
        .ok_or_else(|| String::from("stream window 2 * chunk_rows overflow"))?;
    let d = model.d_model;
    let (qh, kvh, hd) = (model.q_heads, model.kv_heads, model.head_dim);
    let kw = kvh.saturating_mul(hd);
    let qc = (qh + 2 * kvh).saturating_mul(hd);
    let ht = qh.saturating_mul(t);
    let kvt = kvh.saturating_mul(t);
    let wkvt = kvh.saturating_mul(wseq);
    let ffn = model.ffn_width;
    let gu = ffn.saturating_mul(2);
    let e = model.experts.max(1);
    let top_k = model.top_k.max(1).min(e);
    let routed = t.saturating_mul(top_k);
    let (vocab, s) = shortlist_dims(model.head, t)?;
    let use_kacz = matches!(cfg.pull, PullMode::Kacz);
    let kacz_r = cfg.kacz_rows.clamp(1, 32).min(t);

    let tree = model.pisa_tree();
    let bs = chunk_bs(t, tree.block_size);
    let q_blocks = (t / bs).max(1);
    let sel_k = tree.sel_leaf.min(q_blocks.saturating_mul(2)).max(1);

    let v_t = make_view(&[u64::from(t)], "st_t")?;
    let v_d = make_view(&[u64::from(d)], "st_d")?;
    let v_1 = make_view(&[1], "st_1")?;
    let v_c = make_view(&[CTRL_LEN as u64], "st_ctrl")?;
    let v_kw = make_view(&[u64::from(kw)], "st_kw")?;
    let v_wkvt = make_view(&[u64::from(wkvt)], "st_wkvt")?;
    let v_td = make_view(&[u64::from(t), u64::from(d)], "st_td")?;
    let v_tkw = make_view(&[u64::from(t), u64::from(kw)], "st_tkw")?;
    let v_vd = make_view(&[u64::from(vocab), u64::from(d)], "st_vd")?;
    let v_dv = make_view(&[u64::from(d), u64::from(vocab)], "st_dv")?;
    let v_sd = make_view(&[u64::from(s), u64::from(d)], "st_sd")?;
    let v_ts = make_view(&[u64::from(t), u64::from(s)], "st_ts")?;
    let v_qc = make_view(&[u64::from(t), u64::from(qc)], "st_qc")?;
    let v_htd = make_view(&[u64::from(ht), u64::from(hd)], "st_htd")?;
    let v_kvtd = make_view(&[u64::from(kvt), u64::from(hd)], "st_kvtd")?;
    let v_wkvtd = make_view(&[u64::from(wkvt), u64::from(hd)], "st_wkv")?;
    let v_rgu = make_view(&[u64::from(routed), u64::from(gu)], "st_rgu")?;
    let v_rff = make_view(&[u64::from(routed), u64::from(ffn)], "st_rff")?;
    let v_rd = make_view(&[u64::from(routed), u64::from(d)], "st_rd")?;
    let v_cache = make_view(&[u64::from(kw), u64::from(ctx)], "st_kv")?;
    let v_dd = make_view(&[u64::from(d), u64::from(d)], "st_dd")?;
    let v_dqc = make_view(&[u64::from(d), u64::from(qc)], "st_dqc")?;

    let (b, tokens) =
        PlanBuilder::new("stream_mhc").persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, chunk_ids) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, win_ids) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, win_cnt) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, id_seq) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, one_cnt) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, kw_h) = b.persistent(BlockLayout::f32(), v_kw, Sharding::Replicated);
    let (b, kw_d) = b.persistent(BlockLayout::f32(), v_kw, Sharding::Replicated);
    let (b, w_kh) = b.persistent(BlockLayout::f32(), v_wkvt, Sharding::Replicated);
    let (b, w_ti) = b.persistent(BlockLayout::f32(), v_wkvt, Sharding::Replicated);
    let (b, w_cur) = b.persistent(BlockLayout::f32(), v_wkvt, Sharding::Replicated);
    let (b, ctrl) = b.persistent(BlockLayout::f32(), v_c, Sharding::Replicated);
    let (b, loss_acc0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_ema0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_bk0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_scale0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, g_acc0) = b.persistent(BlockLayout::f32(), v_1, Sharding::Replicated);
    let (b, nll0) = b.persistent(BlockLayout::f32(), v_t, Sharding::Replicated);
    let (b, embed0) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, emb_mom0) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, emb_prec0) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, emb_acct0) = b.persistent(BlockLayout::f32(), v_dv, Sharding::Replicated);
    let (b, emb_grad0) = b.persistent(BlockLayout::f32(), v_vd, Sharding::Replicated);
    let (b, final_norm) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, fn_acc0) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
    let (b, short) = alloc_shortlist(b, t, vocab, s)?;
    let (mut b, pisa) = alloc_pisa(b, t, d, qh, kvh, hd, bs, sel_k)?;

    let mut ridx = Vec::new();
    if use_kacz {
        let vr = make_view(&[u64::from(kacz_r)], "st_kr")?;
        for _ in 0..cfg.kacz_iters.max(1) {
            let (nb, ri) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
            b = nb;
            ridx.push(ri);
        }
    }

    let mut layers = Vec::with_capacity(model.layers as usize);
    for _ in 0..model.layers {
        let (nb, attn_norm) = b.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
        let (nb, an_acc) = nb.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
        let (nb, qkv) = alloc_dense(nb, 1, d, qc, false, cfg.mode, use_kacz, cfg.kron_rank)?;
        let (nb, qkv_acc) = nb.persistent(BlockLayout::f32(), v_dqc, Sharding::Replicated);
        let (nb, out) = alloc_dense(nb, 1, d, d, true, cfg.mode, use_kacz, cfg.kron_rank)?;
        let (nb, out_acc) = nb.persistent(BlockLayout::f32(), v_dd, Sharding::Replicated);
        let (nb, moe_norm) = nb.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
        let (nb, mn_acc) = nb.persistent(BlockLayout::f32(), v_d, Sharding::Replicated);
        let (nb, moe) = alloc_moe(nb, t, d, ffn, e, top_k, cfg.mode, cfg.kron_rank)?;
        let v_ggu = make_view(
            &[u64::from(moe.w_gu.in_dim), u64::from(moe.w_gu.out_dim)],
            "st_agu",
        )?;
        let v_gdn = make_view(
            &[u64::from(moe.w_dn.in_dim), u64::from(moe.w_dn.out_dim)],
            "st_adn",
        )?;
        let (nb, gu_acc) = nb.persistent(BlockLayout::f32(), v_ggu, Sharding::Replicated);
        let (nb, dn_acc) = nb.persistent(BlockLayout::f32(), v_gdn, Sharding::Replicated);
        let (nb, k_cache) = nb.persistent(BlockLayout::f32(), v_cache, Sharding::Replicated);
        let (nb, v_cache_id) = nb.persistent(BlockLayout::f32(), v_cache, Sharding::Replicated);
        let (nb, dk_cache) = nb.persistent(BlockLayout::f32(), v_cache, Sharding::Replicated);
        let (nb, dv_cache) = nb.persistent(BlockLayout::f32(), v_cache, Sharding::Replicated);
        b = nb;
        layers.push(StreamLayer {
            attn_norm,
            an_acc,
            qkv,
            qkv_acc,
            out,
            out_acc,
            moe_norm,
            mn_acc,
            moe,
            gu_acc,
            dn_acc,
            k_cache,
            v_cache: v_cache_id,
            dk_cache,
            dv_cache,
        });
    }

    let bag = SpecSet::new();
    let (bag, s_eg) = bag.def(ops::embed_gather());
    let (bag, s_rms) = bag.def(ops::rms_norm());
    let (bag, s_nn) = bag.gemm(false, false, false, sched);
    let (bag, s_nt) = bag.gemm(false, true, false, sched);
    let (bag, s_tn) = bag.gemm(true, false, false, sched);
    let (bag, s_ax) = bag.def(ops::axpby());
    let (bag, s_qs) = bag.def(q_split());
    let (bag, s_kvs) = bag.def(kv_split());
    let (bag, s_cgath) = bag.def(col_gather());
    let (bag, s_pdiff) = bag.def(phase_diff());
    let (bag, s_wpack) = bag.def(win_pack());
    let (bag, s_dpast) = bag.def(dkv_past());
    let (bag, s_dcur) = bag.def(dkv_cur());
    let (bag, s_gacc) = bag.def(grad_accum());
    let (bag, s_smat) = bag.def(scale_mat());
    let (bag, s_sguard) = bag.def(stream_guard());
    let (bag, s_sattn) = bag.sched(ops::sparse_attn(true, sched), sched);
    let (bag, s_spull) = bag.sched(ops::sparse_pull(true, sched), sched);
    let (bag, s_apack) = bag.def(attn_pack());
    let (bag, s_aunp) = bag.def(attn_unpack());
    let (bag, s_djoin) = bag.def(dqkv_join());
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
    let (bag, s_sdel) = bag.def(ops::softmax_delta());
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
    let inv_ctx = 1.0 / (ctx as f32);
    let attn_scale = model.yarn.logit_scale(hd) as f32;

    // ---- Streaming Chunk Forward Prefix (`0 .. fwd_steps`) ----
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
        let (nb, q) = nb.scratch(BlockLayout::f32(), v_htd, ArenaLane::Compute);
        let (nb, k_cur) = nb.scratch(BlockLayout::f32(), v_kvtd, ArenaLane::Compute);
        let (nb, v_cur) = nb.scratch(BlockLayout::f32(), v_kvtd, ArenaLane::Compute);

        let (nb, k_tok) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, k_old) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, k_diff) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, k_cache1) = nb.linear(lyr.k_cache)?;

        let (nb, v_tok) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, v_old) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, v_diff) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, v_cache1) = nb.linear(lyr.v_cache)?;

        let (nb, k_past) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, v_past) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, k_win) = nb.scratch(BlockLayout::f32(), v_wkvtd, ArenaLane::Compute);
        let (nb, v_win) = nb.scratch(BlockLayout::f32(), v_wkvtd, ArenaLane::Compute);

        let (nb, out_ht) = nb.scratch(BlockLayout::f32(), v_htd, ArenaLane::Compute);
        let (nb, x_attn) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, y_out) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, x_mid) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);

        let nb = nb
            .step(kstep(
                "rms_norm",
                s_rms,
                vec![("m", t), ("n", d)],
                vec![inv_d, RMS_EPS],
                vec![cur_x, lyr.attn_norm],
                vec![ss_a, xn_a],
                true,
            ))
            .step(kstep(
                "bgemm_nn",
                s_nn,
                vec![("batch", 1), ("m", t), ("n", qc), ("k", d)],
                vec![1.0],
                vec![xn_a, lyr.qkv.w],
                vec![y_qkv],
                true,
            ))
            .step(kstep(
                "q_split",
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
                "kv_split",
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
                vec![k_cur, v_cur],
                true,
            ))
            .step(kstep(
                "attn_pack",
                s_apack,
                vec![("t", t), ("d", kw), ("ht", kvt), ("hd", hd)],
                vec![],
                vec![k_cur, kw_h, kw_d],
                vec![k_tok],
                true,
            ))
            .step(kstep(
                "col_gather",
                s_cgath,
                vec![("rows", t), ("width", kw), ("vocab", ctx)],
                vec![],
                vec![lyr.k_cache, chunk_ids],
                vec![k_old],
                true,
            ))
            .step(kstep(
                "phase_diff",
                s_pdiff,
                vec![("m", t), ("n", kw)],
                vec![],
                vec![k_tok, k_old, ctrl],
                vec![k_diff],
                true,
            ))
            .step(kstep(
                "lbl_accum",
                s_csr,
                vec![
                    ("width", kw),
                    ("vocab", ctx),
                    ("slots", t),
                    ("tokens", t),
                    ("pairs", t),
                ],
                vec![1.0],
                vec![lyr.k_cache, chunk_ids, k_diff, id_seq, one_cnt, id_seq],
                vec![k_cache1],
                true,
            ))
            .step(kstep(
                "attn_pack",
                s_apack,
                vec![("t", t), ("d", kw), ("ht", kvt), ("hd", hd)],
                vec![],
                vec![v_cur, kw_h, kw_d],
                vec![v_tok],
                true,
            ))
            .step(kstep(
                "col_gather",
                s_cgath,
                vec![("rows", t), ("width", kw), ("vocab", ctx)],
                vec![],
                vec![lyr.v_cache, chunk_ids],
                vec![v_old],
                true,
            ))
            .step(kstep(
                "phase_diff",
                s_pdiff,
                vec![("m", t), ("n", kw)],
                vec![],
                vec![v_tok, v_old, ctrl],
                vec![v_diff],
                true,
            ))
            .step(kstep(
                "lbl_accum",
                s_csr,
                vec![
                    ("width", kw),
                    ("vocab", ctx),
                    ("slots", t),
                    ("tokens", t),
                    ("pairs", t),
                ],
                vec![1.0],
                vec![lyr.v_cache, chunk_ids, v_diff, id_seq, one_cnt, id_seq],
                vec![v_cache1],
                true,
            ))
            .step(kstep(
                "col_gather",
                s_cgath,
                vec![("rows", t), ("width", kw), ("vocab", ctx)],
                vec![],
                vec![k_cache1, win_ids],
                vec![k_past],
                true,
            ))
            .step(kstep(
                "col_gather",
                s_cgath,
                vec![("rows", t), ("width", kw), ("vocab", ctx)],
                vec![],
                vec![v_cache1, win_ids],
                vec![v_past],
                true,
            ))
            .step(kstep(
                "win_pack",
                s_wpack,
                vec![
                    ("wkvt", wkvt),
                    ("t", t),
                    ("kw", kw),
                    ("kvt", kvt),
                    ("hd", hd),
                ],
                vec![],
                vec![k_past, k_cur, w_kh, w_ti, w_cur],
                vec![k_win],
                true,
            ))
            .step(kstep(
                "win_pack",
                s_wpack,
                vec![
                    ("wkvt", wkvt),
                    ("t", t),
                    ("kw", kw),
                    ("kvt", kvt),
                    ("hd", hd),
                ],
                vec![],
                vec![v_past, v_cur, w_kh, w_ti, w_cur],
                vec![v_win],
                true,
            ))
            .step(kstep(
                "block_sparse_attn_causal",
                s_sattn,
                vec![
                    ("heads", qh),
                    ("kv_heads", kvh),
                    ("seq_q", t),
                    ("seq_kv", wseq),
                    ("head_dim", hd),
                    ("block_size", pisa.block_size),
                    ("sel_k", pisa.sel_k),
                    ("q_blocks", pisa.q_blocks),
                ],
                vec![attn_scale],
                vec![q, k_win, v_win, pisa.sel, pisa.cnt],
                vec![out_ht],
                true,
            ))
            .step(kstep(
                "attn_pack",
                s_apack,
                vec![("t", t), ("d", d), ("ht", ht), ("hd", hd)],
                vec![],
                vec![out_ht, pisa.d_h, pisa.d_c],
                vec![x_attn],
                true,
            ))
            .step(kstep(
                "bgemm_nn",
                s_nn,
                vec![("batch", 1), ("m", t), ("n", d), ("k", d)],
                vec![1.0],
                vec![x_attn, lyr.out.w],
                vec![y_out],
                true,
            ))
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", t), ("n", d)],
                vec![1.0, 1.0, 0.0],
                vec![cur_x, y_out],
                vec![x_mid],
                true,
            ));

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

        saved.push(SavedChunk {
            x_in0: cur_x,
            ss_a,
            xn_a,
            y_qkv,
            q,
            k_win,
            v_win,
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

    // ---- Shortlist Readout Forward + On-Device Chunk Loss Accumulation ----
    let (nb, f_ss) = b.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, h_fin) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, sub_emb) = nb.scratch(BlockLayout::f32(), v_sd, ArenaLane::Compute);
    let (nb, raw_s) = nb.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (nb, logits_s) = nb.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (nb, lmax) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, lsum) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, lse) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, nll1) = nb.linear(nll0)?;
    let (nb, chunk_lsum) = nb.scratch(BlockLayout::f32(), v_1, ArenaLane::Compute);
    let (nb, loss_acc1) = nb.linear(loss_acc0)?;

    b = nb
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
        ))
        .step(kstep(
            "vec_sum",
            s_vsum,
            vec![("n", t)],
            vec![1.0],
            vec![nll1],
            vec![chunk_lsum],
            true,
        ))
        .step(kstep(
            "grad_accum",
            s_gacc,
            vec![("m", 1), ("n", 1)],
            vec![],
            vec![loss_acc0, chunk_lsum, ctrl],
            vec![loss_acc1],
            true,
        ));

    let fwd_steps = b.step_count();

    // ---- Reverse Chunk Pullback + Cross-Chunk `dKV` + Gated Commit ----
    let (nb, g_ema1) = b.linear(g_ema0)?;
    let (nb, g_bk1) = nb.linear(g_bk0)?;
    let (nb, g_scale1) = nb.linear(g_scale0)?;
    let (nb, g_acc1) = nb.linear(g_acc0)?;
    let (nb, delta_s) = nb.scratch(BlockLayout::f32(), v_ts, ArenaLane::Compute);
    let (nb, dh_fin) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, g_sub) = nb.scratch(BlockLayout::f32(), v_sd, ArenaLane::Compute);
    let (nb, emb_acct1) = nb.linear(emb_acct0)?;
    let (nb, emb_acct2) = nb.linear(emb_acct1)?;
    let (nb, emb_grad1) = nb.linear(emb_grad0)?;
    let (nb, emb_bp) = nb.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
    let (nb, emb_prec1) = nb.linear(emb_prec0)?;
    let (nb, embed1) = nb.linear(embed0)?;
    let (nb, emb_mom1) = nb.linear(emb_mom0)?;
    let (nb, fn_dot) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
    let (nb, mut dx_cur) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
    let (nb, fn_gw) = nb.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
    let (nb, fn_acc1) = nb.linear(fn_acc0)?;
    let (nb, fn_w1) = nb.linear(final_norm)?;

    b = nb
        .step(kstep(
            "stream_guard",
            s_sguard,
            vec![],
            vec![inv_ctx, cfg.guard_beta, cfg.guard_spike, cfg.guard_floor],
            vec![loss_acc1, g_ema0, g_bk0, g_acc0, ctrl],
            vec![g_ema1, g_bk1, g_scale1, g_acc1],
            true,
        ))
        .step(kstep(
            "softmax_delta",
            s_sdel,
            vec![("m", t), ("n", s)],
            vec![inv_ctx],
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
            "scale_mat",
            s_smat,
            vec![("m", d), ("n", vocab)],
            vec![],
            vec![emb_acct0, ctrl],
            vec![emb_acct1],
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
                emb_acct1,
                short.csr_uniq,
                g_sub,
                short.csr_off,
                short.csr_cnt,
                short.csr_rows,
            ],
            vec![emb_acct2],
            true,
        ))
        .step(kstep(
            "mat_flip",
            s_flip,
            vec![("n", vocab), ("m", d)],
            vec![],
            vec![emb_acct2],
            vec![emb_grad1],
            true,
        ))
        .step(kstep(
            "col_sqema",
            s_csq,
            vec![("n", d), ("m", vocab)],
            vec![cfg.embed_beta],
            vec![emb_grad1, emb_prec0, g_scale1],
            vec![emb_bp, emb_prec1],
            true,
        ))
        .step(kstep(
            "gated_polya",
            s_gp,
            vec![("m", vocab), ("n", d)],
            vec![cfg.embed_beta, cfg.embed_ridge, CTRL_ELR as f32, cfg.decay],
            vec![embed0, emb_mom0, emb_grad1, emb_prec1, ctrl, g_scale1],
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
            "grad_accum",
            s_gacc,
            vec![("m", d), ("n", 1)],
            vec![],
            vec![fn_acc0, fn_gw, ctrl],
            vec![fn_acc1],
            true,
        ))
        .step(kstep(
            "gated_norm",
            s_gn,
            vec![("d", d)],
            vec![],
            vec![final_norm, fn_acc1, ctrl, g_scale1],
            vec![fn_w1],
            true,
        ));

    let tau = cfg.prox_tau.max(1.0e-3);
    let gp = cfg.prox_gp.max(1.0e-3);
    let gm = cfg.prox_gamma.max(1.0e-4);
    let prox_scale = -((gm + gp) / (gp * tau));

    for (idx, sv) in saved.into_iter().enumerate().rev() {
        let lyr = layers[idx];
        let moe = lyr.moe;
        let ec = e.saturating_mul(moe.cap);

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

        let v_ec_d = make_view(&[u64::from(ec), u64::from(d)], "st_ecd")?;
        let v_ec_ff = make_view(&[u64::from(ec), u64::from(ffn)], "st_ecf")?;
        let v_ec_gu = make_view(&[u64::from(ec), u64::from(gu)], "st_ecg")?;
        let v_gdn = make_view(
            &[u64::from(moe.w_dn.in_dim), u64::from(moe.w_dn.out_dim)],
            "st_gdn",
        )?;
        let v_ggu = make_view(
            &[u64::from(moe.w_gu.in_dim), u64::from(moe.w_gu.out_dim)],
            "st_ggu",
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
        let (nb, dn_acc1) = nb.linear(lyr.dn_acc)?;
        let (nb, x_tile) = nb.scratch(BlockLayout::f32(), v_ec_d, ArenaLane::Compute);
        let (nb, dgu_tile) = nb.scratch(BlockLayout::f32(), v_ec_gu, ArenaLane::Compute);
        let (nb, g_gu) = nb.scratch(BlockLayout::f32(), v_ggu, ArenaLane::Compute);
        let (nb, gu_acc1) = nb.linear(lyr.gu_acc)?;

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
            ))
            .step(kstep(
                "bgemm_tn",
                s_tn,
                vec![("batch", e), ("m", ffn), ("n", d), ("k", moe.cap)],
                vec![1.0],
                vec![act_tile, dy_tile],
                vec![g_dn],
                true,
            ))
            .step(kstep(
                "grad_accum",
                s_gacc,
                vec![("m", moe.w_dn.in_dim), ("n", moe.w_dn.out_dim)],
                vec![],
                vec![lyr.dn_acc, g_dn, ctrl],
                vec![dn_acc1],
                true,
            ))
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
            ))
            .step(kstep(
                "bgemm_tn",
                s_tn,
                vec![("batch", e), ("m", d), ("n", gu), ("k", moe.cap)],
                vec![1.0],
                vec![x_tile, dgu_tile],
                vec![g_gu],
                true,
            ))
            .step(kstep(
                "grad_accum",
                s_gacc,
                vec![("m", moe.w_gu.in_dim), ("n", moe.w_gu.out_dim)],
                vec![],
                vec![lyr.gu_acc, g_gu, ctrl],
                vec![gu_acc1],
                true,
            ));

        let mut casts = crate::semantics::bayes_op::lower::lower_ir::CastCache::new();
        let (nb, nbag) = dense_step(
            nb, bag, &mut casts, sched, moe.w_dn, dn_acc1, None, cfg, ctrl, g_scale1,
        )?;
        let (nb, nbag) = dense_step(
            nb, nbag, &mut casts, sched, moe.w_gu, gu_acc1, None, cfg, ctrl, g_scale1,
        )?;
        bag = nbag;

        let (nb, m_dot) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
        let (nb, dm_m) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, gw_m) = nb.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
        let (nb, mn_acc1) = nb.linear(lyr.mn_acc)?;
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
                "grad_accum",
                s_gacc,
                vec![("m", d), ("n", 1)],
                vec![],
                vec![lyr.mn_acc, gw_m, ctrl],
                vec![mn_acc1],
                true,
            ))
            .step(kstep(
                "gated_norm",
                s_gn,
                vec![("d", d)],
                vec![],
                vec![lyr.moe_norm, mn_acc1, ctrl, g_scale1],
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

        let (nb, g_out) = b.scratch(BlockLayout::f32(), v_dd, ArenaLane::Compute);
        let (nb, out_acc1) = nb.linear(lyr.out_acc)?;
        let nb = nb
            .step(kstep(
                "bgemm_tn",
                s_tn,
                vec![("batch", 1), ("m", d), ("n", d), ("k", t)],
                vec![1.0],
                vec![sv.x_attn, dx_mid],
                vec![g_out],
                true,
            ))
            .step(kstep(
                "grad_accum",
                s_gacc,
                vec![("m", d), ("n", d)],
                vec![],
                vec![lyr.out_acc, g_out, ctrl],
                vec![out_acc1],
                true,
            ));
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
            let nb = nb.step(kstep(
                "bgemm_nt",
                s_nt,
                vec![("batch", 1), ("m", t), ("n", d), ("k", d)],
                vec![1.0],
                vec![dx_mid, lyr.out.w],
                vec![da],
                true,
            ));
            (nb, da)
        };
        let (nb, nbag) = dense_step(
            nb,
            bag,
            &mut casts,
            sched,
            lyr.out,
            out_acc1,
            Some((sv.x_attn, dx_mid, t)),
            cfg,
            ctrl,
            g_scale1,
        )?;
        bag = nbag;

        let (nb, d_o) = nb.scratch(BlockLayout::f32(), v_htd, ArenaLane::Compute);
        let (nb, dq) = nb.scratch(BlockLayout::f32(), v_htd, ArenaLane::Compute);
        let (nb, dk_win) = nb.scratch(BlockLayout::f32(), v_wkvtd, ArenaLane::Compute);
        let (nb, dv_win) = nb.scratch(BlockLayout::f32(), v_wkvtd, ArenaLane::Compute);
        let (nb, dk_cross) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, dk1) = nb.linear(lyr.dk_cache)?;
        let (nb, dv_cross) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, dv1) = nb.linear(lyr.dv_cache)?;
        let (nb, dk_past) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, dk2) = nb.linear(dk1)?;
        let (nb, dv_past) = nb.scratch(BlockLayout::f32(), v_tkw, ArenaLane::Compute);
        let (nb, dv2) = nb.linear(dv1)?;
        let (nb, dk_cur) = nb.scratch(BlockLayout::f32(), v_kvtd, ArenaLane::Compute);
        let (nb, dv_cur) = nb.scratch(BlockLayout::f32(), v_kvtd, ArenaLane::Compute);
        let (nb, dqkv) = nb.scratch(BlockLayout::f32(), v_qc, ArenaLane::Compute);
        let (nb, g_qkv) = nb.scratch(BlockLayout::f32(), v_dqc, ArenaLane::Compute);
        let (nb, qkv_acc1) = nb.linear(lyr.qkv_acc)?;

        let nb = nb
            .step(kstep(
                "attn_unpack",
                s_aunp,
                vec![("ht", ht), ("t", t), ("d", d), ("hd", hd)],
                vec![],
                vec![d_attn, pisa.ht_h, pisa.ht_t],
                vec![d_o],
                true,
            ))
            .step(kstep(
                "sparse_pull_causal",
                s_spull,
                vec![
                    ("heads", qh),
                    ("kv_heads", kvh),
                    ("seq_q", t),
                    ("seq_kv", wseq),
                    ("head_dim", hd),
                    ("block_size", pisa.block_size),
                    ("sel_k", pisa.sel_k),
                    ("q_blocks", pisa.q_blocks),
                ],
                vec![attn_scale],
                vec![sv.q, sv.k_win, sv.v_win, d_o, pisa.sel, pisa.cnt],
                vec![dq, dk_win, dv_win],
                true,
            ))
            .step(kstep(
                "col_gather",
                s_cgath,
                vec![("rows", t), ("width", kw), ("vocab", ctx)],
                vec![],
                vec![lyr.dk_cache, chunk_ids],
                vec![dk_cross],
                true,
            ))
            .step(kstep(
                "lbl_accum",
                s_csr,
                vec![
                    ("width", kw),
                    ("vocab", ctx),
                    ("slots", t),
                    ("tokens", t),
                    ("pairs", t),
                ],
                vec![-1.0],
                vec![lyr.dk_cache, chunk_ids, dk_cross, id_seq, one_cnt, id_seq],
                vec![dk1],
                true,
            ))
            .step(kstep(
                "col_gather",
                s_cgath,
                vec![("rows", t), ("width", kw), ("vocab", ctx)],
                vec![],
                vec![lyr.dv_cache, chunk_ids],
                vec![dv_cross],
                true,
            ))
            .step(kstep(
                "lbl_accum",
                s_csr,
                vec![
                    ("width", kw),
                    ("vocab", ctx),
                    ("slots", t),
                    ("tokens", t),
                    ("pairs", t),
                ],
                vec![-1.0],
                vec![lyr.dv_cache, chunk_ids, dv_cross, id_seq, one_cnt, id_seq],
                vec![dv1],
                true,
            ))
            .step(kstep(
                "dkv_past",
                s_dpast,
                vec![
                    ("t", t),
                    ("kw", kw),
                    ("wkvt", wkvt),
                    ("wseq", wseq),
                    ("hd", hd),
                ],
                vec![],
                vec![dk_win, kw_h, kw_d],
                vec![dk_past],
                true,
            ))
            .step(kstep(
                "lbl_accum",
                s_csr,
                vec![
                    ("width", kw),
                    ("vocab", ctx),
                    ("slots", t),
                    ("tokens", t),
                    ("pairs", t),
                ],
                vec![1.0],
                vec![dk1, win_ids, dk_past, id_seq, win_cnt, id_seq],
                vec![dk2],
                true,
            ))
            .step(kstep(
                "dkv_past",
                s_dpast,
                vec![
                    ("t", t),
                    ("kw", kw),
                    ("wkvt", wkvt),
                    ("wseq", wseq),
                    ("hd", hd),
                ],
                vec![],
                vec![dv_win, kw_h, kw_d],
                vec![dv_past],
                true,
            ))
            .step(kstep(
                "lbl_accum",
                s_csr,
                vec![
                    ("width", kw),
                    ("vocab", ctx),
                    ("slots", t),
                    ("tokens", t),
                    ("pairs", t),
                ],
                vec![1.0],
                vec![dv1, win_ids, dv_past, id_seq, win_cnt, id_seq],
                vec![dv2],
                true,
            ))
            .step(kstep(
                "dkv_cur",
                s_dcur,
                vec![
                    ("kvt", kvt),
                    ("hd", hd),
                    ("wkvt", wkvt),
                    ("wseq", wseq),
                    ("t", t),
                    ("kw", kw),
                ],
                vec![],
                vec![dk_win, dk_cross, pisa.kv_h, pisa.kv_t, ctrl],
                vec![dk_cur],
                true,
            ))
            .step(kstep(
                "dkv_cur",
                s_dcur,
                vec![
                    ("kvt", kvt),
                    ("hd", hd),
                    ("wkvt", wkvt),
                    ("wseq", wseq),
                    ("t", t),
                    ("kw", kw),
                ],
                vec![],
                vec![dv_win, dv_cross, pisa.kv_h, pisa.kv_t, ctrl],
                vec![dv_cur],
                true,
            ))
            .step(kstep(
                "dqkv_join",
                s_djoin,
                vec![("t", t), ("qc", qc), ("ht", ht), ("kvt", kvt), ("hd", hd)],
                vec![],
                vec![
                    dq, dk_cur, dv_cur, pisa.ckind, pisa.chead, pisa.cdim, pisa.cpair, pisa.cisgn,
                    pisa.rcos, pisa.rsin,
                ],
                vec![dqkv],
                true,
            ))
            .step(kstep(
                "bgemm_tn",
                s_tn,
                vec![("batch", 1), ("m", d), ("n", qc), ("k", t)],
                vec![1.0],
                vec![sv.xn_a, dqkv],
                vec![g_qkv],
                true,
            ))
            .step(kstep(
                "grad_accum",
                s_gacc,
                vec![("m", d), ("n", qc)],
                vec![],
                vec![lyr.qkv_acc, g_qkv, ctrl],
                vec![qkv_acc1],
                true,
            ));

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
            let nb = nb.step(kstep(
                "bgemm_nt",
                s_nt,
                vec![("batch", 1), ("m", t), ("n", d), ("k", qc)],
                vec![1.0],
                vec![dqkv, lyr.qkv.w],
                vec![dxn],
                true,
            ));
            (nb, dxn)
        };
        let (nb, nbag) = dense_step(
            nb,
            bag,
            &mut casts,
            sched,
            lyr.qkv,
            qkv_acc1,
            Some((sv.xn_a, dqkv, t)),
            cfg,
            ctrl,
            g_scale1,
        )?;
        bag = nbag;

        let (nb, a_dot) = nb.scratch(BlockLayout::f32(), v_t, ArenaLane::Compute);
        let (nb, dm_a) = nb.scratch(BlockLayout::f32(), v_td, ArenaLane::Compute);
        let (nb, gw_a) = nb.scratch(BlockLayout::f32(), v_d, ArenaLane::Compute);
        let (nb, an_acc1) = nb.linear(lyr.an_acc)?;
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
                "grad_accum",
                s_gacc,
                vec![("m", d), ("n", 1)],
                vec![],
                vec![lyr.an_acc, gw_a, ctrl],
                vec![an_acc1],
                true,
            ))
            .step(kstep(
                "gated_norm",
                s_gn,
                vec![("d", d)],
                vec![],
                vec![lyr.attn_norm, an_acc1, ctrl, g_scale1],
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
    Ok(StreamPlan {
        plan,
        specs: bag.items,
        slots: StreamSlots {
            tokens,
            chunk_ids,
            win_ids,
            win_cnt,
            id_seq,
            one_cnt,
            kw_h,
            kw_d,
            w_kh,
            w_ti,
            w_cur,
            ctrl,
            loss_acc: loss_acc0,
            g_ema: g_ema0,
            g_bk: g_bk0,
            g_scale: g_scale0,
            g_acc: g_acc0,
            nll: nll0,
            embed: embed0,
            emb_mom: emb_mom0,
            emb_prec: emb_prec0,
            emb_acct: emb_acct0,
            emb_grad: emb_grad0,
            final_norm,
            fn_acc: fn_acc0,
            short,
            pisa,
            layers,
            ridx,
        },
        fwd_steps,
        model: *model,
        cfg,
        kacz_rows: kacz_r,
    })
}

impl StreamPlan {
    /// Seeds all streaming `mHC4` parameters, precision beliefs, and static
    /// `O(chunk_rows)` window/CSR index tables on any [`Target`].
    pub fn init_stream<T: Target>(
        &self,
        st: &mut State<T>,
        seed: u64,
        lr: f32,
        elr: f32,
    ) -> Result<(), T::Err> {
        let d = self.model.d_model;
        let t = self.model.chunk_rows;
        let wseq = t * 2;
        let (kvh, hd) = (self.model.kv_heads, self.model.head_dim);
        let kw = kvh * hd;
        let wkvt = kvh * wseq;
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

        let ids: Vec<u32> = (0..t).collect();
        let ones = vec![1u32; t as usize];
        st.write_u32(self.slots.id_seq, &ids)?;
        st.write_u32(self.slots.one_cnt, &ones)?;

        let mut kw_h = Vec::with_capacity(kw as usize);
        let mut kw_d = Vec::with_capacity(kw as usize);
        for col in 0..kw {
            kw_h.push(col / hd.max(1));
            kw_d.push(col % hd.max(1));
        }
        st.write_u32(self.slots.kw_h, &kw_h)?;
        st.write_u32(self.slots.kw_d, &kw_d)?;

        let mut w_kh = Vec::with_capacity(wkvt as usize);
        let mut w_ti = Vec::with_capacity(wkvt as usize);
        let mut w_cur = Vec::with_capacity(wkvt as usize);
        for kh in 0..kvh {
            for pos in 0..wseq {
                w_kh.push(kh);
                w_ti.push(pos % t);
                w_cur.push(if pos >= t { 1.0f32 } else { 0.0f32 });
            }
        }
        st.write_u32(self.slots.w_kh, &w_kh)?;
        st.write_u32(self.slots.w_ti, &w_ti)?;
        st.write_f32(self.slots.w_cur, &w_cur)?;

        write_pisa(st, self.slots.pisa, t, d, self.model.yarn)?;
        st.write_f32(self.slots.g_scale, &[0.0])?;
        self.write_ctrl(st, lr, elr, 0.0, 1.0, 0.0)?;
        self.rotate_kacz(st, 0)
    }

    fn write_ctrl<T: Target>(
        &self,
        st: &mut State<T>,
        lr: f32,
        elr: f32,
        acc: f32,
        phase: f32,
        scale: f32,
    ) -> Result<(), T::Err> {
        let mut cvec = [0.0f32; CTRL_LEN];
        cvec[CTRL_LR] = lr;
        cvec[CTRL_ELR] = elr;
        cvec[CTRL_ACC] = acc;
        cvec[CTRL_PHASE] = phase;
        cvec[CTRL_SCALE] = scale;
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

    fn bind_chunk<T: Target>(
        &self,
        st: &mut State<T>,
        chunk_idx: u32,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(), T::Err> {
        let t = self.model.chunk_rows;
        let start = (chunk_idx * t) as usize;
        let end = start + (t as usize);
        let tok_c = &tokens[start..end];
        let lbl_c = &labels[start..end];

        let pos_base = chunk_idx * t;
        let c_ids: Vec<u32> = (pos_base..pos_base + t).collect();
        let wp = stream_pisa(
            chunk_idx,
            t,
            self.slots.pisa.block_size,
            self.slots.pisa.sel_k,
        );
        let chunk_seed =
            seed.wrapping_add(u64::from(chunk_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let short_b = sample_shortlist(
            self.model.head,
            lbl_c,
            self.slots.short.shortlist,
            chunk_seed,
        )
        .map_err(T::Err::from)?;

        st.write_u32(self.slots.tokens, tok_c)?;
        st.write_u32(self.slots.chunk_ids, &c_ids)?;
        st.write_u32(self.slots.win_ids, &wp.win_ids)?;
        st.write_u32(self.slots.win_cnt, &wp.win_cnt)?;
        st.write_u32(self.slots.pisa.sel, &wp.sel)?;
        st.write_u32(self.slots.pisa.cnt, &wp.cnt)?;
        write_yarn(
            st,
            self.slots.pisa.rcos,
            self.slots.pisa.rsin,
            self.model.yarn,
            t,
            self.model.head_dim,
            pos_base,
        )?;
        write_shortlist(st, self.slots.short, &short_b)?;

        for (li, lyr) in self.slots.layers.iter().enumerate() {
            let route = build_route(
                tok_c,
                lyr.moe.experts,
                lyr.moe.top_k,
                lyr.moe.cap,
                li as u32,
            );
            write_route(st, lyr.moe, &route)?;
        }
        Ok(())
    }

    /// Executes one full `num_chunks`-chunk forward + reverse `dkv` pullback +
    /// on-device commit step over `tokens` / `labels` (`len == model.context`)
    /// on any [`Target`] (`0` host math inside the chunk loops).
    pub fn step_stream<T: Target>(
        &self,
        mut st: State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(State<T>, f64), T::Err> {
        let ctx = self.model.context as usize;
        if tokens.len() != ctx || labels.len() != ctx {
            return Err(T::Err::from(format!(
                "step_stream expected {ctx} tokens/labels, got {}/{}",
                tokens.len(),
                labels.len()
            )));
        }
        let c_prev = st.read_f32(self.slots.ctrl, CTRL_LEN)?;
        let (lr, elr) = (c_prev[CTRL_LR], c_prev[CTRL_ELR]);
        let num_chunks = self.model.num_chunks();
        let step_no = st.step();
        self.rotate_kacz(&mut st, step_no)?;

        // 1. Forward sweep (`0 .. num_chunks`): populates `(k_cache, v_cache)` and runs
        //    causal PISA + MoE + shortlist NLL in `O(chunk_rows * D)`.
        for c_idx in 0..num_chunks {
            let acc = if c_idx == 0 { 0.0 } else { 1.0 };
            self.write_ctrl(&mut st, lr, elr, acc, 1.0, 0.0)?;
            self.bind_chunk(&mut st, c_idx, tokens, labels, seed)?;
            st = st.run_prefix(self.fwd_steps)?;
        }

        // 2. Reverse sweep (`(0 .. num_chunks).rev()`): accumulates cross-chunk `(dK,
        //    dV)` via `ops::sparse_pull(true, ...)` + `ops::lbl_accum` and commits all
        //    layer updates on-device at `c_idx == 0`.
        for c_idx in (0..num_chunks).rev() {
            let acc = if c_idx + 1 == num_chunks { 0.0 } else { 1.0 };
            let commit = if c_idx == 0 { 1.0 } else { 0.0 };
            self.write_ctrl(&mut st, lr, elr, acc, 0.0, commit)?;
            self.bind_chunk(&mut st, c_idx, tokens, labels, seed)?;
            st = st.run()?;
        }

        let tot = st.read_f32(self.slots.loss_acc, 1)?[0];
        Ok((st, f64::from(tot) / f64::from(self.model.context.max(1))))
    }

    /// Evaluates forward-only streaming mean shortlist NLL across all
    /// `num_chunks` chunks without mutating parameters or optimizer state.
    pub fn eval_stream<T: Target>(
        &self,
        mut st: State<T>,
        tokens: &[u32],
        labels: &[u32],
        seed: u64,
    ) -> Result<(State<T>, f64), T::Err> {
        let ctx = self.model.context as usize;
        if tokens.len() != ctx || labels.len() != ctx {
            return Err(T::Err::from(format!(
                "eval_stream expected {ctx} tokens/labels, got {}/{}",
                tokens.len(),
                labels.len()
            )));
        }
        let c_prev = st.read_f32(self.slots.ctrl, CTRL_LEN)?;
        let (lr, elr) = (c_prev[CTRL_LR], c_prev[CTRL_ELR]);
        let num_chunks = self.model.num_chunks();

        for c_idx in 0..num_chunks {
            let acc = if c_idx == 0 { 0.0 } else { 1.0 };
            self.write_ctrl(&mut st, lr, elr, acc, 1.0, 0.0)?;
            self.bind_chunk(&mut st, c_idx, tokens, labels, seed)?;
            st = st.run_prefix(self.fwd_steps)?;
        }

        let tot = st.read_f32(self.slots.loss_acc, 1)?[0];
        Ok((st, f64::from(tot) / f64::from(self.model.context.max(1))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semantics::bayes_op::model::{HeadKind, YarnConfig};
    use crate::semantics::ir::metal;
    use crate::semantics::ir::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_aligned};
    use crate::semantics::plan::Ownership;
    use crate::semantics::target::Cpu;

    fn check_emit(specs: &[(KernelSpec, TileSchedule)]) {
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
    fn stream_train() {
        let chunk_rows = 8u32;
        let model_4 = ModelConfig {
            d_model: 16,
            layers: 2,
            kv_anchors: 2,
            q_heads: 4,
            kv_heads: 2,
            head_dim: 4,
            ffn_width: 16,
            experts: 4,
            top_k: 2,
            context: 4 * chunk_rows,
            chunk_rows,
            yarn: YarnConfig::for_context(8, 32, 10_000.0),
            head: HeadKind::GumbelSoftmax { vocab: 128, k: 8 },
        };
        let cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
        let sp = lower_stream(&model_4, cfg, TileSchedule::default()).expect("lower_stream 4");

        // Verify `O(chunk_rows)` bounded scratch arena invariance: scaling from
        // 4 chunks (`context = 32`) to 256 chunks (`context = 2048`) and full
        // `1M` context (`256 x 4096 = 1_048_576`) keeps `scratch_bytes()`
        // strictly invariant with respect to `num_chunks` / `context`.
        let mut model_256 = model_4;
        model_256.context = 256 * chunk_rows;
        let sp_256 =
            lower_stream(&model_256, cfg, TileSchedule::default()).expect("lower_stream 256");
        assert_eq!(
            sp.plan.scratch_bytes(),
            sp_256.plan.scratch_bytes(),
            "scratch arena must be strictly O(chunk_rows), invariant to num_chunks"
        );

        let model_1m = ModelConfig::context_1m(64, HeadKind::GumbelSoftmax { vocab: 4096, k: 8 });
        let mut model_8k = model_1m;
        model_8k.context = 2 * model_1m.chunk_rows;
        let sp_1m = lower_stream(&model_1m, cfg, TileSchedule::default()).expect("lower_stream 1M");
        let sp_8k = lower_stream(&model_8k, cfg, TileSchedule::default()).expect("lower_stream 8K");
        assert_eq!(
            sp_1m.plan.scratch_bytes(),
            sp_8k.plan.scratch_bytes(),
            "1M-context (256x4096) scratch bytes must equal 2-chunk (2x4096) scratch bytes"
        );

        for val in &sp_256.plan.values {
            if matches!(val.ownership, Ownership::Scratch) {
                let dims = &val.view.dims[..usize::from(val.view.rank)];
                assert!(
                    !dims.contains(&u64::from(model_256.context)),
                    "O(context) scratch tensor forbidden in StreamPlan: {val:?}"
                );
            }
        }

        // Verify Metal 4 MSL + Hopper sm_90 CUDA TileIR V13.3 bytecode emission
        // on every kernel in the streaming plan.
        check_emit(&sp.specs);

        // Execute 6 full 4-chunk forward + reverse cross-chunk `dkv` pullback
        // training steps on `State<Cpu>` and verify strictly finite decreasing
        // loss and exact `0.0` `dkv` cache cleanup after every step.
        let mut st = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new()).expect("state");
        sp.init_stream(&mut st, 77, 0.08, 0.22)
            .expect("init_stream");

        let ctx = model_4.context as usize;
        let tokens: Vec<u32> = (0..ctx as u32).map(|i| (i * 7 + 3) % 128).collect();
        let labels: Vec<u32> = (0..ctx as u32).map(|i| (i * 7 + 11) % 128).collect();

        let mut losses = Vec::with_capacity(6);
        for step in 0..6u64 {
            let (ns, loss) = sp
                .step_stream(st, &tokens, &labels, 900 + step * 17)
                .expect("step_stream");
            st = ns;
            assert!(
                loss.is_finite(),
                "non-finite streaming mHC4 loss at step {step}: {loss}"
            );
            losses.push(loss);
        }

        let kw = (model_4.kv_heads * model_4.head_dim) as usize;
        for lyr in &sp.slots.layers {
            let dk = st.read_f32(lyr.dk_cache, kw * ctx).expect("read dk_cache");
            let dv = st.read_f32(lyr.dv_cache, kw * ctx).expect("read dv_cache");
            assert!(
                dk.iter().all(|&v| v == 0.0) && dv.iter().all(|&v| v == 0.0),
                "reverse dkv cache must return cleanly to 0.0 after chunk 0"
            );
        }

        assert!(
            losses[5] < losses[0] - 0.20,
            "expected 4-chunk streaming mHC4 loss decrease over 6 steps: {losses:?}"
        );
        for w in losses.windows(2) {
            assert!(
                w[1] < w[0],
                "expected strictly decreasing 4-chunk streaming loss across 6 steps: {losses:?}"
            );
        }
    }
}
