//! Architecture-agnostic, zero-derivative Gaussian belief-propagation IR lift
//! (`baux::ir::belief`).
//!
//! Lifts arbitrary [`KernelSpec`] programs over the canonical `baux::ir`
//! patterns (`Map`, `RowReduce`, `Gemm`, `CsrAccum`) into centered `(r, rho)`
//! Gauss--Hermite Matrix-Normal Approximate Message Passing (AMP) kernels with
//! **zero** symbolic derivatives, **zero** activation-specific pullback tables,
//! and **zero** extra variance GEMMs:
//!
//! - **`Map` (`lift_map`):** evaluates any scalar `Expr` DAG `phi(x, ...)`
//!   (smooth or discontinuous: `ReLU`, `SiLU`, `GeLU`, `Tanh`, `Sign`,
//!   quantized `round`, `SwiGLU`, custom physics fluxes) at probabilists'
//!   Gauss--Hermite quadrature nodes `z_k = mu + sqrt(v) * t_k` inside
//!   registers, matching forward variance via Parseval's identity in the
//!   orthonormal probabilists' Hermite basis `{H_0, ..., H_{K-1}}` (zero
//!   catastrophic cancellation) and backward centered messages `(r, rho)` via
//!   exact Gaussian statistical linearization / Stein EP: `alpha = fhat_1 /
//!   sqrt(v_z)`, `v_res = sum_{j>=2} fhat_j^2 >= 0`, `r_in = alpha * r_out / (1
//!   + rho_out * v_res)`, `rho_in = alpha^2 * rho_out / (1 + rho_out * v_res)`.
//!   - Strictly scale-equivariant in `r_out` (immune to discrete-support
//!     softmax collapse at large `|r_out|`) with zero `exp()` in backward.
//!   - As `v -> 0` on smooth ops, `r_in -> phi'(mu) * r_out` without ever
//!     forming `phi'`.
//!   - At finite `v > 0`, automatically performs uncertainty-scaled non-local
//!     Gaussian smoothing (active even when `phi' == 0` almost everywhere).
//! - **`Gemm` (`lift_gemm`):** row-variance factorization (`v_W` per output
//!   row, `v_x` per input row) propagates forward variance with **0 extra
//!   GEMMs** (only `RowReduce` norms), keeping total linear cost at `1` fwd +
//!   `2` bwd GEMMs (`Route::Adjoint`, matching Backprop) or delegating backward
//!   activation routing to transpose-free operators (`Route::Kaczmarz`).
//! - **Multi-target:** emits standard [`KernelSpec`]s using existing `UnOp`,
//!   `BinOp`, `Fma`, and `Select` primitives, lowering automatically to Metal 4
//!   MSL, CUDA TileIR, StableHLO MLIR, `#![no_std]` CPU / Lean 4, and Hardcaml
//!   Verilog with zero backend changes.

use alloc::vec;
use alloc::vec::Vec;

use crate::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};

mod gemm;
mod lift;
mod opt;
mod quad;
mod reduce;

pub use gemm::{
    GemmBelief, Route, bwd_prec, damp_linear, lift_gemm, prec_col, row_sq, scale_cols, softmax_msg,
};
pub use lift::{CsrBelief, MapBelief, lift_csr, lift_map};
pub use opt::{
    ProxKind, bw_prox, ctrl_guard, mnd_cols, mnd_rows, mnd_scale, mona_blend, prox_step, snoo_dot,
    snoo_step,
};
pub use quad::{Order, prior_prec, prior_var};
pub use reduce::{ReduceBelief, lift_reduce};

/// Canonical `baux::ir::belief` kernel catalog shared by CPU, Metal 4, and
/// CUDA TileIR (`baux-cuda tile-audit`) verification suites.
#[must_use]
pub fn canonical_belief() -> Vec<KernelSpec> {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let silu = KernelSpec {
        name: "bel_silu",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("y", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(
                1,
                Expr::div(
                    Expr::mat(0),
                    Expr::add(
                        quad::c(1.0),
                        Expr::un(UnOp::Exp, Expr::un(UnOp::Neg, Expr::mat(0))),
                    ),
                ),
            )],
        },
    };
    let map_b = lift_map(&silu, 0, Order::Gh3, "bel_silu_fwd", "bel_silu_bwd")
        .expect("canonical silu lift_map");
    let red_sum = KernelSpec {
        name: "bel_rsum",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: quad::sq_expr(Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    };
    let rsum_b = lift_reduce(
        &red_sum,
        0,
        Order::Gh3,
        ["bel_rsum_fm", "bel_rsum_fv", "bel_rsum_nz", "bel_rsum_bw"],
    )
    .expect("canonical sum lift_reduce");
    let red_max = KernelSpec {
        name: "bel_rmax",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    };
    let rmax_b = lift_reduce(
        &red_max,
        0,
        Order::Gh3,
        ["bel_rmax_fm", "bel_rmax_fv", "bel_rmax_nz", "bel_rmax_bw"],
    )
    .expect("canonical max lift_reduce");
    let slots = Dim::Sym("slots");
    let width = Dim::Sym("width");
    let vocab = Dim::Sym("vocab");
    let rows = Dim::Sym("rows");
    let csr_spec = KernelSpec {
        name: "bel_csr",
        dims: vec!["slots", "width", "vocab", "rows"],
        bufs: vec![
            buf(
                "dst",
                DType::F32,
                Shape::Mat(width, vocab),
                Access::ReadWrite,
            ),
            buf("uniq", DType::U32, Shape::Vec(slots), Access::Read),
            buf("src", DType::F32, Shape::Mat(rows, width), Access::Read),
            buf("off", DType::U32, Shape::Vec(slots), Access::Read),
            buf("cnt", DType::U32, Shape::Vec(slots), Access::Read),
            buf("row_idx", DType::U32, Shape::Vec(rows), Access::Read),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::CsrAccum {
            slots,
            width,
            vocab,
            dst_buf: 0,
            uniq_buf: 1,
            src_buf: 2,
            off_buf: 3,
            cnt_buf: 4,
            rows_buf: 5,
            scale_param: 0,
        },
    };
    let csr_b = lift_csr(&csr_spec, ["bel_csr_fm", "bel_csr_fv", "bel_csr_bw"])
        .expect("canonical lift_csr");
    let mut out = vec![
        row_sq("bel_rsq_f32", DType::F32),
        row_sq("bel_rsq_f16", DType::F16),
        damp_linear("bel_damp", DType::F32, true),
        bwd_prec("bel_bwdp"),
        prec_col("bel_pcol"),
        bw_prox("bel_bwprox"),
        mona_blend("bel_mona"),
        snoo_dot("bel_snoodot"),
        snoo_step("bel_snoostep"),
        mnd_rows("bel_mndrows"),
        mnd_cols("bel_mndcols"),
        mnd_scale("bel_mndscale"),
        scale_cols("bel_scols"),
        softmax_msg(),
        prox_step(ProxKind::Sign, "bel_prox_sign"),
        prox_step(ProxKind::Relu, "bel_prox_relu"),
        prox_step(ProxKind::Clamp, "bel_prox_clamp"),
        ctrl_guard("bel_guard"),
        map_b.fwd,
        map_b.bwd,
        rsum_b.fwd_mean,
        rsum_b.fwd_var,
        rsum_b.bwd,
        rmax_b.fwd_mean,
        rmax_b.fwd_var,
        rmax_b.bwd,
        csr_b.fwd_mean,
        csr_b.fwd_var,
        csr_b.bwd,
    ];
    if let Some(nz) = rmax_b.norm_sum {
        out.push(nz);
    }
    out
}

#[cfg(test)]
mod tests;
