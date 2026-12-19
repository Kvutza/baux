//! Canonical whitening, SPD, normalization, Pólya–Gamma belief, and Muon
//! optimizer kernel specifications.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{
    BinOp, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, sp,
};
use super::build::{c, p, rd, rw, wr};

/// `dst = alpha * x + beta * y + diag * I` (`SpikeWhitener`, `SpdWhitener`).
pub fn axpby() -> KernelSpec {
    let diag = Expr::mul(p(2), Expr::IsDiag);
    let body = Expr::fma(p(0), Expr::mat(0), Expr::fma(p(1), Expr::mat(1), diag));
    KernelSpec {
        name: "axpby",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("y", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("dst", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("alpha"), sp("beta"), sp("diag")],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(2, body)],
        },
    }
}

/// `[FTU23]` tail-floored Woodbury core (`LogCov.wood_tail_inv`,
/// `LogCov.ftu_floor_bound`): `m_mat = tau_stats[0] * I - p_core_inv`,
/// reading the device-computed floor `tau_inv = min(1/λ, U_inv)` with zero
/// host readback.
pub fn ftu_core() -> KernelSpec {
    let diag = Expr::mul(Expr::mat(1), Expr::IsDiag);
    let body = Expr::sub(diag, Expr::mat(0));
    KernelSpec {
        name: "ftu_core",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("p_core_inv", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("tau_stats", Shape::Scalar),
            wr("m_mat", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(2, body)],
        },
    }
}

/// Dimensionless rank-`r` inverse-square-root pullback core
/// (`AffinePolar.spike_exact`, `AffinePolar.affine_cov`):
/// `m_half = I - rsqrt(max(tau_stats[0], 1e-12)) * q_core`, so
/// `L_norm = I - U m_half U^T = (1 / sqrt(tau_inv)) S^{-1/2}` preserves unit
/// bulk scale while damping spike directions by `1 / sqrt(kappa_i)`.
pub fn ftu_half() -> KernelSpec {
    let inv_s = Expr::un(UnOp::Rsqrt, Expr::max(Expr::mat(1), c(1.0e-12)));
    let body = Expr::sub(Expr::IsDiag, Expr::mul(inv_s, Expr::mat(0)));
    KernelSpec {
        name: "ftu_half",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("q_core", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("tau_stats", Shape::Scalar),
            wr("m_half", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(2, body)],
        },
    }
}

/// `[FTU23]` tail-floored Woodbury tau cap (`LogCov.ftu_floor_bound`):
/// `tau_stats[0] = max(min(inv_ridge, max_j row_l1[j]), 1e-12)`.
pub fn ftu_tau() -> KernelSpec {
    let one = Dim::Lit(1);
    let tau = Expr::max(Expr::bin(BinOp::Min, p(0), Expr::RedVal), c(1.0e-12));
    KernelSpec {
        name: "ftu_tau",
        dims: vec!["n"],
        bufs: vec![
            rd("row_l1", Shape::Mat(one, Dim::Var(0))),
            wr("u_inf", Shape::Vec(one)),
            wr("tau_stats", Shape::Scalar),
        ],
        scalars: vec![sp("inv_ridge")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: one,
            cols: Dim::Var(0),
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: vec![(2, tau)],
        },
    }
}

/// `[FTU23]` tail-floored Woodbury combine (`LogCov.wood_tail_inv`):
/// `dst = tau_stats[0] * v_in - sub`, reading `tau_inv` directly from device
/// memory with zero host sync.
pub fn ftu_apply() -> KernelSpec {
    let body = Expr::sub(Expr::mul(Expr::mat(1), Expr::mat(0)), Expr::mat(2));
    KernelSpec {
        name: "ftu_apply",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("v_in", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("tau_stats", Shape::Scalar),
            rd("sub", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("dst", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(3, body)],
        },
    }
}

/// Polya-Gamma natural-precision belief update on `[m, n]` weights with column
/// precision `prec_ema[n]`:
/// `msg = beta * msg_in + (1 - beta) * scale * grad`, `s0 = msg / (ridge +
/// prec)`, `s = s0 / sqrt(s0^2 / 16 + 1)`, `master = master_in * (1 - rate *
/// decay) - rate * s`.
pub fn polya_step() -> KernelSpec {
    let g = Expr::mul(p(0), Expr::mat(2));
    let msg = Expr::add(
        Expr::mul(p(1), Expr::mat(1)),
        Expr::mul(Expr::sub(c(1.0), p(1)), g),
    );
    let s0 = Expr::div(msg.clone(), Expr::add(p(2), Expr::mat(3)));
    let cap = Expr::un(
        UnOp::Sqrt,
        Expr::add(
            Expr::mul(Expr::mul(s0.clone(), s0.clone()), c(0.0625)),
            c(1.0),
        ),
    );
    let s = Expr::div(s0, cap);
    let master = Expr::sub(
        Expr::mul(Expr::mat(0), Expr::sub(c(1.0), Expr::mul(p(3), p(4)))),
        Expr::mul(p(3), s),
    );
    KernelSpec {
        name: "polya_step",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("master_in", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("msg_in", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("grad", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("prec_ema", Shape::Vec(Dim::Var(1))),
            wr("master_out", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("msg_out", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![
            sp("scale"),
            sp("beta"),
            sp("ridge"),
            sp("rate"),
            sp("decay"),
        ],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(4, master), (5, msg)],
        },
    }
}

/// Natural-precision Pólya–Gamma belief update (`BayesOp.lean` §5 `nat_step`,
/// `nat_bal`; Polson, Scott, & Windle 2013) on `[m, n]` weights with column
/// precision `prec_ema[n]`.
pub fn polya_gamma() -> KernelSpec {
    let mut spec = polya_step();
    spec.name = "polya_gamma";
    spec
}

/// Exact Pólya–Gamma secant precision (`BayesOp.lean` §5 `pgPrec`,
/// `pgPrec_pos`, `pgPrec_le_quarter`): `pg(psi) = tanh(psi / 2) / (2 * psi)`
/// for `|psi| > 5e-2`, with exact FP32 Taylor limit `1/4 - psi^2 / 48` near
/// zero (truncation error `< 1.3e-8 < 0.5 ULP`, avoiding FP32 cancellation).
pub fn polya_prec() -> KernelSpec {
    let psi = Expr::mat(0);
    let abs_psi = Expr::un(UnOp::Abs, psi.clone());
    let small = Expr::sub(
        c(0.25),
        Expr::mul(Expr::mul(psi.clone(), psi.clone()), c(1.0 / 48.0)),
    );
    let denom = Expr::max(Expr::mul(c(2.0), abs_psi.clone()), c(1.0e-6));
    let exact = Expr::div(
        Expr::un(UnOp::Tanh, Expr::mul(c(0.5), abs_psi.clone())),
        denom,
    );
    let pg = Expr::sel(Expr::sub(abs_psi, c(5.0e-2)), exact, small);
    KernelSpec {
        name: "polya_prec",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("psi", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("prec", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(1, pg)],
        },
    }
}

/// Nesterov momentum: `mom' = mu * mom + grad`, `upd = grad + mu * mom'`.
pub fn muon_mom() -> KernelSpec {
    let next = Expr::fma(p(0), Expr::mat(1), Expr::mat(0));
    let upd = Expr::fma(p(0), next.clone(), Expr::mat(0));
    KernelSpec {
        name: "muon_mom",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("grad", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rw("mom", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("upd", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("mu")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            stores: vec![(1, next), (2, upd)],
        },
    }
}

/// Frobenius normalization over `n` flattened elements:
/// `ssq = sum x^2`, `y = x * rsqrt(ssq + eps)`.
pub fn muon_norm() -> KernelSpec {
    let y = Expr::mul(
        Expr::mat(0),
        Expr::un(UnOp::Rsqrt, Expr::add(Expr::RedVal, p(0))),
    );
    KernelSpec {
        name: "muon_norm",
        dims: vec!["n"],
        bufs: vec![
            rd("x", Shape::Vec(Dim::Var(0))),
            wr("ssq", Shape::Scalar),
            wr("y", Shape::Vec(Dim::Var(0))),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Lit(1),
            cols: Dim::Var(0),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![(2, y)],
        },
    }
}

/// Row maximum (stage 1 of the stable log-sum-exp).
pub fn lse_max() -> KernelSpec {
    KernelSpec {
        name: "lse_max",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            wr("rowmax", Shape::Vec(Dim::Var(0))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            op: ReduceOp::Max,
            map_in: Expr::mat(0),
            out_buf: 1,
            post: Vec::new(),
        },
    }
}

/// Stable row log-sum-exp (stage 2): `sum = sum_c exp(x - rowmax)`,
/// `lse = rowmax + ln(sum)`, with `rowmax` produced by `lse_max`.
pub fn lse_row() -> KernelSpec {
    let shifted = Expr::sub(Expr::mat(0), Expr::mat(1));
    let lse = Expr::add(Expr::mat(1), Expr::un(UnOp::Log, Expr::RedVal));
    KernelSpec {
        name: "lse_row",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("rowmax", Shape::Vec(Dim::Var(0))),
            wr("sum", Shape::Vec(Dim::Var(0))),
            wr("lse", Shape::Vec(Dim::Var(0))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            op: ReduceOp::Sum,
            map_in: Expr::un(UnOp::Exp, shifted),
            out_buf: 2,
            post: vec![(3, lse)],
        },
    }
}

/// RMS norm: `ss = sum_c x^2`, `y = x * rsqrt(ss * inv_n + eps) * w`.
pub fn rms_norm() -> KernelSpec {
    let scale = Expr::un(UnOp::Rsqrt, Expr::fma(Expr::RedVal, p(0), p(1)));
    let y = Expr::mul(Expr::mul(Expr::mat(0), scale), Expr::mat(1));
    KernelSpec {
        name: "rms_norm",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("w", Shape::Vec(Dim::Var(1))),
            wr("ss", Shape::Vec(Dim::Var(0))),
            wr("y", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("inv_n"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 2,
            post: vec![(3, y)],
        },
    }
}

/// Exact zero-atomic tangent RMSNorm pullback:
/// `ir = rsqrt(ss * inv_n + eps)`, `u = x * ir`,
/// `dot = sum_c (dx * w * u)`, `dm = ir * (w * dx - (dot * inv_n) * u)`.
pub fn rms_tangent() -> KernelSpec {
    let ir = Expr::un(UnOp::Rsqrt, Expr::fma(Expr::mat(3), p(0), p(1)));
    let u = Expr::mul(Expr::mat(0), ir.clone());
    let w_dx = Expr::mul(Expr::mat(1), Expr::mat(2));
    let map_in = Expr::mul(w_dx.clone(), u.clone());
    let corr = Expr::mul(Expr::RedVal, p(0));
    let dm = Expr::mul(ir, Expr::sub(w_dx, Expr::mul(corr, u)));
    KernelSpec {
        name: "rms_tangent",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("x", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("w", Shape::Vec(Dim::Var(1))),
            rd("dx", Shape::Mat(Dim::Var(0), Dim::Var(1))),
            rd("ss", Shape::Vec(Dim::Var(0))),
            wr("dot", Shape::Vec(Dim::Var(0))),
            wr("dm", Shape::Mat(Dim::Var(0), Dim::Var(1))),
        ],
        scalars: vec![sp("inv_n"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(1),
            op: ReduceOp::Sum,
            map_in,
            out_buf: 4,
            post: vec![(5, dm)],
        },
    }
}

/// `[Li24]` left-Lie SPD congruence factor on `[n, n]`:
/// `sv = 0.5 * (s[r, c] + s[c, r])`, `m[r, c] = I[r, c] - alpha * (sv - I[r,
/// c])`.
pub fn spd_congruence() -> KernelSpec {
    let s_t = Expr::load(0, Expr::fma(Expr::Col, Expr::dim(Dim::Var(0)), Expr::Row));
    let sv = Expr::mul(c(0.5), Expr::add(Expr::mat(0), s_t));
    let eye = Expr::IsDiag;
    let factor = Expr::sub(eye.clone(), Expr::mul(p(0), Expr::sub(sv, eye)));
    KernelSpec {
        name: "spd_congruence",
        dims: vec!["n"],
        bufs: vec![
            rd("s", Shape::Mat(Dim::Var(0), Dim::Var(0))),
            wr("m", Shape::Mat(Dim::Var(0), Dim::Var(0))),
        ],
        scalars: vec![sp("alpha")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Var(0),
            cols: Dim::Var(0),
            stores: vec![(1, factor)],
        },
    }
}

/// Symmetrized row `L1` norm (`sum_c |0.5 * (s[r, c] + s[c, r])|`) for
/// Gershgorin / `||S||_inf` left-Lie step certification.
pub fn spd_rownorm() -> KernelSpec {
    let s_t = Expr::load(0, Expr::fma(Expr::Col, Expr::dim(Dim::Var(0)), Expr::Row));
    let sv = Expr::mul(c(0.5), Expr::add(Expr::mat(0), s_t));
    KernelSpec {
        name: "spd_rownorm",
        dims: vec!["n"],
        bufs: vec![
            rd("s", Shape::Mat(Dim::Var(0), Dim::Var(0))),
            wr("row_l1", Shape::Vec(Dim::Var(0))),
        ],
        scalars: Vec::new(),
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Var(0),
            cols: Dim::Var(0),
            op: ReduceOp::Sum,
            map_in: Expr::un(UnOp::Abs, sv),
            out_buf: 1,
            post: Vec::new(),
        },
    }
}

/// Single-TG / single-CTA fused SRAM `[Li24]` left-Lie SPD whitener and inverse
/// for small matrices (`dim <= 32`, `LogCov.lie_spd`, `lie_below`, `lie_above`,
/// `spd_min_bound`): writes `q ≈ S^{-1/2}` and `inv = q^T q ⪯ S^{-1}` in one
/// launch with zero global DRAM roundtrips.
pub fn spd_tiny(mut sched: TileSchedule) -> KernelSpec {
    let side = if sched.bm == 16 && sched.bn == 16 {
        16
    } else {
        32
    };
    sched.threads = 128;
    sched.sg = 4;
    sched.bm = side;
    sched.bn = side;
    let (b, d, s) = (Dim::Var(0), Dim::Var(1), Dim::Var(2));
    let mat = Shape::BatchedMat(b, d, d);
    KernelSpec {
        name: "spd_tiny",
        dims: vec!["batch", "dim", "steps"],
        bufs: vec![rd("g", mat), wr("q", mat), wr("inv", mat)],
        scalars: vec![sp("ridge"), sp("tol")],
        schedule: sched,
        pattern: Pattern::SmallSpd {
            batch: b,
            dim: d,
            steps: s,
            g_buf: 0,
            q_buf: 1,
            inv_buf: 2,
            ridge_param: 0,
            tol_param: 1,
        },
    }
}
