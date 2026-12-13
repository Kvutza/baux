//! Zero-extra-GEMM row-variance Matrix-Normal AMP linear and readout belief
//! kernels.

use alloc::vec;

use crate::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, ScalarParam, Shape,
    TileSchedule, UnOp, buf, sp,
};

use super::quad::{OUT_FLOOR, PREC_FLOOR, PROBIT_K, c};

/// Backward linear message routing strategy for lifted `Gemm` layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Route {
    /// Exact Gaussian factor-graph message `r_x = r_tilde @ M_W` (`2` bwd
    /// GEMMs per layer, matching Backprop's FLOP budget).
    Adjoint,
    /// Omit the `M_W` transpose GEMM so callers substitute a transpose-free
    /// operator (e.g. persistent Block Kaczmarz `KaczOperator`).
    Kaczmarz,
}

/// Zero-extra-GEMM row-variance Matrix-Normal AMP kernel bundle for a
/// 2D linear `z = x @ w^T` (`x: [m, k]`, `w: [n, k]`, `z: [m, n]`).
#[derive(Clone, Debug)]
pub struct GemmBelief {
    /// `x_sq[row] = sum_l x[row, l]^2` (`[m, k] -> [m]`).
    pub row_sq_x: KernelSpec,
    /// `w_sq[col] = sum_l w[col, l]^2` (`[n, k] -> [n]`).
    pub row_sq_w: KernelSpec,
    /// `v_z[i, j] = x_sq[i] * v_w[j] + v_x[i] * w_sq[j] + k * v_x[i] * v_w[j]`.
    pub fwd_var: KernelSpec,
    /// `r_t = r_z / (1 + rho_z * v_z)`, `rho_t = rho_z / (1 + rho_z * v_z)`.
    pub damp: KernelSpec,
    /// `g_w = -scale * r_t^T @ x` (`[n, m] @ [m, k] -> [n, k]`).
    pub weight_stat: KernelSpec,
    /// `r_x = r_t @ w` (`[m, n] @ [n, k] -> [m, k]`), present for
    /// `Route::Adjoint`.
    pub act_pull: Option<KernelSpec>,
    /// `rho_w[j] = decay * rho_w[j] + gain * sum_i rho_t[i, j] * (x_sq[i]/k +
    /// v_x[i])`.
    pub prec_update: KernelSpec,
    /// Zero-extra-GEMM backward isotropic precision propagation (`[SHH25]`
    /// Table 1): `rho_x[i] = sum_j rho_t[i, j] * (w_sq[j] / k + 1 / rho_w[j])`.
    pub bwd_prec: KernelSpec,
    /// Prior-anchored streaming EP column precision update directly on
    /// row-major `rho_t: [m, n]` (no transpose copy).
    pub prec_col: KernelSpec,
}

/// Row squared-norm reduction `out[i] = sum_l mat[i, l]^2` (`[m, k] -> [m]`)
/// supporting any input storage dtype (`F32`, `F16`, `Bf16`).
#[must_use]
pub fn row_sq(name: &'static str, dtype: DType) -> KernelSpec {
    let (m, k) = (Dim::Sym("m"), Dim::Sym("k"));
    KernelSpec {
        name,
        dims: vec!["m", "k"],
        bufs: vec![
            buf("mat", dtype, Shape::Mat(m, k), Access::Read),
            buf("sq", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Fused zero-extra-DRAM AMP cavity variance & message damping kernel for a
/// linear layer `z = x @ M_W` (`x: [m, k]`, `M_W: [k, n]`, `[SHH25]` Table 1):
/// computes `v_z = ((k - 1)/k) * (x_sq[i]*vw[j] + v_x[i]*w_sq[j] +
/// k*v_x[i]*vw[j])` in registers (`vw[j] = 1 / rho_w[j]`), and writes damped
/// `r_t = r_z / (1 + rho_z * v_z)` (cast to `out_dt`) and `rho_t = rho_z /
/// (1 + rho_z * v_z)`. Set `vec_rho = true` when incoming `rho_z` is per-row
/// isotropic `Vec(m)`, or `false` when elementwise `Mat(m, n)`.
#[must_use]
pub fn damp_linear(name: &'static str, out_dt: DType, vec_rho: bool) -> KernelSpec {
    let (m, n, k) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("k"));
    let rho_shape = if vec_rho {
        Shape::Vec(m)
    } else {
        Shape::Mat(m, n)
    };
    let kf = Expr::max(Expr::dim(k), c(1.0));
    let cav = Expr::div(Expr::max(Expr::sub(Expr::dim(k), c(1.0)), c(0.0)), kf);
    let vw = Expr::div(c(1.0), Expr::max(Expr::mat(5), c(PREC_FLOOR)));
    let v_raw = Expr::fma(
        Expr::mat(2),
        vw.clone(),
        Expr::fma(
            Expr::mat(3),
            Expr::mat(4),
            Expr::mul(Expr::dim(k), Expr::mul(Expr::mat(3), vw)),
        ),
    );
    let vz = Expr::max(Expr::mul(cav, v_raw), c(OUT_FLOOR));
    let rho = Expr::max(Expr::mat(1), c(0.0));
    let inv_d = Expr::div(c(1.0), Expr::fma(rho.clone(), vz, c(1.0)));
    let r_raw = Expr::mul(Expr::mat(0), inv_d.clone());
    let clip = if matches!(out_dt, DType::F16) {
        65504.0
    } else {
        1.0e6
    };
    let r_out = Expr::bin(BinOp::Min, Expr::max(r_raw, c(-clip)), c(clip));
    KernelSpec {
        name,
        dims: vec!["m", "n", "k"],
        bufs: vec![
            buf("r_z", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("rho_z", DType::F32, rho_shape, Access::Read),
            buf("x_sq", DType::F32, Shape::Vec(m), Access::Read),
            buf("v_x", DType::F32, Shape::Vec(m), Access::Read),
            buf("w_sq", DType::F32, Shape::Vec(n), Access::Read),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::Read),
            buf("r_t", out_dt, Shape::Mat(m, n), Access::Write),
            buf("rho_t", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(6, r_out), (7, Expr::mul(rho, inv_d))],
        },
    }
}

/// Zero-extra-GEMM backward isotropic precision propagation (`[SHH25]` Table
/// 1): `rho_x[i] = sum_j rho_t[i, j] * (w_sq[j] / k + 1 / rho_w[j])`.
#[must_use]
pub fn bwd_prec(name: &'static str) -> KernelSpec {
    let (m, n, k) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("k"));
    let inv_k = Expr::div(c(1.0), Expr::max(Expr::dim(k), c(1.0)));
    let ew2 = Expr::fma(
        Expr::mat(1),
        inv_k,
        Expr::div(c(1.0), Expr::max(Expr::mat(2), c(PREC_FLOOR))),
    );
    KernelSpec {
        name,
        dims: vec!["m", "n", "k"],
        bufs: vec![
            buf("rho_t", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("w_sq", DType::F32, Shape::Vec(n), Access::Read),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::Read),
            buf("rho_x", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), ew2),
            out_buf: 3,
            post: vec![],
        },
    }
}

/// Prior-anchored streaming EP column precision update directly on row-major
/// `rho_t: [m, n]` (zero transpose copy):
/// `rho_w[j] = max(rho_p + decay * (rho_w[j] - rho_p) + gain * sum_i rho_t[i,j]
/// * (x_sq[i]/k + v_x[i]), 1e-4)`.
#[must_use]
pub fn prec_col(name: &'static str) -> KernelSpec {
    let (n, m, k) = (Dim::Sym("n"), Dim::Sym("m"), Dim::Sym("k"));
    let inv_k = Expr::div(c(1.0), Expr::max(Expr::dim(k), c(1.0)));
    let rho_ij = Expr::load(0, Expr::fma(Expr::Col, Expr::dim(n), Expr::Row));
    let x_msq = Expr::fma(Expr::mat(1), inv_k, Expr::mat(2));
    let rho_p = Expr::param(0);
    let decay = Expr::param(1);
    let gain = Expr::param(2);
    let next = Expr::fma(
        decay,
        Expr::sub(Expr::buf(4), rho_p.clone()),
        Expr::fma(gain, Expr::RedVal, rho_p),
    );
    KernelSpec {
        name,
        dims: vec!["n", "m", "k"],
        bufs: vec![
            buf("rho_t", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("x_sq", DType::F32, Shape::Vec(m), Access::Read),
            buf("v_x", DType::F32, Shape::Vec(m), Access::Read),
            buf("d_rho", DType::F32, Shape::Vec(n), Access::Write),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::ReadWrite),
        ],
        scalars: vec![sp("rho_p"), sp("decay"), sp("gain")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(rho_ij, x_msq),
            out_buf: 3,
            post: vec![(4, Expr::max(next, c(PREC_FLOOR)))],
        },
    }
}

/// Scales columns of a weight cross-moment `grad[i, j]` in-place by relative
/// Bayesian posterior variance `rho_p / max(rho_w[j], 1e-4)` (`[SHH25]`).
#[must_use]
pub fn scale_cols(name: &'static str) -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let s = Expr::div(Expr::param(0), Expr::max(Expr::mat(1), c(PREC_FLOOR)));
    KernelSpec {
        name,
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::Read),
        ],
        scalars: vec![sp("rho_p")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, Expr::mul(Expr::mat(0), s))],
        },
    }
}

fn gemm_var(m: Dim, n: Dim, k: Dim) -> KernelSpec {
    let rd = |nm, s| buf(nm, DType::F32, s, Access::Read);
    KernelSpec {
        name: "amp_gemm_var",
        dims: vec!["m", "n", "k"],
        bufs: vec![
            rd("x_sq", Shape::Vec(m)),
            rd("v_x", Shape::Vec(m)),
            rd("w_sq", Shape::Vec(n)),
            rd("v_w", Shape::Vec(n)),
            buf("v_z", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(
                4,
                Expr::max(
                    Expr::fma(
                        Expr::mat(0),
                        Expr::mat(3),
                        Expr::fma(
                            Expr::mat(1),
                            Expr::mat(2),
                            Expr::mul(Expr::dim(k), Expr::mul(Expr::mat(1), Expr::mat(3))),
                        ),
                    ),
                    c(OUT_FLOOR),
                ),
            )],
        },
    }
}

fn gemm_damp(m: Dim, n: Dim) -> KernelSpec {
    let rd = |nm, s| buf(nm, DType::F32, s, Access::Read);
    let wr = |nm, s| buf(nm, DType::F32, s, Access::Write);
    let inv_d = Expr::div(c(1.0), Expr::fma(Expr::mat(1), Expr::mat(2), c(1.0)));
    KernelSpec {
        name: "amp_damp_msg",
        dims: vec!["m", "n"],
        bufs: vec![
            rd("r_z", Shape::Mat(m, n)),
            rd("rho_z", Shape::Mat(m, n)),
            rd("v_z", Shape::Mat(m, n)),
            wr("r_t", Shape::Mat(m, n)),
            wr("rho_t", Shape::Mat(m, n)),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![
                (3, Expr::mul(Expr::mat(0), inv_d.clone())),
                (4, Expr::mul(Expr::mat(1), inv_d)),
            ],
        },
    }
}

fn gemm_prec(m: Dim, n: Dim) -> KernelSpec {
    let rd = |nm, s| buf(nm, DType::F32, s, Access::Read);
    KernelSpec {
        name: "amp_prec_update",
        dims: vec!["n", "m"],
        bufs: vec![
            rd("rho_t_t", Shape::Mat(n, m)),
            rd("x_msq", Shape::Vec(m)),
            buf("d_rho", DType::F32, Shape::Vec(n), Access::Write),
            buf("rho_w", DType::F32, Shape::Vec(n), Access::ReadWrite),
        ],
        scalars: vec![
            ScalarParam {
                name: "decay",
                dtype: DType::F32,
            },
            ScalarParam {
                name: "gain",
                dtype: DType::F32,
            },
        ],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(1)),
            out_buf: 2,
            post: vec![(
                3,
                Expr::max(
                    Expr::fma(
                        Expr::param(0),
                        Expr::mat(3),
                        Expr::mul(Expr::param(1), Expr::RedVal),
                    ),
                    c(1.0e-4),
                ),
            )],
        },
    }
}

/// Builds the canonical zero-extra-GEMM row-variance Matrix-Normal AMP kernel
/// bundle for any dense linear layer `z = x @ w^T` (`x: [m, k]`, `w: [n, k]`,
/// `z: [m, n]`).
#[must_use]
pub fn lift_gemm(route: Route, sched: TileSchedule) -> GemmBelief {
    let (m, n, k) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("k"));
    let rd = |nm, s| buf(nm, DType::F32, s, Access::Read);
    let wr = |nm, s| buf(nm, DType::F32, s, Access::Write);

    let row_sq_x = KernelSpec {
        name: "amp_row_sq_x",
        dims: vec!["m", "k"],
        bufs: vec![rd("x", Shape::Mat(m, k)), wr("x_sq", Shape::Vec(m))],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    };
    let row_sq_w = KernelSpec {
        name: "amp_row_sq_w",
        dims: vec!["n", "k"],
        bufs: vec![rd("w", Shape::Mat(n, k)), wr("w_sq", Shape::Vec(n))],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::mat(0)),
            out_buf: 1,
            post: vec![],
        },
    };
    let weight_stat = KernelSpec {
        name: "amp_weight_stat",
        dims: vec!["m", "n", "k"],
        bufs: vec![
            rd("r_t", Shape::Mat(m, n)),
            rd("x", Shape::Mat(m, k)),
            wr("g_w", Shape::Mat(n, k)),
        ],
        scalars: vec![sp("scale")],
        schedule: sched,
        pattern: Pattern::Gemm {
            m: n,
            n: k,
            k: m,
            batch: Dim::Lit(1),
            trans_a: true,
            trans_b: false,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: Some(0),
            epilogue: None,
        },
    };
    let act_pull = match route {
        Route::Adjoint => Some(KernelSpec {
            name: "amp_act_pull",
            dims: vec!["m", "n", "k"],
            bufs: vec![
                rd("r_t", Shape::Mat(m, n)),
                rd("w", Shape::Mat(n, k)),
                wr("r_x", Shape::Mat(m, k)),
            ],
            scalars: vec![],
            schedule: sched,
            pattern: Pattern::Gemm {
                m,
                n: k,
                k: n,
                batch: Dim::Lit(1),
                trans_a: false,
                trans_b: false,
                accum: false,
                a_buf: 0,
                b_buf: 1,
                c_buf: 2,
                alpha_param: None,
                epilogue: None,
            },
        }),
        Route::Kaczmarz => None,
    };

    GemmBelief {
        row_sq_x,
        row_sq_w,
        fwd_var: gemm_var(m, n, k),
        damp: gemm_damp(m, n),
        weight_stat,
        act_pull,
        prec_update: gemm_prec(m, n),
        bwd_prec: bwd_prec("amp_bwd_prec"),
        prec_col: prec_col("amp_prec_col"),
    }
}

/// Zero-derivative centered probit-softmax readout belief message:
/// given probit probabilities `p = softmax(mu * kappa)`, one-hot `y`, and
/// logit variance `v_z` (`kappa = rsqrt(1 + (pi/8) * v_z)`), writes
/// `r_z = (y - p) * kappa` and `rho_z = max(p * (1 - p) * kappa^2, 1e-4)`.
#[must_use]
pub fn softmax_msg() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let kappa = Expr::un(UnOp::Rsqrt, Expr::fma(c(PROBIT_K), Expr::mat(2), c(1.0)));
    let p = Expr::mat(0);
    let y = Expr::mat(1);
    KernelSpec {
        name: "amp_softmax_msg",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("probs", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("targets", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("v_z", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("r_z", DType::F32, Shape::Mat(m, n), Access::Write),
            buf("rho_z", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![
                (3, Expr::mul(Expr::sub(y, p.clone()), kappa.clone())),
                (
                    4,
                    Expr::max(
                        Expr::mul(
                            Expr::mul(p.clone(), Expr::sub(c(1.0), p)),
                            Expr::mul(kappa.clone(), kappa),
                        ),
                        c(1.0e-4),
                    ),
                ),
            ],
        },
    }
}
