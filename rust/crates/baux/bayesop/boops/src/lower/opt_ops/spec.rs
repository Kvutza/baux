//! Spectral power-iteration, `RmtPolar`, and `RelFaml` kernel specs.

use alloc::vec;

use super::expr::{c, fin_mask, rmt_invseff};
use ::executor::target::{CTRL_ELR, CTRL_LEN, CTRL_LR, CTRL_NLR};
use ::uop::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf, sp,
};

/// First power-iteration pass `out[r] = sum_c src[r, c] * seed(c, n)` using a
/// smooth asymmetric strictly-positive column seed supported across all axes.
#[must_use]
pub fn mv_init() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let t = Expr::div(Expr::Col, Expr::max(Expr::dim(n), c(1.0)));
    let w = Expr::add(
        c(1.0),
        Expr::add(
            Expr::mul(
                c(0.5),
                Expr::un(UnOp::Tanh, Expr::fma(t.clone(), c(6.0), c(-3.0))),
            ),
            Expr::div(c(0.2), Expr::add(c(1.0), t)),
        ),
    );
    KernelSpec {
        name: "mv_init",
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
            map_in: Expr::mul(Expr::mat(0), w),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Matrix-vector product `out[r] = sum_c src[r, c] * v[c]`.
#[must_use]
pub fn mv_row() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    KernelSpec {
        name: "mv_row",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("v", DType::F32, Shape::Vec(n), Access::Read),
            buf("out", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::mat(0), Expr::load(1, Expr::Col)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Transpose matrix-vector product `out[c] = sum_r src[r, c] * u[r]`.
#[must_use]
pub fn mv_col() -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    KernelSpec {
        name: "mv_col",
        dims: vec!["n", "m"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("u", DType::F32, Shape::Vec(m), Access::Read),
            buf("out", DType::F32, Shape::Vec(n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: n,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::load(0, idx), Expr::load(1, Expr::Col)),
            out_buf: 2,
            post: vec![],
        },
    }
}

/// Clamped spectral normalization on unit-Frobenius matrix `src [m, n]`:
/// `dst = src * rsqrt(max(sig_sq[0], inv_min) + eps)`, bounding `||dst||_2 <=
/// 1` while preserving `Polar`'s scale on isotropic directions.
#[must_use]
pub fn mat_snorm() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let sig_sq = Expr::load(1, Expr::ConstU32(0));
    let scale = Expr::un(
        UnOp::Rsqrt,
        Expr::add(Expr::max(sig_sq, Expr::Param(0)), Expr::Param(1)),
    );
    KernelSpec {
        name: "mat_snorm",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("sig_sq", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("inv_min"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(2, Expr::mul(Expr::mat(0), scale))],
        },
    }
}

/// Adds diagonal spectral mass `s^2 I` to `G_c = C C^T` (`[k, k]`):
/// `G_s = G_c + s^2 * I`.
#[must_use]
pub fn rmt_shift() -> KernelSpec {
    let k = Dim::Sym("kk");
    let batch = Dim::Sym("batch");
    let out = Expr::fma(Expr::load(1, Expr::Col), Expr::Param(0), Expr::mat(0));
    KernelSpec {
        name: "rmt_shift",
        dims: vec!["batch", "kk"],
        bufs: vec![
            buf("g_c", DType::F32, Shape::Mat(batch, k), Access::Read),
            buf("eye", DType::F32, Shape::Vec(k), Access::Read),
            buf("dst", DType::F32, Shape::Mat(batch, k), Access::Write),
        ],
        scalars: vec![sp("s2")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: batch,
            cols: k,
            stores: vec![(2, out)],
        },
    }
}

/// Computes exact rotation-invariant relativistic spike correction kernel
/// `K_diff = (C C^T + s^2 I)^{-1/2} - (1 / s_eff) I` (`[k, k]`) from
/// `spd_tiny` factor `s_half` and captured energy `csq = tr(C C^T)`.
#[must_use]
pub fn rmt_kdiff() -> KernelSpec {
    let k = Dim::Sym("kk");
    let batch = Dim::Sym("batch");
    let inv_seff = rmt_invseff(Expr::load(1, Expr::Row), Expr::Param(0), Expr::Param(1));
    let out = Expr::sub(Expr::mat(0), Expr::mul(Expr::load(2, Expr::Col), inv_seff));
    KernelSpec {
        name: "rmt_kdiff",
        dims: vec!["batch", "kk"],
        bufs: vec![
            buf("s_half", DType::F32, Shape::Mat(batch, k), Access::Read),
            buf("csq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("eye", DType::F32, Shape::Vec(k), Access::Read),
            buf("dst", DType::F32, Shape::Mat(batch, k), Access::Write),
        ],
        scalars: vec![sp("inv_d"), sp("inv_bulk")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: batch,
            cols: k,
            stores: vec![(3, out)],
        },
    }
}

/// Fuses smooth relativistic spike and bulk components on unit-Frobenius
/// `N_hat`: `U = (1 / s_eff) * N_hat + Q @ C_diff` (`SublinearRmt.rel_ball`).
#[must_use]
pub fn rmt_fuse() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let inv_seff = rmt_invseff(Expr::load(2, Expr::Row), Expr::Param(0), Expr::Param(1));
    let out = Expr::fma(inv_seff, Expr::mat(0), Expr::mat(1));
    KernelSpec {
        name: "rmt_fuse",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("n_mat", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("q_cdiff", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("csq", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![sp("inv_d"), sp("inv_bulk")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, out)],
        },
    }
}

/// Bit-exact spike-skip and zero-norm guard for `rmt_q` subspace commit.
#[must_use]
pub fn rmt_qgate() -> KernelSpec {
    let (m, k) = (Dim::Sym("m"), Dim::Sym("k"));
    let one = Dim::Lit(1);
    let qo = Expr::mat(0);
    let qn = Expr::mat(1);
    let q_ok = Expr::sub(Expr::load(2, Expr::Row), c(1.0e-12));
    let gs = Expr::load(3, Expr::ConstU32(0));
    let next = Expr::sel(
        gs,
        Expr::sel(
            q_ok,
            Expr::sel(fin_mask(qn.clone()), qn, qo.clone()),
            qo.clone(),
        ),
        qo,
    );
    KernelSpec {
        name: "rmt_qgate",
        dims: vec!["m", "k"],
        bufs: vec![
            buf("q_old", DType::F32, Shape::Mat(m, k), Access::ReadWrite),
            buf("q_new", DType::F32, Shape::Mat(m, k), Access::Read),
            buf("q_ssq", DType::F32, Shape::Vec(m), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: k,
            stores: vec![(0, next)],
        },
    }
}

/// Computes calibrated inverse bulk scale using the exact rotation-invariant
/// Rayleigh--Schatten cutoff `inv_b[b] = rsqrt(max(tr(S_inv) / ||S_inv||_F^2,
/// rem * inv_bulk + s2))` (`RelFaml.schatten_cutoff`, `RelFaml.defect_bound`)
/// from the `AdaNs`-normalized energy `nsq = ssq / denom^2`, spike energy
/// `csq = ||C||_F^2`, `tr_inv = tr(S_inv)`, and `sinv_sq = ||S_inv||_F^2`.
#[must_use]
pub fn rel_invb() -> KernelSpec {
    let batch = Dim::Sym("batch");
    let one = Dim::Lit(1);
    let ssq = Expr::max(Expr::mat(0), c(0.0));
    let tr_inv = Expr::max(Expr::mat(3), c(1.0e-12));
    let sinv_sq = Expr::max(Expr::mat(4), c(1.0e-12));
    let denom = Expr::max(
        Expr::mat(1),
        Expr::max(Expr::un(UnOp::Sqrt, ssq.clone()), Expr::Param(2)),
    );
    let nsq = Expr::div(ssq, Expr::mul(denom.clone(), denom));
    let rem = Expr::max(Expr::sub(nsq, Expr::mat(2)), c(0.0));
    let b2_rms = Expr::fma(rem, Expr::Param(1), Expr::Param(0));
    let b2_sch = Expr::div(tr_inv, sinv_sq);
    let inv_b = Expr::un(
        UnOp::Rsqrt,
        Expr::max(Expr::max(b2_sch, b2_rms), c(1.0e-12)),
    );
    KernelSpec {
        name: "rel_invb",
        dims: vec!["batch"],
        bufs: vec![
            buf("ssq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("ada_c", DType::F32, Shape::Vec(batch), Access::Read),
            buf("csq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("tr_inv", DType::F32, Shape::Vec(batch), Access::Read),
            buf("sinv_sq", DType::F32, Shape::Vec(batch), Access::Read),
            buf("inv_b", DType::F32, Shape::Vec(batch), Access::Write),
        ],
        scalars: vec![sp("s2"), sp("inv_bulk"), sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: batch,
            cols: one,
            stores: vec![(5, inv_b)],
        },
    }
}

/// Spike-minus-bulk `k x k` kernel `K_diff = S_half - inv_b * I_k`
/// (`RelFaml.spikeDiff`).
#[must_use]
pub fn rel_kdiff() -> KernelSpec {
    let k = Dim::Sym("kk");
    let batch = Dim::Sym("batch");
    let inv_b = Expr::load(1, Expr::Row);
    let out = Expr::sub(Expr::mat(0), Expr::mul(Expr::load(2, Expr::Col), inv_b));
    KernelSpec {
        name: "rel_kdiff",
        dims: vec!["batch", "kk"],
        bufs: vec![
            buf("s_half", DType::F32, Shape::Mat(batch, k), Access::Read),
            buf("inv_b", DType::F32, Shape::Vec(batch), Access::Read),
            buf("eye", DType::F32, Shape::Vec(k), Access::Read),
            buf("dst", DType::F32, Shape::Mat(batch, k), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: batch,
            cols: k,
            stores: vec![(3, out)],
        },
    }
}

/// Exact fused `spikedRel` combine `U = inv_b * N_hat + Q (K_diff C)`
/// (`RelFaml.fuse_eq`).
#[must_use]
pub fn rel_fuse() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let inv_b = Expr::load(2, Expr::Row);
    let out = Expr::fma(inv_b, Expr::mat(0), Expr::mat(1));
    KernelSpec {
        name: "rel_fuse",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("n_mat", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("q_cdiff", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("inv_b", DType::F32, Shape::Vec(m), Access::Read),
            buf("dst", DType::F32, Shape::Mat(m, n), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(3, out)],
        },
    }
}

/// Fused zero-lag basis selector + gated commit (`poly_qsafe` + `rmt_qgate`):
/// writes safe refreshed basis to `q_use` and conditionally commits to `q_old`.
#[must_use]
pub fn poly_qpair() -> KernelSpec {
    let (m, k) = (Dim::Sym("m"), Dim::Sym("k"));
    let one = Dim::Lit(1);
    let qo = Expr::mat(0);
    let qn = Expr::mat(1);
    let q_ok = Expr::sub(Expr::load(2, Expr::Row), c(1.0e-12));
    let gs = Expr::load(3, Expr::ConstU32(0));
    let safe = Expr::sel(
        q_ok,
        Expr::sel(fin_mask(qn.clone()), qn, qo.clone()),
        qo.clone(),
    );
    let next = Expr::sel(gs, safe.clone(), qo);
    KernelSpec {
        name: "poly_qpair",
        dims: vec!["m", "k"],
        bufs: vec![
            buf("q_old", DType::F32, Shape::Mat(m, k), Access::ReadWrite),
            buf("q_new", DType::F32, Shape::Mat(m, k), Access::Read),
            buf("q_ssq", DType::F32, Shape::Vec(m), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            buf("q_use", DType::F32, Shape::Mat(m, k), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: k,
            stores: vec![(4, safe), (0, next)],
        },
    }
}

/// Row-wise Nesterov moment norm `rsq[r] = sum_c u0[r, c]^2` with
/// `u0 = mu * m_next + grad` and `m_next` recomputed inline exactly as
/// `gated_mom` from `(grad, mom, gscale)`: zero `[m, n]` `u0` scratch
/// (`-537 MB` peak VRAM on `262K x 512` embeddings).
#[must_use]
pub fn poly_rmsq() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let mu = Expr::Param(0);
    let g = Expr::mat(0);
    let m_old = Expr::mat(1);
    let gs = Expr::load(2, Expr::ConstU32(0));
    let m_cand = Expr::fma(mu.clone(), m_old.clone(), g.clone());
    let m_next = Expr::sel(
        gs,
        Expr::sel(fin_mask(m_cand.clone()), m_cand, m_old.clone()),
        m_old,
    );
    let u0 = Expr::fma(mu, m_next, g);
    KernelSpec {
        name: "poly_rmsq",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("mom", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
            buf("rsq", DType::F32, Shape::Vec(m), Access::Write),
        ],
        scalars: vec![sp("mu")],
        schedule: TileSchedule {
            threads: 256,
            vec_width: 4,
            ..TileSchedule::default()
        },
        pattern: Pattern::RowReduce {
            rows: m,
            cols: n,
            op: ReduceOp::Sum,
            map_in: Expr::mul(u0.clone(), u0),
            out_buf: 3,
            post: vec![],
        },
    }
}

/// Exact `b = 1` row-wise Relativistic Polar step (`PolyPolar.polypolar_row`):
/// `w'[r, c] = w[r, c] * (1 - lr * decay) - lr * gain * u0[r, c] / sqrt(rsq[r]
/// + max(tot * inv_m, 1e-12))` using unified `CTRL_LR` and zero second-moment
/// state (`-537 MB` `emb_var`), updating both `w` and `mom` in one vectorized
/// pass with `u0` recomputed inline (`0 B` `u0` scratch).
#[must_use]
pub fn poly_rstep() -> KernelSpec {
    let (m, n) = (Dim::Sym("m"), Dim::Sym("n"));
    let one = Dim::Lit(1);
    let clen = Dim::Lit(CTRL_LEN as u32);
    let mu = Expr::Param(3);
    let g = Expr::mat(2);
    let m_old = Expr::mat(1);
    let gs = Expr::load(6, Expr::ConstU32(0));
    let m_cand = Expr::fma(mu.clone(), m_old.clone(), g.clone());
    let m_next = Expr::sel(
        gs.clone(),
        Expr::sel(fin_mask(m_cand.clone()), m_cand, m_old.clone()),
        m_old,
    );
    let u0 = Expr::fma(mu, m_next.clone(), g);
    let lr = Expr::mul(Expr::load(5, Expr::ConstU32(CTRL_ELR as u32)), gs);
    let s2 = Expr::max(
        Expr::mul(Expr::load(4, Expr::ConstU32(0)), Expr::Param(2)),
        c(1.0e-12),
    );
    let denom = Expr::add(Expr::load(3, Expr::Row), s2);
    let inv = Expr::un(UnOp::Rsqrt, Expr::max(denom, c(1.0e-12)));
    let step = Expr::mul(Expr::mul(Expr::var(0), Expr::Param(1)), Expr::mul(u0, inv));
    let w_cand = Expr::sub(
        Expr::mul(
            Expr::mat(0),
            Expr::sub(c(1.0), Expr::mul(Expr::var(0), Expr::Param(0))),
        ),
        step,
    );
    let w_out = Expr::let_in(
        0,
        lr,
        Expr::sel(
            Expr::var(0),
            Expr::sel(fin_mask(w_cand.clone()), w_cand, Expr::mat(0)),
            Expr::mat(0),
        ),
    );
    KernelSpec {
        name: "poly_rstep",
        dims: vec!["m", "n"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("mom", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("grad", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("rsq", DType::F32, Shape::Vec(m), Access::Read),
            buf("tot", DType::F32, Shape::Vec(one), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("decay"), sp("gain"), sp("inv_m"), sp("mu")],
        schedule: TileSchedule::wide_map(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_out), (1, m_next)],
        },
    }
}

/// Exact diagonal `PolyPolar` step for 1D gain/bias vectors
/// (`PolyPolar.diag_polar`):
/// `w'[i] = w[i] * (1 - lr * decay) - lr * u[i] / sqrt(u[i]^2 + max(ssq *
/// inv_d, 1e-12))` using unified `CTRL_LR` and zero second-moment state,
/// bounding every coordinate strictly by `< lr` (`RMS -> RMS` `l_inf`
/// operator norm of `diag(gamma)`).
#[must_use]
pub fn poly_vstep() -> KernelSpec {
    let d = Dim::Sym("d");
    let one = Dim::Lit(1);
    let clen = Dim::Lit(CTRL_LEN as u32);
    let lr = Expr::mul(
        Expr::load(3, Expr::ConstU32(CTRL_NLR as u32)),
        Expr::load(4, Expr::ConstU32(0)),
    );
    let u = Expr::mat(1);
    let ssq = Expr::load(2, Expr::ConstU32(0));
    let s2 = Expr::max(Expr::mul(ssq.clone(), Expr::Param(1)), c(1.0e-12));
    let denom = Expr::add(Expr::mul(u.clone(), u.clone()), s2);
    let inv = Expr::sel(
        Expr::sub(ssq, c(1.0e-12)),
        Expr::un(UnOp::Rsqrt, Expr::max(denom, c(1.0e-12))),
        c(0.0),
    );
    let step = Expr::mul(Expr::var(0), Expr::mul(u, inv));
    let w_cand = Expr::sub(
        Expr::mul(
            Expr::mat(0),
            Expr::sub(c(1.0), Expr::mul(Expr::var(0), Expr::Param(0))),
        ),
        step,
    );
    let w_out = Expr::let_in(
        0,
        lr,
        Expr::sel(
            Expr::var(0),
            Expr::sel(fin_mask(w_cand.clone()), w_cand, Expr::mat(0)),
            Expr::mat(0),
        ),
    );
    KernelSpec {
        name: "poly_vstep",
        dims: vec!["d"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(d, one), Access::ReadWrite),
            buf("u0", DType::F32, Shape::Mat(d, one), Access::Read),
            buf("ssq", DType::F32, Shape::Vec(one), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("decay"), sp("inv_d")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: d,
            cols: one,
            stores: vec![(0, w_out)],
        },
    }
}

/// Trace of small `k x k` matrix `g_c` (`tr(G_c) = ||C||_F^2`,
/// `PolyPolar.polypolar_tall`).
#[must_use]
pub fn tall_tr() -> KernelSpec {
    let k = Dim::Sym("k");
    let one = Dim::Lit(1);
    let idx = Expr::fma(Expr::Col, Expr::dim(k), Expr::Col);
    KernelSpec {
        name: "tall_tr",
        dims: vec!["k"],
        bufs: vec![
            buf("g_c", DType::F32, Shape::Mat(k, k), Access::Read),
            buf("out", DType::F32, Shape::Vec(one), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: one,
            cols: k,
            op: ReduceOp::Sum,
            map_in: Expr::load(0, idx),
            out_buf: 1,
            post: vec![],
        },
    }
}

/// Exact diagonal `b x b` block Grams `G_raw[j, r, c] = sum_i N[i, jb+r] *
/// N[i, jb+c]` in `O(m n b)` FLOPs with zero `m x n` transpose.
#[must_use]
pub fn tall_gram() -> KernelSpec {
    let (pbb, m, n) = (Dim::Sym("pbb"), Dim::Sym("m"), Dim::Sym("n"));
    let idx_a = Expr::fma(Expr::Col, Expr::dim(n), Expr::load(1, Expr::Row));
    let idx_b = Expr::fma(Expr::Col, Expr::dim(n), Expr::load(2, Expr::Row));
    KernelSpec {
        name: "tall_gram",
        dims: vec!["pbb", "m", "n"],
        bufs: vec![
            buf("n_mat", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("col_a", DType::U32, Shape::Vec(pbb), Access::Read),
            buf("col_b", DType::U32, Shape::Vec(pbb), Access::Read),
            buf("g_raw", DType::F32, Shape::Vec(pbb), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: pbb,
            cols: m,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::load(0, idx_a), Expr::load(0, idx_b)),
            out_buf: 3,
            post: vec![],
        },
    }
}

/// Exact bulk block Gram assembly `G_j = G_raw[j] - Q_j Z_j - Z_j^T Q_j^T +
/// Q_j G_c Q_j^T + sblk2 * I_b` (`PolyPolar.polypolar_tall`).
#[must_use]
pub fn tall_gfix() -> KernelSpec {
    let (p, bb) = (Dim::Sym("p"), Dim::Sym("bb"));
    let one = Dim::Lit(1);
    let base = Expr::add(
        Expr::sub(Expr::sub(Expr::mat(0), Expr::mat(1)), Expr::mat(2)),
        Expr::mat(3),
    );
    let out = Expr::fma(
        Expr::load(4, Expr::Col),
        Expr::load(5, Expr::ConstU32(0)),
        base,
    );
    KernelSpec {
        name: "tall_gfix",
        dims: vec!["p", "bb"],
        bufs: vec![
            buf("g_raw", DType::F32, Shape::Mat(p, bb), Access::Read),
            buf("qz", DType::F32, Shape::Mat(p, bb), Access::Read),
            buf("zq", DType::F32, Shape::Mat(p, bb), Access::Read),
            buf("qgq", DType::F32, Shape::Mat(p, bb), Access::Read),
            buf("eye_b", DType::F32, Shape::Vec(bb), Access::Read),
            buf("sblk2", DType::F32, Shape::Vec(one), Access::Read),
            buf("dst", DType::F32, Shape::Mat(p, bb), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: p,
            cols: bb,
            stores: vec![(6, out)],
        },
    }
}

/// Fused zero-transpose right-sided tall `PolyPolar` output + weight update
/// (`PolyPolar.polypolar_tall`): `U = N B_half + C H_1 - (N (B_half Q)) Q^T`
/// directly into `w [m, n]` in `O(m n (b + 2k))` FLOPs with `0 B` `[m, n]`
/// output scratch.
#[must_use]
pub fn tall_step(blk: u32, rank: u32) -> KernelSpec {
    let (m, n, pbb, k) = (Dim::Sym("m"), Dim::Sym("n"), Dim::Sym("pbb"), Dim::Sym("k"));
    let one = Dim::Lit(1);
    let clen = Dim::Lit(CTRL_LEN as u32);
    let mut acc = c(0.0);
    for r in 0..blk {
        let n_idx = Expr::fma(
            Expr::Row,
            Expr::dim(n),
            Expr::add(Expr::load(7, Expr::Col), Expr::ConstU32(r)),
        );
        let b_idx = Expr::add(Expr::load(8, Expr::Col), Expr::ConstU32(r * blk));
        acc = Expr::fma(Expr::load(1, n_idx), Expr::load(2, b_idx), acc);
    }
    for l in 0..rank {
        let rk_idx = Expr::fma(Expr::Row, Expr::dim(k), Expr::ConstU32(l));
        let ck_idx = Expr::fma(Expr::Col, Expr::dim(k), Expr::ConstU32(l));
        acc = Expr::fma(
            Expr::load(3, rk_idx.clone()),
            Expr::load(4, ck_idx.clone()),
            acc,
        );
        acc = Expr::fma(
            Expr::un(UnOp::Neg, Expr::load(5, rk_idx)),
            Expr::load(6, ck_idx),
            acc,
        );
    }
    let lr = Expr::mul(
        Expr::load(9, Expr::ConstU32(CTRL_LR as u32)),
        Expr::load(10, Expr::ConstU32(0)),
    );
    let w_cand = Expr::sub(
        Expr::mul(
            Expr::mat(0),
            Expr::sub(c(1.0), Expr::mul(Expr::var(0), Expr::Param(0))),
        ),
        Expr::mul(Expr::mul(Expr::var(0), Expr::Param(1)), Expr::var(1)),
    );
    let w_out = Expr::let_in(
        0,
        lr,
        Expr::let_in(
            1,
            acc,
            Expr::sel(
                Expr::var(0),
                Expr::sel(fin_mask(w_cand.clone()), w_cand, Expr::mat(0)),
                Expr::mat(0),
            ),
        ),
    );
    KernelSpec {
        name: "tall_step",
        dims: vec!["m", "n", "pbb", "k"],
        bufs: vec![
            buf("w", DType::F32, Shape::Mat(m, n), Access::ReadWrite),
            buf("n_mat", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("b_half", DType::F32, Shape::Vec(pbb), Access::Read),
            buf("c_mat", DType::F32, Shape::Mat(m, k), Access::Read),
            buf("h1_t", DType::F32, Shape::Mat(n, k), Access::Read),
            buf("w_bq", DType::F32, Shape::Mat(m, k), Access::Read),
            buf("q_use", DType::F32, Shape::Mat(n, k), Access::Read),
            buf("blk_off", DType::U32, Shape::Vec(n), Access::Read),
            buf("b_col", DType::U32, Shape::Vec(n), Access::Read),
            buf("ctrl", DType::F32, Shape::Vec(clen), Access::Read),
            buf("gscale", DType::F32, Shape::Vec(one), Access::Read),
        ],
        scalars: vec![sp("decay"), sp("gain")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: m,
            cols: n,
            stores: vec![(0, w_out)],
        },
    }
}
