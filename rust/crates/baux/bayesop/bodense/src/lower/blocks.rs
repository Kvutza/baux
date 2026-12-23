//! Single-source differentiable pretraining blocks expressed once in
//! [`::synth::synth::Graph`] and lowered into fused [`KernelSpec`]s with
//! exact analytical VJPs via [`Graph::vjp`], [`Graph::fuse_map`], and
//! [`Graph::fuse_red`].
//!
//! Uses `sigmoid(x) = 0.5 * (1 + tanh(0.5 * x))` so both forward evaluation
//! and auto-derived reverse-mode pullbacks stay finite and NaN-free across
//! extreme float magnitudes (unlike `1 / (1 + exp(-x))`, whose naive VJP
//! produces `0 * inf = NaN` for `x < -88`).

use ::synth::synth::{Axis, BackpropPolicy, Graph, SymSpec, Tensor};
use ::uop::uop::{BinOp, DType, Dim, KernelSpec, ReduceOp, TileSchedule, UnOp};
use alloc::string::String;
use alloc::vec;

/// Overflow-free `sigmoid(x) = 0.5 * (1 + tanh(0.5 * x))`.
pub fn sig_graph(g: &mut Graph, x: Tensor) -> Result<Tensor, String> {
    let half = g.scalar(0.5)?;
    let one = g.scalar(1.0)?;
    let hx = g.binary(BinOp::Mul, x, half)?;
    let th = g.unary(UnOp::Tanh, hx)?;
    let s1 = g.binary(BinOp::Add, one, th)?;
    g.binary(BinOp::Mul, half, s1)
}

fn swiglu_graph(
    in_dt: DType,
    dy_dt: DType,
    out_dt: DType,
) -> Result<(Graph, Tensor, Tensor, Tensor, Tensor), String> {
    let mut g = Graph::default();
    let gu = g.input_dt(2, 6, in_dt)?;
    let da = g.input_dt(2, 3, dy_dt)?;
    let gate = g.slice(gu, 0, 3)?;
    let up = g.slice(gu, 3, 3)?;
    let sig = sig_graph(&mut g, gate)?;
    let silu = g.binary(BinOp::Mul, gate, sig)?;
    let act_f = g.binary(BinOp::Mul, silu, up)?;
    let act = g.cast(act_f, out_dt)?;
    Ok((g, gu, da, act_f, act))
}

/// Fused SwiGLU forward kernel (`act = silu(gu[:, :ff]) * gu[:, ff:]`) derived
/// from [`swiglu_graph`].
#[must_use]
pub fn swfwd_spec(in_dt: DType, out_dt: DType, name: &'static str) -> KernelSpec {
    let (g, gu, _da, _act_f, act) = swiglu_graph(in_dt, DType::F32, out_dt).expect("swiglu graph");
    g.fuse_map(
        &[gu],
        &[act],
        SymSpec {
            name,
            dims: vec!["t", "ff", "gu"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("ff"),
            col_dims: vec![(3, Dim::Sym("ff")), (6, Dim::Sym("gu"))],
            sched: TileSchedule::default(),
        },
    )
    .expect("swiglu fwd spec")
}

/// Exact analytical SwiGLU backward kernel derived automatically via
/// [`Graph::vjp`] from [`swiglu_graph`].
#[must_use]
pub fn swbwd_spec(in_dt: DType, dy_dt: DType, out_dt: DType, name: &'static str) -> KernelSpec {
    let (mut g, gu, da, act_f, _act) = swiglu_graph(in_dt, dy_dt, out_dt).expect("swiglu graph");
    let dgu_f = g.vjp(act_f, da, &[gu]).expect("swiglu vjp")[0];
    let dgu = g.cast(dgu_f, out_dt).expect("swiglu cast");
    g.fuse_map(
        &[gu, da],
        &[dgu],
        SymSpec {
            name,
            dims: vec!["t", "ff", "gu"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("gu"),
            col_dims: vec![(3, Dim::Sym("ff")), (6, Dim::Sym("gu"))],
            sched: TileSchedule::default(),
        },
    )
    .expect("swiglu bwd spec")
}

fn rms_graph(out_dt: DType) -> Result<(Graph, Tensor, Tensor, Tensor, Tensor), String> {
    let mut g = Graph::default();
    let x = g.input(2, 4)?;
    let w = g.input(1, 4)?;
    let inv_n = g.param(0)?;
    let eps = g.param(1)?;
    let sq = g.binary(BinOp::Mul, x, x)?;
    let ss = g.reduce(ReduceOp::Sum, Axis::Cols, sq)?;
    let ms = g.binary(BinOp::Mul, ss, inv_n)?;
    let var = g.binary(BinOp::Add, ms, eps)?;
    let ir = g.unary(UnOp::Rsqrt, var)?;
    let xn = g.binary(BinOp::Mul, x, ir)?;
    let y_f = g.binary(BinOp::Mul, xn, w)?;
    let y = g.cast(y_f, out_dt)?;
    Ok((g, x, w, ss, y))
}

/// Fused RMSNorm forward kernel (`ss = sum(x^2)`, `y = x * rsqrt(ss*inv_n+eps)
/// * w`) derived from [`rms_graph`].
#[must_use]
pub fn rms_spec(out_dt: DType, name: &'static str) -> KernelSpec {
    let (g, x, w, ss, y) = rms_graph(out_dt).expect("rms graph");
    g.fuse_red(
        &[x, w],
        ss,
        &[y],
        &[],
        SymSpec {
            name,
            dims: vec!["m", "n"],
            scalars: vec!["inv_n", "eps"],
            rows: Dim::Sym("m"),
            cols: Dim::Sym("n"),
            col_dims: vec![],
            sched: TileSchedule::default(),
        },
    )
    .expect("rms fwd spec")
}

/// Exact analytical RMSNorm tangent backward kernel derived automatically via
/// [`Graph::vjp`] from [`rms_graph`], matching the single-launch `RowReduce`
/// layout of `ops::rms_tangent`.
#[must_use]
pub fn rmstan_spec(name: &'static str) -> KernelSpec {
    let (mut g, x, w, ss, y) = rms_graph(DType::F32).expect("rms graph");
    let dy = g.input(2, 4).expect("dy");
    let ss_in = g.input(2, 1).expect("ss_in");
    let dx = g.vjp(y, dy, &[x]).expect("rms vjp")[0];
    let dot = g.find_fold(dx, &[ss]).expect("rms fold");
    g.fuse_red(
        &[x, w, dy, ss_in],
        dot,
        &[dx],
        &[(ss, ss_in)],
        SymSpec {
            name,
            dims: vec!["m", "n"],
            scalars: vec!["inv_n", "eps"],
            rows: Dim::Sym("m"),
            cols: Dim::Sym("n"),
            col_dims: vec![],
            sched: TileSchedule::default(),
        },
    )
    .expect("rms bwd spec")
}

fn route_graph() -> Result<(Graph, Tensor, Tensor, Tensor, Tensor), String> {
    let mut g = Graph::default();
    let vals = g.input(2, 4)?;
    let sig = sig_graph(&mut g, vals)?;
    let sum = g.reduce(ReduceOp::Sum, Axis::Cols, sig)?;
    let eps = g.scalar(1.0e-20)?;
    let den = g.binary(BinOp::Max, sum, eps)?;
    let wts = g.binary(BinOp::Div, sig, den)?;
    Ok((g, vals, sum, sig, wts))
}

/// Single-launch fused MoE router normalization (`sum`, `wts`) derived
/// from [`route_graph`]. Eliminates the separate `route_sig` dispatch and
/// drops the unused `rt_sig` output buffer.
#[must_use]
pub fn route_fwd() -> KernelSpec {
    let (g, vals, sum, _sig, wts) = route_graph().expect("route graph");
    g.fuse_red(
        &[vals],
        sum,
        &[wts],
        &[],
        SymSpec {
            name: "route_norm",
            dims: vec!["t", "k"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("k"),
            col_dims: vec![],
            sched: TileSchedule::default(),
        },
    )
    .expect("route fwd spec")
}

/// Single-launch fused MoE router backward (`route_dtop`) derived
/// automatically via [`Graph::vjp`] from [`route_graph`]. Eliminates the
/// separate `route_wdot` dispatch and its intermediate buffer.
#[must_use]
pub fn route_bwd() -> KernelSpec {
    let (mut g, vals, sum, _sig, wts) = route_graph().expect("route graph");
    let dw = g.input(2, 4).expect("dw");
    let sum_in = g.input(2, 1).expect("sum_in");
    let dv = g.vjp(wts, dw, &[vals]).expect("route vjp")[0];
    let dot = g.find_fold(dv, &[sum]).expect("route fold");
    g.fuse_red(
        &[vals, dw, sum_in],
        dot,
        &[dv],
        &[(sum, sum_in)],
        SymSpec {
            name: "route_dtop",
            dims: vec!["t", "k"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("k"),
            col_dims: vec![],
            sched: TileSchedule::default(),
        },
    )
    .expect("route bwd spec")
}

/// Fused `[t, 4*d] -> [t, d]` stream mean forward derived from `Graph`.
#[must_use]
pub fn smean_spec(dt: DType, name: &'static str) -> KernelSpec {
    let (mut g, st, mean) = mean_graph(dt).expect("mean graph");
    let _ = &mut g;
    g.fuse_map(
        &[st],
        &[mean],
        SymSpec {
            name,
            dims: vec!["t", "d", "d4"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("d"),
            col_dims: vec![(3, Dim::Sym("d")), (12, Dim::Sym("d4"))],
            sched: TileSchedule::default(),
        },
    )
    .expect("smean spec")
}

/// Exact analytical `[t, d] -> [t, 4*d]` stream-mean pullback derived via
/// [`Graph::vjp`] from [`mean_graph`].
#[must_use]
pub fn mpull_spec(dt: DType, name: &'static str) -> KernelSpec {
    let (mut g, st, mean) = mean_graph(dt).expect("mean graph");
    let dm = g.input(2, 3).expect("dm");
    let dst_f = g
        .vjp_with(mean, dm, &[st], &BackpropPolicy)
        .expect("mean vjp")[0];
    let dst = g.cast(dst_f, dt).expect("mean cast");
    g.fuse_map(
        &[dm],
        &[dst],
        SymSpec {
            name,
            dims: vec!["t", "d", "d4"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("d4"),
            col_dims: vec![(3, Dim::Sym("d")), (12, Dim::Sym("d4"))],
            sched: TileSchedule::default(),
        },
    )
    .expect("mpull spec")
}

fn mean_graph(dt: DType) -> Result<(Graph, Tensor, Tensor), String> {
    let mut g = Graph::default();
    let st = g.input_dt(2, 12, dt)?;
    let s0 = g.slice(st, 0, 3)?;
    let s1 = g.slice(st, 3, 3)?;
    let s2 = g.slice(st, 6, 3)?;
    let s3 = g.slice(st, 9, 3)?;
    let a01 = g.binary(BinOp::Add, s0, s1)?;
    let a23 = g.binary(BinOp::Add, s2, s3)?;
    let sum = g.binary(BinOp::Add, a01, a23)?;
    let q = g.scalar(0.25)?;
    let mean = g.binary(BinOp::Mul, sum, q)?;
    Ok((g, st, mean))
}

/// Exact analytical `mHC-4` gate pullback (`(pre_dot, raw_pull)`) derived
/// via [`Graph::vjp_multi`] from one forward gate definition (`raw[t, 24] ->
/// (hpre, m0, hpost)`), with zero `c24_grp`/`c24_k4`/`c24_k16` lookup tables.
#[must_use]
pub fn site_pull() -> (KernelSpec, KernelSpec) {
    let mut g = Graph::default();
    let raw = g.input(2, 24).expect("raw");
    let r_pre = g.slice(raw, 0, 4).expect("r_pre");
    let r_mat = g.slice(raw, 4, 16).expect("r_mat");
    let r_post = g.slice(raw, 20, 4).expect("r_post");
    let s_pre = sig_graph(&mut g, r_pre).expect("s_pre");
    let sum_pre = g.reduce(ReduceOp::Sum, Axis::Cols, s_pre).expect("sum_pre");
    let eps = g.scalar(1.0e-20).expect("eps");
    let den = g.binary(BinOp::Max, sum_pre, eps).expect("den");
    let hpre = g.binary(BinOp::Div, s_pre, den).expect("hpre");
    let s_post = sig_graph(&mut g, r_post).expect("s_post");
    let two = g.scalar(2.0).expect("two");
    let hpost = g.binary(BinOp::Mul, two, s_post).expect("hpost");
    let dhpre = g.input(2, 4).expect("dhpre");
    let drmat = g.input(2, 16).expect("drmat");
    let dhpost = g.input(2, 4).expect("dhpost");
    let sum_in = g.input(2, 1).expect("sum_in");
    let pdot_in = g.input(2, 1).expect("pdot_in");
    let draw = g
        .vjp_multi(
            &[(hpre, dhpre), (r_mat, drmat), (hpost, dhpost)],
            &[raw],
            &BackpropPolicy,
        )
        .expect("site vjp")[0];
    let pdot = g.find_fold(draw, &[sum_pre]).expect("site fold");
    let dot_sp = g
        .fuse_red(
            &[raw, dhpre, sum_in],
            pdot,
            &[],
            &[(sum_pre, sum_in)],
            SymSpec {
                name: "pre_dot",
                dims: vec!["t"],
                scalars: vec![],
                rows: Dim::Sym("t"),
                cols: Dim::Lit(4),
                col_dims: vec![],
                sched: TileSchedule::default(),
            },
        )
        .expect("pre_dot spec");
    let raw_sp = g
        .fuse_mapsub(
            &[raw, dhpre, drmat, dhpost, sum_in, pdot_in],
            &[draw],
            &[(sum_pre, sum_in), (pdot, pdot_in)],
            SymSpec {
                name: "raw_pull",
                dims: vec!["t"],
                scalars: vec![],
                rows: Dim::Sym("t"),
                cols: Dim::Lit(24),
                col_dims: vec![],
                sched: TileSchedule::default(),
            },
        )
        .expect("raw_pull spec");
    (dot_sp, raw_sp)
}

/// Fused logit offset (`raw - log_q`) derived from `Graph`.
#[must_use]
pub fn offset_spec() -> KernelSpec {
    let mut g = Graph::default();
    let raw = g.input(2, 4).expect("raw");
    let log_q = g.input(1, 4).expect("log_q");
    let out = g.binary(BinOp::Sub, raw, log_q).expect("sub");
    g.fuse_map(
        &[raw, log_q],
        &[out],
        SymSpec {
            name: "logit_offset",
            dims: vec!["t", "s"],
            scalars: vec![],
            rows: Dim::Sym("t"),
            cols: Dim::Sym("s"),
            col_dims: vec![],
            sched: TileSchedule::default(),
        },
    )
    .expect("logit_offset spec")
}
