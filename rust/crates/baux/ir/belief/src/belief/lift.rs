//! Gauss--Hermite belief lifts for `Pattern::Map` (`lift_map`) and
//! `Pattern::CsrAccum` (`lift_csr`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, buf, sp};

use super::quad::{OUT_FLOOR, Order, c, gh_moments, sq_expr, stein_pull};

/// Forward and centered backward Gaussian belief kernels lifted from a
/// `Pattern::Map` kernel.
#[derive(Clone, Debug)]
pub struct MapBelief {
    /// Reads original inputs plus `var_in` (last read buffer); writes
    /// `(mu_out, var_out)` where `mu_out` reuses the original output slot and
    /// `var_out` is appended as the final write buffer.
    pub fwd: KernelSpec,
    /// Reads original inputs plus `(var_in, mu_out, r_out, rho_out)`; writes
    /// `(r_in, rho_in)` in centered coordinates (`r = tau - rho * mu`).
    pub bwd: KernelSpec,
}

/// Forward and centered backward Gaussian belief kernels lifted from a
/// `Pattern::CsrAccum` kernel (`dst[r, tok] += scale * sum_{p in slot}
/// src[rows[p], r]`).
#[derive(Clone, Debug)]
pub struct CsrBelief {
    /// Zero-atomic CSR mean accumulation (`mu_dst += scale * sum mu_src`).
    pub fwd_mean: KernelSpec,
    /// Zero-atomic CSR variance accumulation (`var_dst += scale_sq * sum
    /// var_src`, scalar `scale_sq = scale^2`).
    pub fwd_var: KernelSpec,
    /// Zero-atomic backward gather map pulling damped `(r_dst, rho_dst)` into
    /// `(r_src, rho_src)` via `row_tok[row]`.
    pub bwd: KernelSpec,
}

struct MapInfo<'a> {
    rows: Dim,
    cols: Dim,
    in_buf: usize,
    out_buf: usize,
    body: &'a Expr,
}

struct CsrInfo {
    slots: Dim,
    width: Dim,
    vocab: Dim,
    tokens: Dim,
    dst_buf: usize,
    uniq_buf: usize,
    src_buf: usize,
    off_buf: usize,
    cnt_buf: usize,
    rows_buf: usize,
    scale_param: usize,
}

fn parse_map(spec: &KernelSpec, in_buf: usize) -> Result<MapInfo<'_>, String> {
    spec.validate()?;
    let (rows, cols, out_buf, body) = match &spec.pattern {
        Pattern::Map { rows, cols, stores } if stores.len() == 1 => {
            (*rows, *cols, stores[0].0, &stores[0].1)
        }
        Pattern::Map { stores, .. } => {
            return Err(format!(
                "belief::lift_map({}): expected 1 store, found {}",
                spec.name,
                stores.len()
            ));
        }
        _ => {
            return Err(format!(
                "belief::lift_map({}): expected Pattern::Map",
                spec.name
            ));
        }
    };
    if in_buf >= spec.bufs.len() || spec.bufs[in_buf].access != Access::Read {
        return Err(format!(
            "belief::lift_map({}): in_buf {in_buf} must be a Read buffer",
            spec.name
        ));
    }
    Ok(MapInfo {
        rows,
        cols,
        in_buf,
        out_buf,
        body,
    })
}

fn map_fwd(
    spec: &KernelSpec,
    info: &MapInfo<'_>,
    order: Order,
    name: &'static str,
) -> Result<KernelSpec, String> {
    let in_shape = spec.bufs[info.in_buf].shape;
    let out_shape = spec.bufs[info.out_buf].shape;
    // Forward belief kernel: original bufs + [var_in (R), var_out (W)].
    let mut bufs = spec.bufs.clone();
    let f_var_in = bufs.len();
    bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
    let f_var_out = bufs.len();
    bufs.push(buf("var_out", DType::F32, out_shape, Access::Write));
    let mom = gh_moments(info.body, info.in_buf, f_var_in, order)?;
    let var_out = Expr::max(mom.var_elem, c(OUT_FLOOR));
    let fwd = KernelSpec {
        name,
        dims: spec.dims.clone(),
        bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::Map {
            rows: info.rows,
            cols: info.cols,
            stores: vec![(info.out_buf, mom.m1), (f_var_out, var_out)],
        },
    };
    fwd.validate()?;
    Ok(fwd)
}

fn map_bwd(
    spec: &KernelSpec,
    info: &MapInfo<'_>,
    order: Order,
    name: &'static str,
) -> Result<KernelSpec, String> {
    let in_shape = spec.bufs[info.in_buf].shape;
    let out_shape = spec.bufs[info.out_buf].shape;
    // Backward belief kernel: keep input bufs + (out_buf slot preserved as Read
    // for ABI stability, unread because Parseval modes are self-contained) +
    // [var_in (R), r_out (R), rho_out (R), r_in (W), rho_in (W)].
    let mut bufs = spec.bufs.clone();
    bufs[info.out_buf].access = Access::Read;
    let b_var_in = bufs.len();
    bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
    let b_r_out = bufs.len();
    bufs.push(buf("r_out", DType::F32, out_shape, Access::Read));
    let b_rho_out = bufs.len();
    bufs.push(buf("rho_out", DType::F32, out_shape, Access::Read));
    let b_r_in = bufs.len();
    bufs.push(buf("r_in", DType::F32, in_shape, Access::Write));
    let b_rho_in = bufs.len();
    bufs.push(buf("rho_in", DType::F32, in_shape, Access::Write));

    let mom = gh_moments(info.body, info.in_buf, b_var_in, order)?;
    let r_out_e = Expr::mat(b_r_out);
    let rho_out_e = Expr::max(Expr::mat(b_rho_out), c(0.0));
    let (r_in_e, rho_in_e) = stein_pull(mom.alpha, mom.v_res, r_out_e, rho_out_e);
    let bwd = KernelSpec {
        name,
        dims: spec.dims.clone(),
        bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::Map {
            rows: info.rows,
            cols: info.cols,
            stores: vec![(b_r_in, r_in_e), (b_rho_in, rho_in_e)],
        },
    };
    bwd.validate()?;
    Ok(bwd)
}

/// Lifts any single-output `Pattern::Map` kernel into fused forward `(mu_out,
/// var_out)` and centered backward `(r_in, rho_in)` Gauss--Hermite belief
/// kernels with respect to read buffer `in_buf`.
///
/// Works unchanged on smooth (`SiLU`, `GeLU`, `Tanh`), kinked (`ReLU`, `Abs`),
/// and discontinuous (`Sign`, quantized `round`) pointwise expressions, plus
/// multi-input fused maps (e.g. `SwiGLU(g, u) = SiLU(g) * u`) by lifting each
/// input buffer independently.
pub fn lift_map(
    spec: &KernelSpec,
    in_buf: usize,
    order: Order,
    fwd_name: &'static str,
    bwd_name: &'static str,
) -> Result<MapBelief, String> {
    let info = parse_map(spec, in_buf)?;
    let fwd = map_fwd(spec, &info, order, fwd_name)?;
    let bwd = map_bwd(spec, &info, order, bwd_name)?;
    Ok(MapBelief { fwd, bwd })
}

fn parse_csr(spec: &KernelSpec) -> Result<CsrInfo, String> {
    spec.validate()?;
    let Pattern::CsrAccum {
        slots,
        width,
        vocab,
        dst_buf,
        uniq_buf,
        src_buf,
        off_buf,
        cnt_buf,
        rows_buf,
        scale_param,
    } = spec.pattern
    else {
        return Err(format!(
            "belief::lift_csr({}): expected Pattern::CsrAccum",
            spec.name
        ));
    };
    let Shape::Mat(tokens, _) = spec.bufs[src_buf].shape else {
        return Err(format!(
            "belief::lift_csr({}): src_buf {src_buf} must have Mat(tokens, width) shape",
            spec.name
        ));
    };
    Ok(CsrInfo {
        slots,
        width,
        vocab,
        tokens,
        dst_buf,
        uniq_buf,
        src_buf,
        off_buf,
        cnt_buf,
        rows_buf,
        scale_param,
    })
}

fn csr_var(spec: &KernelSpec, info: &CsrInfo, name: &'static str) -> Result<KernelSpec, String> {
    let mut bufs = spec.bufs.clone();
    bufs[info.dst_buf] = buf(
        "var_dst",
        DType::F32,
        spec.bufs[info.dst_buf].shape,
        Access::ReadWrite,
    );
    bufs[info.src_buf] = buf(
        "var_src",
        DType::F32,
        spec.bufs[info.src_buf].shape,
        Access::Read,
    );
    let mut scalars = spec.scalars.clone();
    scalars[info.scale_param] = sp("scale_sq");
    let fwd_var = KernelSpec {
        name,
        dims: spec.dims.clone(),
        bufs,
        scalars,
        schedule: spec.schedule,
        pattern: Pattern::CsrAccum {
            slots: info.slots,
            width: info.width,
            vocab: info.vocab,
            dst_buf: info.dst_buf,
            uniq_buf: info.uniq_buf,
            src_buf: info.src_buf,
            off_buf: info.off_buf,
            cnt_buf: info.cnt_buf,
            rows_buf: info.rows_buf,
            scale_param: info.scale_param,
        },
    };
    fwd_var.validate()?;
    Ok(fwd_var)
}

fn csr_bwd(spec: &KernelSpec, info: &CsrInfo, name: &'static str) -> Result<KernelSpec, String> {
    // Backward gather map over [tokens, width]:
    //   idx = Col * vocab + row_tok[Row]
    //   denom = 1 + max(rho_dst[idx], 0) * max(v_dst[idx], 0)
    //   r_src[Row, Col] = scale * r_dst[idx] / denom
    //   rho_src[Row, Col] = scale^2 * max(rho_dst[idx], 0) / denom
    // Full source dims list: Var indices in the copied pattern stay valid
    // (a filtered subset would renumber them).
    let bwd_dims: Vec<&'static str> = spec.dims.clone();
    let idx_e = Expr::fma(Expr::Col, Expr::dim(info.vocab), Expr::load(0, Expr::Row));
    let r_d = Expr::load(1, idx_e.clone());
    let rho_d = Expr::max(Expr::load(2, idx_e.clone()), c(0.0));
    let v_d = Expr::max(Expr::load(3, idx_e), c(0.0));
    let inv_d = Expr::div(c(1.0), Expr::fma(rho_d.clone(), v_d, c(1.0)));
    let sc = Expr::param(0);
    let r_src_e = Expr::mul(Expr::mul(sc.clone(), r_d), inv_d.clone());
    let rho_src_e = Expr::mul(Expr::mul(sq_expr(sc), rho_d), inv_d);
    let mat_wv = Shape::Mat(info.width, info.vocab);
    let mat_tw = Shape::Mat(info.tokens, info.width);
    let bwd = KernelSpec {
        name,
        dims: bwd_dims,
        bufs: vec![
            buf("row_tok", DType::U32, Shape::Vec(info.tokens), Access::Read),
            buf("r_dst", DType::F32, mat_wv, Access::Read),
            buf("rho_dst", DType::F32, mat_wv, Access::Read),
            buf("v_dst", DType::F32, mat_wv, Access::Read),
            buf("r_src", DType::F32, mat_tw, Access::Write),
            buf("rho_src", DType::F32, mat_tw, Access::Write),
        ],
        scalars: vec![sp("scale")],
        schedule: spec.schedule,
        pattern: Pattern::Map {
            rows: info.tokens,
            cols: info.width,
            stores: vec![(4, r_src_e), (5, rho_src_e)],
        },
    };
    bwd.validate()?;
    Ok(bwd)
}

/// Lifts any `Pattern::CsrAccum` kernel into zero-atomic forward mean/variance
/// CSR accumulations and a zero-atomic backward indexed-gather belief map.
pub fn lift_csr(spec: &KernelSpec, names: [&'static str; 3]) -> Result<CsrBelief, String> {
    let info = parse_csr(spec)?;
    let [nm_mean, nm_var, nm_bwd] = names;
    let mut fwd_mean = spec.clone();
    fwd_mean.name = nm_mean;
    fwd_mean.validate()?;
    let fwd_var = csr_var(spec, &info, nm_var)?;
    let bwd = csr_bwd(spec, &info, nm_bwd)?;
    Ok(CsrBelief {
        fwd_mean,
        fwd_var,
        bwd,
    })
}
