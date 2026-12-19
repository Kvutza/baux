//! Gauss--Hermite belief lift for `Pattern::RowReduce` (`lift_reduce`).

use alloc::format;
use alloc::string::String;
use alloc::vec;

use crate::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, UnOp, buf};

use super::quad::{Order, VAR_FLOOR, c, gh_moments, sq_expr, stein_pull};

/// Forward and centered backward Gaussian belief kernels lifted from a
/// `Pattern::RowReduce` kernel (`Sum`, `Max`, or `Min`).
#[derive(Clone, Debug)]
pub struct ReduceBelief {
    /// Reads original inputs plus `var_in`; writes reduced forward mean
    /// `mu_out: Vec(rows)` to the original output slot.
    pub fwd_mean: KernelSpec,
    /// Reads original inputs plus `var_in`; writes reduced forward variance
    /// (`Sum`: exact independent sum `sum_j v_j`; `Max`/`Min`: mean element
    /// variance `v_bar[i] = (1/cols) sum_j v_j` used as soft-argmax scale).
    pub fwd_var: KernelSpec,
    /// Present for `ReduceOp::Max | ReduceOp::Min`: computes the overflow-free
    /// Boltzmann partition sum `z_norm[i] = sum_j exp(sgn * (m1_ij - M[i]) /
    /// tau[i]) >= 1` for normalized finite-variance responsibility weights.
    pub norm_sum: Option<KernelSpec>,
    /// Centered backward `(r_in, rho_in)` map propagating `(r_out, rho_out)`
    /// across columns (`Sum`: uniform broadcast; `Max`/`Min`: normalized
    /// responsibility `p_ij` with exact tie symmetry) through the
    /// Gauss--Hermite Stein pre-map `map_in`.
    pub bwd: KernelSpec,
}

struct RedInfo<'a> {
    rows: Dim,
    cols: Dim,
    op: ReduceOp,
    map_in: &'a Expr,
    in_buf: usize,
    out_buf: usize,
}

fn parse_reduce(spec: &KernelSpec, in_buf: usize) -> Result<RedInfo<'_>, String> {
    spec.validate()?;
    let (rows, cols, op, map_in, out_buf) = match &spec.pattern {
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } if post.is_empty() => (*rows, *cols, *op, map_in, *out_buf),
        Pattern::RowReduce { .. } => {
            return Err(format!(
                "belief::lift_reduce({}): post-reduction stores are not yet supported",
                spec.name
            ));
        }
        _ => {
            return Err(format!(
                "belief::lift_reduce({}): expected Pattern::RowReduce",
                spec.name
            ));
        }
    };
    if in_buf >= spec.bufs.len() || spec.bufs[in_buf].access != Access::Read {
        return Err(format!(
            "belief::lift_reduce({}): in_buf {in_buf} must be a Read buffer",
            spec.name
        ));
    }
    if !matches!(spec.bufs[out_buf].shape, Shape::Vec(_)) {
        return Err(format!(
            "belief::lift_reduce({}): out_buf {out_buf} must have Vec(rows) shape",
            spec.name
        ));
    }
    Ok(RedInfo {
        rows,
        cols,
        op,
        map_in,
        in_buf,
        out_buf,
    })
}

fn reduce_mean(
    spec: &KernelSpec,
    info: &RedInfo<'_>,
    order: Order,
    name: &'static str,
) -> Result<KernelSpec, String> {
    let mut bufs = spec.bufs.clone();
    let var_slot = bufs.len();
    bufs.push(buf(
        "var_in",
        DType::F32,
        spec.bufs[info.in_buf].shape,
        Access::Read,
    ));
    let mom = gh_moments(info.map_in, info.in_buf, var_slot, order)?;
    let fwd_mean = KernelSpec {
        name,
        dims: spec.dims.clone(),
        bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::RowReduce {
            rows: info.rows,
            cols: info.cols,
            op: info.op,
            map_in: mom.m1,
            out_buf: info.out_buf,
            post: vec![],
        },
    };
    fwd_mean.validate()?;
    Ok(fwd_mean)
}

fn reduce_var(
    spec: &KernelSpec,
    info: &RedInfo<'_>,
    order: Order,
    name: &'static str,
) -> Result<KernelSpec, String> {
    let mut bufs = spec.bufs.clone();
    bufs[info.out_buf] = buf(
        "var_out",
        DType::F32,
        spec.bufs[info.out_buf].shape,
        Access::Write,
    );
    let var_slot = bufs.len();
    bufs.push(buf(
        "var_in",
        DType::F32,
        spec.bufs[info.in_buf].shape,
        Access::Read,
    ));
    let mom = gh_moments(info.map_in, info.in_buf, var_slot, order)?;
    let var_map = match info.op {
        ReduceOp::Sum => mom.var_elem,
        ReduceOp::Max | ReduceOp::Min => {
            Expr::div(mom.var_elem, Expr::max(Expr::dim(info.cols), c(1.0)))
        }
    };
    let fwd_var = KernelSpec {
        name,
        dims: spec.dims.clone(),
        bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::RowReduce {
            rows: info.rows,
            cols: info.cols,
            op: ReduceOp::Sum,
            map_in: var_map,
            out_buf: info.out_buf,
            post: vec![],
        },
    };
    fwd_var.validate()?;
    Ok(fwd_var)
}

fn sum_bwd(
    spec: &KernelSpec,
    info: &RedInfo<'_>,
    order: Order,
    name: &'static str,
) -> Result<KernelSpec, String> {
    let in_shape = spec.bufs[info.in_buf].shape;
    let out_shape = spec.bufs[info.out_buf].shape;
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

    let mom = gh_moments(info.map_in, info.in_buf, b_var_in, order)?;
    let r_out_e = Expr::load(b_r_out, Expr::Row);
    let rho_out_e = Expr::max(Expr::load(b_rho_out, Expr::Row), c(0.0));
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

fn boltz_logit(m1: Expr, out_buf: usize, v_bar_slot: usize, sgn: f32) -> Expr {
    let tau = Expr::un(
        UnOp::Sqrt,
        Expr::max(Expr::load(v_bar_slot, Expr::Row), c(VAR_FLOOR)),
    );
    Expr::div(
        Expr::mul(c(sgn), Expr::sub(m1, Expr::load(out_buf, Expr::Row))),
        tau,
    )
}

fn extrema_norm(
    spec: &KernelSpec,
    info: &RedInfo<'_>,
    order: Order,
    sgn: f32,
    name: &'static str,
) -> Result<KernelSpec, String> {
    let in_shape = spec.bufs[info.in_buf].shape;
    let out_shape = spec.bufs[info.out_buf].shape;
    // Partition normalizer: z_norm[i] = sum_j exp(sgn * (m1_ij - M[i]) / tau[i])
    let mut bufs = spec.bufs.clone();
    bufs[info.out_buf].access = Access::Read;
    let n_var_in = bufs.len();
    bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
    let n_v_bar = bufs.len();
    bufs.push(buf("var_out", DType::F32, out_shape, Access::Read));
    let n_z_out = bufs.len();
    bufs.push(buf("z_norm", DType::F32, out_shape, Access::Write));

    let mom = gh_moments(info.map_in, info.in_buf, n_var_in, order)?;
    let logit = boltz_logit(mom.m1, info.out_buf, n_v_bar, sgn);
    let norm_spec = KernelSpec {
        name,
        dims: spec.dims.clone(),
        bufs,
        scalars: spec.scalars.clone(),
        schedule: spec.schedule,
        pattern: Pattern::RowReduce {
            rows: info.rows,
            cols: info.cols,
            op: ReduceOp::Sum,
            map_in: Expr::un(UnOp::Exp, logit),
            out_buf: n_z_out,
            post: vec![],
        },
    };
    norm_spec.validate()?;
    Ok(norm_spec)
}

fn extrema_bwd(
    spec: &KernelSpec,
    info: &RedInfo<'_>,
    order: Order,
    sgn: f32,
    name: &'static str,
) -> Result<KernelSpec, String> {
    let in_shape = spec.bufs[info.in_buf].shape;
    let out_shape = spec.bufs[info.out_buf].shape;
    // Backward map: responsibility p_ij * (r_out, p_ij * rho_out) through Stein
    // pre-map.
    let mut bufs = spec.bufs.clone();
    bufs[info.out_buf].access = Access::Read;
    let b_var_in = bufs.len();
    bufs.push(buf("var_in", DType::F32, in_shape, Access::Read));
    let b_v_bar = bufs.len();
    bufs.push(buf("var_out", DType::F32, out_shape, Access::Read));
    let b_z_norm = bufs.len();
    bufs.push(buf("z_norm", DType::F32, out_shape, Access::Read));
    let b_r_out = bufs.len();
    bufs.push(buf("r_out", DType::F32, out_shape, Access::Read));
    let b_rho_out = bufs.len();
    bufs.push(buf("rho_out", DType::F32, out_shape, Access::Read));
    let b_r_in = bufs.len();
    bufs.push(buf("r_in", DType::F32, in_shape, Access::Write));
    let b_rho_in = bufs.len();
    bufs.push(buf("rho_in", DType::F32, in_shape, Access::Write));

    let mom = gh_moments(info.map_in, info.in_buf, b_var_in, order)?;
    let logit = boltz_logit(mom.m1, info.out_buf, b_v_bar, sgn);
    let p_ij = Expr::div(
        Expr::un(UnOp::Exp, logit),
        Expr::max(Expr::load(b_z_norm, Expr::Row), c(1.0)),
    );
    let r_y = Expr::mul(p_ij.clone(), Expr::load(b_r_out, Expr::Row));
    let rho_y = Expr::mul(
        sq_expr(p_ij),
        Expr::max(Expr::load(b_rho_out, Expr::Row), c(0.0)),
    );
    let (r_in_e, rho_in_e) = stein_pull(mom.alpha, mom.v_res, r_y, rho_y);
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

/// Lifts any `Pattern::RowReduce` kernel (`Sum`, `Max`, or `Min`, with empty
/// `post`) into zero-derivative Gauss--Hermite forward `(fwd_mean, fwd_var)`
/// and centered backward `(bwd)` belief kernels with respect to `in_buf`.
///
/// - `ReduceOp::Sum`: exact additive mean and independent variance sum, with
///   exact Stein statistical linearization backward through `map_in`.
/// - `ReduceOp::Max | ReduceOp::Min`: overflow-free finite-variance Boltzmann
///   responsibility weights `p_ij = exp(sgn * (m1_ij - M[i]) / tau[i]) /
///   z_norm[i]` (`sum_j p_ij = 1`), giving exact `1/k` symmetry at `k`-way ties
///   and recovering the exact subgradient as `v -> 0` with zero derivatives.
pub fn lift_reduce(
    spec: &KernelSpec,
    in_buf: usize,
    order: Order,
    names: [&'static str; 4],
) -> Result<ReduceBelief, String> {
    let info = parse_reduce(spec, in_buf)?;
    let [nm_mean, nm_var, nm_norm, nm_bwd] = names;
    let fwd_mean = reduce_mean(spec, &info, order, nm_mean)?;
    let fwd_var = reduce_var(spec, &info, order, nm_var)?;
    let (norm_sum, bwd) = match info.op {
        ReduceOp::Sum => (None, sum_bwd(spec, &info, order, nm_bwd)?),
        ReduceOp::Max | ReduceOp::Min => {
            let sgn = if matches!(info.op, ReduceOp::Max) {
                1.0f32
            } else {
                -1.0f32
            };
            let norm = extrema_norm(spec, &info, order, sgn, nm_norm)?;
            let bwd = extrema_bwd(spec, &info, order, sgn, nm_bwd)?;
            (Some(norm), bwd)
        }
    };
    Ok(ReduceBelief {
        fwd_mean,
        fwd_var,
        norm_sum,
        bwd,
    })
}
