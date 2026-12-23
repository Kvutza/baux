//! Structural validation for [`KernelSpec`] expressions, buffer indices,
//! dimension bindings, and schedule invariants.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::expr::Expr;
use super::pattern::{MhcOp, Pattern, pattern_dims};
use super::scalar::{Access, Dim};
use super::spec::KernelSpec;

fn check_dimexpr(name: &str, dim: Dim, dims: &[&str]) -> Result<(), String> {
    match dim {
        Dim::Sym(sym) if !dims.contains(&sym) => {
            Err(format!("{name}: undeclared dim '{sym}' in expr"))
        }
        Dim::Var(i) if i as usize >= dims.len() => {
            Err(format!("{name}: dim var {i} out of declared dims"))
        }
        _ => Ok(()),
    }
}

fn check_leaf(
    name: &str,
    e: &Expr,
    n_bufs: usize,
    n_scalars: usize,
    allow_acc: bool,
    dims: &[&str],
    env: &[u32],
) -> Result<(), String> {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) if *i >= n_bufs => {
            Err(format!("{name}: expr buf {i} >= {n_bufs}"))
        }
        Expr::Param(i) if *i >= n_scalars => Err(format!("{name}: expr param {i} >= {n_scalars}")),
        Expr::Acc if !allow_acc => Err(format!("{name}: Expr::Acc is only valid in Gemm epilogue")),
        Expr::Dim(d) => check_dimexpr(name, *d, dims),
        Expr::Var(id) if !env.contains(id) => Err(format!("{name}: unbound Expr::Var({id})")),
        _ => Ok(()),
    }
}

fn check_scoped(
    name: &str,
    e: &Expr,
    n_bufs: usize,
    n_scalars: usize,
    allow_acc: bool,
    dims: &[&str],
    env: &mut Vec<u32>,
) -> Result<(), String> {
    match e {
        Expr::Load(i, _) if *i >= n_bufs => Err(format!("{name}: load buf {i} >= {n_bufs}")),
        Expr::Load(_, x) | Expr::Un(_, x) => {
            check_scoped(name, x, n_bufs, n_scalars, allow_acc, dims, env)
        }
        Expr::Bin(_, a, b) => {
            check_scoped(name, a, n_bufs, n_scalars, allow_acc, dims, env)?;
            check_scoped(name, b, n_bufs, n_scalars, allow_acc, dims, env)
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            check_scoped(name, a, n_bufs, n_scalars, allow_acc, dims, env)?;
            check_scoped(name, b, n_bufs, n_scalars, allow_acc, dims, env)?;
            check_scoped(name, c, n_bufs, n_scalars, allow_acc, dims, env)
        }
        Expr::Let(id, rhs, body) => {
            check_scoped(name, rhs, n_bufs, n_scalars, allow_acc, dims, env)?;
            env.push(*id);
            let res = check_scoped(name, body, n_bufs, n_scalars, allow_acc, dims, env);
            env.pop();
            res
        }
        _ => check_leaf(name, e, n_bufs, n_scalars, allow_acc, dims, env),
    }
}

fn check_expr(spec: &KernelSpec, e: &Expr, allow_acc: bool) -> Result<(), String> {
    let mut env = Vec::new();
    check_scoped(
        spec.name,
        e,
        spec.bufs.len(),
        spec.scalars.len(),
        allow_acc,
        &spec.dims,
        &mut env,
    )
}

fn check_bufs(spec: &KernelSpec, pairs: &[(usize, &str)]) -> Result<(), String> {
    let n_bufs = spec.bufs.len();
    for &(idx, label) in pairs {
        if idx >= n_bufs {
            return Err(format!("{}: {label} buf {idx} >= {n_bufs}", spec.name));
        }
    }
    Ok(())
}

fn check_param(spec: &KernelSpec, param: Option<usize>, label: &str) -> Result<(), String> {
    if let Some(p) = param
        && p >= spec.scalars.len()
    {
        return Err(format!("{}: {label} OOB", spec.name));
    }
    Ok(())
}

fn check_dims(spec: &KernelSpec) -> Result<(), String> {
    for dim in pattern_dims(&spec.pattern) {
        match dim {
            Dim::Sym(sym) if !spec.dims.contains(&sym) => {
                return Err(format!("{}: undeclared dim '{sym}' in pattern", spec.name));
            }
            Dim::Var(i) if i as usize >= spec.dims.len() => {
                return Err(format!(
                    "{}: dim var {i} out of declared dims ({})",
                    spec.name,
                    spec.dims.len()
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

fn check_map(spec: &KernelSpec, stores: &[(usize, Expr)]) -> Result<(), String> {
    if stores.is_empty() {
        return Err(format!("{}: Map must have >= 1 store", spec.name));
    }
    let mut written = Vec::with_capacity(stores.len());
    for (dst, e) in stores {
        check_bufs(spec, &[(*dst, "store")])?;
        if spec.bufs[*dst].access == Access::Read {
            return Err(format!(
                "{}: Map store targets read-only buf {} ({})",
                spec.name, *dst, spec.bufs[*dst].name
            ));
        }
        if written.contains(dst) {
            return Err(format!(
                "{}: Map writes duplicate dst buf {} ({}) under simultaneous-store semantics",
                spec.name, *dst, spec.bufs[*dst].name
            ));
        }
        written.push(*dst);
        check_expr(spec, e, false)?;
    }
    Ok(())
}

fn check_gemm(
    spec: &KernelSpec,
    a_buf: usize,
    b_buf: usize,
    c_buf: usize,
    alpha_param: Option<usize>,
    epilogue: Option<&Expr>,
) -> Result<(), String> {
    check_bufs(spec, &[(a_buf, "a"), (b_buf, "b"), (c_buf, "c")])?;
    check_param(spec, alpha_param, "alpha_param")?;
    if let Some(ep) = epilogue {
        check_expr(spec, ep, true)?;
    }
    if spec.schedule.bm == 0
        || spec.schedule.bn == 0
        || (!spec.schedule.use_tensorops && spec.schedule.bk == 0)
    {
        return Err(format!("{}: GEMM tile dims must be nonzero", spec.name));
    }
    Ok(())
}

fn check_core(spec: &KernelSpec) -> Result<(), String> {
    match &spec.pattern {
        Pattern::Map { stores, .. } => check_map(spec, stores),
        Pattern::RowReduce {
            map_in,
            out_buf,
            post,
            ..
        } => {
            check_expr(spec, map_in, false)?;
            check_bufs(spec, &[(*out_buf, "out")])?;
            for (dst, e) in post {
                check_bufs(spec, &[(*dst, "post")])?;
                check_expr(spec, e, false)?;
            }
            Ok(())
        }
        Pattern::Gemm {
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
            ..
        } => check_gemm(
            spec,
            *a_buf,
            *b_buf,
            *c_buf,
            *alpha_param,
            epilogue.as_ref(),
        ),
        Pattern::CsrAccum {
            dst_buf,
            uniq_buf,
            src_buf,
            off_buf,
            cnt_buf,
            rows_buf,
            scale_param,
            ..
        } => {
            check_bufs(
                spec,
                &[
                    (*dst_buf, "dst"),
                    (*uniq_buf, "uniq"),
                    (*src_buf, "src"),
                    (*off_buf, "off"),
                    (*cnt_buf, "cnt"),
                    (*rows_buf, "rows"),
                ],
            )?;
            check_param(spec, Some(*scale_param), "scale_param")
        }
        Pattern::FlashAttn {
            q_buf,
            k_buf,
            v_buf,
            out_buf,
            ..
        } => {
            check_bufs(
                spec,
                &[
                    (*q_buf, "q"),
                    (*k_buf, "k"),
                    (*v_buf, "v"),
                    (*out_buf, "out"),
                ],
            )?;
            if spec.bufs.len() != 4 && spec.bufs.len() != 5 {
                return Err(format!(
                    "{}: FlashAttn expects 4 bufs (or 5 with lse)",
                    spec.name
                ));
            }
            if spec.scalars.len() > 1 {
                return Err(format!(
                    "{}: FlashAttn accepts at most one scale scalar",
                    spec.name
                ));
            }
            if spec.bufs.len() == 5 && spec.bufs[4].access == Access::Read {
                return Err(format!(
                    "{}: FlashAttn lse buf 4 must be writable",
                    spec.name
                ));
            }
            Ok(())
        }
        Pattern::RaggedGemm {
            a_buf,
            b_buf,
            c_buf,
            off_buf,
            tok_buf,
            alpha_param,
            ..
        } => {
            check_bufs(
                spec,
                &[
                    (*a_buf, "a"),
                    (*b_buf, "b"),
                    (*c_buf, "c"),
                    (*off_buf, "off"),
                    (*tok_buf, "tok"),
                ],
            )?;
            check_param(spec, *alpha_param, "alpha_param")?;
            if spec.schedule.bm == 0 || spec.schedule.bn == 0 || spec.schedule.bk == 0 {
                return Err(format!(
                    "{}: RaggedGemm tile dims must be nonzero",
                    spec.name
                ));
            }
            Ok(())
        }
        Pattern::BlockSparseAttn {
            q_buf,
            k_buf,
            v_buf,
            sel_buf,
            cnt_buf,
            out_buf,
            scale_param,
            ..
        } => {
            check_bufs(
                spec,
                &[
                    (*q_buf, "q"),
                    (*k_buf, "k"),
                    (*v_buf, "v"),
                    (*sel_buf, "sel"),
                    (*cnt_buf, "cnt"),
                    (*out_buf, "out"),
                ],
            )?;
            check_param(spec, *scale_param, "scale_param")
        }
        _ => check_extra(spec),
    }
}

fn check_mhc(spec: &KernelSpec, op: MhcOp) -> Result<(), String> {
    let need = match op {
        MhcOp::Fwd => 5,
        MhcOp::Bwd => 9,
        MhcOp::Pull => 8,
    };
    if spec.bufs.len() < need {
        return Err(format!("{}: MhcUpd requires {need} bufs", spec.name));
    }
    if op == MhcOp::Pull && spec.scalars.is_empty() {
        return Err(format!("{}: MhcUpd::Pull requires 1 scalar", spec.name));
    }
    Ok(())
}

fn check_extra(spec: &KernelSpec) -> Result<(), String> {
    match &spec.pattern {
        Pattern::AxisReduce {
            ops,
            map_in,
            out_bufs,
            ..
        } => {
            if ops.is_empty() || ops.len() != map_in.len() || ops.len() != out_bufs.len() {
                return Err(format!(
                    "{}: AxisReduce ops/map_in/out_bufs lengths must match and be >= 1",
                    spec.name
                ));
            }
            for (e, dst) in map_in.iter().zip(out_bufs) {
                check_expr(spec, e, false)?;
                check_bufs(spec, &[(*dst, "out")])?;
            }
            Ok(())
        }
        Pattern::SparseAttnPull {
            q_buf,
            k_buf,
            v_buf,
            do_buf,
            sel_buf,
            cnt_buf,
            dq_buf,
            dk_buf,
            dv_buf,
            scale_param,
            ..
        } => {
            check_bufs(
                spec,
                &[
                    (*q_buf, "q"),
                    (*k_buf, "k"),
                    (*v_buf, "v"),
                    (*do_buf, "do"),
                    (*sel_buf, "sel"),
                    (*cnt_buf, "cnt"),
                    (*dq_buf, "dq"),
                    (*dk_buf, "dk"),
                    (*dv_buf, "dv"),
                ],
            )?;
            check_param(spec, *scale_param, "scale_param")
        }
        Pattern::SmallSpd {
            g_buf,
            q_buf,
            inv_buf,
            ridge_param,
            tol_param,
            ..
        } => {
            check_bufs(spec, &[(*g_buf, "g"), (*q_buf, "q"), (*inv_buf, "inv")])?;
            if *ridge_param >= spec.scalars.len() || *tol_param >= spec.scalars.len() {
                return Err(format!("{}: SmallSpd scalar param OOB", spec.name));
            }
            Ok(())
        }
        Pattern::Sink4 {
            steps, backward, ..
        } => check_sink4(spec, *steps, *backward),
        Pattern::MhcUpd { op, .. } => check_mhc(spec, *op),
        Pattern::TopK {
            in_buf,
            val_buf,
            idx_buf,
            ..
        } => check_bufs(
            spec,
            &[(*in_buf, "in"), (*val_buf, "val"), (*idx_buf, "idx")],
        ),
        Pattern::SegmentReduce {
            map_in,
            off_buf,
            out_buf,
            ..
        } => {
            check_bufs(spec, &[(*off_buf, "off"), (*out_buf, "out")])?;
            check_expr(spec, map_in, false)
        }
        Pattern::Scan {
            a_buf,
            b_buf,
            h_buf,
            out_buf,
            ..
        } => check_scan(spec, *a_buf, *b_buf, *h_buf, *out_buf),
        _ => Ok(()),
    }
}

fn check_sink4(spec: &KernelSpec, steps: u32, backward: bool) -> Result<(), String> {
    if steps == 0 {
        return Err(format!("{}: Sink4 steps must be > 0", spec.name));
    }
    let need = if backward { 7 } else { 5 };
    if spec.bufs.len() < need {
        return Err(format!("{}: Sink4 requires {need} bufs", spec.name));
    }
    Ok(())
}

fn check_scan(
    spec: &KernelSpec,
    a_buf: usize,
    b_buf: usize,
    h_buf: usize,
    out_buf: usize,
) -> Result<(), String> {
    check_bufs(
        spec,
        &[(a_buf, "a"), (b_buf, "b"), (h_buf, "h"), (out_buf, "out")],
    )?;
    if out_buf == a_buf || out_buf == b_buf || out_buf == h_buf {
        return Err(format!(
            "{}: Scan out_buf must not alias a/b/h inputs",
            spec.name
        ));
    }
    Ok(())
}

impl KernelSpec {
    /// Verifies structural invariants (`0` buffer index OOB, valid tile dims).
    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("kernel name must be non-empty".into());
        }
        if self.schedule.threads == 0 || !self.schedule.threads.is_multiple_of(32) {
            return Err(format!(
                "{}: threads ({}) must be a positive multiple of 32",
                self.name, self.schedule.threads
            ));
        }
        check_dims(self)?;
        check_core(self)
    }
}
