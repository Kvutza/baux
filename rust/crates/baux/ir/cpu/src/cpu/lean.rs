//! Lean 4 `TensorIr` exporter (`emit_lean`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{BinOp, BufParam, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, UnOp};
use super::rust_expr::line;

fn dim_lean(d: Dim, dims: &[&str]) -> String {
    match d {
        Dim::Lit(n) => format!("(Dim.lit {n})"),
        Dim::Sym(s) => format!("d{s}"),
        Dim::Var(i) => format!("d{}", dims.get(i as usize).copied().unwrap_or("var")),
    }
}

fn shape_lean(sh: Shape, dims: &[&str]) -> Result<String, String> {
    match sh {
        Shape::Scalar => Ok("Shape.scl".into()),
        Shape::Vec(n) => Ok(format!("(Shape.vec {})", dim_lean(n, dims))),
        Shape::Mat(m, n) => Ok(format!(
            "(Shape.mat {} {})",
            dim_lean(m, dims),
            dim_lean(n, dims)
        )),
        Shape::BatchedMat(..) => Err("batched shape has no TensorIr form".into()),
    }
}

struct Graph {
    nodes: Vec<String>,
    inputs: Vec<(String, String)>,
    names: Vec<(String, usize)>,
}

impl Graph {
    fn push(&mut self, node: String) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn arg(&mut self, name: &str, shape: &str) -> usize {
        if let Some((_, id)) = self.names.iter().find(|(n, _)| n == name) {
            return *id;
        }
        let id = self.push(format!("Node.arg {} {shape}", self.inputs.len()));
        self.inputs.push((String::from(name), String::from(shape)));
        self.names.push((String::from(name), id));
        id
    }
}

struct LeanCx {
    rows: Dim,
    cols: Dim,
    red: Option<usize>,
    row_vec: bool,
    target: String,
}

fn lean_buf(b: &BufParam, spec: &KernelSpec, cx: &LeanCx, g: &mut Graph) -> Result<usize, String> {
    let sh = shape_lean(b.shape, &spec.dims)?;
    let id = g.arg(b.name, &sh);
    if cx.row_vec {
        return match b.shape {
            Shape::Vec(d) if d.same_in(cx.rows, &spec.dims) => Ok(id),
            Shape::Scalar => Ok(g.push(format!("Node.bcastScl {id} {}", cx.target))),
            _ => Err("unbroadcastable buffer in row vector".into()),
        };
    }
    match b.shape {
        Shape::Mat(..) => Ok(id),
        Shape::Scalar => Ok(g.push(format!("Node.bcastScl {id} {}", cx.target))),
        Shape::Vec(d) if d.same_in(cx.cols, &spec.dims) => Ok(g.push(format!(
            "Node.bcastCol {id} {} {}",
            dim_lean(cx.rows, &spec.dims),
            dim_lean(cx.cols, &spec.dims)
        ))),
        Shape::Vec(d) if d.same_in(cx.rows, &spec.dims) => Ok(g.push(format!(
            "Node.bcastRow {id} {} {}",
            dim_lean(cx.rows, &spec.dims),
            dim_lean(cx.cols, &spec.dims)
        ))),
        _ => Err("unbroadcastable buffer".into()),
    }
}

fn lean_unop(op: UnOp) -> &'static str {
    match op {
        UnOp::Neg => "neg",
        UnOp::Abs => "abs",
        UnOp::Sqrt => "sqrt",
        UnOp::Rsqrt => "rsqrt",
        UnOp::Exp => "exp",
        UnOp::Log => "log",
        UnOp::Tanh => "tanh",
        UnOp::ToF32 | UnOp::ToF16 => unreachable!(),
    }
}

fn lean_binop(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "add",
        BinOp::Sub => "sub",
        BinOp::Mul => "mul",
        BinOp::Div => "div",
        BinOp::Max => "max",
        BinOp::Min => "min",
    }
}

fn lean_leaf(
    e: &Expr,
    spec: &KernelSpec,
    cx: &LeanCx,
    g: &mut Graph,
) -> Option<Result<usize, String>> {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => Some(lean_buf(&spec.bufs[*i], spec, cx, g)),
        Expr::Param(i) => {
            let id = g.arg(spec.scalars[*i].name, "Shape.scl");
            Some(Ok(g.push(format!("Node.bcastScl {id} {}", cx.target))))
        }
        Expr::RedVal => Some(match cx.red {
            None => Err(String::from("RedVal outside RowReduce")),
            Some(id) if cx.row_vec => Ok(id),
            Some(id) => Ok(g.push(format!(
                "Node.bcastRow {id} {} {}",
                dim_lean(cx.rows, &spec.dims),
                dim_lean(cx.cols, &spec.dims)
            ))),
        }),
        Expr::ConstF32(v) => {
            let num = (f64::from(*v) * 1_000_000.0) as i64;
            Some(Ok(g.push(format!("Node.lit ({num}) 1000000 {}", cx.target))))
        }
        Expr::IsDiag if !cx.row_vec => Some(Ok(g.push(format!(
            "Node.isDiag {} {}",
            dim_lean(cx.rows, &spec.dims),
            dim_lean(cx.cols, &spec.dims)
        )))),
        _ => None,
    }
}

fn lean_scoped(
    e: &Expr,
    spec: &KernelSpec,
    cx: &LeanCx,
    g: &mut Graph,
    lets: &mut Vec<(u32, usize)>,
) -> Result<usize, String> {
    if let Some(res) = lean_leaf(e, spec, cx, g) {
        return res;
    }
    match e {
        Expr::Un(UnOp::ToF32 | UnOp::ToF16, x) => lean_scoped(x, spec, cx, g, lets),
        Expr::Un(op, x) => {
            let v = lean_scoped(x, spec, cx, g, lets)?;
            let lean = lean_unop(*op);
            Ok(g.push(format!("Node.un UnOp.{lean} {v} {}", cx.target)))
        }
        Expr::Bin(op, a, b) => {
            let x = lean_scoped(a, spec, cx, g, lets)?;
            let y = lean_scoped(b, spec, cx, g, lets)?;
            let lean = lean_binop(*op);
            Ok(g.push(format!("Node.bin BinOp.{lean} {x} {y} {}", cx.target)))
        }
        Expr::Fma(a, b, d) => {
            let x = lean_scoped(a, spec, cx, g, lets)?;
            let y = lean_scoped(b, spec, cx, g, lets)?;
            let z = lean_scoped(d, spec, cx, g, lets)?;
            let prod = g.push(format!("Node.bin BinOp.mul {x} {y} {}", cx.target));
            Ok(g.push(format!("Node.bin BinOp.add {prod} {z} {}", cx.target)))
        }
        Expr::Select(k, t, f) => {
            let kc = lean_scoped(k, spec, cx, g, lets)?;
            let tc = lean_scoped(t, spec, cx, g, lets)?;
            let fc = lean_scoped(f, spec, cx, g, lets)?;
            Ok(g.push(format!("Node.select {kc} {tc} {fc} {}", cx.target)))
        }
        Expr::Let(id, rhs, body) => {
            let rv = lean_scoped(rhs, spec, cx, g, lets)?;
            lets.push((*id, rv));
            let out = lean_scoped(body, spec, cx, g, lets);
            lets.pop();
            out
        }
        Expr::Var(id) => lets
            .iter()
            .rev()
            .find(|(k, _)| *k == *id)
            .map(|(_, node)| *node)
            .ok_or_else(|| format!("unbound Expr::Var({id})")),
        other => Err(format!("{other:?} has no TensorIr form")),
    }
}

fn expr_lean(
    e: &Expr,
    spec: &KernelSpec,
    rows: Dim,
    cols: Dim,
    red: Option<usize>,
    row_vec: bool,
    g: &mut Graph,
) -> Result<usize, String> {
    let target = if row_vec {
        format!("(Shape.vec {})", dim_lean(rows, &spec.dims))
    } else {
        format!(
            "(Shape.mat {} {})",
            dim_lean(rows, &spec.dims),
            dim_lean(cols, &spec.dims)
        )
    };
    let cx = LeanCx {
        rows,
        cols,
        red,
        row_vec,
        target,
    };
    let mut lets = Vec::new();
    lean_scoped(e, spec, &cx, g, &mut lets)
}

fn lean_rowred(
    spec: &KernelSpec,
    g: &mut Graph,
    rc: (Dim, Dim),
    op: ReduceOp,
    map_in: &Expr,
    out_buf: usize,
    post: &[(usize, Expr)],
) -> Result<Vec<(String, usize)>, String> {
    let (rows, cols) = rc;
    let x = expr_lean(map_in, spec, rows, cols, None, false, g)?;
    let lean = match op {
        ReduceOp::Sum => "sum",
        ReduceOp::Max => "max",
        ReduceOp::Min => "min",
    };
    let red = g.push(format!(
        "Node.redRow RedOp.{lean} {x} {} {}",
        dim_lean(rows, &spec.dims),
        dim_lean(cols, &spec.dims)
    ));
    let mut outs = alloc::vec![(String::from(spec.bufs[out_buf].name), red)];
    for (dst, e) in post {
        let row_vec = spec.bufs[*dst].shape == Shape::Vec(rows) && rows != cols;
        let id = expr_lean(e, spec, rows, cols, Some(red), row_vec, g)?;
        outs.push((String::from(spec.bufs[*dst].name), id));
    }
    Ok(outs)
}

fn lean_gemm(
    spec: &KernelSpec,
    g: &mut Graph,
    mnk: [Dim; 3],
    flags: [bool; 3],
    idx: [usize; 3],
    alpha_param: Option<usize>,
) -> Vec<(String, usize)> {
    let [trans_a, trans_b, accum] = flags;
    let [a_buf, b_buf, c_buf] = idx;
    let (m, n, k) = (
        dim_lean(mnk[0], &spec.dims),
        dim_lean(mnk[1], &spec.dims),
        dim_lean(mnk[2], &spec.dims),
    );
    let id = match (trans_a, trans_b) {
        (false, false) => {
            let lhs = g.arg(spec.bufs[a_buf].name, &format!("(Shape.mat {m} {k})"));
            let rhs = g.arg(spec.bufs[b_buf].name, &format!("(Shape.mat {k} {n})"));
            g.push(format!("Node.matmul {lhs} {rhs} {m} {k} {n}"))
        }
        (false, true) => {
            let lhs = g.arg(spec.bufs[a_buf].name, &format!("(Shape.mat {m} {k})"));
            let rhs = g.arg(spec.bufs[b_buf].name, &format!("(Shape.mat {n} {k})"));
            g.push(format!("Node.matmulT {lhs} {rhs} {m} {n} {k}"))
        }
        (true, false) => {
            let lhs = g.arg(spec.bufs[a_buf].name, &format!("(Shape.mat {k} {m})"));
            let rhs = g.arg(spec.bufs[b_buf].name, &format!("(Shape.mat {k} {n})"));
            g.push(format!("Node.matmulTN {lhs} {rhs} {m} {n} {k}"))
        }
        (true, true) => unreachable!(),
    };
    let mat = format!("(Shape.mat {m} {n})");
    let id = match alpha_param {
        Some(i) => {
            let a = g.arg(spec.scalars[i].name, "Shape.scl");
            let a = g.push(format!("Node.bcastScl {a} {mat}"));
            g.push(format!("Node.bin BinOp.mul {a} {id} {mat}"))
        }
        None => id,
    };
    let id = if accum {
        let prev = g.arg(&format!("{}_in", spec.bufs[c_buf].name), &mat);
        g.push(format!("Node.bin BinOp.add {prev} {id} {mat}"))
    } else {
        id
    };
    alloc::vec![(String::from(spec.bufs[c_buf].name), id)]
}

fn graph_lean(spec: &KernelSpec, g: &mut Graph) -> Result<Vec<(String, usize)>, String> {
    match &spec.pattern {
        Pattern::Map { rows, cols, stores } => {
            let mut outs = Vec::new();
            for (dst, e) in stores {
                let id = expr_lean(e, spec, *rows, *cols, None, false, g)?;
                outs.push((String::from(spec.bufs[*dst].name), id));
            }
            Ok(outs)
        }
        Pattern::RowReduce {
            rows,
            cols,
            op,
            map_in,
            out_buf,
            post,
        } => lean_rowred(spec, g, (*rows, *cols), *op, map_in, *out_buf, post),
        Pattern::Gemm {
            m,
            n,
            k,
            trans_a,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
            ..
        } if !(*trans_a && *trans_b) && epilogue.is_none() => Ok(lean_gemm(
            spec,
            g,
            [*m, *n, *k],
            [*trans_a, *trans_b, *accum],
            [*a_buf, *b_buf, *c_buf],
            *alpha_param,
        )),
        _ => Err(format!("{} pattern has no TensorIr form", spec.name)),
    }
}

/// Emits a `BauxResearch.Codegen.TensorIr.Kernel` constructor taking the
/// symbolic dims as `Nat` arguments. Patterns without a `TensorIr` node form
/// (`CsrAccum`, `FlashAttn`, `bgemm_tt`, index expressions) emit an
/// `-- unsupported:` comment instead of a declaration.
pub fn emit_lean(spec: &KernelSpec) -> Result<String, String> {
    spec.validate()?;
    let mut g = Graph {
        nodes: Vec::new(),
        inputs: Vec::new(),
        names: Vec::new(),
    };
    let outs = graph_lean(spec, &mut g)?;
    let mut s = String::new();
    let args = spec.dims.join(" ");
    line(&mut s, 0, "open BauxResearch.Codegen.TensorIr in");
    line(
        &mut s,
        0,
        &format!("def {}Kernel ({args} : Nat) : Kernel :=", spec.name),
    );
    for d in &spec.dims {
        line(&mut s, 1, &format!("let d{d} := Dim.sym \"{d}\" {d}"));
    }
    line(
        &mut s,
        1,
        "{ name := \"__NAME__\""
            .replace("__NAME__", spec.name)
            .as_str(),
    );
    let dims: Vec<String> = spec
        .dims
        .iter()
        .map(|d| format!("(\"{d}\", {d})"))
        .collect();
    line(&mut s, 2, &format!("dims := [{}]", dims.join(", ")));
    let ins: Vec<String> = g
        .inputs
        .iter()
        .map(|(n, sh)| format!("(\"{n}\", {sh})"))
        .collect();
    line(&mut s, 2, &format!("inputs := [{}]", ins.join(", ")));
    line(&mut s, 2, "nodes := [");
    for (i, n) in g.nodes.iter().enumerate() {
        let sep = if i + 1 == g.nodes.len() { "" } else { "," };
        line(&mut s, 3, &format!("{n}{sep}"));
    }
    line(&mut s, 2, "]");
    let os: Vec<String> = outs
        .iter()
        .map(|(n, id)| format!("(\"{n}\", {id})"))
        .collect();
    line(&mut s, 2, &format!("outputs := [{}] }}", os.join(", ")));
    Ok(s)
}
