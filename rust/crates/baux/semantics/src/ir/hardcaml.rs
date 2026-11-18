//! Hardcaml OCaml RTL renderer emitting synthesizable Verilog-ready circuits
//! for `ocaml/hardware/`.
//!
//! `emit_hardcaml` lowers a `KernelSpec` to an OxCaml / Hardcaml module that
//! follows `ocaml/hardware/distance.ml`: `open Hardcaml`, `Reg_spec`,
//! `reg_fb` accumulators, `Circuit.create_exn`, and
//! `Rtl.create Verilog [ create () ] |> Rtl.full_hierarchy |> Rope.to_string`.
//!
//! All data is signed Q`bits-frac_bits`.`frac_bits` fixed point. Each valid
//! beat carries `lanes` elements; `first`/`last` delimit a row (or dot
//! product) of `ceil(len / lanes)` beats. There is no backpressure, bubbles
//! preserve the accumulator, and `valid_out` qualifies the registered result.
//! The host pads the unused tail lanes of the final beat with the neutral
//! element of the reduction (`0` for sums, a repeated element for max/min).
//! Transcendentals (`Sqrt`, `Rsqrt`, `Exp`, `Log`, `Tanh`) and `Div` have no
//! fixed-point lowering and return `Err`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::uop::{BinOp, Dim, Expr, KernelSpec, Pattern, ReduceOp, UnOp};

/// Signed Q-format hardware parameters shared with `ocaml/hardware/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtlConfig {
    /// Total signed word width in bits.
    pub bits: u32,
    /// Fractional bits (`value = raw / 2^frac_bits`).
    pub frac_bits: u32,
    /// Parallel elements per beat.
    pub lanes: u32,
    /// Register products / lane results before the reduction.
    pub pipeline: bool,
}

fn clog2(n: u32) -> u32 {
    if n <= 1 {
        0
    } else {
        32 - (n - 1).leading_zeros()
    }
}

fn ident(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn check(cfg: RtlConfig) -> Result<(), String> {
    if !(4..=32).contains(&cfg.bits) {
        return Err("hardcaml: bits must be in 4..=32".into());
    }
    if cfg.frac_bits >= cfg.bits {
        return Err("hardcaml: frac_bits must be < bits".into());
    }
    if !(1..=64).contains(&cfg.lanes) {
        return Err("hardcaml: lanes must be in 1..=64".into());
    }
    Ok(())
}

fn qconst(v: f64, cfg: RtlConfig) -> Result<i64, String> {
    if !v.is_finite() {
        return Err("hardcaml: non-finite constant".into());
    }
    let x = v * (1u64 << cfg.frac_bits) as f64;
    let lo = -(1i64 << (cfg.bits - 1));
    let hi = (1i64 << (cfg.bits - 1)) - 1;
    let r = (x + if x >= 0.0 { 0.5 } else { -0.5 }) as i64;
    Ok(r.clamp(lo, hi))
}

fn dim(d: Dim, dims: &[&str], env: &[(&str, u32)]) -> Result<u32, String> {
    let n = d.resolve_in(dims, env)?;
    if n == 0 {
        return Err("hardcaml: zero dimension".into());
    }
    Ok(n)
}

fn buf(spec: &KernelSpec, i: usize) -> Result<String, String> {
    spec.bufs
        .get(i)
        .map(|b| ident(b.name))
        .ok_or_else(|| format!("hardcaml: buf {i} out of range"))
}

fn scalar(spec: &KernelSpec, i: usize) -> Result<String, String> {
    spec.scalars
        .get(i)
        .map(|p| ident(p.name))
        .ok_or_else(|| format!("hardcaml: param {i} out of range"))
}

/// Lane-local lowering context for `Expr` (`sfx` is the lane port suffix).
struct Site<'a> {
    spec: &'a KernelSpec,
    cfg: RtlConfig,
    sfx: String,
    red: bool,
    acc: bool,
}

fn leaf(ins: &mut Vec<String>, name: String) -> String {
    if !ins.contains(&name) {
        ins.push(name.clone());
    }
    name
}

/// Lowers `Expr` to an OCaml `Signal.t` expression of width `bits`.
fn lower(e: &Expr, s: &Site, ins: &mut Vec<String>) -> Result<String, String> {
    let (w, f) = (s.cfg.bits, s.cfg.frac_bits);
    let hi = w - 1;
    Ok(match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => {
            leaf(ins, format!("in_{}{}", buf(s.spec, *i)?, s.sfx))
        }
        Expr::Load(_, _) => return Err("hardcaml: indexed Load has no static RTL form".into()),
        Expr::Param(i) => leaf(ins, format!("p_{}", scalar(s.spec, *i)?)),
        Expr::Dim(Dim::Lit(v)) => {
            format!(
                "(of_signed_int ~width:{w} ({}))",
                qconst(f64::from(*v), s.cfg)?
            )
        }
        Expr::Dim(Dim::Sym(_) | Dim::Var(_)) => {
            return Err("hardcaml: symbolic Dim has no static RTL form".into());
        }
        Expr::RedVal if s.red => "red".to_string(),
        Expr::RedVal => return Err("hardcaml: RedVal outside a reduction".into()),
        Expr::Acc if s.acc => "scaled".to_string(),
        Expr::Acc => return Err("hardcaml: Acc outside a Gemm epilogue".into()),
        Expr::ConstF32(v) => {
            format!(
                "(of_signed_int ~width:{w} ({}))",
                qconst(f64::from(*v), s.cfg)?
            )
        }
        Expr::ConstU32(v) => {
            format!(
                "(of_signed_int ~width:{w} ({}))",
                qconst(f64::from(*v), s.cfg)?
            )
        }
        Expr::Idx => leaf(ins, format!("idx{}", s.sfx)),
        Expr::Row => leaf(ins, "row".to_string()),
        Expr::Col => leaf(ins, "col".to_string()),
        Expr::IsDiag => {
            let (r, c) = (leaf(ins, "row".to_string()), leaf(ins, "col".to_string()));
            let one = qconst(1.0, s.cfg)?;
            format!("(mux2 ({r} ==: {c}) (of_signed_int ~width:{w} {one}) (zero {w}))")
        }
        Expr::Un(op, x) => {
            let x = lower(x, s, ins)?;
            match op {
                UnOp::Neg => format!("(negate {x})"),
                UnOp::Abs => format!("(let v = {x} in mux2 (msb v) (negate v) v)"),
                UnOp::ToF32 | UnOp::ToF16 => x,
                _ => return Err(format!("hardcaml: {op:?} has no fixed-point lowering")),
            }
        }
        Expr::Bin(op, a, b) => {
            let (a, b) = (lower(a, s, ins)?, lower(b, s, ins)?);
            match op {
                BinOp::Add => format!("({a} +: {b})"),
                BinOp::Sub => format!("({a} -: {b})"),
                BinOp::Mul => format!("(select (sra ({a} *+ {b}) ~by:{f}) ~high:{hi} ~low:0)"),
                BinOp::Max => format!("(let a = {a} and b = {b} in mux2 (a >+ b) a b)"),
                BinOp::Min => format!("(let a = {a} and b = {b} in mux2 (a <+ b) a b)"),
                BinOp::Div => return Err("hardcaml: Div has no fixed-point lowering".into()),
            }
        }
        Expr::Fma(a, b, c) => {
            let (a, b, c) = (lower(a, s, ins)?, lower(b, s, ins)?, lower(c, s, ins)?);
            format!("((select (sra ({a} *+ {b}) ~by:{f}) ~high:{hi} ~low:0) +: {c})")
        }
        Expr::Select(c, t, g) => {
            let (c, t, g) = (lower(c, s, ins)?, lower(t, s, ins)?, lower(g, s, ins)?);
            format!("(mux2 ({c} >+ zero {w}) {t} {g})")
        }
        Expr::Let(id, rhs, body) => {
            let r = lower(rhs, s, ins)?;
            let b = lower(body, s, ins)?;
            format!("(let v{id} = {r} in {b})")
        }
        Expr::Var(id) => format!("v{id}"),
    })
}

fn open(o: &mut String, name: &str, cfg: RtlConfig, note: &str) {
    o.push_str(&format!(
        "(* {note}: Q{}.{} signed, {} lane(s), pipeline={} *)\n",
        cfg.bits - cfg.frac_bits,
        cfg.frac_bits,
        cfg.lanes,
        cfg.pipeline
    ));
    o.push_str("open Hardcaml\n\n");
    o.push_str(&format!("let name = \"{}\"\n\n", ident(name)));
}

fn tree(o: &mut String) {
    o.push_str(
        "let rec balanced f = function\n  | [] -> invalid_arg \"empty tree\"\n  | [ x ] -> x\n  | xs -> balanced f (pair_up f xs)\n\nand pair_up f = function\n  | a :: b :: rest -> f a b :: pair_up f rest\n  | xs -> xs\n\n",
    );
}

fn close(o: &mut String) {
    o.push_str(
        "\nlet verilog () =\n  Rtl.create Verilog [ create () ] |> Rtl.full_hierarchy |> Rope.to_string\n",
    );
}

fn decls(o: &mut String, ins: &[String], w: u32) {
    for n in ins {
        o.push_str(&format!("  let {n} = input \"{n}\" {w} in\n"));
    }
}

fn clocked(o: &mut String) {
    o.push_str("  let clock = input \"clock\" 1 and clear = input \"clear\" 1 in\n");
    o.push_str("  let spec = Reg_spec.create ~clock ~clear () in\n");
}

fn stream(o: &mut String) {
    o.push_str("  let valid = input \"valid\" 1 in\n");
    o.push_str("  let first = input \"first\" 1 and last = input \"last\" 1 in\n");
}

fn stage(o: &mut String, pipe: bool) {
    if pipe {
        o.push_str(
            "  let valid, first, last = (reg spec valid, reg spec first, reg spec last) in\n",
        );
    }
}

fn lanes(
    spec: &KernelSpec,
    cfg: RtlConfig,
    e: &Expr,
    ins: &mut Vec<String>,
) -> Result<Vec<String>, String> {
    (0..cfg.lanes)
        .map(|l| {
            let s = Site {
                spec,
                cfg,
                sfx: format!("_{l}"),
                red: false,
                acc: false,
            };
            lower(e, &s, ins)
        })
        .collect()
}

fn list(name: &str, items: &[String], o: &mut String) {
    o.push_str(&format!("  let {name} = [\n"));
    for x in items {
        o.push_str(&format!("    {x};\n"));
    }
    o.push_str("  ] in\n");
}

fn acc(o: &mut String, upd: &str) {
    o.push_str(&format!(
        "  let acc = reg_fb spec ~enable:valid ~width ~f:(fun previous -> mux2 first chunk ({upd})) in\n"
    ));
}

fn map(spec: &KernelSpec, cfg: RtlConfig, stores: &[(usize, Expr)]) -> Result<String, String> {
    if stores.is_empty() {
        return Err("hardcaml: Map without stores".into());
    }
    let mut ins = Vec::new();
    let mut outs = Vec::new();
    let mut body = String::new();
    for (k, (dst, e)) in stores.iter().enumerate() {
        let name = buf(spec, *dst)?;
        for (l, x) in lanes(spec, cfg, e, &mut ins)?.iter().enumerate() {
            let v = if cfg.pipeline {
                format!("reg spec ~enable:valid {x}")
            } else {
                x.clone()
            };
            body.push_str(&format!("  let r{k}_{l} = {v} in\n"));
            outs.push(format!("output \"out_{name}_{l}\" r{k}_{l}"));
        }
    }
    let mut o = String::new();
    open(&mut o, spec.name, cfg, "Map");
    o.push_str("let create () =\n  let open Signal in\n");
    if cfg.pipeline {
        clocked(&mut o);
        o.push_str("  let valid = input \"valid\" 1 in\n");
        outs.push("output \"valid_out\" (reg spec valid)".to_string());
    }
    decls(&mut o, &ins, cfg.bits);
    o.push_str(&body);
    o.push_str(&format!(
        "  Circuit.create_exn ~name [ {} ]\n",
        outs.join("; ")
    ));
    close(&mut o);
    Ok(o)
}

fn reduce(
    spec: &KernelSpec,
    cfg: RtlConfig,
    env: &[(&str, u32)],
    p: (&Dim, ReduceOp, &Expr, usize, &[(usize, Expr)]),
) -> Result<String, String> {
    let (cols, op, map_in, out_buf, post) = p;
    let n = dim(*cols, &spec.dims, env)?;
    if cfg.lanes > n {
        return Err("hardcaml: lanes must not exceed cols".into());
    }
    let w = cfg.bits;
    let aw = if op == ReduceOp::Sum { w + clog2(n) } else { w };
    let mut ins = Vec::new();
    let terms = lanes(spec, cfg, map_in, &mut ins)?;
    buf(spec, out_buf)?;
    let (comb, upd) = match op {
        ReduceOp::Sum => ("( +: )", "previous +: chunk"),
        ReduceOp::Max => (
            "(fun a b -> mux2 (a >+ b) a b)",
            "mux2 (previous >+ chunk) previous chunk",
        ),
        ReduceOp::Min => (
            "(fun a b -> mux2 (a <+ b) a b)",
            "mux2 (previous <+ chunk) previous chunk",
        ),
    };
    let mut pins = Vec::new();
    let mut pouts = Vec::new();
    let site = Site {
        spec,
        cfg,
        sfx: String::new(),
        red: true,
        acc: false,
    };
    for (dst, e) in post {
        let x = lower(e, &site, &mut pins)?;
        pouts.push(format!("output \"out_{}\" {x}", buf(spec, *dst)?));
    }
    let mut o = String::new();
    open(&mut o, spec.name, cfg, "RowReduce");
    tree(&mut o);
    o.push_str("let create () =\n  let open Signal in\n");
    clocked(&mut o);
    stream(&mut o);
    decls(&mut o, &ins, w);
    list("terms", &terms, &mut o);
    if cfg.pipeline {
        o.push_str("  let terms = List.map (reg spec ~enable:valid) terms in\n");
    }
    stage(&mut o, cfg.pipeline);
    o.push_str(&format!("  let width = {aw} in\n"));
    o.push_str(&format!(
        "  let chunk = balanced {comb} (List.map (fun t -> sresize t ~width) terms) in\n"
    ));
    acc(&mut o, upd);
    decls(&mut o, &pins, w);
    if !post.is_empty() {
        o.push_str(&format!(
            "  let red = select acc ~high:{} ~low:0 in\n",
            w - 1
        ));
    }
    let mut outs = Vec::new();
    outs.push("output \"reduced\" acc".to_string());
    outs.extend(pouts);
    outs.push("output \"valid_out\" (reg spec (valid &: last))".to_string());
    o.push_str(&format!(
        "  Circuit.create_exn ~name [ {} ]\n",
        outs.join("; ")
    ));
    close(&mut o);
    Ok(o)
}

fn gemm(
    spec: &KernelSpec,
    cfg: RtlConfig,
    env: &[(&str, u32)],
    dims: [&Dim; 4],
    flags: (bool, Option<usize>),
    bufs: [usize; 3],
    epilogue: Option<&Expr>,
) -> Result<String, String> {
    let [m, n, k, batch] = dims;
    let (accum, alpha) = flags;
    for d in [m, n, batch] {
        dim(*d, &spec.dims, env)?;
    }
    let k = dim(*k, &spec.dims, env)?;
    if cfg.lanes > k {
        return Err("hardcaml: lanes must not exceed k".into());
    }
    let (w, f) = (cfg.bits, cfg.frac_bits);
    let hi = w - 1;
    let aw = 2 * w + clog2(k);
    let (a, b, c) = (
        buf(spec, bufs[0])?,
        buf(spec, bufs[1])?,
        buf(spec, bufs[2])?,
    );
    let mut ep_ins = Vec::new();
    let ep_expr = if let Some(ep) = epilogue {
        let site = Site {
            spec,
            cfg,
            sfx: String::new(),
            red: false,
            acc: true,
        };
        Some(lower(ep, &site, &mut ep_ins)?)
    } else {
        None
    };
    let mut o = String::new();
    open(&mut o, spec.name, cfg, "Gemm");
    tree(&mut o);
    o.push_str("let create () =\n  let open Signal in\n");
    clocked(&mut o);
    stream(&mut o);
    let mut products = Vec::new();
    for l in 0..cfg.lanes {
        o.push_str(&format!(
            "  let a{l} = input \"in_{a}_{l}\" {w} and b{l} = input \"in_{b}_{l}\" {w} in\n"
        ));
        products.push(format!("a{l} *+ b{l}"));
    }
    list("products", &products, &mut o);
    if cfg.pipeline {
        o.push_str("  let products = List.map (reg spec ~enable:valid) products in\n");
    }
    stage(&mut o, cfg.pipeline);
    o.push_str(&format!("  let width = {aw} in\n"));
    o.push_str(
        "  let chunk = balanced ( +: ) (List.map (fun p -> sresize p ~width) products) in\n",
    );
    acc(&mut o, "previous +: chunk");
    o.push_str(&format!(
        "  let scaled = select (sra acc ~by:{f}) ~high:{hi} ~low:0 in\n"
    ));
    if let Some(p) = alpha {
        let name = scalar(spec, p)?;
        o.push_str(&format!("  let alpha = input \"p_{name}\" {w} in\n"));
        o.push_str(&format!(
            "  let scaled = select (sra (scaled *+ alpha) ~by:{f}) ~high:{hi} ~low:0 in\n"
        ));
    }
    if accum {
        o.push_str(&format!("  let c_in = input \"in_{c}\" {w} in\n"));
        o.push_str("  let scaled = scaled +: c_in in\n");
    }
    if let Some(ex) = ep_expr {
        decls(&mut o, &ep_ins, w);
        o.push_str(&format!("  let scaled = {ex} in\n"));
    }
    o.push_str(&format!(
        "  Circuit.create_exn ~name [ output \"out_{c}\" scaled; output \"acc\" acc; output \"valid_out\" (reg spec (valid &: last)) ]\n"
    ));
    close(&mut o);
    Ok(o)
}

fn csr(
    spec: &KernelSpec,
    cfg: RtlConfig,
    env: &[(&str, u32)],
    p: (&[Dim; 3], [usize; 2], usize),
) -> Result<String, String> {
    let (dims, [dst, src], scale) = p;
    let slots = dim(dims[0], &spec.dims, env)?;
    dim(dims[1], &spec.dims, env)?;
    dim(dims[2], &spec.dims, env)?;
    let (w, f) = (cfg.bits, cfg.frac_bits);
    let hi = w - 1;
    // Guard bits bound the number of rows gathered into one slot.
    let aw = w + clog2(cfg.lanes) + 16;
    let (dst, src, sc) = (buf(spec, dst)?, buf(spec, src)?, scalar(spec, scale)?);
    let sw = clog2(slots).max(1);
    let mut o = String::new();
    open(&mut o, spec.name, cfg, "CsrAccum");
    tree(&mut o);
    o.push_str("let create () =\n  let open Signal in\n");
    clocked(&mut o);
    stream(&mut o);
    o.push_str(&format!("  let slot = input \"slot\" {sw} in\n"));
    o.push_str(&format!("  let scale = input \"p_{sc}\" {w} in\n"));
    let mut terms = Vec::new();
    for l in 0..cfg.lanes {
        o.push_str(&format!("  let s{l} = input \"in_{src}_{l}\" {w} in\n"));
        terms.push(format!("s{l}"));
    }
    list("terms", &terms, &mut o);
    if cfg.pipeline {
        o.push_str("  let terms = List.map (reg spec ~enable:valid) terms in\n");
        o.push_str("  let slot = reg spec ~enable:valid slot in\n");
    }
    stage(&mut o, cfg.pipeline);
    o.push_str(&format!("  let width = {aw} in\n"));
    o.push_str("  let chunk = balanced ( +: ) (List.map (fun t -> sresize t ~width) terms) in\n");
    acc(&mut o, "previous +: chunk");
    o.push_str(&format!(
        "  let sum = select acc ~high:{hi} ~low:0 in\n  let value = select (sra (sum *+ scale) ~by:{f}) ~high:{hi} ~low:0 in\n"
    ));
    o.push_str(&format!(
        "  Circuit.create_exn ~name [ output \"out_{dst}\" value; output \"out_slot\" (reg spec ~enable:(valid &: last) slot); output \"valid_out\" (reg spec (valid &: last)) ]\n"
    ));
    close(&mut o);
    Ok(o)
}

fn flash(
    spec: &KernelSpec,
    cfg: RtlConfig,
    env: &[(&str, u32)],
    p: (&[Dim; 3], bool),
) -> Result<String, String> {
    let (dims, causal) = p;
    let hd = dim(dims[0], &spec.dims, env)?;
    dim(dims[1], &spec.dims, env)?;
    dim(dims[2], &spec.dims, env)?;
    if cfg.lanes > hd {
        return Err("hardcaml: lanes must not exceed head_dim".into());
    }
    let (w, f) = (cfg.bits, cfg.frac_bits);
    let hi = w - 1;
    let aw = 2 * w + clog2(hd);
    let mut o = String::new();
    open(&mut o, spec.name, cfg, "FlashAttn");
    tree(&mut o);
    o.push_str("let create () =\n  let open Signal in\n");
    clocked(&mut o);
    stream(&mut o);
    o.push_str("  let first_kv = input \"first_kv\" 1 in\n");
    o.push_str(&format!("  let scale = input \"scale\" {w} in\n"));
    if causal {
        o.push_str("  let masked = input \"masked\" 1 in\n");
    }
    let mut products = Vec::new();
    for l in 0..cfg.lanes {
        o.push_str(&format!(
            "  let q{l} = input \"q_{l}\" {w} and k{l} = input \"k_{l}\" {w} in\n"
        ));
        products.push(format!("q{l} *+ k{l}"));
    }
    list("products", &products, &mut o);
    if cfg.pipeline {
        o.push_str("  let products = List.map (reg spec ~enable:valid) products in\n");
    }
    stage(&mut o, cfg.pipeline);
    o.push_str(&format!("  let width = {aw} in\n"));
    o.push_str(
        "  let chunk = balanced ( +: ) (List.map (fun p -> sresize p ~width) products) in\n",
    );
    acc(&mut o, "previous +: chunk");
    o.push_str("  let score_valid = reg spec (valid &: last) in\n");
    o.push_str(&format!(
        "  let dot = select (sra acc ~by:{f}) ~high:{hi} ~low:0 in\n  let score = select (sra (dot *+ scale) ~by:{f}) ~high:{hi} ~low:0 in\n"
    ));
    if causal {
        let lo = -(1i64 << hi);
        o.push_str(&format!(
            "  let score = mux2 masked (of_signed_int ~width:{w} ({lo})) score in\n"
        ));
    }
    o.push_str(
        "  let step previous = mux2 first_kv score (mux2 (previous >+ score) previous score) in\n",
    );
    o.push_str(&format!(
        "  let running_max = reg_fb spec ~enable:score_valid ~width:{w} ~f:step in\n"
    ));
    o.push_str("  let next_max = step running_max in\n");
    o.push_str(
        "  Circuit.create_exn ~name [ output \"score\" score; output \"running_max\" running_max; output \"shifted\" (score -: next_max); output \"delta\" (running_max -: next_max); output \"score_valid\" score_valid ]\n",
    );
    close(&mut o);
    Ok(o)
}

/// Emits a synthesizable Hardcaml OCaml module for `spec`.
///
/// The module exposes `create ()` (a `Circuit.t`) and `verilog ()` (the
/// generated Verilog text). `FlashAttn` emits the Q·K score, running row max,
/// and the `score - max` / `old_max - new_max` exponent arguments; the
/// exponential itself is left to an external stage.
pub fn emit_hardcaml(
    spec: &KernelSpec,
    env: &[(&str, u32)],
    cfg: RtlConfig,
) -> Result<String, String> {
    check(cfg)?;
    spec.validate()?;
    match &spec.pattern {
        Pattern::Map { stores, .. } => map(spec, cfg, stores),
        Pattern::RowReduce {
            cols,
            op,
            map_in,
            out_buf,
            post,
            ..
        } => reduce(spec, cfg, env, (cols, *op, map_in, *out_buf, post)),
        Pattern::Gemm {
            m,
            n,
            k,
            batch,
            accum,
            a_buf,
            b_buf,
            c_buf,
            alpha_param,
            epilogue,
            ..
        } => gemm(
            spec,
            cfg,
            env,
            [m, n, k, batch],
            (*accum, *alpha_param),
            [*a_buf, *b_buf, *c_buf],
            epilogue.as_ref(),
        ),
        Pattern::CsrAccum {
            slots,
            width,
            vocab,
            dst_buf,
            src_buf,
            scale_param,
            ..
        } => csr(
            spec,
            cfg,
            env,
            (
                &[*slots, *width, *vocab],
                [*dst_buf, *src_buf],
                *scale_param,
            ),
        ),
        Pattern::FlashAttn {
            seq_q,
            seq_kv,
            head_dim,
            causal,
            ..
        } => flash(spec, cfg, env, (&[*head_dim, *seq_q, *seq_kv], *causal)),
        Pattern::RaggedGemm { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::SparseAttnPull { .. }
        | Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::SmallSpd { .. } => Err(format!(
            "{}: dynamic ragged/block-sparse/axis-reduce pattern has no static Hardcaml RTL form",
            spec.name
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::super::uop::{Access, BufParam, DType, ScalarParam, Shape, TileSchedule};
    use super::*;
    use alloc::boxed::Box;
    use alloc::vec;

    fn param(name: &'static str, access: Access) -> BufParam {
        BufParam {
            name,
            dtype: DType::F32,
            shape: Shape::Vec(Dim::Sym("n")),
            access,
        }
    }

    fn spec(pattern: Pattern) -> KernelSpec {
        KernelSpec {
            name: "k-test",
            dims: vec!["n"],
            bufs: vec![
                param("x", Access::Read),
                param("y", Access::Read),
                param("z", Access::Write),
            ],
            scalars: vec![ScalarParam {
                name: "alpha",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern,
        }
    }

    const CFG: RtlConfig = RtlConfig {
        bits: 16,
        frac_bits: 8,
        lanes: 4,
        pipeline: true,
    };

    fn common(src: &str) {
        assert!(src.contains("open Hardcaml"));
        assert!(src.contains("Circuit.create_exn ~name"));
        assert!(src.contains(
            "let verilog () =\n  Rtl.create Verilog [ create () ] |> Rtl.full_hierarchy |> Rope.to_string"
        ));
    }

    #[test]
    fn map() {
        let e = Expr::max(
            Expr::mul(Expr::buf(0), Expr::buf(1)),
            Expr::un(UnOp::Abs, Expr::sub(Expr::buf(0), Expr::c(0.5))),
        );
        let s = spec(Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Sym("n"),
            stores: vec![(2, e)],
        });
        let src = emit_hardcaml(&s, &[("n", 64)], CFG).unwrap();
        common(&src);
        assert!(src.contains("*+") && src.contains("~by:8") && src.contains("negate"));
        assert!(src.contains("of_signed_int ~width:16 (128)"));
        assert!(src.contains("reg spec ~enable:valid") && src.contains("out_z_3"));
        assert!(src.contains("let name = \"k_test\""));
    }

    #[test]
    fn reduce() {
        let s = spec(Pattern::RowReduce {
            rows: Dim::Lit(1),
            cols: Dim::Sym("n"),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::buf(0), Expr::buf(0)),
            out_buf: 2,
            post: vec![(2, Expr::Un(UnOp::Neg, Box::new(Expr::RedVal)))],
        });
        let src = emit_hardcaml(&s, &[("n", 64)], CFG).unwrap();
        common(&src);
        assert!(src.contains("reg_fb spec ~enable:valid ~width ~f:"));
        assert!(src.contains("let width = 22 in"));
        assert!(src.contains("output \"valid_out\" (reg spec (valid &: last))"));
        assert!(src.contains("balanced ( +: )"));
        assert!(emit_hardcaml(&s, &[], CFG).is_err());
    }

    #[test]
    fn dot() {
        let s = spec(Pattern::Gemm {
            m: Dim::Lit(2),
            n: Dim::Lit(2),
            k: Dim::Sym("n"),
            batch: Dim::Lit(1),
            trans_a: false,
            trans_b: false,
            accum: false,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: Some(0),
            epilogue: None,
        });
        let src = emit_hardcaml(&s, &[("n", 64)], CFG).unwrap();
        common(&src);
        assert!(src.contains("let width = 38 in"));
        assert!(src.contains("a3 *+ b3") && src.contains("p_alpha"));
    }

    #[test]
    fn reject() {
        let e = Expr::un(UnOp::Exp, Expr::buf(0));
        let s = spec(Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Lit(1),
            stores: vec![(2, e)],
        });
        assert!(emit_hardcaml(&s, &[], CFG).is_err());
        let bad = RtlConfig { bits: 2, ..CFG };
        assert!(emit_hardcaml(&s, &[], bad).is_err());
    }
}
