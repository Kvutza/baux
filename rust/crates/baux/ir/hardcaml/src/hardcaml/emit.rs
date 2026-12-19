use super::super::uop::{Dim, Expr, KernelSpec, ReduceOp};
pub(crate) use super::expr::{RtlConfig, Site, buf, clog2, dim, ident, lanes, lower, scalar};
use alloc::string::String;
use alloc::vec::Vec;

pub(crate) fn open(o: &mut String, name: &str, cfg: RtlConfig, note: &str) {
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

pub(crate) fn tree(o: &mut String) {
    o.push_str(
        "let rec balanced f = function\n  | [] -> invalid_arg \"empty tree\"\n  | [ x ] -> x\n  | xs -> balanced f (pair_up f xs)\n\nand pair_up f = function\n  | a :: b :: rest -> f a b :: pair_up f rest\n  | xs -> xs\n\n",
    );
}

pub(crate) fn close(o: &mut String) {
    o.push_str(
        "\nlet verilog () =\n  Rtl.create Verilog [ create () ] |> Rtl.full_hierarchy |> Rope.to_string\n",
    );
}

fn decls(o: &mut String, ins: &[String], w: u32) {
    for n in ins {
        o.push_str(&format!("  let {n} = input \"{n}\" {w} in\n"));
    }
}

pub(crate) fn clocked(o: &mut String) {
    o.push_str("  let clock = input \"clock\" 1 and clear = input \"clear\" 1 in\n");
    o.push_str("  let spec = Reg_spec.create ~clock ~clear () in\n");
}

pub(crate) fn stream(o: &mut String) {
    o.push_str("  let valid = input \"valid\" 1 in\n");
    o.push_str("  let first = input \"first\" 1 and last = input \"last\" 1 in\n");
}

pub(crate) fn stage(o: &mut String, pipe: bool) {
    if pipe {
        o.push_str(
            "  let valid, first, last = (reg spec valid, reg spec first, reg spec last) in\n",
        );
    }
}

pub(crate) fn list(name: &str, items: &[String], o: &mut String) {
    o.push_str(&format!("  let {name} = [\n"));
    for x in items {
        o.push_str(&format!("    {x};\n"));
    }
    o.push_str("  ] in\n");
}

pub(crate) fn acc(o: &mut String, upd: &str) {
    o.push_str(&format!(
        "  let acc = reg_fb spec ~enable:valid ~width ~f:(fun previous -> mux2 first chunk ({upd})) in\n"
    ));
}

pub(crate) fn map(
    spec: &KernelSpec,
    cfg: RtlConfig,
    stores: &[(usize, Expr)],
) -> Result<String, String> {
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

pub(crate) fn reduce(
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

pub(crate) fn gemm(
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

pub(crate) fn flash(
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
