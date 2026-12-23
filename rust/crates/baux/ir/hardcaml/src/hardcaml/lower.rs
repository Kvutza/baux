use super::super::uop::{Dim, KernelSpec, Pattern};
use super::emit::{
    RtlConfig, acc, buf, clocked, clog2, close, dim, flash, gemm, list, map, open, reduce, scalar,
    stage, stream, tree,
};
use alloc::string::String;
use alloc::vec::Vec;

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
            mask,
            ..
        } => flash(
            spec,
            cfg,
            env,
            (&[*head_dim, *seq_q, *seq_kv], mask.masked()),
        ),
        Pattern::RaggedGemm { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::SparseAttnPull { .. }
        | Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::SmallSpd { .. }
        | Pattern::Sink4 { .. }
        | Pattern::MhcUpd { .. } => Err(format!(
            "{}: dynamic ragged/block-sparse/axis-reduce pattern has no static Hardcaml RTL form",
            spec.name
        )),
    }
}
