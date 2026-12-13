//! Structured `cuda_tile` MLIR text emitter for `baux::ir::KernelSpec`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::tile;
use super::super::uop::{DType, KernelSpec, Pattern, Program, ReduceOp};
use super::version::{TileIrVersion, supports_tileir};

const fn tile_ty(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::Bf16 => "bf16",
        DType::Fp8E4M3 => "f8E4M3FN",
        DType::Fp8E5M2 => "f8E5M2",
        DType::Fp4E2M1 => "f4E2M1FN",
        DType::U32 => "i32",
        DType::I32 => "i32",
    }
}

/// Emit NVIDIA CUDA Tile IR hints attribute string (`occupancy`,
/// `num_cta_in_cga`, `max_divisibility`) tuned for `sm` (`80`, `90`, `100`,
/// `120`).
fn opt_hints(spec: &KernelSpec, sm: u32) -> String {
    let sc = spec.schedule;
    let cga = if sc.collective > 1 {
        sc.collective.min(2)
    } else if sm >= 100
        && matches!(
            spec.pattern,
            Pattern::Gemm { .. } | Pattern::RaggedGemm { .. }
        )
    {
        2u32
    } else {
        1u32
    };
    let occ = match spec.pattern {
        Pattern::FlashAttn { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. }
        | Pattern::SmallSpd { .. } => 2u32,
        _ => 1u32,
    };
    let mut parts = Vec::new();
    parts.push(format!("occupancy = {occ}"));
    if cga > 1 {
        parts.push(format!("num_cta_in_cga = {cga}"));
    }
    if sc.dynamic_grid {
        parts.push(String::from("dynamic_sched = true"));
    }
    if sc.sched_barrier {
        parts.push(String::from("sched_barrier = true"));
    }
    if sc.compute_regs > 0 {
        parts.push(format!("compute_regs = {}", sc.compute_regs));
    }
    if sc.wg_m {
        parts.push(String::from("wg_m = true"));
    }
    parts.push(String::from("max_divisibility = 16"));
    format!("optimization_hints = <sm_{sm} = {{{}}}>", parts.join(", "))
}

fn load_attrs(latency: u32, allow_tma: bool) -> String {
    let tma = if allow_tma { "true" } else { "false" };
    if latency > 0 {
        format!("{{allow_tma = {tma}, latency = {} : i32}}", latency.min(10))
    } else {
        format!("{{allow_tma = {tma}}}")
    }
}

fn entry_args(spec: &KernelSpec) -> String {
    let mut args = Vec::new();
    for (i, b) in spec.bufs.iter().enumerate() {
        args.push(format!("%buf{i}: !cuda_tile.ptr<{}>", tile_ty(b.dtype)));
    }
    for d in &spec.dims {
        args.push(format!("%dim_{d}: !cuda_tile.tile<i32>"));
    }
    for p in &spec.scalars {
        args.push(format!(
            "%p_{}: !cuda_tile.tile<{}>",
            p.name,
            tile_ty(p.dtype)
        ));
    }
    args.join(", ")
}

fn body_map(spec: &KernelSpec) -> String {
    let sc = spec.schedule;
    let vw = sc.vec_width.max(1);
    let tile_n = sc.threads.saturating_mul(vw).max(64);
    let attrs = load_attrs(sc.load_latency, false);
    let dt = tile_ty(spec.bufs[0].dtype);
    format!(
        "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
         \x20   %view_in = cuda_tile.make_tensor_view %buf0 : !cuda_tile.ptr<{dt}> -> !cuda_tile.tensor_view<?x{dt}, strides=[1]>\n\
         \x20   %part_in = cuda_tile.make_partition_view %view_in : !cuda_tile.partition_view<tile=({tile_n}), !cuda_tile.tensor_view<?x{dt}, strides=[1]>>\n\
         \x20   %val, %tok0 = cuda_tile.load_view_tko weak %part_in[%pid_x] {attrs} : !cuda_tile.tile<{tile_n}x{dt}>, !cuda_tile.token\n\
         \x20   %tok1 = cuda_tile.store_view_tko weak %val, %part_in[%pid_x] : !cuda_tile.token\n\
         \x20   cuda_tile.return\n"
    )
}

fn body_rowred(spec: &KernelSpec, op: ReduceOp) -> String {
    let blk = spec.schedule.threads.max(128);
    let dt = tile_ty(spec.bufs[0].dtype);
    let red_op = match op {
        ReduceOp::Sum => "addf",
        ReduceOp::Max => "maximumf",
        ReduceOp::Min => "minimumf",
    };
    format!(
        "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
         \x20   %view = cuda_tile.make_tensor_view %buf0 : !cuda_tile.ptr<{dt}> -> !cuda_tile.tensor_view<?x?x{dt}, strides=[?, 1]>\n\
         \x20   %part = cuda_tile.make_partition_view %view : !cuda_tile.partition_view<tile=(1x{blk}), !cuda_tile.tensor_view<?x?x{dt}, strides=[?, 1]>>\n\
         \x20   %row, %tok0 = cuda_tile.load_view_tko weak %part[%pid_x, %c0] {{allow_tma = false}} : !cuda_tile.tile<1x{blk}x{dt}>, !cuda_tile.token\n\
         \x20   %red = cuda_tile.reduce %row dim=1 identities=[0.0] {{op = \"{red_op}\"}} : !cuda_tile.tile<1x{blk}x{dt}> -> !cuda_tile.tile<1xf32>\n\
         \x20   cuda_tile.return\n"
    )
}

fn body_gemm(spec: &KernelSpec) -> String {
    let Pattern::Gemm {
        trans_a,
        trans_b,
        accum,
        a_buf,
        b_buf,
        c_buf,
        epilogue,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected Gemm");
    };
    let sc = spec.schedule;
    let sw = 1u32 << sc.swizzle_log.min(3);
    let sk = sc.split_k.max(1);
    let st = sc.stages.max(1);
    let has_ep = epilogue.is_some();
    let attrs = load_attrs(sc.load_latency.max(2), true);
    let (bm, bn, bk) = (sc.bm.max(16), sc.bn.max(16), sc.bk.max(16));
    let em = if sc.epi_m > 0 { sc.epi_m } else { bm };
    let en = if sc.epi_n > 0 { sc.epi_n } else { bn };
    let mm = sc.minor_m;
    let (ta, tb, tc) = (
        tile_ty(spec.bufs[*a_buf].dtype),
        tile_ty(spec.bufs[*b_buf].dtype),
        tile_ty(spec.bufs[*c_buf].dtype),
    );
    format!(
        "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
         \x20   %va = cuda_tile.make_tensor_view %buf{a_buf} : !cuda_tile.ptr<{ta}> -> !cuda_tile.tensor_view<?x?x{ta}, strides=[?, 1]>\n\
         \x20   %vb = cuda_tile.make_tensor_view %buf{b_buf} : !cuda_tile.ptr<{tb}> -> !cuda_tile.tensor_view<?x?x{tb}, strides=[?, 1]>\n\
         \x20   %vc = cuda_tile.make_tensor_view %buf{c_buf} : !cuda_tile.ptr<{tc}> -> !cuda_tile.tensor_view<?x?x{tc}, strides=[?, 1]>\n\
         \x20   %pa = cuda_tile.make_partition_view %va : !cuda_tile.partition_view<tile=({bm}x{bk}), !cuda_tile.tensor_view<?x?x{ta}, strides=[?, 1]>>\n\
         \x20   %pb = cuda_tile.make_partition_view %vb : !cuda_tile.partition_view<tile=({bk}x{bn}), !cuda_tile.tensor_view<?x?x{tb}, strides=[?, 1]>>\n\
         \x20   %pc = cuda_tile.make_partition_view %vc : !cuda_tile.partition_view<tile=({em}x{en}), !cuda_tile.tensor_view<?x?x{tc}, strides=[?, 1]>>\n\
         \x20   %ta, %tok_a = cuda_tile.load_view_tko weak %pa[%pid_y, %c0] {attrs} : !cuda_tile.tile<{bm}x{bk}x{ta}>, !cuda_tile.token\n\
         \x20   %tb, %tok_b = cuda_tile.load_view_tko weak %pb[%c0, %pid_x] {attrs} : !cuda_tile.tile<{bk}x{bn}x{tb}>, !cuda_tile.token\n\
         \x20   %acc = cuda_tile.mmaf %ta, %tb, %zero {{trans_a = {trans_a}, trans_b = {trans_b}, accum = {accum}, swizzle_m = {sw}, minor_m = {mm}, stages = {st} : i32, epi_tile = [{em}, {en}], split_k = {sk}, epilogue = {has_ep}}} : !cuda_tile.tile<{bm}x{bk}x{ta}>, !cuda_tile.tile<{bk}x{bn}x{tb}>, !cuda_tile.tile<{bm}x{bn}xf32> -> !cuda_tile.tile<{bm}x{bn}xf32>\n\
         \x20   %tok_c = cuda_tile.store_view_tko weak %acc, %pc[%pid_y, %pid_x] : !cuda_tile.token\n\
         \x20   cuda_tile.return\n"
    )
}

fn body_ragged(spec: &KernelSpec) -> String {
    let Pattern::RaggedGemm {
        trans_b,
        accum,
        a_buf,
        b_buf,
        c_buf,
        ..
    } = &spec.pattern
    else {
        unreachable!("expected RaggedGemm");
    };
    let sc = spec.schedule;
    let attrs = load_attrs(sc.load_latency.max(2), true);
    let (bm, bn, bk) = (sc.bm.max(16), sc.bn.max(16), sc.bk.max(16));
    let (ta, tb, tc) = (
        tile_ty(spec.bufs[*a_buf].dtype),
        tile_ty(spec.bufs[*b_buf].dtype),
        tile_ty(spec.bufs[*c_buf].dtype),
    );
    format!(
        "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
         \x20   %va = cuda_tile.make_tensor_view %buf{a_buf} {{assume_div_by = 16}} : !cuda_tile.ptr<{ta}> -> !cuda_tile.tensor_view<?x?x{ta}, strides=[?, 1]>\n\
         \x20   %vb = cuda_tile.make_tensor_view %buf{b_buf} {{assume_div_by = 16}} : !cuda_tile.ptr<{tb}> -> !cuda_tile.tensor_view<?x?x{tb}, strides=[?, 1]>\n\
         \x20   %ta, %tok_a = cuda_tile.load_view_tko weak %va[%pid_y, %c0] {attrs} : !cuda_tile.tile<{bm}x{bk}x{ta}>, !cuda_tile.token\n\
         \x20   %tb, %tok_b = cuda_tile.load_view_tko weak %vb[%c0, %pid_x] {attrs} : !cuda_tile.tile<{bk}x{bn}x{tb}>, !cuda_tile.token\n\
         \x20   %acc = cuda_tile.mmaf %ta, %tb, %zero {{trans_b = {trans_b}, accum = {accum}}} : !cuda_tile.tile<{bm}x{bk}x{ta}>, !cuda_tile.tile<{bk}x{bn}x{tb}>, !cuda_tile.tile<{bm}x{bn}xf32> -> !cuda_tile.tile<{bm}x{bn}x{tc}>\n\
         \x20   %tok_c = cuda_tile.store_view_tko weak %acc, %buf{c_buf}[%pid_y, %pid_x] : !cuda_tile.token\n\
         \x20   cuda_tile.return\n"
    )
}

fn body_csr(spec: &KernelSpec, dst_buf: usize, src_buf: usize, ver: TileIrVersion) -> String {
    let dt = tile_ty(spec.bufs[src_buf].dtype);
    let op_ld = if ver >= TileIrVersion::V13_3 {
        "cuda_tile.load_gather_tko"
    } else {
        "cuda_tile.load_ptr_tko"
    };
    let op_st = if ver >= TileIrVersion::V13_3 {
        "cuda_tile.store_scatter_tko"
    } else {
        "cuda_tile.store_ptr_tko"
    };
    format!(
        "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
         \x20   %src, %tok0 = {op_ld} weak %buf{src_buf}[%pid_x] : !cuda_tile.tile<128x{dt}>, !cuda_tile.token\n\
         \x20   %tok1 = {op_st} weak %src, %buf{dst_buf}[%pid_x] : !cuda_tile.token\n\
         \x20   cuda_tile.return\n"
    )
}

fn body_sparse(spec: &KernelSpec, causal: bool, q_buf: usize) -> String {
    let sc = spec.schedule;
    let attrs = load_attrs(sc.load_latency.max(2), true);
    let dt = tile_ty(spec.bufs[q_buf].dtype);
    let gf = sc.group_fuse.max(1);
    let bm = sc.bm.max(32);
    let bn = sc.bn.max(32);
    let st = sc.stages.max(1);
    format!(
        "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
         \x20   %q, %tok_q = cuda_tile.load_view_tko weak %buf{q_buf}[%pid_y, %pid_x] {attrs} : !cuda_tile.tile<{bm}x64x{dt}>, !cuda_tile.token\n\
         \x20   cuda_tile.for %blk in (%c0 to %dim_sel_k step %c1) {{causal = {causal}, group_fuse = {gf} : i32, stages = {st} : i32}} {{\n\
         \x20     %s = cuda_tile.mmaf %q, %k_blk, %zero {{trans_b = true}} : !cuda_tile.tile<{bm}x64x{dt}>, !cuda_tile.tile<{bn}x64x{dt}>, !cuda_tile.tile<{bm}x{bn}xf32> -> !cuda_tile.tile<{bm}x{bn}xf32>\n\
         \x20     %m = cuda_tile.reduce %s dim=1 identities=[0.0] {{op = \"maximumf\"}} : !cuda_tile.tile<{bm}x{bn}xf32> -> !cuda_tile.tile<{bm}xf32>\n\
         \x20     %o = cuda_tile.mmaf %p_blk, %v_blk, %o_acc : !cuda_tile.tile<{bm}x{bn}x{dt}>, !cuda_tile.tile<{bn}x64x{dt}>, !cuda_tile.tile<{bm}x64xf32> -> !cuda_tile.tile<{bm}x64xf32>\n\
         \x20   }}\n\
         \x20   cuda_tile.return\n"
    )
}

fn body_pull(spec: &KernelSpec, causal: bool, q_buf: usize) -> String {
    let sc = spec.schedule;
    let attrs = load_attrs(sc.load_latency.max(2), true);
    let dt = tile_ty(spec.bufs[q_buf].dtype);
    let gf = sc.group_fuse.max(1);
    let bm = sc.bwd_bm.max(32);
    let bn = sc.bwd_bn.max(32);
    let st = sc.stages.max(1);
    format!(
        "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
         \x20   %q, %tok_q = cuda_tile.load_view_tko weak %buf{q_buf}[%pid_y, %pid_x] {attrs} : !cuda_tile.tile<{bm}x64x{dt}>, !cuda_tile.token\n\
         \x20   cuda_tile.for %blk in (%c0 to %dim_seq_kv step %c{bn}) {{causal = {causal}, group_fuse = {gf} : i32, stages = {st} : i32, bwd_tile = [{bm}, {bn}], phase_split = true}} {{\n\
         \x20     %s = cuda_tile.mmaf %q, %k, %zero {{trans_b = true}} : !cuda_tile.tile<{bm}x64x{dt}>, !cuda_tile.tile<{bn}x64x{dt}>, !cuda_tile.tile<{bm}x{bn}xf32> -> !cuda_tile.tile<{bm}x{bn}xf32>\n\
         \x20     %dp = cuda_tile.mmaf %do, %v, %zero {{trans_b = true}} : !cuda_tile.tile<{bm}x64x{dt}>, !cuda_tile.tile<{bn}x64x{dt}>, !cuda_tile.tile<{bm}x{bn}xf32> -> !cuda_tile.tile<{bm}x{bn}xf32>\n\
         \x20     %dq = cuda_tile.mmaf %ds, %k, %dq_acc : !cuda_tile.tile<{bm}x{bn}x{dt}>, !cuda_tile.tile<{bn}x64x{dt}>, !cuda_tile.tile<{bm}x64xf32> -> !cuda_tile.tile<{bm}x64xf32>\n\
         \x20   }}\n\
         \x20   cuda_tile.return\n"
    )
}

fn body_text(spec: &KernelSpec, ver: TileIrVersion) -> String {
    match &spec.pattern {
        Pattern::Map { .. } => body_map(spec),
        Pattern::RowReduce { op, .. } => body_rowred(spec, *op),
        Pattern::Gemm { .. } => body_gemm(spec),
        Pattern::RaggedGemm { .. } => body_ragged(spec),
        Pattern::CsrAccum {
            dst_buf, src_buf, ..
        } => body_csr(spec, *dst_buf, *src_buf, ver),
        Pattern::BlockSparseAttn { mask, q_buf, .. } => body_sparse(spec, mask.masked(), *q_buf),
        Pattern::AxisReduce { ops, .. } => {
            let blk = spec.schedule.threads.max(128);
            let dt = tile_ty(spec.bufs[0].dtype);
            let accs = ops.len();
            format!(
                "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
                 \x20   %tile, %tok0 = cuda_tile.load_view_tko weak %buf0[%pid_x, %c0] {{allow_tma = false}} : !cuda_tile.tile<1x{blk}x{dt}>, !cuda_tile.token\n\
                 \x20   %red = cuda_tile.reduce %tile dim=1 identities=[0.0] {{accs = {accs} : i32}} : !cuda_tile.tile<1x{blk}x{dt}> -> !cuda_tile.tile<1xf32>\n\
                 \x20   cuda_tile.return\n"
            )
        }
        Pattern::SparseAttnPull { mask, q_buf, .. } => body_pull(spec, mask.masked(), *q_buf),
        Pattern::SmallSpd { steps, .. } => format!(
            "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
             \x20   %g, %tok_g = cuda_tile.load_view_tko weak %buf0[%pid_x, %c0] {{allow_tma = true}} : !cuda_tile.tile<32x32xf32>, !cuda_tile.token\n\
             \x20   cuda_tile.for %it in (%c0 to %c{} step %c1) {{\n\
             \x20     %qs = cuda_tile.mmaf %q, %g, %zero : !cuda_tile.tile<32x32xf32>, !cuda_tile.tile<32x32xf32>, !cuda_tile.tile<32x32xf32> -> !cuda_tile.tile<32x32xf32>\n\
             \x20     %a = cuda_tile.mmaf %qs, %q, %zero {{trans_b = true}} : !cuda_tile.tile<32x32xf32>, !cuda_tile.tile<32x32xf32>, !cuda_tile.tile<32x32xf32> -> !cuda_tile.tile<32x32xf32>\n\
             \x20   }}\n\
             \x20   cuda_tile.return\n",
            steps.expr_in(&spec.dims)
        ),
        Pattern::FlashAttn { .. }
        | Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. }
        | Pattern::Sink4 { .. }
        | Pattern::MhcUpd { .. } => String::new(),
    }
}

/// Emit one `KernelSpec` as verified NVIDIA `cuda_tile` IR (`sm` =
/// `10*maj+min`).
pub fn emit_tileir(spec: &KernelSpec, sm: u32, ver: TileIrVersion) -> Result<String, String> {
    spec.validate()?;
    if matches!(spec.pattern, Pattern::TopK { .. }) {
        return Err(format!(
            "{}: top_k pattern targets CPU reference / Metal 4 / CUDA TileIR binary directly; TileIR text emission pending",
            spec.name
        ));
    }
    let (maj, min) = (sm / 10, sm % 10);
    if !supports_tileir(maj, min, ver) {
        return Err(format!(
            "{}: sm_{sm} requires newer CUDA Tile IR than {}",
            spec.name,
            ver.tag()
        ));
    }
    if let Pattern::FlashAttn { q_buf, .. } = &spec.pattern {
        let target = if sm >= 100 {
            tile::TileTarget::blackwell(true)
        } else {
            tile::TileTarget::hopper()
        };
        let graph = tile::flash_graph(target, spec.bufs[*q_buf].dtype, 64);
        return tile::emit_cuda(&graph, target, sm);
    }
    let hints = opt_hints(spec, sm);
    let args = entry_args(spec);
    let body = body_text(spec, ver);
    Ok(format!(
        "cuda_tile.module @{} attributes {{tile_ir_version = \"{}\"}} {{\n\
         \x20 cuda_tile.entry @{}({}) attributes {{{hints}}} {{\n\
         {body}\
         \x20 }}\n\
         }}\n",
        spec.name,
        ver.tag(),
        spec.name,
        args,
    ))
}

/// Emit every kernel in `prog` as a CUDA Tile IR translation unit.
pub fn emit_program(prog: &Program, sm: u32, ver: TileIrVersion) -> Result<String, String> {
    let mut out = String::new();
    for k in &prog.kernels {
        out.push_str(&emit_tileir(k, sm, ver)?);
        out.push('\n');
    }
    Ok(out)
}
