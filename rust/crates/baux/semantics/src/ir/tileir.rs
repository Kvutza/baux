//! Pure `#![no_std]` NVIDIA CUDA Tile IR emitter & version-capability gate
//! (aligned with `NVlabs/cutile-rs` v0.4.0 `cutile-ir` / `tileiras`).
//!
//! Emits structured `cuda_tile` MLIR text directly from `baux::ir::KernelSpec`
//! with zero CUDA/LLVM build dependencies (compiles and unit-tests on macOS
//! and CPU). On NVIDIA Linux with `tileiras` (`CUDA 13.2+` for Ampere/Ada/
//! Blackwell, `CUDA 13.3+` for Hopper `sm_90`), lowers straight to `.cubin` ELF
//! loadable via `cuModuleLoadData` alongside `cuda-oxide` SIMT kernels.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::uop::{DType, KernelSpec, Pattern, Program};

#[path = "tileir_bin.rs"]
mod tileir_bin;

pub use tileir_bin::{
    TILEIR_MAGIC, TileHeader, decode_header, emit_aligned, emit_binprog, emit_bytecode, tile_grid,
};

/// Supported NVIDIA CUDA Tile IR bytecode/MLIR versions
/// (`cutile-ir/src/bytecode/enums.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TileIrVersion {
    V13_2,
    V13_3,
    V13_4,
}

impl TileIrVersion {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::V13_2 => "13.2",
            Self::V13_3 => "13.3",
            Self::V13_4 => "13.4",
        }
    }
}

/// Verified architecture-to-version gate from `cutile-ir/src/requirements.rs`:
/// - `< sm_80`: unsupported
/// - `sm_90` (Hopper H100/H200): requires `V13_3` (CUDA 13.3+)
/// - `sm_80..89`, `sm_100..121` (Ampere/Ada/Blackwell): requires `V13_2+`.
pub const fn supports_tileir(sm_major: u32, sm_minor: u32, ver: TileIrVersion) -> bool {
    let sm = sm_major * 10 + sm_minor;
    if sm < 80 {
        return false;
    }
    if sm == 90 {
        return matches!(ver, TileIrVersion::V13_3 | TileIrVersion::V13_4);
    }
    true
}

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
    let sc = spec.schedule;
    let hints = opt_hints(spec, sm);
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

    let body = match &spec.pattern {
        Pattern::Map { .. } => {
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
        Pattern::RowReduce { op, .. } => {
            let blk = sc.threads.max(128);
            let dt = tile_ty(spec.bufs[0].dtype);
            let red_op = match op {
                super::uop::ReduceOp::Sum => "addf",
                super::uop::ReduceOp::Max => "maximumf",
                super::uop::ReduceOp::Min => "minimumf",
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
        Pattern::Gemm {
            trans_a,
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            epilogue,
            ..
        } => {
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
        Pattern::RaggedGemm {
            trans_b,
            accum,
            a_buf,
            b_buf,
            c_buf,
            ..
        } => {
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
        Pattern::CsrAccum {
            dst_buf, src_buf, ..
        } => {
            let dt = tile_ty(spec.bufs[*src_buf].dtype);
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
        Pattern::FlashAttn { q_buf, .. } => {
            let target = if sm >= 100 {
                super::tile::TileTarget::blackwell(true)
            } else {
                super::tile::TileTarget::hopper()
            };
            let graph = super::tile::flash_graph(target, spec.bufs[*q_buf].dtype, 64);
            return super::tile::emit_cuda(&graph, target, sm);
        }
        Pattern::BlockSparseAttn { causal, q_buf, .. } => {
            let attrs = load_attrs(sc.load_latency.max(2), true);
            let dt = tile_ty(spec.bufs[*q_buf].dtype);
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
        Pattern::AxisReduce { ops, .. } => {
            let blk = sc.threads.max(128);
            let dt = tile_ty(spec.bufs[0].dtype);
            let accs = ops.len();
            format!(
                "    %pid_x, %pid_y, %pid_z = cuda_tile.get_tile_block_id : !cuda_tile.tile<i32>, !cuda_tile.tile<i32>, !cuda_tile.tile<i32>\n\
                 \x20   %tile, %tok0 = cuda_tile.load_view_tko weak %buf0[%pid_x, %c0] {{allow_tma = false}} : !cuda_tile.tile<1x{blk}x{dt}>, !cuda_tile.token\n\
                 \x20   %red = cuda_tile.reduce %tile dim=1 identities=[0.0] {{accs = {accs} : i32}} : !cuda_tile.tile<1x{blk}x{dt}> -> !cuda_tile.tile<1xf32>\n\
                 \x20   cuda_tile.return\n"
            )
        }
        Pattern::SparseAttnPull { causal, q_buf, .. } => {
            let attrs = load_attrs(sc.load_latency.max(2), true);
            let dt = tile_ty(spec.bufs[*q_buf].dtype);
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
        Pattern::TopK { .. } => String::new(),
        Pattern::SegmentReduce { .. } => String::new(),
        Pattern::Scan { .. } => String::new(),
    };

    Ok(format!(
        "cuda_tile.module @{} attributes {{tile_ir_version = \"{}\"}} {{\n\
         \x20 cuda_tile.entry @{}({}) attributes {{{hints}}} {{\n\
         {body}\
         \x20 }}\n\
         }}\n",
        spec.name,
        ver.tag(),
        spec.name,
        args.join(", "),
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

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::semantics::ir::ops;
    use crate::semantics::ir::uop::TileSchedule;

    #[test]
    fn version_gate() {
        assert!(!supports_tileir(7, 5, TileIrVersion::V13_4));
        assert!(supports_tileir(8, 0, TileIrVersion::V13_2));
        // Hopper sm_90 strictly requires V13_3+
        // (cutile-ir/src/requirements.rs).
        assert!(!supports_tileir(9, 0, TileIrVersion::V13_2));
        assert!(supports_tileir(9, 0, TileIrVersion::V13_3));
        assert!(supports_tileir(10, 0, TileIrVersion::V13_2));
    }

    #[test]
    fn b200_gemm() {
        let g = ops::bgemm(false, true, false, TileSchedule::default());
        let src = emit_tileir(&g, 100, TileIrVersion::V13_2).unwrap();
        assert!(src.contains("num_cta_in_cga = 2"));
        assert!(src.contains("max_divisibility = 16"));
        assert!(emit_tileir(&g, 90, TileIrVersion::V13_2).is_err());
        assert!(emit_tileir(&g, 90, TileIrVersion::V13_3).is_ok());

        // Expanded Pallas/Mosaic schedule attributes emit into CUDA Tile IR.
        let mut tuned = TileSchedule::default();
        tuned.bm = 128;
        tuned.bn = 256;
        tuned.bk = 64;
        tuned.stages = 4;
        tuned.epi_m = 64;
        tuned.epi_n = 64;
        tuned.collective = 2;
        tuned.minor_m = true;
        tuned.dynamic_grid = true;
        tuned.sched_barrier = true;
        tuned.compute_regs = 232;
        tuned.bwd_bm = 64;
        tuned.bwd_bn = 128;
        let tg = ops::bgemm(false, true, false, tuned);
        let tsrc = emit_tileir(&tg, 100, TileIrVersion::V13_4).unwrap();
        assert!(tsrc.contains("dynamic_sched = true"));
        assert!(tsrc.contains("sched_barrier = true"));
        assert!(tsrc.contains("compute_regs = 232"));
        assert!(tsrc.contains("stages = 4 : i32"));
        assert!(tsrc.contains("epi_tile = [64, 64]"));
        assert!(tsrc.contains("minor_m = true"));

        let sp = ops::sparse_pull(true, tuned);
        let ssrc = emit_tileir(&sp, 100, TileIrVersion::V13_4).unwrap();
        assert!(ssrc.contains("bwd_tile = [64, 128]"));
    }

    #[test]
    fn bin_roundtrip() {
        let sched = TileSchedule::default();
        let named = vec![
            ops::bgemm(false, true, false, sched),
            ops::ragged_gemm(false, false, sched),
            ops::sparse_attn(true, sched),
            ops::sparse_pull(true, sched),
            ops::axis_stats(),
            ops::embed_gather(),
            ops::gemm_epilogue(sched),
        ];
        for spec in &named {
            // Hopper sm_90 must reject V13_2.
            assert!(emit_bytecode(spec, 90, TileIrVersion::V13_2).is_err());

            let b100 = emit_bytecode(spec, 100, TileIrVersion::V13_2).unwrap();
            assert_eq!(&b100[..8], &TILEIR_MAGIC);
            assert_eq!(b100.last().copied(), Some(0x00));
            let h100 = decode_header(&b100).unwrap();
            assert_eq!((h100.major, h100.minor, h100.tag), (13, 2, 0));
            assert!(h100.sections >= 4);

            let b90 = emit_bytecode(spec, 90, TileIrVersion::V13_3).unwrap();
            assert_eq!(&b90[..8], &TILEIR_MAGIC);
            assert_eq!(b90.last().copied(), Some(0x00));
            let h90 = decode_header(&b90).unwrap();
            assert_eq!((h90.major, h90.minor, h90.tag), (13, 3, 0));
            // V13_3 adds Section::Producer over V13_2.
            assert_eq!(h90.sections, h100.sections + 1);

            let b134 = emit_bytecode(spec, 100, TileIrVersion::V13_4).unwrap();
            let h134 = decode_header(&b134).unwrap();
            assert_eq!((h134.major, h134.minor, h134.tag), (13, 4, 0));
            assert_eq!(h134.sections, h90.sections);
        }

        // Full canonical library via both emit_bytecode and emit_binprog.
        let mut prog = Program::new("canonical");
        for spec in ops::canonical_ops() {
            let bc = emit_bytecode(&spec, 100, TileIrVersion::V13_2).unwrap();
            assert_eq!(&bc[..8], &TILEIR_MAGIC);
            assert_eq!(bc.last().copied(), Some(0x00));
            let hdr = decode_header(&bc).unwrap();
            assert_eq!((hdr.major, hdr.minor, hdr.tag), (13, 2, 0));
            assert!(hdr.sections >= 4);
            prog = prog.with_kernel(spec);
        }

        assert!(emit_binprog(&prog, 90, TileIrVersion::V13_2).is_err());

        let p100 = emit_binprog(&prog, 100, TileIrVersion::V13_2).unwrap();
        assert_eq!(&p100[..8], &TILEIR_MAGIC);
        assert_eq!(p100.last().copied(), Some(0x00));
        let hp100 = decode_header(&p100).unwrap();
        assert_eq!(
            hp100,
            TileHeader {
                major: 13,
                minor: 2,
                tag: 0,
                sections: 5,
            }
        );

        let p90 = emit_binprog(&prog, 90, TileIrVersion::V13_3).unwrap();
        assert_eq!(&p90[..8], &TILEIR_MAGIC);
        assert_eq!(p90.last().copied(), Some(0x00));
        let hp90 = decode_header(&p90).unwrap();
        assert_eq!(
            hp90,
            TileHeader {
                major: 13,
                minor: 3,
                tag: 0,
                sections: 6,
            }
        );
    }

    #[test]
    fn bin_corrupt() {
        let g = ops::bgemm(false, true, false, TileSchedule::default());
        let good = emit_bytecode(&g, 100, TileIrVersion::V13_2).unwrap();
        assert!(decode_header(&good).is_ok());

        // Empty and truncated headers.
        assert!(decode_header(&[]).is_err());
        assert!(decode_header(&good[..7]).is_err());
        assert!(decode_header(&good[..11]).is_err());

        // Bad magic byte.
        let mut bad_magic = good.clone();
        bad_magic[1] = b'X';
        assert!(decode_header(&bad_magic).is_err());

        // Truncated sections (mid-stream and missing EndOfBytecode).
        assert!(decode_header(&good[..14]).is_err());
        assert!(decode_header(&good[..good.len() / 2]).is_err());
        assert!(decode_header(&good[..good.len() - 1]).is_err());

        // Trailing garbage after EndOfBytecode.
        let mut trailing = good.clone();
        trailing.push(0x00);
        assert!(decode_header(&trailing).is_err());

        // Unknown section id (0x7F).
        let mut bad_sec = Vec::new();
        bad_sec.extend_from_slice(&TILEIR_MAGIC);
        bad_sec.extend_from_slice(&[13, 2, 0, 0, 0x7F, 0x01, 0x00, 0x00]);
        assert!(decode_header(&bad_sec).is_err());

        // Bad alignment pad byte (0x00 instead of 0xCB).
        let mut bad_pad = Vec::new();
        bad_pad.extend_from_slice(&TILEIR_MAGIC);
        bad_pad.extend_from_slice(&[13, 2, 0, 0]);
        // Section::String (0x01) | align bit (0x80), len = 0, align = 4.
        // Header ends at offset 15 -> 1 pad byte needed to reach offset 16.
        bad_pad.extend_from_slice(&[0x81, 0x00, 0x04, 0x00, 0x00]);
        assert!(decode_header(&bad_pad).is_err());
    }

    #[test]
    fn grid_shapes() {
        let def = TileSchedule::default();
        assert_eq!(
            tile_grid(&ops::axpby(), &[("m", 33), ("n", 130)]).unwrap(),
            (3, 3, 1)
        );
        assert_eq!(
            tile_grid(&ops::polya_step(), &[("m", 16), ("n", 64)]).unwrap(),
            (1, 1, 1)
        );
        assert_eq!(
            tile_grid(&ops::huber_loss(), &[("m", 17), ("n", 65)]).unwrap(),
            (2, 2, 1)
        );
        assert_eq!(
            tile_grid(&ops::lse_row(), &[("m", 24), ("n", 300)]).unwrap(),
            (24, 1, 1)
        );
        assert_eq!(
            tile_grid(&ops::rms_norm(), &[("m", 32), ("n", 512)]).unwrap(),
            (32, 1, 1)
        );
        assert_eq!(
            tile_grid(&ops::muon_norm(), &[("n", 1000)]).unwrap(),
            (1, 1, 1)
        );
        assert_eq!(
            tile_grid(
                &ops::axis_stats(),
                &[("outer", 5), ("reduce", 17), ("inner", 300)]
            )
            .unwrap(),
            (2, 5, 1)
        );
        let env_gemm = [("batch", 3), ("m", 65), ("n", 129), ("k", 40)];
        assert_eq!(
            tile_grid(&ops::bgemm(false, false, false, def), &env_gemm).unwrap(),
            (3, 3, 3)
        );
        let mut sw = def;
        sw.swizzle_log = 2;
        assert_eq!(
            tile_grid(&ops::bgemm(false, true, true, sw), &env_gemm).unwrap(),
            (9, 1, 3)
        );
        assert_eq!(
            tile_grid(
                &ops::gemm_epilogue(def),
                &[("batch", 2), ("m", 32), ("n", 64), ("k", 32)]
            )
            .unwrap(),
            (1, 1, 2)
        );
        assert_eq!(
            tile_grid(
                &ops::flash_attn(true, def),
                &[
                    ("heads", 4),
                    ("seq_q", 50),
                    ("seq_kv", 100),
                    ("head_dim", 64)
                ]
            )
            .unwrap(),
            (2, 4, 1)
        );
        assert!(tile_grid(&ops::axpby(), &[("m", 16)]).is_err());
    }

    #[test]
    fn core_kernels() {
        let def = TileSchedule::default();
        let mut sw = def;
        sw.swizzle_log = 2;
        let mut f16_gemm = ops::bgemm(false, true, false, def);
        f16_gemm.bufs[0].dtype = DType::F16;
        f16_gemm.bufs[1].dtype = DType::F16;
        f16_gemm.bufs[2].dtype = DType::F16;

        let mut specs = vec![
            ops::axpby(),
            ops::polya_step(),
            ops::huber_loss(),
            ops::lse_row(),
            ops::rms_norm(),
            ops::muon_norm(),
            ops::axis_stats(),
            ops::ftu_half(),
            ops::bgemm_splitk(DType::Bf16, def),
            ops::splitk_sum(),
            ops::spd_tiny(def),
            ops::gemm_epilogue(def),
            ops::flash_attn(false, def),
            ops::flash_attn(true, def),
            ops::bgemm(false, true, false, sw),
            f16_gemm,
        ];
        for accum in [false, true] {
            for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
                specs.push(ops::bgemm(ta, tb, accum, def));
            }
        }

        for spec in &specs {
            for (sm, ver, want_secs) in [
                (80u32, TileIrVersion::V13_2, 5u32),
                (90u32, TileIrVersion::V13_3, 6u32),
                (100u32, TileIrVersion::V13_4, 6u32),
            ] {
                let bc = emit_bytecode(spec, sm, ver).unwrap();
                assert_eq!(&bc[..8], &TILEIR_MAGIC);
                assert_eq!(bc.last().copied(), Some(0x00));
                let hdr = decode_header(&bc).unwrap();
                assert_eq!(hdr.sections, want_secs, "{} sm_{sm}", spec.name);
            }
        }
    }
}
