//! Binary `.tileir` module assembly, validation, and pattern dispatch.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{Expr, KernelSpec, Pattern, Program};
use super::decode::write_header;
use super::pool::{ModuleState, WireType};
use super::section;
use super::version::{TileIrVersion, supports_tileir};
use super::wire::{self, Section, TypeTag};
use super::writer::BodyWriter;

fn emit_dense(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid: [u64; 3], tok0: u64) -> bool {
    match &spec.pattern {
        Pattern::Map { .. } => super::map::emit_map(w, spec, pid[0], pid[1], tok0),
        Pattern::Gemm { .. } => super::gemm::emit_gemm(w, spec, pid[0], pid[1], pid[2], tok0),
        Pattern::RowReduce { .. } => super::rowred::emit_rowred(w, spec, pid[0], tok0),
        Pattern::AxisReduce { .. } => super::axisred::emit_axisred(w, spec, pid[0], pid[1], tok0),
        Pattern::FlashAttn { .. } => super::attn::emit_attn(w, spec, pid[0], pid[1], tok0),
        Pattern::RaggedGemm { .. } => super::ragged::emit_ragged(w, spec, pid[0], pid[1], tok0),
        Pattern::CsrAccum { .. } => super::csr::emit_csr(w, spec, pid[0], pid[1], tok0),
        Pattern::BlockSparseAttn { .. } => {
            super::sparse::emit_sparse(w, spec, pid[0], pid[1], tok0);
        }
        Pattern::SparseAttnPull { .. }
        | Pattern::SmallSpd { .. }
        | Pattern::Sink4 { .. }
        | Pattern::MhcUpd { .. }
        | Pattern::TopK { .. }
        | Pattern::SegmentReduce { .. }
        | Pattern::Scan { .. } => return false,
    }
    true
}

fn emit_special(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid: [u64; 3], tok0: u64) {
    match &spec.pattern {
        Pattern::SparseAttnPull { .. } => {
            super::pull::emit_pull(w, spec, pid[0], pid[1], pid[2], tok0);
        }
        Pattern::SmallSpd { .. } => super::spd::emit_spd(w, spec, pid[0], tok0),
        Pattern::Sink4 { .. } => super::sink4::emit_sink4(w, spec, pid[0], tok0),
        Pattern::MhcUpd { .. } => super::mhcupd::emit_mhcupd(w, spec, pid[0], pid[1], pid[2], tok0),
        Pattern::TopK { .. } => super::topk::emit_topk(w, spec, pid[0], tok0),
        Pattern::SegmentReduce { .. } => super::segment::emit_segment(w, spec, pid[0], tok0),
        Pattern::Scan { .. } => super::scan::emit_scan(w, spec, pid[0], tok0),
        Pattern::Map { .. }
        | Pattern::Gemm { .. }
        | Pattern::RowReduce { .. }
        | Pattern::AxisReduce { .. }
        | Pattern::FlashAttn { .. }
        | Pattern::RaggedGemm { .. }
        | Pattern::CsrAccum { .. }
        | Pattern::BlockSparseAttn { .. } => unreachable!("handled by emit_dense"),
    }
}

fn emit_body(w: &mut BodyWriter<'_>, spec: &KernelSpec, sm: u32) {
    let (pid_x, pid_y, pid_z) = w.block_id();
    let tok0 = w.make_token();
    let pid = [pid_x, pid_y, pid_z];
    let target = if sm >= 100 {
        super::super::tile::TileTarget::blackwell(false)
    } else if sm >= 90 {
        super::super::tile::TileTarget::hopper()
    } else {
        super::super::tile::TileTarget::ada()
    };
    if let Ok(Some(tg)) = super::super::tile::lower_spec(spec, &[], target)
        && super::tgraph::emit_spec(w, &tg, spec, pid, tok0)
    {
        w.emit_return();
        return;
    }
    if !emit_dense(w, spec, pid, tok0) {
        emit_special(w, spec, pid, tok0);
    }
    w.emit_return();
}

fn write_funcs(
    out: &mut Vec<u8>,
    state: &mut ModuleState,
    specs: &[&KernelSpec],
    sm: u32,
    dim_div: u64,
) {
    if specs.is_empty() {
        return;
    }
    let mut w = Vec::new();
    wire::write_varint(&mut w, specs.len() as u64);
    for &spec in specs {
        let name_idx = state.strings.intern(spec.name);
        let mut inputs = Vec::with_capacity(spec.bufs.len() + spec.dims.len() + spec.scalars.len());
        for b in &spec.bufs {
            inputs.push(WireType::PtrTile(wire::dtype_tag(b.dtype), Vec::new()));
        }
        for _ in &spec.dims {
            inputs.push(WireType::Tile(TypeTag::I32, Vec::new()));
        }
        for p in &spec.scalars {
            inputs.push(WireType::Tile(wire::dtype_tag(p.dtype), Vec::new()));
        }
        let arg_count = inputs.len() as u64;
        let sig_idx = state.types.intern(&WireType::Func {
            inputs,
            results: Vec::new(),
        });

        wire::write_varint(&mut w, name_idx);
        wire::write_varint(&mut w, sig_idx);
        w.push(wire::FLAG_KERNEL | wire::FLAG_HINTS);
        let di_idx = state.begin_fn();
        wire::write_varint(&mut w, di_idx);
        section::write_hints(&mut w, state, spec, sm);

        let mut bw = BodyWriter::new(state, arg_count, sm, dim_div);
        emit_body(&mut bw, spec, sm);
        let body = bw.buf;
        wire::write_varint(&mut w, body.len() as u64);
        w.extend_from_slice(&body);
    }
    wire::align_pos(&mut w, 8);
    wire::write_section(out, Section::Func, &w, 8);
}

fn check_const(e: &Expr, name: &str) -> Result<(), String> {
    match e {
        Expr::ConstU32(v) if *v > i32::MAX as u32 => Err(format!(
            "{name}: ConstU32({v}) exceeds TileIR signed i32::MAX"
        )),
        Expr::Load(_, idx) => check_const(idx, name),
        Expr::Un(_, x) => check_const(x, name),
        Expr::Bin(_, a, b) => {
            check_const(a, name)?;
            check_const(b, name)
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            check_const(a, name)?;
            check_const(b, name)?;
            check_const(c, name)
        }
        Expr::Let(_, rhs, body) => {
            check_const(rhs, name)?;
            check_const(body, name)
        }
        _ => Ok(()),
    }
}

fn check_spec(spec: &KernelSpec) -> Result<(), String> {
    spec.validate()?;
    match &spec.pattern {
        Pattern::Map { stores, .. } => {
            for (_, e) in stores {
                check_const(e, spec.name)?;
            }
        }
        Pattern::RowReduce { map_in, post, .. } => {
            check_const(map_in, spec.name)?;
            for (_, e) in post {
                check_const(e, spec.name)?;
            }
        }
        Pattern::AxisReduce { map_in, .. } => {
            for e in map_in {
                check_const(e, spec.name)?;
            }
        }
        Pattern::Gemm {
            epilogue: Some(e), ..
        } => check_const(e, spec.name)?,
        _ => {}
    }
    Ok(())
}

fn emit_module(
    specs: &[&KernelSpec],
    sm: u32,
    ver: TileIrVersion,
    dim_div: u64,
) -> Result<Vec<u8>, String> {
    let (maj, min) = (sm / 10, sm % 10);
    if !supports_tileir(maj, min, ver) {
        let label = specs.first().map_or("program", |s| s.name);
        return Err(format!(
            "{label}: sm_{sm} requires newer CUDA Tile IR than {}",
            ver.tag()
        ));
    }
    for &spec in specs {
        check_spec(spec)?;
    }

    let mut state = ModuleState::new(ver);
    let prod_idx = state.strings.intern(wire::PRODUCER);
    let arch_key = format!("sm_{sm}");
    state.strings.intern(&arch_key);
    state.strings.intern("occupancy");
    state.strings.intern("num_cta_in_cga");
    state.strings.intern("max_divisibility");
    state.types.intern(&WireType::Scalar(TypeTag::I32));

    let mut out = Vec::new();
    write_header(&mut out, ver);
    write_funcs(&mut out, &mut state, specs, sm, dim_div);
    section::write_consts(&mut out, &state.consts);
    section::write_debug(&mut out, &state.debug);
    section::write_types(&mut out, &state.types, ver);
    section::write_strings(&mut out, &state.strings);
    if ver >= TileIrVersion::V13_3 {
        let mut prod = Vec::new();
        wire::write_varint(&mut prod, prod_idx);
        wire::write_section(&mut out, Section::Producer, &prod, 1);
    }
    out.push(Section::EndOfBytecode.code());
    Ok(out)
}

/// Emit one `KernelSpec` as verified binary `.tileir` bytecode (`sm` =
/// `10*maj+min`) with optional power-of-two dimension/stride divisibility hints
/// (`dim_div` in `{1, 2, 4, 8, 16}`) to unlock Hopper/Blackwell TMA paths.
pub fn emit_aligned(
    spec: &KernelSpec,
    sm: u32,
    ver: TileIrVersion,
    dim_div: u64,
) -> Result<Vec<u8>, String> {
    let clamped = if dim_div >= 2 && dim_div.is_power_of_two() {
        dim_div.min(16)
    } else {
        1
    };
    emit_module(&[spec], sm, ver, clamped)
}

/// Emit one `KernelSpec` as verified binary `.tileir` bytecode (`sm` =
/// `10*maj+min`).
pub fn emit_bytecode(spec: &KernelSpec, sm: u32, ver: TileIrVersion) -> Result<Vec<u8>, String> {
    emit_module(&[spec], sm, ver, 1)
}

/// Emit every kernel in `prog` into a unified binary `.tileir` module.
pub fn emit_binprog(prog: &Program, sm: u32, ver: TileIrVersion) -> Result<Vec<u8>, String> {
    let refs: Vec<&KernelSpec> = prog.kernels.iter().collect();
    emit_module(&refs, sm, ver, 1)
}
