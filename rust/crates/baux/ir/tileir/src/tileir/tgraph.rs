//! Direct binary `.tileir` bytecode emitter from a solved [`TileGraph`].
//!
//! Lowers the 6 composable [`TileOp`] primitives (`AsyncCopy`, `Mma`,
//! `Reduce`, `Map`, `Cast`, `Relayout`) and [`StageLoop`] directly through
//! `BodyWriter` into real NVIDIA TileIR bytecode compiled by `tileiras`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::super::layout::MemorySpace;
use super::super::tile::{self, TileGraph, TileOp, TileVal};
use super::super::uop::{BinOp, DType, Dim, Expr, UnOp};
use super::arith;
use super::decode;
use super::pool::{ModuleState, WireType};
use super::section;
use super::version;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

fn shape_i64(ty: &tile::TileType) -> Vec<i64> {
    if ty.shape.is_empty() {
        vec![1]
    } else {
        ty.shape.iter().map(|&d| d as i64).collect()
    }
}

fn shape_i32(ty: &tile::TileType) -> Vec<i32> {
    if ty.shape.is_empty() {
        vec![1]
    } else {
        ty.shape.iter().map(|&d| d as i32).collect()
    }
}

struct GraphState {
    /// SSA value IDs for each `TileVal` (Global entries hold kernel arg index).
    ssa: Vec<Option<u64>>,
    /// Global `TileVal` -> kernel arg pointer index.
    arg_idx: Vec<Option<u64>>,
    /// First scalar parameter kernel arg index.
    param_base: u64,
    /// Number of scalar parameters.
    num_params: usize,
    /// Current memory ordering token.
    tok: u64,
}

fn max_param(ops: &[TileOp]) -> usize {
    fn in_expr(e: &Expr) -> usize {
        match e {
            Expr::Param(i) => i + 1,
            Expr::Un(_, a) | Expr::Load(_, a) => in_expr(a),
            Expr::Bin(_, a, b) | Expr::Let(_, a, b) => in_expr(a).max(in_expr(b)),
            Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
                in_expr(a).max(in_expr(b)).max(in_expr(c))
            }
            _ => 0,
        }
    }
    let mut m = 0usize;
    for op in ops {
        match op {
            TileOp::Map { expr, .. } => m = m.max(in_expr(expr)),
            TileOp::RangeLoop { roles, .. } | TileOp::StageLoop { roles, .. } => {
                for (_, b) in roles {
                    m = m.max(max_param(b));
                }
            }
            TileOp::WarpMap(roles) => {
                for (_, b) in roles {
                    m = m.max(max_param(b));
                }
            }
            TileOp::ProfileRegion { body, .. } => m = m.max(max_param(body)),
            _ => {}
        }
    }
    m
}

fn emit_gun(w: &mut BodyWriter<'_>, op: UnOp, x: u64, shape: &[i64], ty: &WireType) -> u64 {
    match op {
        UnOp::Neg => w.emit_unaryf(Opcode::NegF, x, ty),
        UnOp::Abs => w.emit_unaryf(Opcode::AbsF, x, ty),
        UnOp::Sqrt => w.emit_unaryf(Opcode::Sqrt, x, ty),
        UnOp::Rsqrt => w.emit_unaryf(Opcode::Rsqrt, x, ty),
        UnOp::Exp => {
            let log2e = w.splat_f32(core::f32::consts::LOG2_E, shape);
            let sc = w.emit_binf(Opcode::MulF, x, log2e, ty);
            w.emit_unaryf(Opcode::Exp2, sc, ty)
        }
        UnOp::Log => w.emit_unaryf(Opcode::Log, x, ty),
        UnOp::Tanh => w.emit_unaryf(Opcode::TanH, x, ty),
        UnOp::ToF32 | UnOp::ToF16 => x,
    }
}

fn emit_gbin(w: &mut BodyWriter<'_>, op: BinOp, x: u64, y: u64, ty: &WireType) -> u64 {
    let code = match op {
        BinOp::Add => Opcode::AddF,
        BinOp::Sub => Opcode::SubF,
        BinOp::Mul => Opcode::MulF,
        BinOp::Div => Opcode::DivF,
        BinOp::Max => Opcode::MaxF,
        BinOp::Min => Opcode::MinF,
    };
    w.emit_binf(code, x, y, ty)
}

fn emit_gexpr(
    w: &mut BodyWriter<'_>,
    e: &Expr,
    in_vals: &[u64],
    param_base: u64,
    shape: &[i64],
) -> u64 {
    let ty = WireType::Tile(TypeTag::F32, shape.into());
    match e {
        Expr::ConstF32(v) => w.splat_f32(*v, shape),
        Expr::ConstU32(v) => w.splat_f32(*v as f32, shape),
        Expr::BufElem(i) | Expr::BufRowCol(i) => in_vals[*i],
        Expr::Param(i) => w.bcast_scalar(param_base + *i as u64, TypeTag::F32, shape),
        Expr::Un(op, a) => {
            let x = emit_gexpr(w, a, in_vals, param_base, shape);
            emit_gun(w, *op, x, shape, &ty)
        }
        Expr::Bin(op, a, b) => {
            let x = emit_gexpr(w, a, in_vals, param_base, shape);
            let y = emit_gexpr(w, b, in_vals, param_base, shape);
            emit_gbin(w, *op, x, y, &ty)
        }
        Expr::Fma(a, b, c) => {
            let x = emit_gexpr(w, a, in_vals, param_base, shape);
            let y = emit_gexpr(w, b, in_vals, param_base, shape);
            let z = emit_gexpr(w, c, in_vals, param_base, shape);
            w.emit_fma(x, y, z, &ty)
        }
        _ => w.splat_f32(0.0, shape),
    }
}

fn load_global(w: &mut BodyWriter<'_>, g: &TileGraph, st: &mut GraphState, v: TileVal) -> u64 {
    let ptr = st.arg_idx[v.0 as usize].expect("global tile arg");
    let ty = g.ty(v);
    let sh = shape_i64(ty);
    let tile = shape_i32(ty);
    let (tv, strides) = if sh.len() == 2 {
        let r = w.const_i32(sh[0] as i32);
        let c = w.const_i32(sh[1] as i32);
        (
            w.view_2d(ptr, TypeTag::F32, r, c),
            vec![wire::DYNAMIC_DIM, 1],
        )
    } else {
        let n = w.const_i32(sh[0] as i32);
        (w.view_1d(ptr, TypeTag::F32, n), vec![1])
    };
    let dsh = vec![wire::DYNAMIC_DIM; sh.len()];
    let pv = w.part_view(
        tv,
        &tile,
        TypeTag::F32,
        &dsh,
        &strides,
        Some(wire::PAD_ZERO),
    );
    let c0 = w.const_i32(0);
    let idxs = vec![c0; sh.len()];
    let (val, tok1) = w.load_view(
        pv,
        &idxs,
        st.tok,
        &WireType::Tile(TypeTag::F32, sh),
        true,
        1,
    );
    st.tok = tok1;
    val
}

fn store_global(
    w: &mut BodyWriter<'_>,
    g: &TileGraph,
    st: &mut GraphState,
    dst: TileVal,
    val: u64,
) {
    let ptr = st.arg_idx[dst.0 as usize].expect("global tile arg");
    let ty = g.ty(dst);
    let sh = shape_i64(ty);
    let tile = shape_i32(ty);
    let (tv, strides) = if sh.len() == 2 {
        let r = w.const_i32(sh[0] as i32);
        let c = w.const_i32(sh[1] as i32);
        (
            w.view_2d(ptr, TypeTag::F32, r, c),
            vec![wire::DYNAMIC_DIM, 1],
        )
    } else {
        let n = w.const_i32(sh[0] as i32);
        (w.view_1d(ptr, TypeTag::F32, n), vec![1])
    };
    let dsh = vec![wire::DYNAMIC_DIM; sh.len()];
    let pv = w.part_view(tv, &tile, TypeTag::F32, &dsh, &strides, None);
    let c0 = w.const_i32(0);
    let idxs = vec![c0; sh.len()];
    st.tok = w.store_view(val, pv, &idxs, st.tok);
}

fn ensure_val(w: &mut BodyWriter<'_>, g: &TileGraph, st: &mut GraphState, v: TileVal) -> u64 {
    if let Some(id) = st.ssa[v.0 as usize] {
        return id;
    }
    let ty = g.ty(v);
    let id = if ty.space == MemorySpace::Global {
        load_global(w, g, st, v)
    } else if ty.name == "m_i" {
        w.splat_f32(-1.0e30, &shape_i64(ty))
    } else {
        w.zero_tile(DType::F32, &shape_i64(ty))
    };
    st.ssa[v.0 as usize] = Some(id);
    id
}

fn bcast_to(w: &mut BodyWriter<'_>, val: u64, src_sh: &[i64], dst_sh: &[i64]) -> u64 {
    if src_sh == dst_sh {
        return val;
    }
    let mut cur = val;
    if src_sh.len() == 1 && dst_sh.len() == 2 {
        let reshaped = if src_sh[0] == dst_sh[0] {
            vec![src_sh[0], 1]
        } else {
            vec![1, src_sh[0]]
        };
        cur = w.emit_reshape(cur, &WireType::Tile(TypeTag::F32, reshaped));
    }
    w.emit_bcast(cur, &WireType::Tile(TypeTag::F32, dst_sh.into()))
}

#[allow(clippy::too_many_arguments)]
fn emit_gmma(
    w: &mut BodyWriter<'_>,
    g: &TileGraph,
    st: &mut GraphState,
    dst: TileVal,
    lhs: TileVal,
    rhs: TileVal,
    acc: Option<TileVal>,
    trans: (bool, bool),
) {
    let mut a = ensure_val(w, g, st, lhs);
    let mut b = ensure_val(w, g, st, rhs);
    let mut ash = shape_i64(g.ty(lhs));
    let mut bsh = shape_i64(g.ty(rhs));
    if trans.0 && ash.len() == 2 {
        ash.swap(0, 1);
        a = w.emit_permute(a, &[1, 0], &WireType::Tile(TypeTag::F32, ash.clone()));
    }
    if trans.1 && bsh.len() == 2 {
        bsh.swap(0, 1);
        b = w.emit_permute(b, &[1, 0], &WireType::Tile(TypeTag::F32, bsh.clone()));
    }
    let am = arith::to_mma(w, a, TypeTag::TF32, &ash);
    let bm = arith::to_mma(w, b, TypeTag::TF32, &bsh);
    let dsh = shape_i64(g.ty(dst));
    let c = match acc {
        Some(av) => ensure_val(w, g, st, av),
        None => w.zero_tile(DType::F32, &dsh),
    };
    let out = w.emit_mmaf(am, bm, c, &WireType::Tile(TypeTag::F32, dsh));
    st.ssa[dst.0 as usize] = Some(out);
}

fn resolve_trip(dim: Dim, env: &[(&str, u32)]) -> Result<u32, String> {
    match dim {
        Dim::Lit(n) => Ok(n),
        Dim::Sym(s) => env
            .iter()
            .find(|(k, _)| *k == s)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("missing trip_dim '{s}'")),
        Dim::Var(i) => env
            .get(i as usize)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("missing trip_dim var {i}")),
    }
}

fn emit_leaf(
    w: &mut BodyWriter<'_>,
    g: &TileGraph,
    st: &mut GraphState,
    op: &TileOp,
    env: &[(&str, u32)],
) -> Result<(), String> {
    match op {
        TileOp::AsyncCopy { src, dst, .. } | TileOp::Relayout { src, dst } => {
            let sv = ensure_val(w, g, st, *src);
            if g.ty(*dst).space == MemorySpace::Global {
                store_global(w, g, st, *dst, sv);
            } else {
                st.ssa[dst.0 as usize] = Some(sv);
            }
        }
        TileOp::Mma {
            dst,
            lhs,
            rhs,
            acc,
            trans_a,
            trans_b,
            ..
        } => emit_gmma(w, g, st, *dst, *lhs, *rhs, *acc, (*trans_a, *trans_b)),
        TileOp::Reduce { dst, src, axis, op } => {
            let sv = ensure_val(w, g, st, *src);
            let dsh = shape_i64(g.ty(*dst));
            st.ssa[dst.0 as usize] = Some(w.emit_reduce(sv, *axis as u64, &dsh, *op, DType::F32));
        }
        TileOp::Map { dst, inputs, expr } => {
            let dsh = shape_i64(g.ty(*dst));
            let ivals: Vec<u64> = inputs
                .iter()
                .map(|&v| {
                    let id = ensure_val(w, g, st, v);
                    bcast_to(w, id, &shape_i64(g.ty(v)), &dsh)
                })
                .collect();
            st.ssa[dst.0 as usize] = Some(emit_gexpr(w, expr, &ivals, st.param_base, &dsh));
        }
        TileOp::Cast { dst, src, .. } | TileOp::RemoteSend { src, dst, .. } => {
            st.ssa[dst.0 as usize] = Some(ensure_val(w, g, st, *src));
        }
        TileOp::ProfileRegion { body, .. } => {
            for sub in body {
                emit_leaf(w, g, st, sub, env)?;
            }
        }
        TileOp::WarpMap(roles) => {
            for (_, body) in roles {
                for sub in body {
                    emit_leaf(w, g, st, sub, env)?;
                }
            }
        }
        TileOp::Gather { .. } => {
            return Err(format!("{}: TileIR Gather not yet lowered", g.name));
        }
        TileOp::Select { .. } => {
            return Err(format!("{}: TileIR Select not yet lowered", g.name));
        }
        TileOp::RangeLoop { .. } => {
            return Err(format!("{}: TileIR RangeLoop not yet lowered", g.name));
        }
        TileOp::StageLoop {
            trip_dim,
            step,
            roles,
            ..
        } => {
            let trip = resolve_trip(*trip_dim, env)?;
            let mut iv = 0u32;
            while iv < trip {
                for (_, body) in roles {
                    for sub in body {
                        emit_leaf(w, g, st, sub, env)?;
                    }
                }
                iv += (*step).max(1);
            }
        }
    }
    Ok(())
}

fn assemble_mod(
    state: &ModuleState,
    ver: version::TileIrVersion,
    prod_idx: u64,
    func_sec: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    decode::write_header(&mut out, ver);
    wire::write_section(&mut out, wire::Section::Func, func_sec, 8);
    section::write_consts(&mut out, &state.consts);
    section::write_debug(&mut out, &state.debug);
    section::write_types(&mut out, &state.types, ver);
    section::write_strings(&mut out, &state.strings);
    if ver >= version::TileIrVersion::V13_3 {
        let mut prod = Vec::new();
        wire::write_varint(&mut prod, prod_idx);
        wire::write_section(&mut out, wire::Section::Producer, &prod, 1);
    }
    out.push(wire::Section::EndOfBytecode.code());
    out
}

/// Emit a solved [`TileGraph`] directly to real binary `.tileir` bytecode for
/// `tileiras` on NVIDIA Ada/Hopper/Blackwell GPUs.
pub fn emit_tilegraph(
    g: &TileGraph,
    target: tile::TileTarget,
    sm: u32,
    ver: version::TileIrVersion,
    env: &[(&str, u32)],
) -> Result<Vec<u8>, String> {
    if !version::supports_tileir(sm / 10, sm % 10, ver) {
        return Err(format!("{}: sm_{sm} unsupported on {}", g.name, ver.tag()));
    }
    let sol = tile::solve_layouts(g, target)?;
    let regs = tile::check_regs(g, target)?;
    let occ = target.max_occupancy(sol.shared_plan.total_bytes, regs.peak_regs);

    let mut state = ModuleState::new(ver);
    let prod_idx = state.strings.intern(wire::PRODUCER);
    state.strings.intern(&format!("sm_{sm}"));
    state.types.intern(&WireType::Scalar(TypeTag::I32));

    let mut inputs = Vec::new();
    let mut arg_idx = vec![None; g.values.len()];
    for (idx, ty) in g.values.iter().enumerate() {
        if ty.space == MemorySpace::Global {
            arg_idx[idx] = Some(inputs.len() as u64);
            inputs.push(WireType::PtrTile(TypeTag::F32, Vec::new()));
        }
    }
    let param_base = inputs.len() as u64;
    let num_params = max_param(&g.ops);
    for _ in 0..num_params {
        inputs.push(WireType::Tile(TypeTag::F32, Vec::new()));
    }
    let arg_count = inputs.len() as u64;
    let name_idx = state.strings.intern(g.name);
    let sig_idx = state.types.intern(&WireType::Func {
        inputs,
        results: Vec::new(),
    });

    let mut func_sec = Vec::new();
    wire::write_varint(&mut func_sec, 1);
    wire::write_varint(&mut func_sec, name_idx);
    wire::write_varint(&mut func_sec, sig_idx);
    func_sec.push(wire::FLAG_KERNEL | wire::FLAG_HINTS);
    let di_idx = state.begin_fn();
    wire::write_varint(&mut func_sec, di_idx);
    section::write_occ(&mut func_sec, &mut state, sm, u64::from(occ), 1);

    let mut bw = BodyWriter::new(&mut state, arg_count, sm, 1);
    let tok0 = bw.make_token();
    let mut gs = GraphState {
        ssa: vec![None; g.values.len()],
        arg_idx,
        param_base,
        num_params,
        tok: tok0,
    };
    for op in &g.ops {
        emit_leaf(&mut bw, g, &mut gs, op, env)?;
    }
    bw.emit_return();
    wire::write_varint(&mut func_sec, bw.buf.len() as u64);
    func_sec.extend_from_slice(&bw.buf);
    wire::align_pos(&mut func_sec, 8);
    let _ = gs.num_params;
    Ok(assemble_mod(&state, ver, prod_idx, &func_sec))
}

pub(super) fn emit_spec(
    w: &mut BodyWriter<'_>,
    _g: &TileGraph,
    spec: &super::super::uop::KernelSpec,
    pid: [u64; 3],
    tok0: u64,
) -> bool {
    use super::super::uop::Pattern;
    match &spec.pattern {
        Pattern::Map { .. } => super::map::emit_map(w, spec, pid[0], pid[1], tok0),
        Pattern::Gemm { .. } => super::gemm::emit_gemm(w, spec, pid[0], pid[1], pid[2], tok0),
        Pattern::RowReduce { .. } => super::rowred::emit_rowred(w, spec, pid[0], tok0),
        Pattern::FlashAttn { .. } => super::attn::emit_attn(w, spec, pid[0], pid[1], tok0),
        _ => return false,
    }
    true
}
