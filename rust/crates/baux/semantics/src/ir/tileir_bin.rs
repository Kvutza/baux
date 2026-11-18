//! Pure `#![no_std]` `#![forbid(unsafe_code)]` NVIDIA CUDA Tile IR binary
//! `.tileir` bytecode writer and header verifier matching `NVlabs/cutile-rs`
//! v0.4.0 (`cutile-ir/src/bytecode/`).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::LOG2_E;
use core::mem;

use super::super::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, Program, ReduceOp, Shape, TileSchedule,
    UnOp,
};
use super::{TileIrVersion, supports_tileir};

/// 8-byte Tile IR bytecode file magic (`cutile-ir/src/bytecode/enums.rs`).
pub const TILEIR_MAGIC: [u8; 8] = [0x7F, b'T', b'i', b'l', b'e', b'I', b'R', 0x00];

/// Alignment padding sentinel (`cutile-ir/src/bytecode/enums.rs`).
const ALIGN_BYTE: u8 = 0xCB;

/// MLIR `ShapedType::kDynamic` marker (`cutile-ir/src/ir/types.rs`).
const DYNAMIC_DIM: i64 = i64::MIN;

/// Producer identifier embedded in `Section::Producer` (`V13_3+`).
const PRODUCER: &str = "baux-tileir";

/// Debug table unknown-location tag (`DebugTag::Unknown = 0`).
const DEBUG_UNKNOWN: u8 = 0x00;

/// Kernel entry flag (`FunctionFlag::KindKernel = 0x02`).
const FLAG_KERNEL: u8 = 0x02;

/// Optimization hints flag (`FunctionFlag::HasOptimizationHints = 0x04`).
const FLAG_HINTS: u8 = 0x04;

/// PartitionView zero-padding tag (`PaddingValue::Zero = 0`).
const PAD_ZERO: u8 = 0;

/// Default 2D tile rows for `Pattern::Map`.
const MAP_TM: u32 = 16;

/// Default 2D tile cols for `Pattern::Map`.
const MAP_TN: u32 = 64;

/// Head-dimension tile width for `Pattern::FlashAttn`.
const ATTN_DTILE: u32 = 64;

/// Comparison predicates (`cutile-ir/src/ir/attr.rs`).
const PRED_EQ: u64 = 0;
const PRED_LT: u64 = 2;
const PRED_LE: u64 = 3;
const PRED_GT: u64 = 4;
const PRED_GE: u64 = 5;

/// Integer division rounding modes (`cutile-ir/src/ir/attr.rs`).
const ROUND_ZERO: u64 = 1;
const ROUND_POSINF: u64 = 3;

/// Decoded Tile IR bytecode header and validated section count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileHeader {
    pub major: u8,
    pub minor: u8,
    pub tag: u16,
    pub sections: u32,
}

/// Bytecode section identifiers (`cutile-ir/src/bytecode/enums.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    EndOfBytecode,
    String,
    Func,
    Debug,
    Constant,
    Type,
    Global,
    Producer,
}

impl Section {
    const fn code(self) -> u8 {
        match self {
            Self::EndOfBytecode => 0x00,
            Self::String => 0x01,
            Self::Func => 0x02,
            Self::Debug => 0x03,
            Self::Constant => 0x04,
            Self::Type => 0x05,
            Self::Global => 0x06,
            Self::Producer => 0x07,
        }
    }

    const fn from_code(byte: u8) -> Option<Self> {
        match byte {
            0x00 => Some(Self::EndOfBytecode),
            0x01 => Some(Self::String),
            0x02 => Some(Self::Func),
            0x03 => Some(Self::Debug),
            0x04 => Some(Self::Constant),
            0x05 => Some(Self::Type),
            0x06 => Some(Self::Global),
            0x07 => Some(Self::Producer),
            _ => None,
        }
    }
}

/// Frozen Tile IR type tags (`cutile-ir/src/bytecode/enums.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum TypeTag {
    I1,
    I32,
    F16,
    BF16,
    F32,
    TF32,
    F8E4M3FN,
    F8E5M2,
    Pointer,
    Tile,
    TensorView,
    PartitionView,
    Func,
    Token,
    F4E2M1FN,
}

impl TypeTag {
    const fn code(self) -> u64 {
        match self {
            Self::I1 => 0,
            Self::I32 => 3,
            Self::F16 => 5,
            Self::BF16 => 6,
            Self::F32 => 7,
            Self::TF32 => 8,
            Self::F8E4M3FN => 10,
            Self::F8E5M2 => 11,
            Self::Pointer => 12,
            Self::Tile => 13,
            Self::TensorView => 14,
            Self::PartitionView => 15,
            Self::Func => 16,
            Self::Token => 17,
            Self::F4E2M1FN => 19,
        }
    }
}

/// Frozen Tile IR attribute tags (`cutile-ir/src/bytecode/enums.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttrTag {
    Integer,
    Float,
    Bool,
    DivBy,
    Dictionary,
    OptHints,
}

impl AttrTag {
    const fn code(self) -> u64 {
        match self {
            Self::Integer => 1,
            Self::Float => 2,
            Self::Bool => 3,
            Self::DivBy => 8,
            Self::Dictionary => 10,
            Self::OptHints => 11,
        }
    }
}

/// Frozen Tile IR opcodes (`cutile-ir/src/bytecode/opcode.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Opcode {
    AbsF,
    AddF,
    AddI,
    AndI,
    Assume,
    Broadcast,
    CmpF,
    CmpI,
    Constant,
    Continue,
    DivF,
    DivI,
    Exp,
    Exp2,
    Fma,
    For,
    FToF,
    FToI,
    GetTileBlockId,
    Iota,
    IToF,
    LoadPtrTko,
    LoadViewTko,
    Log,
    MakePartitionView,
    MakeTensorView,
    MakeToken,
    MaxF,
    MaxI,
    MinF,
    MinI,
    MmaF,
    MulF,
    MulI,
    NegF,
    Offset,
    Permute,
    Reduce,
    RemI,
    Reshape,
    Return,
    Rsqrt,
    Select,
    Sqrt,
    StorePtrTko,
    StoreViewTko,
    SubF,
    SubI,
    TanH,
    Yield,
}

impl Opcode {
    const fn code(self) -> u64 {
        match self {
            Self::AbsF => 0x00,
            Self::AddF => 0x02,
            Self::AddI => 0x03,
            Self::AndI => 0x04,
            Self::Assume => 0x06,
            Self::Broadcast => 0x0B,
            Self::CmpF => 0x0E,
            Self::CmpI => 0x0F,
            Self::Constant => 0x10,
            Self::Continue => 0x11,
            Self::DivF => 0x14,
            Self::DivI => 0x15,
            Self::Exp => 0x17,
            Self::Exp2 => 0x18,
            Self::Fma => 0x28,
            Self::For => 0x29,
            Self::FToF => 0x2A,
            Self::FToI => 0x2B,
            Self::GetTileBlockId => 0x30,
            Self::Iota => 0x3A,
            Self::IToF => 0x3B,
            Self::LoadPtrTko => 0x3D,
            Self::LoadViewTko => 0x3E,
            Self::Log => 0x3F,
            Self::MakePartitionView => 0x42,
            Self::MakeTensorView => 0x43,
            Self::MakeToken => 0x44,
            Self::MaxF => 0x45,
            Self::MaxI => 0x46,
            Self::MinF => 0x47,
            Self::MinI => 0x48,
            Self::MmaF => 0x49,
            Self::MulF => 0x4C,
            Self::MulI => 0x4E,
            Self::NegF => 0x4F,
            Self::Offset => 0x51,
            Self::Permute => 0x53,
            Self::Reduce => 0x58,
            Self::RemI => 0x5A,
            Self::Reshape => 0x5B,
            Self::Return => 0x5C,
            Self::Rsqrt => 0x5D,
            Self::Select => 0x5F,
            Self::Sqrt => 0x64,
            Self::StorePtrTko => 0x65,
            Self::StoreViewTko => 0x66,
            Self::SubF => 0x67,
            Self::SubI => 0x68,
            Self::TanH => 0x6A,
            Self::Yield => 0x6D,
        }
    }
}

const fn version_triple(ver: TileIrVersion) -> (u8, u8, u16) {
    match ver {
        TileIrVersion::V13_2 => (13, 2, 0),
        TileIrVersion::V13_3 => (13, 3, 0),
        TileIrVersion::V13_4 => (13, 4, 0),
    }
}

const fn dtype_tag(dt: DType) -> TypeTag {
    match dt {
        DType::F32 => TypeTag::F32,
        DType::F16 => TypeTag::F16,
        DType::Bf16 => TypeTag::BF16,
        DType::Fp8E4M3 => TypeTag::F8E4M3FN,
        DType::Fp8E5M2 => TypeTag::F8E5M2,
        DType::Fp4E2M1 => TypeTag::F4E2M1FN,
        DType::U32 | DType::I32 => TypeTag::I32,
    }
}

const fn is_float(dt: DType) -> bool {
    matches!(
        dt,
        DType::F32 | DType::F16 | DType::Bf16 | DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1
    )
}

const fn ceil_div(a: u32, b: u32) -> u32 {
    if a == 0 || b == 0 { 0 } else { a.div_ceil(b) }
}

fn gemm_tile(sc: TileSchedule) -> (u32, u32, u32) {
    let bm = sc.bm.clamp(16, 256).next_power_of_two();
    let bn = sc.bn.clamp(16, 256).next_power_of_two();
    let bk = sc.bk.clamp(16, 128).next_power_of_two();
    (bm, bn, bk)
}

fn ragged_tile(sc: TileSchedule) -> (u32, u32, u32) {
    let bm = sc.bm.clamp(16, 64).next_power_of_two();
    let bn = sc.bn.clamp(16, 64).next_power_of_two();
    let bk = sc.bk.clamp(16, 32).next_power_of_two();
    (bm, bn, bk)
}

fn red_blk(sc: TileSchedule) -> u32 {
    sc.threads.clamp(64, 1024).next_power_of_two()
}

fn map_tile(sc: TileSchedule) -> (u32, u32) {
    if sc.bm >= 16 && sc.bn >= 128 {
        (
            sc.bm.min(64).next_power_of_two(),
            sc.bn.min(256).next_power_of_two(),
        )
    } else {
        (MAP_TM, MAP_TN)
    }
}

fn axis_blk(sc: TileSchedule) -> u32 {
    sc.threads.clamp(32, 256).next_power_of_two()
}

fn attn_tile(sc: TileSchedule) -> (u32, u32, u32) {
    let bm = sc.bm.clamp(16, 64).next_power_of_two();
    let bn = sc.bn.clamp(16, 64).next_power_of_two();
    (bm, bn, ATTN_DTILE)
}

fn sparse_tile(sc: TileSchedule) -> u32 {
    sc.bm.clamp(16, 32).next_power_of_two()
}

fn pull_outer(spec: &KernelSpec) -> u32 {
    let Pattern::SparseAttnPull {
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        ..
    } = &spec.pattern
    else {
        return sparse_tile(spec.schedule);
    };
    let dense = *sel_buf == *cnt_buf && spec.bufs.len() >= 10;
    let qk = mma_pair(spec.bufs[*q_buf].dtype, spec.bufs[*k_buf].dtype);
    let dov = mma_pair(spec.bufs[*do_buf].dtype, spec.bufs[*v_buf].dtype);
    if dense && qk != TypeTag::TF32 && dov != TypeTag::TF32 {
        spec.schedule.bm.clamp(16, 64).next_power_of_two()
    } else {
        sparse_tile(spec.schedule)
    }
}

/// Compute the exact CUDA Tile IR launch grid `(gx, gy, gz)` matching the
/// lowered kernel emitted by [`emit_bytecode`].
pub fn tile_grid(spec: &KernelSpec, env: &[(&str, u32)]) -> Result<(u32, u32, u32), String> {
    spec.validate()?;
    let sc = spec.schedule;
    match &spec.pattern {
        Pattern::Map { rows, cols, .. } => {
            let m = rows.resolve_in(&spec.dims, env)?;
            let n = cols.resolve_in(&spec.dims, env)?;
            let (tm, tn) = map_tile(sc);
            Ok((ceil_div(n, tn), ceil_div(m, tm), 1))
        }
        Pattern::Gemm { m, n, batch, .. } => {
            let (bm, bn, _) = gemm_tile(sc);
            let mv = m.resolve_in(&spec.dims, env)?;
            let nv = n.resolve_in(&spec.dims, env)?;
            let nb = batch.resolve_in(&spec.dims, env)?;
            let tm = ceil_div(mv, bm);
            let tn = ceil_div(nv, bn);
            if sc.swizzle_log == 0 {
                Ok((tn, tm, nb))
            } else {
                Ok((tm.saturating_mul(tn), 1, nb))
            }
        }
        Pattern::RowReduce { rows, .. } => Ok((rows.resolve_in(&spec.dims, env)?, 1, 1)),
        Pattern::AxisReduce { outer, inner, .. } => {
            let blk = axis_blk(sc);
            Ok((
                ceil_div(inner.resolve_in(&spec.dims, env)?, blk),
                outer.resolve_in(&spec.dims, env)?,
                1,
            ))
        }
        Pattern::FlashAttn { seq_q, heads, .. } => {
            let (bm, _, _) = attn_tile(sc);
            Ok((
                ceil_div(seq_q.resolve_in(&spec.dims, env)?, bm),
                heads.resolve_in(&spec.dims, env)?,
                1,
            ))
        }
        Pattern::RaggedGemm {
            experts, tokens, n, ..
        } => {
            let (bm, bn, _) = ragged_tile(sc);
            let tv = tokens.resolve_in(&spec.dims, env)?;
            let ev = experts.resolve_in(&spec.dims, env)?;
            let gy = tv
                .min(ceil_div(tv, bm).saturating_add(ev.saturating_sub(1)))
                .max(1);
            Ok((ceil_div(n.resolve_in(&spec.dims, env)?, bn), gy, 1))
        }
        Pattern::BlockSparseAttn { seq_q, heads, .. } => {
            let td = sparse_tile(sc);
            Ok((
                ceil_div(seq_q.resolve_in(&spec.dims, env)?, td),
                heads.resolve_in(&spec.dims, env)?,
                1,
            ))
        }
        Pattern::SparseAttnPull {
            seq_q,
            seq_kv,
            heads,
            kv_heads,
            ..
        } => {
            let td = pull_outer(spec);
            let gx = ceil_div(seq_q.resolve_in(&spec.dims, env)?, td)
                .max(ceil_div(seq_kv.resolve_in(&spec.dims, env)?, td));
            let gy = heads
                .resolve_in(&spec.dims, env)?
                .max(kv_heads.resolve_in(&spec.dims, env)?);
            Ok((gx, gy, 2))
        }
        Pattern::CsrAccum { slots, width, .. } => Ok((
            ceil_div(width.resolve_in(&spec.dims, env)?, 32),
            slots.resolve_in(&spec.dims, env)?,
            1,
        )),
        Pattern::SmallSpd { batch, .. } => Ok((batch.resolve_in(&spec.dims, env)?, 1, 1)),
        Pattern::TopK { rows, .. } => Ok((rows.resolve_in(&spec.dims, env)?, 1, 1)),
        Pattern::SegmentReduce { segments, .. } => {
            Ok((segments.resolve_in(&spec.dims, env)?, 1, 1))
        }
        Pattern::Scan { rows, .. } => Ok((rows.resolve_in(&spec.dims, env)?, 1, 1)),
    }
}

fn write_varint(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn read_byte(data: &[u8], pos: &mut usize) -> Result<u8, String> {
    let b = *data
        .get(*pos)
        .ok_or_else(|| String::from("unexpected end of tileir bytecode"))?;
    *pos += 1;
    Ok(b)
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut out: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        let b = read_byte(data, pos)?;
        if shift == 63 && (b & 0x7F) > 1 {
            return Err(String::from("tileir varint overflow"));
        }
        out |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift > 63 {
            return Err(String::from("tileir varint overflow"));
        }
    }
}

fn write_svarint(buf: &mut Vec<u8>, val: i64) {
    let v = val as u64;
    let enc = (v << 1) ^ ((val >> 63) as u64);
    write_varint(buf, enc);
}

fn put_u32(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

fn put_i32(buf: &mut Vec<u8>, val: i32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

fn put_i64(buf: &mut Vec<u8>, val: i64) {
    buf.extend_from_slice(&val.to_le_bytes());
}

fn put_u64(buf: &mut Vec<u8>, val: u64) {
    buf.extend_from_slice(&val.to_le_bytes());
}

fn patch_u32(buf: &mut [u8], pos: usize, val: u32) {
    buf[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
}

fn patch_u64(buf: &mut [u8], pos: usize, val: u64) {
    buf[pos..pos + 8].copy_from_slice(&val.to_le_bytes());
}

fn align_pos(buf: &mut Vec<u8>, align: usize) {
    if align < 2 {
        return;
    }
    let pad = (align - (buf.len() % align)) % align;
    for _ in 0..pad {
        buf.push(ALIGN_BYTE);
    }
}

fn write_header(out: &mut Vec<u8>, ver: TileIrVersion) {
    let (major, minor, tag) = version_triple(ver);
    out.extend_from_slice(&TILEIR_MAGIC);
    out.push(major);
    out.push(minor);
    out.extend_from_slice(&tag.to_le_bytes());
}

fn write_section(out: &mut Vec<u8>, sec: Section, payload: &[u8], align: u64) {
    let mut id = sec.code() & 0x7F;
    if align > 1 {
        id |= 0x80;
    }
    out.push(id);
    write_varint(out, payload.len() as u64);
    if align > 1 {
        write_varint(out, align);
        align_pos(out, align as usize);
    }
    out.extend_from_slice(payload);
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum WireType {
    Scalar(TypeTag),
    Ptr(TypeTag),
    PtrTile(TypeTag, Vec<i64>),
    Tile(TypeTag, Vec<i64>),
    TensorView {
        elem: TypeTag,
        shape: Vec<i64>,
        strides: Vec<i64>,
    },
    PartView {
        tile: Vec<i32>,
        elem: TypeTag,
        shape: Vec<i64>,
        strides: Vec<i64>,
        map: Vec<i32>,
        pad: Option<u8>,
    },
    Func {
        inputs: Vec<WireType>,
        results: Vec<WireType>,
    },
    Token,
}

#[derive(Default)]
struct StringPool {
    list: Vec<String>,
    index: BTreeMap<String, u64>,
}

impl StringPool {
    fn new() -> Self {
        Self::default()
    }

    fn intern(&mut self, s: &str) -> u64 {
        if let Some(&idx) = self.index.get(s) {
            return idx;
        }
        let idx = self.list.len() as u64;
        let owned = String::from(s);
        self.index.insert(owned.clone(), idx);
        self.list.push(owned);
        idx
    }
}

#[derive(Default)]
struct TypePool {
    list: Vec<WireType>,
    index: BTreeMap<WireType, u64>,
}

impl TypePool {
    fn new() -> Self {
        Self::default()
    }

    fn intern(&mut self, ty: &WireType) -> u64 {
        if let Some(&idx) = self.index.get(ty) {
            return idx;
        }
        self.register_deps(ty);
        let idx = self.list.len() as u64;
        self.index.insert(ty.clone(), idx);
        self.list.push(ty.clone());
        idx
    }

    fn register_deps(&mut self, ty: &WireType) {
        match ty {
            WireType::Ptr(s) | WireType::Tile(s, _) => {
                self.intern(&WireType::Scalar(*s));
            }
            WireType::PtrTile(s, _) => {
                self.intern(&WireType::Ptr(*s));
            }
            WireType::TensorView { elem, .. } => {
                self.intern(&WireType::Scalar(*elem));
            }
            WireType::PartView {
                elem,
                shape,
                strides,
                ..
            } => {
                let tv = WireType::TensorView {
                    elem: *elem,
                    shape: shape.clone(),
                    strides: strides.clone(),
                };
                self.intern(&tv);
            }
            WireType::Func { inputs, results } => {
                for inp in inputs {
                    self.intern(inp);
                }
                for res in results {
                    self.intern(res);
                }
            }
            WireType::Scalar(_) | WireType::Token => {}
        }
    }

    fn lookup(&self, ty: &WireType) -> u64 {
        self.index[ty]
    }
}

struct ConstPool {
    entries: Vec<Vec<u8>>,
    index: BTreeMap<Vec<u8>, u64>,
}

impl ConstPool {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: BTreeMap::new(),
        }
    }

    fn add(&mut self, raw: &[u8]) -> u64 {
        if let Some(&idx) = self.index.get(raw) {
            return idx;
        }
        let mut entry = Vec::with_capacity(raw.len() + 2);
        write_varint(&mut entry, raw.len() as u64);
        entry.extend_from_slice(raw);
        let idx = self.entries.len() as u64;
        self.index.insert(raw.to_vec(), idx);
        self.entries.push(entry);
        idx
    }
}

struct ModuleState {
    ver: TileIrVersion,
    strings: StringPool,
    types: TypePool,
    consts: ConstPool,
    debug: Vec<Vec<u64>>,
}

impl ModuleState {
    fn new(ver: TileIrVersion) -> Self {
        Self {
            ver,
            strings: StringPool::new(),
            types: TypePool::new(),
            consts: ConstPool::new(),
            debug: Vec::new(),
        }
    }

    fn begin_fn(&mut self) -> u64 {
        self.debug.push(vec![0u64]);
        self.debug.len() as u64
    }

    fn record_op(&mut self) {
        if let Some(ids) = self.debug.last_mut() {
            ids.push(0u64);
        }
    }
}

fn write_strings(out: &mut Vec<u8>, pool: &StringPool) {
    if pool.list.is_empty() {
        return;
    }
    let mut w = Vec::new();
    write_varint(&mut w, pool.list.len() as u64);
    align_pos(&mut w, 4);
    let off_pos = w.len();
    for _ in 0..pool.list.len() {
        put_u32(&mut w, 0);
    }
    let mut running: u32 = 0;
    for (i, s) in pool.list.iter().enumerate() {
        patch_u32(&mut w, off_pos + i * 4, running);
        w.extend_from_slice(s.as_bytes());
        running += s.len() as u32;
    }
    write_section(out, Section::String, &w, 4);
}

fn encode_type(ty: &WireType, pool: &TypePool, w: &mut Vec<u8>, ver: TileIrVersion) {
    match ty {
        WireType::Scalar(tag) => write_varint(w, tag.code()),
        WireType::Ptr(elem) => {
            write_varint(w, TypeTag::Pointer.code());
            if ver >= TileIrVersion::V13_4 {
                write_varint(w, 0);
            }
            write_varint(w, pool.lookup(&WireType::Scalar(*elem)));
        }
        WireType::PtrTile(elem, shape) => {
            write_varint(w, TypeTag::Tile.code());
            write_varint(w, pool.lookup(&WireType::Ptr(*elem)));
            write_varint(w, shape.len() as u64);
            for &d in shape {
                put_i64(w, d);
            }
        }
        WireType::Tile(elem, shape) => {
            write_varint(w, TypeTag::Tile.code());
            write_varint(w, pool.lookup(&WireType::Scalar(*elem)));
            write_varint(w, shape.len() as u64);
            for &d in shape {
                put_i64(w, d);
            }
        }
        WireType::TensorView {
            elem,
            shape,
            strides,
        } => {
            write_varint(w, TypeTag::TensorView.code());
            if ver >= TileIrVersion::V13_4 {
                write_varint(w, 0);
            }
            write_varint(w, pool.lookup(&WireType::Scalar(*elem)));
            write_varint(w, shape.len() as u64);
            for &d in shape {
                put_i64(w, d);
            }
            write_varint(w, strides.len() as u64);
            for &s in strides {
                put_i64(w, s);
            }
        }
        WireType::PartView {
            tile,
            elem,
            shape,
            strides,
            map,
            pad,
        } => {
            write_varint(w, TypeTag::PartitionView.code());
            if ver >= TileIrVersion::V13_3 {
                write_varint(w, u64::from(pad.is_some()));
            }
            write_varint(w, tile.len() as u64);
            for &d in tile {
                put_i32(w, d);
            }
            let tv = WireType::TensorView {
                elem: *elem,
                shape: shape.clone(),
                strides: strides.clone(),
            };
            write_varint(w, pool.lookup(&tv));
            write_varint(w, map.len() as u64);
            for &m in map {
                put_i32(w, m);
            }
            if ver >= TileIrVersion::V13_3 {
                if let Some(p) = pad {
                    w.push(*p);
                }
            } else {
                w.push(u8::from(pad.is_some()));
                if let Some(p) = pad {
                    write_varint(w, u64::from(*p));
                }
            }
        }
        WireType::Func { inputs, results } => {
            write_varint(w, TypeTag::Func.code());
            write_varint(w, inputs.len() as u64);
            for inp in inputs {
                write_varint(w, pool.lookup(inp));
            }
            write_varint(w, results.len() as u64);
            for res in results {
                write_varint(w, pool.lookup(res));
            }
        }
        WireType::Token => write_varint(w, TypeTag::Token.code()),
    }
}

fn write_types(out: &mut Vec<u8>, pool: &TypePool, ver: TileIrVersion) {
    if pool.list.is_empty() {
        return;
    }
    let mut w = Vec::new();
    write_varint(&mut w, pool.list.len() as u64);
    align_pos(&mut w, 4);
    let off_pos = w.len();
    for _ in 0..pool.list.len() {
        put_u32(&mut w, 0);
    }
    let mut running: u32 = 0;
    for (i, ty) in pool.list.iter().enumerate() {
        patch_u32(&mut w, off_pos + i * 4, running);
        let start = w.len();
        encode_type(ty, pool, &mut w, ver);
        running += (w.len() - start) as u32;
    }
    write_section(out, Section::Type, &w, 4);
}

fn write_consts(out: &mut Vec<u8>, pool: &ConstPool) {
    if pool.entries.is_empty() {
        return;
    }
    let mut w = Vec::new();
    write_varint(&mut w, pool.entries.len() as u64);
    align_pos(&mut w, 8);
    let off_pos = w.len();
    for _ in 0..pool.entries.len() {
        put_u64(&mut w, 0);
    }
    let mut running: u64 = 0;
    for (i, entry) in pool.entries.iter().enumerate() {
        patch_u64(&mut w, off_pos + i * 8, running);
        w.extend_from_slice(entry);
        running += entry.len() as u64;
    }
    write_section(out, Section::Constant, &w, 8);
}

fn write_debug(out: &mut Vec<u8>, per_fn: &[Vec<u64>]) {
    let mut w = Vec::new();
    write_varint(&mut w, per_fn.len() as u64);
    align_pos(&mut w, 4);
    let mut idx_off: u32 = 0;
    for ids in per_fn {
        put_u32(&mut w, idx_off);
        idx_off += ids.len() as u32;
    }
    write_varint(&mut w, idx_off as u64);
    align_pos(&mut w, 8);
    for ids in per_fn {
        for &id in ids {
            put_u64(&mut w, id);
        }
    }
    // Single Unknown (tag 0) attribute keeps decoders that reject empty
    // debug tables satisfied (`cutile-ir/src/bytecode/debug_info.rs`).
    write_varint(&mut w, 1);
    align_pos(&mut w, 4);
    put_u32(&mut w, 0);
    w.push(DEBUG_UNKNOWN);
    write_section(out, Section::Debug, &w, 8);
}

fn write_hints(w: &mut Vec<u8>, state: &mut ModuleState, spec: &KernelSpec, sm: u32) {
    let cga: u64 = if sm >= 100
        && matches!(
            spec.pattern,
            Pattern::Gemm { .. } | Pattern::RaggedGemm { .. }
        ) {
        2
    } else {
        1
    };
    let occ: u64 = match spec.pattern {
        Pattern::FlashAttn { .. }
        | Pattern::BlockSparseAttn { .. }
        | Pattern::SparseAttnPull { .. } => 2,
        _ => 1,
    };
    let arch_key = format!("sm_{sm}");
    let arch_idx = state.strings.intern(&arch_key);
    let occ_idx = state.strings.intern("occupancy");
    let i32_ty = state.types.intern(&WireType::Scalar(TypeTag::I32));
    let mut entries = vec![(occ_idx, occ)];
    if cga > 1 && sm >= 90 {
        let cga_idx = state.strings.intern("num_cta_in_cga");
        entries.push((cga_idx, cga));
    }

    // Self-contained OptimizationHints attribute in Func section header.
    write_varint(w, AttrTag::OptHints.code());
    write_varint(w, 1);
    write_varint(w, arch_idx);
    write_varint(w, AttrTag::Dictionary.code());
    write_varint(w, entries.len() as u64);
    for (k_idx, val) in entries {
        write_varint(w, k_idx);
        write_varint(w, AttrTag::Integer.code());
        write_varint(w, i32_ty);
        write_varint(w, val);
    }
}

fn write_loadhints(w: &mut Vec<u8>, state: &mut ModuleState, sm: u32, tma: bool, lat: u32) {
    let arch_key = format!("sm_{sm}");
    let arch_idx = state.strings.intern(&arch_key);
    let tma_idx = state.strings.intern("allow_tma");
    let lat_idx = state.strings.intern("latency");
    let i32_ty = state.types.intern(&WireType::Scalar(TypeTag::I32));
    let count: u64 = if lat > 0 { 2 } else { 1 };

    // Inline OptimizationHints attribute on LoadViewTko (omits OptHints tag).
    write_varint(w, 1);
    write_varint(w, arch_idx);
    write_varint(w, AttrTag::Dictionary.code());
    write_varint(w, count);
    write_varint(w, tma_idx);
    write_varint(w, AttrTag::Bool.code());
    w.push(u8::from(tma));
    if lat > 0 {
        write_varint(w, lat_idx);
        write_varint(w, AttrTag::Integer.code());
        write_varint(w, i32_ty);
        write_varint(w, lat.min(10) as u64);
    }
}

struct BodyWriter<'a> {
    state: &'a mut ModuleState,
    buf: Vec<u8>,
    arg_cnt: u64,
    next_val: u64,
    block_ops: u64,
    sm: u32,
    dim_div: u64,
}

impl<'a> BodyWriter<'a> {
    fn new(state: &'a mut ModuleState, args: u64, sm: u32, dim_div: u64) -> Self {
        Self {
            state,
            buf: Vec::new(),
            arg_cnt: args,
            next_val: args,
            block_ops: 0,
            sm,
            dim_div,
        }
    }

    fn alloc_val(&mut self) -> u64 {
        let v = self.next_val;
        self.next_val += 1;
        v
    }

    fn mark_op(&mut self) {
        self.block_ops += 1;
        self.state.record_op();
    }

    fn block_id(&mut self) -> (u64, u64, u64) {
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, Vec::new()));
        write_varint(&mut self.buf, Opcode::GetTileBlockId.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, ty);
        (self.alloc_val(), self.alloc_val(), self.alloc_val())
    }

    fn make_token(&mut self) -> u64 {
        self.mark_op();
        let ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::MakeToken.code());
        write_varint(&mut self.buf, ty);
        self.alloc_val()
    }

    fn assume_div(&mut self, ptr: u64, elem: TypeTag, div: u64) -> u64 {
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::PtrTile(elem, Vec::new()));
        write_varint(&mut self.buf, Opcode::Assume.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, AttrTag::DivBy.code());
        write_varint(&mut self.buf, div);
        self.buf.push(0);
        write_varint(&mut self.buf, ptr);
        self.alloc_val()
    }

    fn assume_i32(&mut self, val: u64, div: u64) -> u64 {
        if div <= 1 || !div.is_power_of_two() {
            return val;
        }
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, Vec::new()));
        write_varint(&mut self.buf, Opcode::Assume.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, AttrTag::DivBy.code());
        write_varint(&mut self.buf, div);
        self.buf.push(0);
        write_varint(&mut self.buf, val);
        self.alloc_val()
    }

    fn const_i32(&mut self, val: i32) -> u64 {
        let const_idx = self.state.consts.add(&val.to_le_bytes());
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, Vec::new()));
        write_varint(&mut self.buf, Opcode::Constant.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, const_idx);
        self.alloc_val()
    }

    fn const_f32(&mut self, val: f32) -> u64 {
        let const_idx = self.state.consts.add(&val.to_le_bytes());
        self.mark_op();
        let ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::F32, Vec::new()));
        write_varint(&mut self.buf, Opcode::Constant.code());
        write_varint(&mut self.buf, ty);
        write_varint(&mut self.buf, const_idx);
        self.alloc_val()
    }

    fn bcast_scalar(&mut self, val: u64, elem: TypeTag, shape: &[i64]) -> u64 {
        if shape.is_empty() {
            return val;
        }
        let unit = vec![1i64; shape.len()];
        let reshaped = self.emit_reshape(val, &WireType::Tile(elem, unit));
        if shape.iter().all(|&d| d == 1) {
            return reshaped;
        }
        self.emit_bcast(reshaped, &WireType::Tile(elem, shape.into()))
    }

    fn bcast_ptr(&mut self, ptr: u64, elem: TypeTag, shape: &[i64]) -> u64 {
        if shape.is_empty() {
            return ptr;
        }
        let unit = vec![1i64; shape.len()];
        let reshaped = self.emit_reshape(ptr, &WireType::PtrTile(elem, unit));
        if shape.iter().all(|&d| d == 1) {
            return reshaped;
        }
        self.emit_bcast(reshaped, &WireType::PtrTile(elem, shape.into()))
    }

    fn maybe_bcast(&mut self, val: u64, elem: TypeTag, src: &[i64], dst: &[i64]) -> u64 {
        if src == dst {
            val
        } else {
            self.emit_bcast(val, &WireType::Tile(elem, dst.into()))
        }
    }

    fn splat_f32(&mut self, val: f32, shape: &[i64]) -> u64 {
        let s = self.const_f32(val);
        self.bcast_scalar(s, TypeTag::F32, shape)
    }

    fn splat_i32(&mut self, val: i32, shape: &[i64]) -> u64 {
        let s = self.const_i32(val);
        self.bcast_scalar(s, TypeTag::I32, shape)
    }

    fn zero_tile(&mut self, dt: DType, shape: &[i64]) -> u64 {
        let elem = dtype_tag(dt);
        let raw_len = dt.bytes() as usize;
        let zeros = vec![0u8; raw_len];
        let const_idx = self.state.consts.add(&zeros);
        self.mark_op();
        let scalar_ty = self.state.types.intern(&WireType::Tile(elem, Vec::new()));
        write_varint(&mut self.buf, Opcode::Constant.code());
        write_varint(&mut self.buf, scalar_ty);
        write_varint(&mut self.buf, const_idx);
        let cur = self.alloc_val();
        self.bcast_scalar(cur, elem, shape)
    }

    fn tensor_view(
        &mut self,
        ptr: u64,
        elem: TypeTag,
        shape: &[i64],
        strides: &[i64],
        dyn_shape: &[u64],
        dyn_strides: &[u64],
    ) -> u64 {
        debug_assert_eq!(
            dyn_shape.len(),
            shape.iter().filter(|&&d| d == DYNAMIC_DIM).count()
        );
        debug_assert_eq!(
            dyn_strides.len(),
            strides.iter().filter(|&&d| d == DYNAMIC_DIM).count()
        );
        self.mark_op();
        let tv = WireType::TensorView {
            elem,
            shape: shape.into(),
            strides: strides.into(),
        };
        let tv_ty = self.state.types.intern(&tv);
        write_varint(&mut self.buf, Opcode::MakeTensorView.code());
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, tv_ty);
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, dyn_shape.len() as u64);
        for &v in dyn_shape {
            write_varint(&mut self.buf, v);
        }
        write_varint(&mut self.buf, dyn_strides.len() as u64);
        for &v in dyn_strides {
            write_varint(&mut self.buf, v);
        }
        self.alloc_val()
    }

    fn view_1d(&mut self, ptr: u64, elem: TypeTag, len: u64) -> u64 {
        self.tensor_view(ptr, elem, &[DYNAMIC_DIM], &[1], &[len], &[])
    }

    fn view_2d(&mut self, ptr: u64, elem: TypeTag, rows: u64, cols: u64) -> u64 {
        let p = if self.dim_div >= 2 && ptr < self.arg_cnt {
            self.assume_div(ptr, elem, 16)
        } else {
            ptr
        };
        let cols_a = self.assume_i32(cols, self.dim_div);
        self.tensor_view(
            p,
            elem,
            &[DYNAMIC_DIM, DYNAMIC_DIM],
            &[DYNAMIC_DIM, 1],
            &[rows, cols_a],
            &[cols_a],
        )
    }

    fn view_3d(&mut self, ptr: u64, elem: TypeTag, batch: u64, rows: u64, cols: u64) -> u64 {
        let p = if self.dim_div >= 2 && ptr < self.arg_cnt {
            self.assume_div(ptr, elem, 16)
        } else {
            ptr
        };
        let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
        let cols_a = self.assume_i32(cols, self.dim_div);
        let stride0_raw = self.emit_muli(rows, cols_a, &i32_0d);
        let stride0 = self.assume_i32(stride0_raw, self.dim_div);
        self.tensor_view(
            p,
            elem,
            &[DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM],
            &[DYNAMIC_DIM, DYNAMIC_DIM, 1],
            &[batch, rows, cols_a],
            &[stride0, cols_a],
        )
    }

    fn part_view(
        &mut self,
        tv: u64,
        tile: &[i32],
        elem: TypeTag,
        shape: &[i64],
        strides: &[i64],
        pad: Option<u8>,
    ) -> u64 {
        self.mark_op();
        let map: Vec<i32> = (0..tile.len() as i32).collect();
        let pv = WireType::PartView {
            tile: tile.into(),
            elem,
            shape: shape.into(),
            strides: strides.into(),
            map,
            pad,
        };
        let pv_ty = self.state.types.intern(&pv);
        write_varint(&mut self.buf, Opcode::MakePartitionView.code());
        write_varint(&mut self.buf, pv_ty);
        write_varint(&mut self.buf, tv);
        self.alloc_val()
    }

    fn load_view(
        &mut self,
        view: u64,
        idxs: &[u64],
        tok: u64,
        tile_ty: &WireType,
        tma: bool,
        lat: u32,
    ) -> (u64, u64) {
        self.mark_op();
        let res_ty = self.state.types.intern(tile_ty);
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::LoadViewTko.code());
        write_varint(&mut self.buf, 2);
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, tok_ty);
        // Bit 1 = optimization_hints, bit 2 = token operand present.
        write_varint(&mut self.buf, 0x06);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        write_loadhints(&mut self.buf, self.state, self.sm, tma, lat);
        if self.state.ver >= TileIrVersion::V13_4 {
            write_varint(&mut self.buf, idxs.len() as u64);
            for _ in idxs {
                self.buf.push(0);
            }
        }
        write_varint(&mut self.buf, view);
        write_varint(&mut self.buf, idxs.len() as u64);
        for &idx in idxs {
            write_varint(&mut self.buf, idx);
        }
        write_varint(&mut self.buf, tok);
        (self.alloc_val(), self.alloc_val())
    }

    fn store_view(&mut self, val: u64, view: u64, idxs: &[u64], tok: u64) -> u64 {
        self.mark_op();
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::StoreViewTko.code());
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, tok_ty);
        // Bit 2 = token operand present.
        write_varint(&mut self.buf, 0x04);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        if self.state.ver >= TileIrVersion::V13_4 {
            write_varint(&mut self.buf, idxs.len() as u64);
            for _ in idxs {
                self.buf.push(0);
            }
        }
        write_varint(&mut self.buf, val);
        write_varint(&mut self.buf, view);
        write_varint(&mut self.buf, idxs.len() as u64);
        for &idx in idxs {
            write_varint(&mut self.buf, idx);
        }
        write_varint(&mut self.buf, tok);
        self.alloc_val()
    }

    fn load_ptr(&mut self, ptr: u64, tok: u64, tile_ty: &WireType) -> (u64, u64) {
        self.mark_op();
        let res_ty = self.state.types.intern(tile_ty);
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::LoadPtrTko.code());
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, tok_ty);
        // Bit 4 = token operand group 3 present.
        write_varint(&mut self.buf, 1u64 << 4);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, tok);
        (self.alloc_val(), self.alloc_val())
    }

    fn load_masked(
        &mut self,
        ptr: u64,
        mask: u64,
        pad: u64,
        tok: u64,
        tile_ty: &WireType,
    ) -> (u64, u64) {
        self.mark_op();
        let res_ty = self.state.types.intern(tile_ty);
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::LoadPtrTko.code());
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, tok_ty);
        // Bits 2, 3, 4 = mask, paddingValue, and token operand groups present.
        write_varint(&mut self.buf, 0x1C);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, mask);
        write_varint(&mut self.buf, pad);
        write_varint(&mut self.buf, tok);
        (self.alloc_val(), self.alloc_val())
    }

    fn store_masked(&mut self, ptr: u64, val: u64, mask: u64, tok: u64) -> u64 {
        self.mark_op();
        let tok_ty = self.state.types.intern(&WireType::Token);
        write_varint(&mut self.buf, Opcode::StorePtrTko.code());
        write_varint(&mut self.buf, tok_ty);
        // Bits 2 and 3 = mask and token operand groups present.
        write_varint(&mut self.buf, 0x0C);
        write_varint(&mut self.buf, 0); // MemoryOrdering::Weak
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, val);
        write_varint(&mut self.buf, mask);
        write_varint(&mut self.buf, tok);
        self.alloc_val()
    }

    fn emit_mmaf(&mut self, a: u64, b: u64, c: u64, acc_ty: &WireType) -> u64 {
        self.mark_op();
        let ty = self.state.types.intern(acc_ty);
        write_varint(&mut self.buf, Opcode::MmaF.code());
        write_varint(&mut self.buf, ty);
        if self.state.ver >= TileIrVersion::V13_3 {
            write_varint(&mut self.buf, 0); // fast_acc = false
        }
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        write_varint(&mut self.buf, c);
        self.alloc_val()
    }

    fn emit_fma(&mut self, a: u64, b: u64, c: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Fma.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 0); // flush_to_zero = false
        write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        write_varint(&mut self.buf, c);
        self.alloc_val()
    }

    fn emit_binf(&mut self, op: Opcode, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, op.code());
        write_varint(&mut self.buf, ty_idx);
        match op {
            Opcode::AddF | Opcode::SubF | Opcode::MulF | Opcode::DivF => {
                write_varint(&mut self.buf, 0); // flush_to_zero = false
                write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
            }
            Opcode::MaxF | Opcode::MinF => {
                write_varint(&mut self.buf, 0); // flags = 0
            }
            _ => unreachable!("non-float binary opcode"),
        }
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_unaryf(&mut self, op: Opcode, x: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, op.code());
        write_varint(&mut self.buf, ty_idx);
        match op {
            Opcode::AbsF | Opcode::NegF | Opcode::Log => {}
            Opcode::Sqrt => {
                write_varint(&mut self.buf, 0); // flush_to_zero = false
                write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
            }
            Opcode::Rsqrt | Opcode::Exp2 => {
                write_varint(&mut self.buf, 0); // flush_to_zero = false
            }
            Opcode::Exp => {
                if self.state.ver >= TileIrVersion::V13_3 {
                    write_varint(&mut self.buf, 5); // RoundingMode::Full
                }
            }
            Opcode::TanH => {
                write_varint(&mut self.buf, 5); // RoundingMode::Full
            }
            _ => unreachable!("non-float unary opcode"),
        }
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    fn emit_addi(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::AddI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 0); // IntegerOverflow::None
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_subi(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::SubI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 0); // IntegerOverflow::None
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_muli(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::MulI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 0); // IntegerOverflow::None
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_andi(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::AndI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_divi(&mut self, a: u64, b: u64, round: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::DivI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 1); // Signedness::Signed
        write_varint(&mut self.buf, round);
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_remi(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::RemI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 1); // Signedness::Signed
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_mini(&mut self, a: u64, b: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::MinI.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 1); // Signedness::Signed
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_cmpf(&mut self, pred: u64, a: u64, b: u64, shape: &[i64]) -> u64 {
        self.mark_op();
        let res_ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I1, shape.into()));
        write_varint(&mut self.buf, Opcode::CmpF.code());
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, pred);
        write_varint(&mut self.buf, 1); // ComparisonOrdering::Ordered
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_cmpi(&mut self, pred: u64, a: u64, b: u64, shape: &[i64]) -> u64 {
        self.mark_op();
        let res_ty = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I1, shape.into()));
        write_varint(&mut self.buf, Opcode::CmpI.code());
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, pred);
        write_varint(&mut self.buf, 1); // Signedness::Signed
        write_varint(&mut self.buf, a);
        write_varint(&mut self.buf, b);
        self.alloc_val()
    }

    fn emit_select(&mut self, cond: u64, t: u64, f: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Select.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, cond);
        write_varint(&mut self.buf, t);
        write_varint(&mut self.buf, f);
        self.alloc_val()
    }

    fn emit_ftof(&mut self, x: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::FToF.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    fn emit_itof(&mut self, x: u64, signed: bool, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::IToF.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, u64::from(signed));
        write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    fn emit_ftoi(&mut self, x: u64, signed: bool, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::FToI.code());
        write_varint(&mut self.buf, ty_idx);
        if self.state.ver >= TileIrVersion::V13_4 {
            write_varint(&mut self.buf, 0); // saturating = false
        }
        write_varint(&mut self.buf, u64::from(signed));
        write_varint(&mut self.buf, 6); // RoundingMode::NearestIntToZero
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    fn cast_f32(&mut self, val: u64, dt: DType, shape: &[i64]) -> u64 {
        match dt {
            DType::F32 => val,
            DType::U32 => self.emit_itof(val, false, &WireType::Tile(TypeTag::F32, shape.into())),
            DType::I32 => self.emit_itof(val, true, &WireType::Tile(TypeTag::F32, shape.into())),
            _ => self.emit_ftof(val, &WireType::Tile(TypeTag::F32, shape.into())),
        }
    }

    fn cast_from(&mut self, val: u64, dt: DType, shape: &[i64]) -> u64 {
        match dt {
            DType::F32 => val,
            DType::U32 => self.emit_ftoi(val, false, &WireType::Tile(TypeTag::I32, shape.into())),
            DType::I32 => self.emit_ftoi(val, true, &WireType::Tile(TypeTag::I32, shape.into())),
            _ => self.emit_ftof(val, &WireType::Tile(dtype_tag(dt), shape.into())),
        }
    }

    fn emit_offset(&mut self, ptr: u64, off: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Offset.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, ptr);
        write_varint(&mut self.buf, off);
        self.alloc_val()
    }

    fn emit_bcast(&mut self, x: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Broadcast.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    fn emit_reshape(&mut self, x: u64, ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Reshape.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    fn emit_permute(&mut self, x: u64, perm: &[i32], ty: &WireType) -> u64 {
        self.mark_op();
        let ty_idx = self.state.types.intern(ty);
        write_varint(&mut self.buf, Opcode::Permute.code());
        write_varint(&mut self.buf, ty_idx);
        write_varint(&mut self.buf, perm.len() as u64);
        for &p in perm {
            put_i32(&mut self.buf, p);
        }
        write_varint(&mut self.buf, x);
        self.alloc_val()
    }

    fn emit_iota(&mut self, len: i64) -> u64 {
        self.mark_op();
        let ty_idx = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, vec![len]));
        write_varint(&mut self.buf, Opcode::Iota.code());
        write_varint(&mut self.buf, ty_idx);
        self.alloc_val()
    }

    fn emit_reduce(&mut self, x: u64, dim: u64, out_shape: &[i64], op: ReduceOp, dt: DType) -> u64 {
        self.mark_op();
        let elem = dtype_tag(dt);
        let scalar_ty = self.state.types.intern(&WireType::Scalar(elem));
        let tile0_ty = self.state.types.intern(&WireType::Tile(elem, Vec::new()));
        let res_ty = self
            .state
            .types
            .intern(&WireType::Tile(elem, out_shape.into()));

        write_varint(&mut self.buf, Opcode::Reduce.code());
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, res_ty);
        write_varint(&mut self.buf, dim);
        // Inline Array of 1 identity attribute.
        write_varint(&mut self.buf, 1);
        if is_float(dt) {
            write_varint(&mut self.buf, AttrTag::Float.code());
            write_varint(&mut self.buf, scalar_ty);
            let bits: u64 = match (dt, op) {
                (DType::F16, ReduceOp::Sum) => 0x0000,
                (DType::F16, ReduceOp::Max) => 0xFC00,
                (DType::F16, ReduceOp::Min) => 0x7C00,
                (DType::Bf16, ReduceOp::Sum) => 0x0000,
                (DType::Bf16, ReduceOp::Max) => 0xFF80,
                (DType::Bf16, ReduceOp::Min) => 0x7F80,
                (_, ReduceOp::Sum) => 0.0f32.to_bits() as u64,
                (_, ReduceOp::Max) => f32::NEG_INFINITY.to_bits() as u64,
                (_, ReduceOp::Min) => f32::INFINITY.to_bits() as u64,
            };
            write_svarint(&mut self.buf, bits as i64);
        } else {
            write_varint(&mut self.buf, AttrTag::Integer.code());
            write_varint(&mut self.buf, scalar_ty);
            let id: i32 = match op {
                ReduceOp::Sum => 0,
                ReduceOp::Max => i32::MIN,
                ReduceOp::Min => i32::MAX,
            };
            write_varint(&mut self.buf, id as i64 as u64);
        }
        // Operands (sized).
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, x);

        // Combiner region (1 region, 1 block, 2 0D scalar tile args, 2 ops).
        let saved = self.next_val;
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, 2);
        write_varint(&mut self.buf, tile0_ty);
        write_varint(&mut self.buf, tile0_ty);
        let lhs = saved;
        let rhs = saved + 1;
        let combined = saved + 2;
        write_varint(&mut self.buf, 2);

        // Combiner op (inside Reduce's block, not parent block_ops).
        self.state.record_op();
        if is_float(dt) {
            match op {
                ReduceOp::Sum => {
                    write_varint(&mut self.buf, Opcode::AddF.code());
                    write_varint(&mut self.buf, tile0_ty);
                    write_varint(&mut self.buf, 0); // flush_to_zero
                    write_varint(&mut self.buf, 0); // RoundingMode::NearestEven
                }
                ReduceOp::Max => {
                    write_varint(&mut self.buf, Opcode::MaxF.code());
                    write_varint(&mut self.buf, tile0_ty);
                    write_varint(&mut self.buf, 0);
                }
                ReduceOp::Min => {
                    write_varint(&mut self.buf, Opcode::MinF.code());
                    write_varint(&mut self.buf, tile0_ty);
                    write_varint(&mut self.buf, 0);
                }
            }
        } else {
            let (comb, attr_val) = match op {
                ReduceOp::Sum => (Opcode::AddI, 0u64), // IntegerOverflow::None
                ReduceOp::Max => (Opcode::MaxI, 1u64), // Signedness::Signed
                ReduceOp::Min => (Opcode::MinI, 1u64), // Signedness::Signed
            };
            write_varint(&mut self.buf, comb.code());
            write_varint(&mut self.buf, tile0_ty);
            write_varint(&mut self.buf, attr_val);
        }
        write_varint(&mut self.buf, lhs);
        write_varint(&mut self.buf, rhs);

        // Yield combiner result (inside Reduce's block).
        self.state.record_op();
        write_varint(&mut self.buf, Opcode::Yield.code());
        write_varint(&mut self.buf, 0);
        write_varint(&mut self.buf, 1);
        write_varint(&mut self.buf, combined);

        // Roll back block-scoped values, then allocate Reduce result.
        self.next_val = saved;
        self.alloc_val()
    }

    fn emit_continue(&mut self, operands: &[u64]) {
        self.mark_op();
        write_varint(&mut self.buf, Opcode::Continue.code());
        write_varint(&mut self.buf, 0);
        write_varint(&mut self.buf, operands.len() as u64);
        for &v in operands {
            write_varint(&mut self.buf, v);
        }
    }

    fn emit_for<F>(
        &mut self,
        lb: u64,
        ub: u64,
        step: u64,
        inits: &[(u64, WireType)],
        body: F,
    ) -> Vec<u64>
    where
        F: FnOnce(&mut Self, u64, &[u64]) -> Vec<u64>,
    {
        self.mark_op();
        let i32_0d = self
            .state
            .types
            .intern(&WireType::Tile(TypeTag::I32, Vec::new()));
        let res_tys: Vec<u64> = inits
            .iter()
            .map(|(_, ty)| self.state.types.intern(ty))
            .collect();

        write_varint(&mut self.buf, Opcode::For.code());
        write_varint(&mut self.buf, res_tys.len() as u64);
        for &ty in &res_tys {
            write_varint(&mut self.buf, ty);
        }
        write_varint(&mut self.buf, 0); // unsigned_cmp = false (signed)
        write_varint(&mut self.buf, (3 + inits.len()) as u64);
        write_varint(&mut self.buf, lb);
        write_varint(&mut self.buf, ub);
        write_varint(&mut self.buf, step);
        for &(val, _) in inits {
            write_varint(&mut self.buf, val);
        }
        write_varint(&mut self.buf, 1); // 1 region
        write_varint(&mut self.buf, 1); // 1 block
        write_varint(&mut self.buf, (1 + res_tys.len()) as u64);
        write_varint(&mut self.buf, i32_0d);
        for &ty in &res_tys {
            write_varint(&mut self.buf, ty);
        }

        // Capture body op bytes and top-level block op count cleanly.
        let saved_buf = mem::take(&mut self.buf);
        let saved_ops = self.block_ops;
        let saved_val = self.next_val;
        self.block_ops = 0;

        let iv = saved_val;
        let iter_vals: Vec<u64> = (0..inits.len()).map(|i| saved_val + 1 + i as u64).collect();
        self.next_val = saved_val + 1 + inits.len() as u64;

        let next_vals = body(self, iv, &iter_vals);
        debug_assert_eq!(next_vals.len(), inits.len());
        self.emit_continue(&next_vals);

        let body_ops = self.block_ops;
        let body_bytes = mem::replace(&mut self.buf, saved_buf);
        self.block_ops = saved_ops;
        self.next_val = saved_val;

        write_varint(&mut self.buf, body_ops);
        self.buf.extend_from_slice(&body_bytes);

        (0..inits.len()).map(|_| self.alloc_val()).collect()
    }

    fn emit_return(&mut self) {
        self.mark_op();
        write_varint(&mut self.buf, Opcode::Return.code());
        write_varint(&mut self.buf, 0);
        write_varint(&mut self.buf, 0);
    }
}

fn dim_val(w: &mut BodyWriter<'_>, spec: &KernelSpec, dim: Dim) -> u64 {
    match dim {
        Dim::Lit(n) => w.const_i32(n as i32),
        Dim::Sym(name) => spec
            .dims
            .iter()
            .position(|&d| d == name)
            .map_or_else(|| w.const_i32(1), |k| (spec.bufs.len() + k) as u64),
        Dim::Var(i) => (spec.bufs.len() + i as usize) as u64,
    }
}

fn param_val(w: &mut BodyWriter<'_>, spec: &KernelSpec, idx: usize) -> u64 {
    let raw = (spec.bufs.len() + spec.dims.len() + idx) as u64;
    let dt = spec.scalars[idx].dtype;
    w.cast_f32(raw, dt, &[])
}

fn buf_elems(w: &mut BodyWriter<'_>, spec: &KernelSpec, idx: usize) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    match spec.bufs[idx].shape {
        Shape::Scalar => w.const_i32(1),
        Shape::Vec(n) => dim_val(w, spec, n),
        Shape::Mat(m, n) => {
            let mv = dim_val(w, spec, m);
            let nv = dim_val(w, spec, n);
            w.emit_muli(mv, nv, &i32_0d)
        }
        Shape::BatchedMat(b, m, n) => {
            let bv = dim_val(w, spec, b);
            let mv = dim_val(w, spec, m);
            let nv = dim_val(w, spec, n);
            let mn = w.emit_muli(mv, nv, &i32_0d);
            w.emit_muli(bv, mn, &i32_0d)
        }
    }
}

const fn red_id(op: ReduceOp) -> f32 {
    match op {
        ReduceOp::Sum => 0.0,
        ReduceOp::Max => f32::NEG_INFINITY,
        ReduceOp::Min => f32::INFINITY,
    }
}

fn red_comb(w: &mut BodyWriter<'_>, op: ReduceOp, a: u64, b: u64, ty: &WireType) -> u64 {
    let code = match op {
        ReduceOp::Sum => Opcode::AddF,
        ReduceOp::Max => Opcode::MaxF,
        ReduceOp::Min => Opcode::MinF,
    };
    w.emit_binf(code, a, b, ty)
}

fn collect_bufs(e: &Expr, out: &mut Vec<usize>) {
    match e {
        Expr::BufElem(i) | Expr::BufRowCol(i) => {
            if !out.contains(i) {
                out.push(*i);
            }
        }
        Expr::Load(_, idx) | Expr::Un(_, idx) => collect_bufs(idx, out),
        Expr::Bin(_, a, b) => {
            collect_bufs(a, out);
            collect_bufs(b, out);
        }
        Expr::Fma(a, b, c) | Expr::Select(a, b, c) => {
            collect_bufs(a, out);
            collect_bufs(b, out);
            collect_bufs(c, out);
        }
        Expr::Let(_, rhs, body) => {
            collect_bufs(rhs, out);
            collect_bufs(body, out);
        }
        Expr::Param(_)
        | Expr::Dim(_)
        | Expr::RedVal
        | Expr::Acc
        | Expr::ConstF32(_)
        | Expr::ConstU32(_)
        | Expr::Idx
        | Expr::Row
        | Expr::Col
        | Expr::IsDiag
        | Expr::Var(_) => {}
    }
}

#[derive(Clone, Copy)]
enum ViewKind {
    Scalar,
    RowVec,
    ColVec,
    Mat2d,
    Batch3d,
    OuterInner,
    OuterVec,
    RedVec,
    InnerVec,
}

#[derive(Clone, Copy)]
struct ViewEntry {
    pv: u64,
    kind: ViewKind,
}

enum ExprMode<'a> {
    Tile2d {
        tm: i64,
        tn: i64,
        rows: Dim,
        cols: Dim,
        m_v: u64,
        n_v: u64,
        batch: Option<u64>,
        tile_m: u64,
        tile_n: u64,
        lat: u32,
    },
    Row1d {
        blk: i64,
        cols_v: u64,
        row: u64,
        col_tile: u64,
        c0: u64,
        views: &'a BTreeMap<usize, ViewEntry>,
    },
    Axis1d {
        blk: i64,
        nr: u64,
        ni: u64,
        o: u64,
        r: u64,
        inner_tile: u64,
        c0: u64,
        views: &'a BTreeMap<usize, ViewEntry>,
    },
}

struct ExprCtx<'a> {
    shape: Vec<i64>,
    mode: ExprMode<'a>,
    tok: u64,
    read_tok: u64,
    red: Option<u64>,
    acc: Option<u64>,
    row_i32: Option<u64>,
    col_i32: Option<u64>,
    idx_i32: Option<u64>,
    in_bounds: Option<u64>,
    loads: BTreeMap<(usize, bool), u64>,
    flat_cse: BTreeMap<(usize, u64), u64>,
    expr_cse: BTreeMap<Vec<u8>, u64>,
    idx_cse: BTreeMap<Vec<u8>, u64>,
    lets: Vec<(u32, u64)>,
}

fn expr_key(e: &Expr, lets: &[(u32, u64)], bound: &mut Vec<u32>, out: &mut Vec<u8>) {
    match e {
        Expr::BufElem(i) => {
            out.push(0);
            out.extend_from_slice(&(*i as u32).to_le_bytes());
        }
        Expr::BufRowCol(i) => {
            out.push(1);
            out.extend_from_slice(&(*i as u32).to_le_bytes());
        }
        Expr::Load(i, idx) => {
            out.push(2);
            out.extend_from_slice(&(*i as u32).to_le_bytes());
            expr_key(idx, lets, bound, out);
        }
        Expr::Param(i) => {
            out.push(3);
            out.extend_from_slice(&(*i as u32).to_le_bytes());
        }
        Expr::Dim(d) => {
            out.push(4);
            match d {
                Dim::Lit(v) => {
                    out.push(0);
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Dim::Sym(s) => {
                    out.push(1);
                    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
                    out.extend_from_slice(s.as_bytes());
                }
                Dim::Var(i) => {
                    out.push(2);
                    out.extend_from_slice(&i.to_le_bytes());
                }
            }
        }
        Expr::RedVal => out.push(5),
        Expr::Acc => out.push(6),
        Expr::ConstF32(v) => {
            out.push(7);
            out.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        Expr::ConstU32(v) => {
            out.push(8);
            out.extend_from_slice(&v.to_le_bytes());
        }
        Expr::Idx => out.push(9),
        Expr::Row => out.push(10),
        Expr::Col => out.push(11),
        Expr::IsDiag => out.push(12),
        Expr::Un(op, x) => {
            out.push(13);
            out.push(*op as u8);
            expr_key(x, lets, bound, out);
        }
        Expr::Bin(op, a, b) => {
            out.push(14);
            out.push(*op as u8);
            expr_key(a, lets, bound, out);
            expr_key(b, lets, bound, out);
        }
        Expr::Fma(a, b, c) => {
            out.push(15);
            expr_key(a, lets, bound, out);
            expr_key(b, lets, bound, out);
            expr_key(c, lets, bound, out);
        }
        Expr::Select(cond, t, f) => {
            out.push(16);
            expr_key(cond, lets, bound, out);
            expr_key(t, lets, bound, out);
            expr_key(f, lets, bound, out);
        }
        Expr::Let(id, rhs, body) => {
            out.push(17);
            out.extend_from_slice(&id.to_le_bytes());
            expr_key(rhs, lets, bound, out);
            bound.push(*id);
            expr_key(body, lets, bound, out);
            bound.pop();
        }
        Expr::Var(id) => {
            out.push(18);
            if let Some(depth) = bound.iter().rev().position(|k| k == id) {
                out.push(0);
                out.extend_from_slice(&(depth as u32).to_le_bytes());
            } else if let Some(&(_, ssa)) = lets.iter().rev().find(|(k, _)| k == id) {
                out.push(1);
                out.extend_from_slice(&ssa.to_le_bytes());
            } else {
                out.push(2);
                out.extend_from_slice(&id.to_le_bytes());
            }
        }
    }
}

impl<'a> ExprCtx<'a> {
    fn new(
        shape: Vec<i64>,
        mode: ExprMode<'a>,
        tok: u64,
        red: Option<u64>,
        acc: Option<u64>,
    ) -> Self {
        Self {
            shape,
            mode,
            tok,
            read_tok: tok,
            red,
            acc,
            row_i32: None,
            col_i32: None,
            idx_i32: None,
            in_bounds: None,
            loads: BTreeMap::new(),
            flat_cse: BTreeMap::new(),
            expr_cse: BTreeMap::new(),
            idx_cse: BTreeMap::new(),
            lets: Vec::new(),
        }
    }
    fn ensure_row(&mut self, w: &mut BodyWriter<'_>) -> u64 {
        if let Some(v) = self.row_i32 {
            return v;
        }
        let v = match self.mode {
            ExprMode::Tile2d { tm, tn, tile_m, .. } => {
                let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
                let tm_c = w.const_i32(tm as i32);
                let base = w.emit_muli(tile_m, tm_c, &i32_0d);
                let base_1d = w.bcast_scalar(base, TypeTag::I32, &[tm]);
                let iota = w.emit_iota(tm);
                let r1 = w.emit_addi(base_1d, iota, &WireType::Tile(TypeTag::I32, vec![tm]));
                let r2 = w.emit_reshape(r1, &WireType::Tile(TypeTag::I32, vec![tm, 1]));
                w.maybe_bcast(r2, TypeTag::I32, &[tm, 1], &[tm, tn])
            }
            ExprMode::Row1d { blk, row, .. } => w.bcast_scalar(row, TypeTag::I32, &[blk]),
            ExprMode::Axis1d {
                blk,
                ni,
                o,
                inner_tile,
                ..
            } => {
                let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
                let blk_c = w.const_i32(blk as i32);
                let j_base = w.emit_muli(inner_tile, blk_c, &i32_0d);
                let j_bcast = w.bcast_scalar(j_base, TypeTag::I32, &[blk]);
                let j_iota = w.emit_iota(blk);
                let j = w.emit_addi(j_bcast, j_iota, &WireType::Tile(TypeTag::I32, vec![blk]));
                let o_ni = w.emit_muli(o, ni, &i32_0d);
                let o_ni_b = w.bcast_scalar(o_ni, TypeTag::I32, &[blk]);
                w.emit_addi(o_ni_b, j, &WireType::Tile(TypeTag::I32, vec![blk]))
            }
        };
        self.row_i32 = Some(v);
        v
    }

    fn ensure_col(&mut self, w: &mut BodyWriter<'_>) -> u64 {
        if let Some(v) = self.col_i32 {
            return v;
        }
        let v = match self.mode {
            ExprMode::Tile2d { tm, tn, tile_n, .. } => {
                let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
                let tn_c = w.const_i32(tn as i32);
                let base = w.emit_muli(tile_n, tn_c, &i32_0d);
                let base_1d = w.bcast_scalar(base, TypeTag::I32, &[tn]);
                let iota = w.emit_iota(tn);
                let c1 = w.emit_addi(base_1d, iota, &WireType::Tile(TypeTag::I32, vec![tn]));
                let c2 = w.emit_reshape(c1, &WireType::Tile(TypeTag::I32, vec![1, tn]));
                w.maybe_bcast(c2, TypeTag::I32, &[1, tn], &[tm, tn])
            }
            ExprMode::Row1d { blk, col_tile, .. } => {
                if blk == 1 {
                    w.splat_i32(0, &[1])
                } else {
                    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
                    let blk_c = w.const_i32(blk as i32);
                    let base = w.emit_muli(col_tile, blk_c, &i32_0d);
                    let base_b = w.bcast_scalar(base, TypeTag::I32, &[blk]);
                    let iota = w.emit_iota(blk);
                    w.emit_addi(base_b, iota, &WireType::Tile(TypeTag::I32, vec![blk]))
                }
            }
            ExprMode::Axis1d { blk, r, .. } => w.bcast_scalar(r, TypeTag::I32, &[blk]),
        };
        self.col_i32 = Some(v);
        v
    }

    fn ensure_idx(&mut self, w: &mut BodyWriter<'_>) -> u64 {
        if let Some(v) = self.idx_i32 {
            return v;
        }
        let v = match self.mode {
            ExprMode::Tile2d { n_v, .. } => {
                let r = self.ensure_row(w);
                let c = self.ensure_col(w);
                let ty = WireType::Tile(TypeTag::I32, self.shape.clone());
                let nv = w.bcast_scalar(n_v, TypeTag::I32, &self.shape);
                let rn = w.emit_muli(r, nv, &ty);
                w.emit_addi(rn, c, &ty)
            }
            ExprMode::Row1d { cols_v, .. } => {
                let r = self.ensure_row(w);
                let c = self.ensure_col(w);
                let ty = WireType::Tile(TypeTag::I32, self.shape.clone());
                let nv = w.bcast_scalar(cols_v, TypeTag::I32, &self.shape);
                let rn = w.emit_muli(r, nv, &ty);
                w.emit_addi(rn, c, &ty)
            }
            ExprMode::Axis1d {
                blk,
                nr,
                ni,
                o,
                r,
                inner_tile,
                ..
            } => {
                let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
                let o_nr = w.emit_muli(o, nr, &i32_0d);
                let o_r = w.emit_addi(o_nr, r, &i32_0d);
                let base = w.emit_muli(o_r, ni, &i32_0d);
                let blk_c = w.const_i32(blk as i32);
                let j_base = w.emit_muli(inner_tile, blk_c, &i32_0d);
                let ty = WireType::Tile(TypeTag::I32, vec![blk]);
                let j_bcast = w.bcast_scalar(j_base, TypeTag::I32, &[blk]);
                let j_iota = w.emit_iota(blk);
                let j = w.emit_addi(j_bcast, j_iota, &ty);
                let base_b = w.bcast_scalar(base, TypeTag::I32, &[blk]);
                w.emit_addi(base_b, j, &ty)
            }
        };
        self.idx_i32 = Some(v);
        v
    }

    fn ensure_bounds(&mut self, w: &mut BodyWriter<'_>) -> Option<u64> {
        if self.in_bounds.is_some() {
            return self.in_bounds;
        }
        let v = match self.mode {
            ExprMode::Tile2d { m_v, n_v, .. } => {
                let r = self.ensure_row(w);
                let c = self.ensure_col(w);
                let mv = w.bcast_scalar(m_v, TypeTag::I32, &self.shape);
                let nv = w.bcast_scalar(n_v, TypeTag::I32, &self.shape);
                let r_ok = w.emit_cmpi(PRED_LT, r, mv, &self.shape);
                let c_ok = w.emit_cmpi(PRED_LT, c, nv, &self.shape);
                let i1_ty = WireType::Tile(TypeTag::I1, self.shape.clone());
                Some(w.emit_andi(r_ok, c_ok, &i1_ty))
            }
            ExprMode::Row1d { blk, cols_v, .. } => {
                if blk == 1 {
                    None
                } else {
                    let c = self.ensure_col(w);
                    let nv = w.bcast_scalar(cols_v, TypeTag::I32, &[blk]);
                    Some(w.emit_cmpi(PRED_LT, c, nv, &[blk]))
                }
            }
            ExprMode::Axis1d {
                blk,
                ni,
                inner_tile,
                ..
            } => {
                let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
                let blk_c = w.const_i32(blk as i32);
                let j_base = w.emit_muli(inner_tile, blk_c, &i32_0d);
                let j_bcast = w.bcast_scalar(j_base, TypeTag::I32, &[blk]);
                let j_iota = w.emit_iota(blk);
                let j = w.emit_addi(j_bcast, j_iota, &WireType::Tile(TypeTag::I32, vec![blk]));
                let nv = w.bcast_scalar(ni, TypeTag::I32, &[blk]);
                Some(w.emit_cmpi(PRED_LT, j, nv, &[blk]))
            }
        };
        self.in_bounds = v;
        v
    }

    fn load_int(&mut self, w: &mut BodyWriter<'_>, spec: &KernelSpec, buf: usize, idx: u64) -> u64 {
        if let Some(&hit) = self.flat_cse.get(&(buf, idx)) {
            return hit;
        }
        let len_i32 = buf_elems(w, spec, buf);
        let z_i32 = w.splat_i32(0, &self.shape);
        let len_tile = w.bcast_scalar(len_i32, TypeTag::I32, &self.shape);
        let ge0 = w.emit_cmpi(PRED_GE, idx, z_i32, &self.shape);
        let lt_len = w.emit_cmpi(PRED_LT, idx, len_tile, &self.shape);
        let i1_ty = WireType::Tile(TypeTag::I1, self.shape.clone());
        let mut mask = w.emit_andi(ge0, lt_len, &i1_ty);
        if let Some(ib) = self.ensure_bounds(w) {
            mask = w.emit_andi(mask, ib, &i1_ty);
        }
        let dt = spec.bufs[buf].dtype;
        let tag = dtype_tag(dt);
        let ptr_tile = w.bcast_ptr(buf as u64, tag, &self.shape);
        let ptr_ty = WireType::PtrTile(tag, self.shape.clone());
        let off_ptr = w.emit_offset(ptr_tile, idx, &ptr_ty);
        let pad = w.zero_tile(dt, &self.shape);
        let val_ty = WireType::Tile(tag, self.shape.clone());
        let is_ro = spec.bufs[buf].access == Access::Read;
        let in_tok = if is_ro { self.read_tok } else { self.tok };
        let (raw, tok1) = w.load_masked(off_ptr, mask, pad, in_tok, &val_ty);
        if !is_ro {
            self.tok = tok1;
        }
        self.flat_cse.insert((buf, idx), raw);
        raw
    }

    fn load_flat(
        &mut self,
        w: &mut BodyWriter<'_>,
        spec: &KernelSpec,
        buf: usize,
        idx: u64,
    ) -> u64 {
        let dt = spec.bufs[buf].dtype;
        let raw = self.load_int(w, spec, buf, idx);
        w.cast_f32(raw, dt, &self.shape)
    }

    fn slot_int(&mut self, w: &mut BodyWriter<'_>, spec: &KernelSpec, buf: usize) -> Option<u64> {
        let bshape = spec.bufs[buf].shape;
        if matches!(bshape, Shape::Scalar) {
            return Some(w.splat_i32(0, &self.shape));
        }
        match self.mode {
            ExprMode::Tile2d { rows, cols, .. } => match bshape {
                Shape::Vec(d) if d.same_in(cols, &spec.dims) => Some(self.ensure_col(w)),
                Shape::Vec(d) if d.same_in(rows, &spec.dims) => Some(self.ensure_row(w)),
                Shape::Mat(..) => Some(self.ensure_idx(w)),
                _ => None,
            },
            ExprMode::Row1d { views, .. } => match views.get(&buf).map(|v| v.kind) {
                Some(ViewKind::Scalar) => Some(w.splat_i32(0, &self.shape)),
                Some(ViewKind::RowVec) => Some(self.ensure_row(w)),
                Some(ViewKind::ColVec) => Some(self.ensure_col(w)),
                Some(ViewKind::Mat2d) => Some(self.ensure_idx(w)),
                _ => None,
            },
            ExprMode::Axis1d { .. } => None,
        }
    }

    fn load_buf(
        &mut self,
        w: &mut BodyWriter<'_>,
        spec: &KernelSpec,
        buf: usize,
        flat: bool,
    ) -> u64 {
        let key = (buf, flat);
        if let Some(&cached) = self.loads.get(&key) {
            return cached;
        }
        let dt = spec.bufs[buf].dtype;
        let tag = dtype_tag(dt);
        let bshape = spec.bufs[buf].shape;
        let d1 = [DYNAMIC_DIM];
        let s1 = [1i64];
        let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
        let s2 = [DYNAMIC_DIM, 1i64];
        let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
        let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];

        let val = match self.mode {
            ExprMode::Tile2d {
                tm,
                tn,
                rows,
                cols,
                batch,
                tile_m,
                tile_n,
                lat,
                ..
            } => {
                if flat && matches!(bshape, Shape::Vec(_)) && !matches!(rows, Dim::Lit(1)) {
                    let idx = self.ensure_idx(w);
                    self.load_flat(w, spec, buf, idx)
                } else {
                    match bshape {
                        Shape::Scalar => {
                            let c0 = w.const_i32(0);
                            let tv = w.tensor_view(buf as u64, tag, &[1], &[1], &[], &[]);
                            let pv = w.part_view(tv, &[1], tag, &[1], &[1], Some(PAD_ZERO));
                            let (raw, t1) = w.load_view(
                                pv,
                                &[c0],
                                self.tok,
                                &WireType::Tile(tag, vec![1]),
                                false,
                                lat,
                            );
                            self.tok = t1;
                            let f = w.cast_f32(raw, dt, &[1]);
                            let r = w.emit_reshape(f, &WireType::Tile(TypeTag::F32, vec![1, 1]));
                            w.maybe_bcast(r, TypeTag::F32, &[1, 1], &[tm, tn])
                        }
                        Shape::Vec(d) if d.same_in(cols, &spec.dims) => {
                            let dv = dim_val(w, spec, d);
                            let tv = w.view_1d(buf as u64, tag, dv);
                            let pv = w.part_view(tv, &[tn as i32], tag, &d1, &s1, Some(PAD_ZERO));
                            let (raw, t1) = w.load_view(
                                pv,
                                &[tile_n],
                                self.tok,
                                &WireType::Tile(tag, vec![tn]),
                                false,
                                lat,
                            );
                            self.tok = t1;
                            let f = w.cast_f32(raw, dt, &[tn]);
                            let r = w.emit_reshape(f, &WireType::Tile(TypeTag::F32, vec![1, tn]));
                            w.maybe_bcast(r, TypeTag::F32, &[1, tn], &[tm, tn])
                        }
                        Shape::Vec(d) => {
                            let dv = dim_val(w, spec, d);
                            let tv = w.view_1d(buf as u64, tag, dv);
                            let pv = w.part_view(tv, &[tm as i32], tag, &d1, &s1, Some(PAD_ZERO));
                            let (raw, t1) = w.load_view(
                                pv,
                                &[tile_m],
                                self.tok,
                                &WireType::Tile(tag, vec![tm]),
                                false,
                                lat,
                            );
                            self.tok = t1;
                            let f = w.cast_f32(raw, dt, &[tm]);
                            let r = w.emit_reshape(f, &WireType::Tile(TypeTag::F32, vec![tm, 1]));
                            w.maybe_bcast(r, TypeTag::F32, &[tm, 1], &[tm, tn])
                        }
                        Shape::Mat(rm, rn) => {
                            let rm_v = dim_val(w, spec, rm);
                            let rn_v = dim_val(w, spec, rn);
                            let tv = w.view_2d(buf as u64, tag, rm_v, rn_v);
                            let pv = w.part_view(
                                tv,
                                &[tm as i32, tn as i32],
                                tag,
                                &d2,
                                &s2,
                                Some(PAD_ZERO),
                            );
                            let (raw, t1) = w.load_view(
                                pv,
                                &[tile_m, tile_n],
                                self.tok,
                                &WireType::Tile(tag, vec![tm, tn]),
                                false,
                                lat,
                            );
                            self.tok = t1;
                            w.cast_f32(raw, dt, &[tm, tn])
                        }
                        Shape::BatchedMat(b, rm, rn) => {
                            let bv = dim_val(w, spec, b);
                            let rm_v = dim_val(w, spec, rm);
                            let rn_v = dim_val(w, spec, rn);
                            let bi = batch.unwrap_or_else(|| w.const_i32(0));
                            let tv = w.view_3d(buf as u64, tag, bv, rm_v, rn_v);
                            let pv = w.part_view(
                                tv,
                                &[1, tm as i32, tn as i32],
                                tag,
                                &d3,
                                &s3,
                                Some(PAD_ZERO),
                            );
                            let (raw, t1) = w.load_view(
                                pv,
                                &[bi, tile_m, tile_n],
                                self.tok,
                                &WireType::Tile(tag, vec![1, tm, tn]),
                                false,
                                lat,
                            );
                            self.tok = t1;
                            let r = w.emit_reshape(raw, &WireType::Tile(tag, vec![tm, tn]));
                            w.cast_f32(r, dt, &[tm, tn])
                        }
                    }
                }
            }
            ExprMode::Row1d {
                blk,
                row,
                col_tile,
                c0,
                views,
                ..
            } => {
                let entry = views[&buf];
                match entry.kind {
                    ViewKind::Scalar => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[c0],
                            self.tok,
                            &WireType::Tile(tag, vec![1]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let f = w.cast_f32(raw, dt, &[1]);
                        w.maybe_bcast(f, TypeTag::F32, &[1], &[blk])
                    }
                    ViewKind::RowVec => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[row],
                            self.tok,
                            &WireType::Tile(tag, vec![1]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let f = w.cast_f32(raw, dt, &[1]);
                        w.maybe_bcast(f, TypeTag::F32, &[1], &[blk])
                    }
                    ViewKind::ColVec => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[col_tile],
                            self.tok,
                            &WireType::Tile(tag, vec![blk]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        w.cast_f32(raw, dt, &[blk])
                    }
                    ViewKind::Mat2d => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[row, col_tile],
                            self.tok,
                            &WireType::Tile(tag, vec![1, blk]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let r = w.emit_reshape(raw, &WireType::Tile(tag, vec![blk]));
                        w.cast_f32(r, dt, &[blk])
                    }
                    ViewKind::Batch3d => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[c0, row, col_tile],
                            self.tok,
                            &WireType::Tile(tag, vec![1, 1, blk]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let r = w.emit_reshape(raw, &WireType::Tile(tag, vec![blk]));
                        w.cast_f32(r, dt, &[blk])
                    }
                    _ => unreachable!("unused Row1d view kind"),
                }
            }
            ExprMode::Axis1d {
                blk,
                o,
                r,
                inner_tile,
                c0,
                views,
                ..
            } => {
                let entry = views[&buf];
                match entry.kind {
                    ViewKind::Scalar => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[c0],
                            self.tok,
                            &WireType::Tile(tag, vec![1]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let f = w.cast_f32(raw, dt, &[1]);
                        w.maybe_bcast(f, TypeTag::F32, &[1], &[blk])
                    }
                    ViewKind::OuterVec => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[o],
                            self.tok,
                            &WireType::Tile(tag, vec![1]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let f = w.cast_f32(raw, dt, &[1]);
                        w.maybe_bcast(f, TypeTag::F32, &[1], &[blk])
                    }
                    ViewKind::RedVec => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[r],
                            self.tok,
                            &WireType::Tile(tag, vec![1]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let f = w.cast_f32(raw, dt, &[1]);
                        w.maybe_bcast(f, TypeTag::F32, &[1], &[blk])
                    }
                    ViewKind::InnerVec => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[inner_tile],
                            self.tok,
                            &WireType::Tile(tag, vec![blk]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        w.cast_f32(raw, dt, &[blk])
                    }
                    ViewKind::OuterInner => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[o, inner_tile],
                            self.tok,
                            &WireType::Tile(tag, vec![1, blk]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let r0 = w.emit_reshape(raw, &WireType::Tile(tag, vec![blk]));
                        w.cast_f32(r0, dt, &[blk])
                    }
                    ViewKind::Mat2d => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[r, inner_tile],
                            self.tok,
                            &WireType::Tile(tag, vec![1, blk]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let r0 = w.emit_reshape(raw, &WireType::Tile(tag, vec![blk]));
                        w.cast_f32(r0, dt, &[blk])
                    }
                    ViewKind::Batch3d => {
                        let (raw, t1) = w.load_view(
                            entry.pv,
                            &[o, r, inner_tile],
                            self.tok,
                            &WireType::Tile(tag, vec![1, 1, blk]),
                            false,
                            0,
                        );
                        self.tok = t1;
                        let r0 = w.emit_reshape(raw, &WireType::Tile(tag, vec![blk]));
                        w.cast_f32(r0, dt, &[blk])
                    }
                    _ => unreachable!("unused Axis1d view kind"),
                }
            }
        };
        self.loads.insert(key, val);
        val
    }
}

fn lower_idx(w: &mut BodyWriter<'_>, spec: &KernelSpec, ctx: &mut ExprCtx<'_>, e: &Expr) -> u64 {
    let mut key = Vec::new();
    let mut bound = Vec::new();
    expr_key(e, &ctx.lets, &mut bound, &mut key);
    if let Some(&hit) = ctx.idx_cse.get(&key) {
        return hit;
    }
    let i32_ty = WireType::Tile(TypeTag::I32, ctx.shape.clone());
    let out = match e {
        Expr::Row => ctx.ensure_row(w),
        Expr::Col => ctx.ensure_col(w),
        Expr::Idx => ctx.ensure_idx(w),
        Expr::Dim(d) => {
            let dv = dim_val(w, spec, *d);
            w.bcast_scalar(dv, TypeTag::I32, &ctx.shape)
        }
        Expr::ConstU32(v) => w.splat_i32(*v as i32, &ctx.shape),
        Expr::BufElem(i) if matches!(spec.bufs[*i].dtype, DType::U32 | DType::I32) => {
            let idx = ctx.ensure_idx(w);
            ctx.load_int(w, spec, *i, idx)
        }
        Expr::BufRowCol(i) if matches!(spec.bufs[*i].dtype, DType::U32 | DType::I32) => {
            if let Some(idx) = ctx.slot_int(w, spec, *i) {
                ctx.load_int(w, spec, *i, idx)
            } else {
                let idx_f = lower_expr(w, spec, ctx, e);
                w.emit_ftoi(idx_f, true, &i32_ty)
            }
        }
        Expr::Load(i, idx_e) if matches!(spec.bufs[*i].dtype, DType::U32 | DType::I32) => {
            let idx = lower_idx(w, spec, ctx, idx_e);
            ctx.load_int(w, spec, *i, idx)
        }
        Expr::Fma(a, b, c) => {
            let av = lower_idx(w, spec, ctx, a);
            let bv = lower_idx(w, spec, ctx, b);
            let cv = lower_idx(w, spec, ctx, c);
            let prod = w.emit_muli(av, bv, &i32_ty);
            w.emit_addi(prod, cv, &i32_ty)
        }
        Expr::Bin(BinOp::Add, a, b) => {
            let av = lower_idx(w, spec, ctx, a);
            let bv = lower_idx(w, spec, ctx, b);
            w.emit_addi(av, bv, &i32_ty)
        }
        Expr::Bin(BinOp::Sub, a, b) => {
            let av = lower_idx(w, spec, ctx, a);
            let bv = lower_idx(w, spec, ctx, b);
            w.emit_subi(av, bv, &i32_ty)
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            let av = lower_idx(w, spec, ctx, a);
            let bv = lower_idx(w, spec, ctx, b);
            w.emit_muli(av, bv, &i32_ty)
        }
        Expr::Let(id, rhs, body) => {
            let rv = lower_expr(w, spec, ctx, rhs);
            ctx.lets.push((*id, rv));
            let res = lower_idx(w, spec, ctx, body);
            ctx.lets.pop();
            res
        }
        _ => {
            let idx_f = lower_expr(w, spec, ctx, e);
            w.emit_ftoi(idx_f, true, &i32_ty)
        }
    };
    ctx.idx_cse.insert(key, out);
    out
}

fn lower_expr(w: &mut BodyWriter<'_>, spec: &KernelSpec, ctx: &mut ExprCtx<'_>, e: &Expr) -> u64 {
    if let Expr::Var(id) = e
        && let Some(&(_, ssa)) = ctx.lets.iter().rev().find(|(k, _)| k == id)
    {
        return ssa;
    }
    let mut key = Vec::new();
    let mut bound = Vec::new();
    expr_key(e, &ctx.lets, &mut bound, &mut key);
    if let Some(&hit) = ctx.expr_cse.get(&key) {
        return hit;
    }
    let f32_ty = WireType::Tile(TypeTag::F32, ctx.shape.clone());
    let out = match e {
        Expr::BufElem(i) => ctx.load_buf(w, spec, *i, true),
        Expr::BufRowCol(i) => ctx.load_buf(w, spec, *i, false),
        Expr::Load(i, idx_e) => {
            let idx_i = lower_idx(w, spec, ctx, idx_e);
            ctx.load_flat(w, spec, *i, idx_i)
        }
        Expr::Param(i) => {
            let p = param_val(w, spec, *i);
            w.bcast_scalar(p, TypeTag::F32, &ctx.shape)
        }
        Expr::Dim(d) => {
            let dv = dim_val(w, spec, *d);
            let f0 = w.emit_itof(dv, false, &WireType::Tile(TypeTag::F32, Vec::new()));
            w.bcast_scalar(f0, TypeTag::F32, &ctx.shape)
        }
        Expr::RedVal => ctx
            .red
            .unwrap_or_else(|| w.zero_tile(DType::F32, &ctx.shape)),
        Expr::Acc => ctx
            .acc
            .unwrap_or_else(|| w.zero_tile(DType::F32, &ctx.shape)),
        Expr::ConstF32(v) => w.splat_f32(*v, &ctx.shape),
        Expr::ConstU32(v) => w.splat_f32(*v as f32, &ctx.shape),
        Expr::Idx => {
            let v = ctx.ensure_idx(w);
            w.emit_itof(v, true, &f32_ty)
        }
        Expr::Row => {
            let v = ctx.ensure_row(w);
            w.emit_itof(v, true, &f32_ty)
        }
        Expr::Col => {
            let v = ctx.ensure_col(w);
            w.emit_itof(v, true, &f32_ty)
        }
        Expr::IsDiag => {
            let r = ctx.ensure_row(w);
            let c = ctx.ensure_col(w);
            let eq = w.emit_cmpi(PRED_EQ, r, c, &ctx.shape);
            let one = w.splat_f32(1.0, &ctx.shape);
            let zero = w.splat_f32(0.0, &ctx.shape);
            w.emit_select(eq, one, zero, &f32_ty)
        }
        Expr::Un(op, x) => {
            let v = lower_expr(w, spec, ctx, x);
            match op {
                UnOp::Neg => w.emit_unaryf(Opcode::NegF, v, &f32_ty),
                UnOp::Abs => w.emit_unaryf(Opcode::AbsF, v, &f32_ty),
                UnOp::Sqrt => w.emit_unaryf(Opcode::Sqrt, v, &f32_ty),
                UnOp::Rsqrt => w.emit_unaryf(Opcode::Rsqrt, v, &f32_ty),
                UnOp::Exp => w.emit_unaryf(Opcode::Exp, v, &f32_ty),
                UnOp::Log => w.emit_unaryf(Opcode::Log, v, &f32_ty),
                UnOp::Tanh => w.emit_unaryf(Opcode::TanH, v, &f32_ty),
                UnOp::ToF32 => v,
                UnOp::ToF16 => {
                    let h = w.emit_ftof(v, &WireType::Tile(TypeTag::F16, ctx.shape.clone()));
                    w.emit_ftof(h, &f32_ty)
                }
            }
        }
        Expr::Bin(op, a, b) => {
            let lhs = lower_expr(w, spec, ctx, a);
            let rhs = lower_expr(w, spec, ctx, b);
            let code = match op {
                BinOp::Add => Opcode::AddF,
                BinOp::Sub => Opcode::SubF,
                BinOp::Mul => Opcode::MulF,
                BinOp::Div => Opcode::DivF,
                BinOp::Max => Opcode::MaxF,
                BinOp::Min => Opcode::MinF,
            };
            w.emit_binf(code, lhs, rhs, &f32_ty)
        }
        Expr::Fma(a, b, c) => {
            let va = lower_expr(w, spec, ctx, a);
            let vb = lower_expr(w, spec, ctx, b);
            let vc = lower_expr(w, spec, ctx, c);
            w.emit_fma(va, vb, vc, &f32_ty)
        }
        Expr::Select(cond, t, f) => {
            let vc = lower_expr(w, spec, ctx, cond);
            let vt = lower_expr(w, spec, ctx, t);
            let vf = lower_expr(w, spec, ctx, f);
            let z = w.splat_f32(0.0, &ctx.shape);
            let gt = w.emit_cmpf(PRED_GT, vc, z, &ctx.shape);
            w.emit_select(gt, vt, vf, &f32_ty)
        }
        Expr::Let(id, rhs, body) => {
            let rv = lower_expr(w, spec, ctx, rhs);
            ctx.lets.push((*id, rv));
            let res = lower_expr(w, spec, ctx, body);
            ctx.lets.pop();
            res
        }
        Expr::Var(_) => w.zero_tile(DType::F32, &ctx.shape),
    };
    ctx.expr_cse.insert(key, out);
    out
}

fn emit_map(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, pid_y: u64, tok0: u64) {
    let Pattern::Map { rows, cols, stores } = &spec.pattern else {
        return;
    };
    let (map_tm, map_tn) = map_tile(spec.schedule);
    let tm = if matches!(rows, Dim::Lit(1)) {
        1i64
    } else {
        map_tm as i64
    };
    let tn = if matches!(cols, Dim::Lit(1)) {
        1i64
    } else {
        map_tn as i64
    };
    let m_v = dim_val(w, spec, *rows);
    let n_v = dim_val(w, spec, *cols);
    let mut ctx = ExprCtx::new(
        vec![tm, tn],
        ExprMode::Tile2d {
            tm,
            tn,
            rows: *rows,
            cols: *cols,
            m_v,
            n_v,
            batch: None,
            tile_m: pid_y,
            tile_n: pid_x,
            lat: spec.schedule.load_latency,
        },
        tok0,
        None,
        None,
    );

    // Evaluate every store before writing so read-write buffers observe
    // pre-store values.
    let mut pending = Vec::with_capacity(stores.len());
    for (dst, expr) in stores {
        let val = lower_expr(w, spec, &mut ctx, expr);
        pending.push((*dst, val));
    }

    let mut tok = ctx.tok;
    let d1 = [DYNAMIC_DIM];
    let s1 = [1i64];
    let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
    let s2 = [DYNAMIC_DIM, 1i64];
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];

    for (dst, val_f32) in pending {
        let dst_dt = spec.bufs[dst].dtype;
        let dst_tag = dtype_tag(dst_dt);
        let out = w.cast_from(val_f32, dst_dt, &[tm, tn]);
        match spec.bufs[dst].shape {
            Shape::Mat(rm, rn) => {
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let tv = w.view_2d(dst as u64, dst_tag, rm_v, rn_v);
                let pv = w.part_view(tv, &[tm as i32, tn as i32], dst_tag, &d2, &s2, None);
                tok = w.store_view(out, pv, &[pid_y, pid_x], tok);
            }
            Shape::BatchedMat(b, rm, rn) => {
                let bv = dim_val(w, spec, b);
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let c0 = w.const_i32(0);
                let out3 = w.emit_reshape(out, &WireType::Tile(dst_tag, vec![1, tm, tn]));
                let tv = w.view_3d(dst as u64, dst_tag, bv, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, tm as i32, tn as i32], dst_tag, &d3, &s3, None);
                tok = w.store_view(out3, pv, &[c0, pid_y, pid_x], tok);
            }
            Shape::Vec(d) if d.same_in(*cols, &spec.dims) && tm == 1 => {
                let dv = dim_val(w, spec, d);
                let out1 = w.emit_reshape(out, &WireType::Tile(dst_tag, vec![tn]));
                let tv = w.view_1d(dst as u64, dst_tag, dv);
                let pv = w.part_view(tv, &[tn as i32], dst_tag, &d1, &s1, None);
                tok = w.store_view(out1, pv, &[pid_x], tok);
            }
            Shape::Vec(d) if tn == 1 => {
                let dv = dim_val(w, spec, d);
                let out1 = w.emit_reshape(out, &WireType::Tile(dst_tag, vec![tm]));
                let tv = w.view_1d(dst as u64, dst_tag, dv);
                let pv = w.part_view(tv, &[tm as i32], dst_tag, &d1, &s1, None);
                tok = w.store_view(out1, pv, &[pid_y], tok);
            }
            Shape::Vec(d) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_2d(dst as u64, dst_tag, m_v, dv);
                let pv = w.part_view(tv, &[tm as i32, tn as i32], dst_tag, &d2, &s2, None);
                tok = w.store_view(out, pv, &[pid_y, pid_x], tok);
            }
            Shape::Scalar => {
                let c0 = w.const_i32(0);
                let s_val = if tm == 1 && tn == 1 {
                    w.emit_reshape(out, &WireType::Tile(dst_tag, vec![1]))
                } else {
                    let r0 = w.emit_reduce(val_f32, 1, &[tm], ReduceOp::Sum, DType::F32);
                    let r1 = w.emit_reduce(r0, 0, &[], ReduceOp::Sum, DType::F32);
                    let r2 = w.emit_reshape(r1, &WireType::Tile(TypeTag::F32, vec![1]));
                    w.cast_from(r2, dst_dt, &[1])
                };
                let tv = w.tensor_view(dst as u64, dst_tag, &[1], &[1], &[], &[]);
                let pv = w.part_view(tv, &[1], dst_tag, &[1], &[1], None);
                tok = w.store_view(s_val, pv, &[c0], tok);
            }
        }
    }
}

fn emit_gemm(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    pid_y: u64,
    pid_z: u64,
    tok0: u64,
) {
    let Pattern::Gemm {
        m,
        n,
        k,
        batch,
        trans_a,
        trans_b,
        accum,
        a_buf,
        b_buf,
        c_buf,
        alpha_param,
        epilogue,
    } = &spec.pattern
    else {
        return;
    };
    let sc = spec.schedule;
    let is_splitk = spec.name.starts_with("bgemm_sk_");
    let (bm, bn, bk_raw) = gemm_tile(sc);
    let bk = if is_splitk { bk_raw.min(64) } else { bk_raw };
    let (bm_i, bn_i, bk_i) = (bm as i32, bn as i32, bk as i32);
    let (bm_l, bn_l, bk_l) = (bm as i64, bn as i64, bk as i64);
    let m_v = dim_val(w, spec, *m);
    let n_v = dim_val(w, spec, *n);
    let k_v = dim_val(w, spec, *k);
    let b_v = dim_val(w, spec, *batch);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());

    let tile_b = pid_z;
    let (tile_m, tile_n) = if sc.swizzle_log == 0 {
        (pid_y, pid_x)
    } else {
        let gm = 1i32 << sc.swizzle_log.min(3);
        let bm_c = w.const_i32(bm_i);
        let bn_c = w.const_i32(bn_i);
        let num_m = w.emit_divi(m_v, bm_c, ROUND_POSINF, &i32_0d);
        let num_n = w.emit_divi(n_v, bn_c, ROUND_POSINF, &i32_0d);
        let gm_v = w.const_i32(gm);
        let in_grp_sz = w.emit_muli(gm_v, num_n, &i32_0d);
        let grp_id = w.emit_divi(pid_x, in_grp_sz, ROUND_ZERO, &i32_0d);
        let first_m = w.emit_muli(grp_id, gm_v, &i32_0d);
        let rem_m = w.emit_subi(num_m, first_m, &i32_0d);
        let grp_m = w.emit_mini(rem_m, gm_v, &i32_0d);
        let in_grp = w.emit_remi(pid_x, in_grp_sz, &i32_0d);
        let off_m = w.emit_remi(in_grp, grp_m, &i32_0d);
        let tm_idx = w.emit_addi(first_m, off_m, &i32_0d);
        let tn_idx = w.emit_divi(in_grp, grp_m, ROUND_ZERO, &i32_0d);
        (tm_idx, tn_idx)
    };

    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    let a_dt = spec.bufs[*a_buf].dtype;
    let b_dt = spec.bufs[*b_buf].dtype;
    let c_dt = spec.bufs[*c_buf].dtype;
    let a_tag = dtype_tag(a_dt);
    let b_tag = dtype_tag(b_dt);
    let c_tag = dtype_tag(c_dt);
    let lat = sc.load_latency;

    let d_div = w.dim_div;
    let m_a = w.assume_i32(m_v, d_div);
    let n_a = w.assume_i32(n_v, d_div);
    let k_a = w.assume_i32(k_v, d_div);
    let a_ptr = w.assume_div(*a_buf as u64, a_tag, 16);
    let b_ptr = w.assume_div(*b_buf as u64, b_tag, 16);
    let c_ptr = w.assume_div(*c_buf as u64, c_tag, 16);

    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let a_batched = matches!(spec.bufs[*a_buf].shape, Shape::BatchedMat(..));
    let b_batched = matches!(spec.bufs[*b_buf].shape, Shape::BatchedMat(..));
    let a_b_dim = if a_batched { b_v } else { c1 };
    let b_b_dim = if b_batched { b_v } else { c1 };
    let a_tile_b = if a_batched { tile_b } else { c0 };
    let b_tile_b = if b_batched { tile_b } else { c0 };

    let pv_a = if *trans_a {
        let tv = w.view_3d(a_ptr, a_tag, a_b_dim, k_a, m_a);
        w.part_view(tv, &[1, bk_i, bm_i], a_tag, &d3, &s3, Some(PAD_ZERO))
    } else {
        let tv = w.view_3d(a_ptr, a_tag, a_b_dim, m_a, k_a);
        w.part_view(tv, &[1, bm_i, bk_i], a_tag, &d3, &s3, Some(PAD_ZERO))
    };

    let pv_b = if *trans_b {
        let tv = w.view_3d(b_ptr, b_tag, b_b_dim, n_a, k_a);
        w.part_view(tv, &[1, bn_i, bk_i], b_tag, &d3, &s3, Some(PAD_ZERO))
    } else {
        let tv = w.view_3d(b_ptr, b_tag, b_b_dim, k_a, n_a);
        w.part_view(tv, &[1, bk_i, bn_i], b_tag, &d3, &s3, Some(PAD_ZERO))
    };

    let tv_c = w.view_3d(c_ptr, c_tag, b_v, m_a, n_a);
    let pv_c_wr = w.part_view(tv_c, &[1, bm_i, bn_i], c_tag, &d3, &s3, None);

    let mma_low = a_dt == b_dt && matches!(a_dt, DType::F16 | DType::Bf16);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![bm_l, bn_l]);
    let acc0 = w.zero_tile(DType::F32, &[bm_l, bn_l]);
    let bk_c = w.const_i32(bk_i);
    let num_k = w.emit_divi(k_a, bk_c, ROUND_POSINF, &i32_0d);
    let (k_start, k_end) = if is_splitk {
        let c64 = w.const_i32(64);
        let n_blk = w.emit_divi(k_a, c64, ROUND_POSINF, &i32_0d);
        let b_mul0 = w.emit_muli(tile_b, n_blk, &i32_0d);
        let blk0 = w.emit_divi(b_mul0, b_v, ROUND_ZERO, &i32_0d);
        let tb1 = w.emit_addi(tile_b, c1, &i32_0d);
        let b_mul1 = w.emit_muli(tb1, n_blk, &i32_0d);
        let blk1 = w.emit_divi(b_mul1, b_v, ROUND_ZERO, &i32_0d);
        let scale_k = w.const_i32(64 / bk_i);
        let ks_raw = w.emit_muli(blk0, scale_k, &i32_0d);
        let ke_raw = w.emit_muli(blk1, scale_k, &i32_0d);
        (
            w.emit_mini(ks_raw, num_k, &i32_0d),
            w.emit_mini(ke_raw, num_k, &i32_0d),
        )
    } else {
        (c0, num_k)
    };

    // Read-only A/B K-loop: keep `tok0` loop-invariant so A and B issue
    // concurrently and `tileiras` can software-pipeline TMA + WGMMA stages.
    let loop_out = w.emit_for(
        k_start,
        k_end,
        c1,
        &[(acc0, acc_ty.clone())],
        |w, k_idx, iter| {
            let acc_cur = iter[0];
            let ta_raw = if *trans_a {
                let (raw, _) = w.load_view(
                    pv_a,
                    &[a_tile_b, k_idx, tile_m],
                    tok0,
                    &WireType::Tile(a_tag, vec![1, bk_l, bm_l]),
                    true,
                    lat,
                );
                let r = w.emit_reshape(raw, &WireType::Tile(a_tag, vec![bk_l, bm_l]));
                w.emit_permute(r, &[1, 0], &WireType::Tile(a_tag, vec![bm_l, bk_l]))
            } else {
                let (raw, _) = w.load_view(
                    pv_a,
                    &[a_tile_b, tile_m, k_idx],
                    tok0,
                    &WireType::Tile(a_tag, vec![1, bm_l, bk_l]),
                    true,
                    lat,
                );
                w.emit_reshape(raw, &WireType::Tile(a_tag, vec![bm_l, bk_l]))
            };

            let tb_raw = if *trans_b {
                let (raw, _) = w.load_view(
                    pv_b,
                    &[b_tile_b, tile_n, k_idx],
                    tok0,
                    &WireType::Tile(b_tag, vec![1, bn_l, bk_l]),
                    true,
                    lat,
                );
                let r = w.emit_reshape(raw, &WireType::Tile(b_tag, vec![bn_l, bk_l]));
                w.emit_permute(r, &[1, 0], &WireType::Tile(b_tag, vec![bk_l, bn_l]))
            } else {
                let (raw, _) = w.load_view(
                    pv_b,
                    &[b_tile_b, k_idx, tile_n],
                    tok0,
                    &WireType::Tile(b_tag, vec![1, bk_l, bn_l]),
                    true,
                    lat,
                );
                w.emit_reshape(raw, &WireType::Tile(b_tag, vec![bk_l, bn_l]))
            };

            // Route F32 GEMMs through hardware TF32 Tensor Cores (`F32->TF32`
            // + `MmaF(TF32, TF32, F32)`) instead of SIMT FFMA emulation.
            let (ta, tb) = if mma_low {
                (ta_raw, tb_raw)
            } else {
                let a_f32 = w.cast_f32(ta_raw, a_dt, &[bm_l, bk_l]);
                let b_f32 = w.cast_f32(tb_raw, b_dt, &[bk_l, bn_l]);
                let ta_tf = w.emit_ftof(a_f32, &WireType::Tile(TypeTag::TF32, vec![bm_l, bk_l]));
                let tb_tf = w.emit_ftof(b_f32, &WireType::Tile(TypeTag::TF32, vec![bk_l, bn_l]));
                (ta_tf, tb_tf)
            };
            let acc_next = w.emit_mmaf(ta, tb, acc_cur, &acc_ty);
            vec![acc_next]
        },
    );

    let mut out = loop_out[0];
    let mut tok = tok0;

    if let Some(ap) = *alpha_param {
        let a_s = param_val(w, spec, ap);
        let a_tile = w.bcast_scalar(a_s, TypeTag::F32, &[bm_l, bn_l]);
        out = w.emit_binf(Opcode::MulF, out, a_tile, &acc_ty);
    }

    if *accum {
        let pv_c_rd = w.part_view(tv_c, &[1, bm_i, bn_i], c_tag, &d3, &s3, Some(PAD_ZERO));
        let (c_raw, tok_c) = w.load_view(
            pv_c_rd,
            &[tile_b, tile_m, tile_n],
            tok,
            &WireType::Tile(c_tag, vec![1, bm_l, bn_l]),
            true,
            lat,
        );
        tok = tok_c;
        let c_2d = w.emit_reshape(c_raw, &WireType::Tile(c_tag, vec![bm_l, bn_l]));
        let c_f32 = w.cast_f32(c_2d, c_dt, &[bm_l, bn_l]);
        out = w.emit_binf(Opcode::AddF, c_f32, out, &acc_ty);
    }

    if let Some(ep) = epilogue {
        let mut ctx = ExprCtx::new(
            vec![bm_l, bn_l],
            ExprMode::Tile2d {
                tm: bm_l,
                tn: bn_l,
                rows: *m,
                cols: *n,
                m_v,
                n_v,
                batch: Some(tile_b),
                tile_m,
                tile_n,
                lat: 0,
            },
            tok,
            None,
            Some(out),
        );
        out = lower_expr(w, spec, &mut ctx, ep);
        tok = ctx.tok;
    }

    let out_c = w.cast_from(out, c_dt, &[bm_l, bn_l]);
    let out_3d = w.emit_reshape(out_c, &WireType::Tile(c_tag, vec![1, bm_l, bn_l]));
    let _ = w.store_view(out_3d, pv_c_wr, &[tile_b, tile_m, tile_n], tok);
}

fn hoist_rowviews(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    bufs: &[usize],
    cols: Dim,
    w_tile: i32,
    row_only: bool,
) -> BTreeMap<usize, ViewEntry> {
    let d1 = [DYNAMIC_DIM];
    let s1 = [1i64];
    let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
    let s2 = [DYNAMIC_DIM, 1i64];
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    let mut map = BTreeMap::new();
    for &b in bufs {
        let tag = dtype_tag(spec.bufs[b].dtype);
        let entry = match spec.bufs[b].shape {
            Shape::Scalar => {
                let tv = w.tensor_view(b as u64, tag, &[1], &[1], &[], &[]);
                let pv = w.part_view(tv, &[1], tag, &[1], &[1], Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Scalar,
                }
            }
            Shape::Vec(d) if !row_only && d.same_in(cols, &spec.dims) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(b as u64, tag, dv);
                let pv = w.part_view(tv, &[w_tile], tag, &d1, &s1, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::ColVec,
                }
            }
            Shape::Vec(d) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(b as u64, tag, dv);
                let pv = w.part_view(tv, &[1], tag, &d1, &s1, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::RowVec,
                }
            }
            Shape::Mat(rm, rn) => {
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let tv = w.view_2d(b as u64, tag, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, w_tile], tag, &d2, &s2, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Mat2d,
                }
            }
            Shape::BatchedMat(bd, rm, rn) => {
                let bv = dim_val(w, spec, bd);
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let tv = w.view_3d(b as u64, tag, bv, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, 1, w_tile], tag, &d3, &s3, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Batch3d,
                }
            }
        };
        map.insert(b, entry);
    }
    map
}

fn emit_rowred(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::RowReduce {
        rows,
        cols,
        op,
        map_in,
        out_buf,
        post,
    } = &spec.pattern
    else {
        return;
    };
    let blk = red_blk(spec.schedule);
    let blk_i = blk as i32;
    let blk_l = blk as i64;
    let row = pid_x;
    let m_v = dim_val(w, spec, *rows);
    let cols_v = dim_val(w, spec, *cols);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let blk_v = w.const_i32(blk_i);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let num_tiles = w.emit_divi(cols_v, blk_v, ROUND_POSINF, &i32_0d);

    let mut in_bufs = Vec::new();
    collect_bufs(map_in, &mut in_bufs);
    let in_views = hoist_rowviews(w, spec, &in_bufs, *cols, blk_i, false);

    let iota_blk = w.emit_iota(blk_l);
    let cols_blk = w.bcast_scalar(cols_v, TypeTag::I32, &[blk_l]);
    let id_val = red_id(*op);
    let id_tile = w.splat_f32(id_val, &[blk_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![blk_l]);
    let i32_blk = WireType::Tile(TypeTag::I32, vec![blk_l]);

    let loop1 = w.emit_for(
        c0,
        num_tiles,
        c1,
        &[(id_tile, acc_ty.clone()), (tok0, WireType::Token)],
        |w, j, iter| {
            let acc_cur = iter[0];
            let tok_cur = iter[1];
            let col_base = w.emit_muli(j, blk_v, &i32_0d);
            let col_bcast = w.bcast_scalar(col_base, TypeTag::I32, &[blk_l]);
            let col_i32 = w.emit_addi(col_bcast, iota_blk, &i32_blk);
            let in_bounds = w.emit_cmpi(PRED_LT, col_i32, cols_blk, &[blk_l]);
            let mut ctx = ExprCtx::new(
                vec![blk_l],
                ExprMode::Row1d {
                    blk: blk_l,
                    cols_v,
                    row,
                    col_tile: j,
                    c0,
                    views: &in_views,
                },
                tok_cur,
                None,
                None,
            );
            ctx.col_i32 = Some(col_i32);
            ctx.in_bounds = Some(in_bounds);
            let mapped = lower_expr(w, spec, &mut ctx, map_in);
            let masked = w.emit_select(in_bounds, mapped, id_tile, &acc_ty);
            let acc_next = red_comb(w, *op, acc_cur, masked, &acc_ty);
            vec![acc_next, ctx.tok]
        },
    );

    let acc_final = loop1[0];
    let mut tok = loop1[1];
    let red = w.emit_reduce(acc_final, 0, &[], *op, DType::F32);
    let red_1 = w.emit_reshape(red, &WireType::Tile(TypeTag::F32, vec![1]));

    // Store raw reduction result into out_buf.
    let d1 = [DYNAMIC_DIM];
    let s1 = [1i64];
    let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
    let s2 = [DYNAMIC_DIM, 1i64];
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    {
        let dst = *out_buf;
        let out_dt = spec.bufs[dst].dtype;
        let out_tag = dtype_tag(out_dt);
        let out_val = w.cast_from(red_1, out_dt, &[1]);
        match spec.bufs[dst].shape {
            Shape::Scalar => {
                let tv = w.tensor_view(dst as u64, out_tag, &[1], &[1], &[], &[]);
                let pv = w.part_view(tv, &[1], out_tag, &[1], &[1], None);
                tok = w.store_view(out_val, pv, &[c0], tok);
            }
            Shape::Vec(d) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(dst as u64, out_tag, dv);
                let pv = w.part_view(tv, &[1], out_tag, &d1, &s1, None);
                tok = w.store_view(out_val, pv, &[row], tok);
            }
            Shape::Mat(rm, rn) => {
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let out_11 = w.emit_reshape(out_val, &WireType::Tile(out_tag, vec![1, 1]));
                let tv = w.view_2d(dst as u64, out_tag, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, 1], out_tag, &d2, &s2, None);
                tok = w.store_view(out_11, pv, &[row, c0], tok);
            }
            Shape::BatchedMat(bd, rm, rn) => {
                let bv = dim_val(w, spec, bd);
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let out_111 = w.emit_reshape(out_val, &WireType::Tile(out_tag, vec![1, 1, 1]));
                let tv = w.view_3d(dst as u64, out_tag, bv, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, 1, 1], out_tag, &d3, &s3, None);
                tok = w.store_view(out_111, pv, &[c0, row, c0], tok);
            }
        }
    }

    let mut scalar_posts = Vec::new();
    let mut elem_posts = Vec::new();
    for (dst, expr) in post {
        let is_elem = match spec.bufs[*dst].shape {
            Shape::Mat(..) | Shape::BatchedMat(..) => true,
            Shape::Vec(d) => d.same_in(*cols, &spec.dims) && !d.same_in(*rows, &spec.dims),
            Shape::Scalar => false,
        };
        if is_elem {
            elem_posts.push((*dst, expr));
        } else {
            scalar_posts.push((*dst, expr));
        }
    }

    if !scalar_posts.is_empty() {
        let mut s_bufs = Vec::new();
        for &(_, expr) in &scalar_posts {
            collect_bufs(expr, &mut s_bufs);
        }
        let s_views = hoist_rowviews(w, spec, &s_bufs, *cols, 1, true);
        let mut ctx = ExprCtx::new(
            vec![1],
            ExprMode::Row1d {
                blk: 1,
                cols_v,
                row,
                col_tile: c0,
                c0,
                views: &s_views,
            },
            tok,
            Some(red_1),
            None,
        );
        let mut pend = Vec::with_capacity(scalar_posts.len());
        for &(dst, expr) in &scalar_posts {
            pend.push((dst, lower_expr(w, spec, &mut ctx, expr)));
        }
        tok = ctx.tok;
        for (dst, val_f32) in pend {
            let dt = spec.bufs[dst].dtype;
            let tag = dtype_tag(dt);
            let out = w.cast_from(val_f32, dt, &[1]);
            match spec.bufs[dst].shape {
                Shape::Scalar => {
                    let tv = w.tensor_view(dst as u64, tag, &[1], &[1], &[], &[]);
                    let pv = w.part_view(tv, &[1], tag, &[1], &[1], None);
                    tok = w.store_view(out, pv, &[c0], tok);
                }
                Shape::Vec(d) => {
                    let dv = dim_val(w, spec, d);
                    let tv = w.view_1d(dst as u64, tag, dv);
                    let pv = w.part_view(tv, &[1], tag, &d1, &s1, None);
                    tok = w.store_view(out, pv, &[row], tok);
                }
                _ => {
                    let tv = w.view_1d(dst as u64, tag, m_v);
                    let pv = w.part_view(tv, &[1], tag, &d1, &s1, None);
                    tok = w.store_view(out, pv, &[row], tok);
                }
            }
        }
    }

    if !elem_posts.is_empty() {
        let mut p_bufs = Vec::new();
        for &(_, expr) in &elem_posts {
            collect_bufs(expr, &mut p_bufs);
        }
        let p_views = hoist_rowviews(w, spec, &p_bufs, *cols, blk_i, false);
        let mut dst_views = Vec::with_capacity(elem_posts.len());
        for &(dst, _) in &elem_posts {
            let tag = dtype_tag(spec.bufs[dst].dtype);
            let pv = match spec.bufs[dst].shape {
                Shape::Mat(rm, rn) => {
                    let rm_v = dim_val(w, spec, rm);
                    let rn_v = dim_val(w, spec, rn);
                    let tv = w.view_2d(dst as u64, tag, rm_v, rn_v);
                    w.part_view(tv, &[1, blk_i], tag, &d2, &s2, None)
                }
                Shape::Vec(d) => {
                    let dv = dim_val(w, spec, d);
                    let tv = w.view_1d(dst as u64, tag, dv);
                    w.part_view(tv, &[blk_i], tag, &d1, &s1, None)
                }
                Shape::BatchedMat(bd, rm, rn) => {
                    let bv = dim_val(w, spec, bd);
                    let rm_v = dim_val(w, spec, rm);
                    let rn_v = dim_val(w, spec, rn);
                    let tv = w.view_3d(dst as u64, tag, bv, rm_v, rn_v);
                    w.part_view(tv, &[1, 1, blk_i], tag, &d3, &s3, None)
                }
                Shape::Scalar => {
                    let tv = w.tensor_view(dst as u64, tag, &[1], &[1], &[], &[]);
                    w.part_view(tv, &[1], tag, &[1], &[1], None)
                }
            };
            dst_views.push((dst, pv));
        }

        let red_blk = w.emit_bcast(red_1, &acc_ty);
        let _ = w.emit_for(
            c0,
            num_tiles,
            c1,
            &[(tok, WireType::Token)],
            |w, j, iter| {
                let tok_cur = iter[0];
                let mut ctx = ExprCtx::new(
                    vec![blk_l],
                    ExprMode::Row1d {
                        blk: blk_l,
                        cols_v,
                        row,
                        col_tile: j,
                        c0,
                        views: &p_views,
                    },
                    tok_cur,
                    Some(red_blk),
                    None,
                );
                let mut pend = Vec::with_capacity(elem_posts.len());
                for &(dst, expr) in &elem_posts {
                    pend.push((dst, lower_expr(w, spec, &mut ctx, expr)));
                }
                let mut tok_i = ctx.tok;
                for ((dst, val_f32), &(_, pv)) in pend.into_iter().zip(&dst_views) {
                    let dt = spec.bufs[dst].dtype;
                    let tag = dtype_tag(dt);
                    let out = w.cast_from(val_f32, dt, &[blk_l]);
                    match spec.bufs[dst].shape {
                        Shape::Mat(..) => {
                            let out_2d = w.emit_reshape(out, &WireType::Tile(tag, vec![1, blk_l]));
                            tok_i = w.store_view(out_2d, pv, &[row, j], tok_i);
                        }
                        Shape::Vec(_) => {
                            tok_i = w.store_view(out, pv, &[j], tok_i);
                        }
                        Shape::BatchedMat(..) => {
                            let out_3d =
                                w.emit_reshape(out, &WireType::Tile(tag, vec![1, 1, blk_l]));
                            tok_i = w.store_view(out_3d, pv, &[c0, row, j], tok_i);
                        }
                        Shape::Scalar => {}
                    }
                }
                vec![tok_i]
            },
        );
    }
}

fn load_scalar(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    buf: usize,
    idx: u64,
    tok: u64,
) -> (u64, u64) {
    let dt = spec.bufs[buf].dtype;
    let tag = dtype_tag(dt);
    let len_i32 = buf_elems(w, spec, buf);
    let z = w.splat_i32(0, &[]);
    let len_t = w.bcast_scalar(len_i32, TypeTag::I32, &[]);
    let ge0 = w.emit_cmpi(PRED_GE, idx, z, &[]);
    let lt = w.emit_cmpi(PRED_LT, idx, len_t, &[]);
    let i1_ty = WireType::Tile(TypeTag::I1, Vec::new());
    let mask = w.emit_andi(ge0, lt, &i1_ty);
    let ptr_b = w.bcast_ptr(buf as u64, tag, &[]);
    let ptr = w.emit_offset(ptr_b, idx, &WireType::PtrTile(tag, Vec::new()));
    let pad = w.zero_tile(dt, &[]);
    let (raw, tok1) = w.load_masked(ptr, mask, pad, tok, &WireType::Tile(tag, Vec::new()));
    (w.cast_f32(raw, dt, &[]), tok1)
}

/// Keep-mask for the current block tile: in-bounds lanes whose column index
/// was not picked in any earlier rank (picked indices live in `idx_buf`).
#[allow(clippy::too_many_arguments)]
fn keep_mask(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    idx_buf: usize,
    row: u64,
    k_v: u64,
    rank: u64,
    col_i32: u64,
    in_bounds: u64,
    blk_l: i64,
    c0: u64,
    c1: u64,
    tok: u64,
) -> (u64, u64) {
    let i1_blk = WireType::Tile(TypeTag::I1, vec![blk_l]);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let false0 = w.emit_cmpi(PRED_LT, c0, c0, &[]);
    let zero_blk = w.bcast_scalar(false0, TypeTag::I1, &[blk_l]);
    let out = w.emit_for(
        c0,
        rank,
        c1,
        &[(in_bounds, i1_blk.clone()), (tok, WireType::Token)],
        |w, prev, iter| {
            let keep = iter[0];
            let tok_cur = iter[1];
            let base = w.emit_muli(row, k_v, &i32_0d);
            let off = w.emit_addi(base, prev, &i32_0d);
            let (raw, tok1) = load_scalar(w, spec, idx_buf, off, tok_cur);
            let picked = w.emit_ftoi(raw, true, &i32_0d);
            let picked_blk = w.bcast_scalar(picked, TypeTag::I32, &[blk_l]);
            let eq = w.emit_cmpi(PRED_EQ, col_i32, picked_blk, &[blk_l]);
            let next = w.emit_select(eq, zero_blk, keep, &i1_blk);
            vec![next, tok1]
        },
    );
    (out[0], out[1])
}

/// Linear recurrence scan: `pid_x` is the row `r`. The outer loop walks
/// `blk`-wide lane tiles; per tile the inner loop over `t` carries the
/// accumulator tile `h_t = a_t * h_{t-1} + b_t`, seeded from `h_buf[r, :]`
/// and storing every step to `out_buf[r, t, :]`. Masked lanes pass the
/// accumulator through (`a = 1`, `b = 0`); partition views suppress their
/// out-of-range loads (zero pad) and stores.
fn emit_scan(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::Scan {
        rows,
        steps,
        lane,
        a_buf,
        b_buf,
        h_buf,
        out_buf,
    } = &spec.pattern
    else {
        return;
    };
    let (a_buf, b_buf, h_buf, out_buf) = (*a_buf, *b_buf, *h_buf, *out_buf);
    let blk = red_blk(spec.schedule);
    let blk_i = blk as i32;
    let blk_l = blk as i64;
    let row = pid_x;
    let rows_v = dim_val(w, spec, *rows);
    let steps_v = dim_val(w, spec, *steps);
    let lane_v = dim_val(w, spec, *lane);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let blk_v = w.const_i32(blk_i);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_blk = WireType::Tile(TypeTag::I32, vec![blk_l]);
    let num_tiles = w.emit_divi(lane_v, blk_v, ROUND_POSINF, &i32_0d);

    let a_dt = spec.bufs[a_buf].dtype;
    let b_dt = spec.bufs[b_buf].dtype;
    let h_dt = spec.bufs[h_buf].dtype;
    let o_dt = spec.bufs[out_buf].dtype;
    let a_tag = dtype_tag(a_dt);
    let b_tag = dtype_tag(b_dt);
    let h_tag = dtype_tag(h_dt);
    let o_tag = dtype_tag(o_dt);

    let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
    let s2 = [DYNAMIC_DIM, 1i64];
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];

    let tv_h = w.view_2d(h_buf as u64, h_tag, rows_v, lane_v);
    let pv_h = w.part_view(tv_h, &[1, blk_i], h_tag, &d2, &s2, Some(PAD_ZERO));
    let tv_a = w.view_3d(a_buf as u64, a_tag, rows_v, steps_v, lane_v);
    let pv_a = w.part_view(tv_a, &[1, 1, blk_i], a_tag, &d3, &s3, Some(PAD_ZERO));
    let tv_b = w.view_3d(b_buf as u64, b_tag, rows_v, steps_v, lane_v);
    let pv_b = w.part_view(tv_b, &[1, 1, blk_i], b_tag, &d3, &s3, Some(PAD_ZERO));
    let tv_o = w.view_3d(out_buf as u64, o_tag, rows_v, steps_v, lane_v);
    let pv_o = w.part_view(tv_o, &[1, 1, blk_i], o_tag, &d3, &s3, None);

    let iota_blk = w.emit_iota(blk_l);
    let lane_blk = w.bcast_scalar(lane_v, TypeTag::I32, &[blk_l]);
    let one_f = w.splat_f32(1.0, &[1, blk_l]);
    let zero_f = w.splat_f32(0.0, &[1, blk_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![1, blk_l]);

    let _ = w.emit_for(
        c0,
        num_tiles,
        c1,
        &[(tok0, WireType::Token)],
        |w, j, iter| {
            let tok_cur = iter[0];
            let col_base = w.emit_muli(j, blk_v, &i32_0d);
            let col_blk = w.bcast_scalar(col_base, TypeTag::I32, &[blk_l]);
            let col_i32 = w.emit_addi(col_blk, iota_blk, &i32_blk);
            let inb_1d = w.emit_cmpi(PRED_LT, col_i32, lane_blk, &[blk_l]);
            let inb_2d = w.emit_reshape(inb_1d, &WireType::Tile(TypeTag::I1, vec![1, blk_l]));
            let (raw_h, tok1) = w.load_view(
                pv_h,
                &[row, j],
                tok_cur,
                &WireType::Tile(h_tag, vec![1, blk_l]),
                false,
                0,
            );
            let h_f = w.cast_f32(raw_h, h_dt, &[1, blk_l]);
            let acc0 = w.emit_select(inb_2d, h_f, zero_f, &acc_ty);
            let inner = w.emit_for(
                c0,
                steps_v,
                c1,
                &[(acc0, acc_ty.clone()), (tok1, WireType::Token)],
                |w, t, iter| {
                    let acc_cur = iter[0];
                    let tok_cur = iter[1];
                    let (raw_a, tok_a) = w.load_view(
                        pv_a,
                        &[row, t, j],
                        tok_cur,
                        &WireType::Tile(a_tag, vec![1, 1, blk_l]),
                        false,
                        0,
                    );
                    let a_tile = w.emit_reshape(raw_a, &WireType::Tile(a_tag, vec![1, blk_l]));
                    let a_f = w.cast_f32(a_tile, a_dt, &[1, blk_l]);
                    let (raw_b, tok_b) = w.load_view(
                        pv_b,
                        &[row, t, j],
                        tok_a,
                        &WireType::Tile(b_tag, vec![1, 1, blk_l]),
                        false,
                        0,
                    );
                    let b_tile = w.emit_reshape(raw_b, &WireType::Tile(b_tag, vec![1, blk_l]));
                    let b_f = w.cast_f32(b_tile, b_dt, &[1, blk_l]);
                    let ause = w.emit_select(inb_2d, a_f, one_f, &acc_ty);
                    let buse = w.emit_select(inb_2d, b_f, zero_f, &acc_ty);
                    let acc_next = w.emit_fma(ause, acc_cur, buse, &acc_ty);
                    let out_f = w.cast_from(acc_next, o_dt, &[1, blk_l]);
                    let out_3d = w.emit_reshape(out_f, &WireType::Tile(o_tag, vec![1, 1, blk_l]));
                    let tok_next = w.store_view(out_3d, pv_o, &[row, t, j], tok_b);
                    vec![acc_next, tok_next]
                },
            );
            vec![inner[1]]
        },
    );
}

fn emit_segment(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::SegmentReduce {
        segments,
        lane,
        op,
        map_in,
        off_buf,
        out_buf,
    } = &spec.pattern
    else {
        return;
    };
    let (off_buf, out_buf, op) = (*off_buf, *out_buf, *op);
    let blk = red_blk(spec.schedule);
    let blk_i = blk as i32;
    let blk_l = blk as i64;
    let row = pid_x;
    let seg_v = dim_val(w, spec, *segments);
    let lane_v = dim_val(w, spec, *lane);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let blk_v = w.const_i32(blk_i);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let i32_1d = WireType::Tile(TypeTag::I32, vec![blk_l]);

    let (lo, tok1) = read_i32(w, off_buf as u64, row, tok0);
    let hi_idx = w.emit_addi(row, c1, &i32_0d);
    let (hi, tok2) = read_i32(w, off_buf as u64, hi_idx, tok1);
    let span = w.emit_subi(hi, lo, &i32_0d);
    let num_tiles = w.emit_divi(span, blk_v, ROUND_POSINF, &i32_0d);

    let iota_blk = w.emit_iota(blk_l);
    let span_blk = w.bcast_scalar(span, TypeTag::I32, &[blk_l]);
    let lo_blk = w.bcast_scalar(lo, TypeTag::I32, &[blk_l]);
    let row_2d = w.bcast_scalar(row, TypeTag::I32, &[1, blk_l]);
    let id_tile = w.splat_f32(red_id(op), &[1, blk_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![1, blk_l]);

    let loop1 = w.emit_for(
        c0,
        num_tiles,
        c1,
        &[(id_tile, acc_ty.clone()), (tok2, WireType::Token)],
        |w, j, iter| {
            let acc_cur = iter[0];
            let tok_cur = iter[1];
            let k_base = w.emit_muli(j, blk_v, &i32_0d);
            let k_bcast = w.bcast_scalar(k_base, TypeTag::I32, &[blk_l]);
            let k_1d = w.emit_addi(k_bcast, iota_blk, &i32_1d);
            let inb_1d = w.emit_cmpi(PRED_LT, k_1d, span_blk, &[blk_l]);
            let flat_1d = w.emit_addi(lo_blk, k_1d, &i32_1d);
            let col_2d = w.emit_reshape(k_1d, &WireType::Tile(TypeTag::I32, vec![1, blk_l]));
            let idx_2d = w.emit_reshape(flat_1d, &WireType::Tile(TypeTag::I32, vec![1, blk_l]));
            let inb_2d = w.emit_reshape(inb_1d, &WireType::Tile(TypeTag::I1, vec![1, blk_l]));
            let mut ctx = ExprCtx::new(
                vec![1, blk_l],
                ExprMode::Tile2d {
                    tm: 1,
                    tn: blk_l,
                    rows: *segments,
                    cols: *lane,
                    m_v: seg_v,
                    n_v: lane_v,
                    batch: None,
                    tile_m: row,
                    tile_n: j,
                    lat: 0,
                },
                tok_cur,
                None,
                None,
            );
            ctx.row_i32 = Some(row_2d);
            ctx.col_i32 = Some(col_2d);
            ctx.idx_i32 = Some(idx_2d);
            ctx.in_bounds = Some(inb_2d);
            let mapped = lower_expr(w, spec, &mut ctx, map_in);
            let masked = w.emit_select(inb_2d, mapped, id_tile, &acc_ty);
            let acc_next = red_comb(w, op, acc_cur, masked, &acc_ty);
            vec![acc_next, ctx.tok]
        },
    );

    let acc_final = loop1[0];
    let tok = loop1[1];
    let red = w.emit_reduce(acc_final, 1, &[1], op, DType::F32);

    let d1 = [DYNAMIC_DIM];
    let s1 = [1i64];
    let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
    let s2 = [DYNAMIC_DIM, 1i64];
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    let dst_dt = spec.bufs[out_buf].dtype;
    let dst_tag = dtype_tag(dst_dt);
    let out_val = w.cast_from(red, dst_dt, &[1]);
    match spec.bufs[out_buf].shape {
        Shape::Scalar => {
            let tv = w.tensor_view(out_buf as u64, dst_tag, &[1], &[1], &[], &[]);
            let pv = w.part_view(tv, &[1], dst_tag, &[1], &[1], None);
            let _ = w.store_view(out_val, pv, &[c0], tok);
        }
        Shape::Vec(d) => {
            let dv = dim_val(w, spec, d);
            let tv = w.view_1d(out_buf as u64, dst_tag, dv);
            let pv = w.part_view(tv, &[1], dst_tag, &d1, &s1, None);
            let _ = w.store_view(out_val, pv, &[row], tok);
        }
        Shape::Mat(rm, rn) => {
            let rm_v = dim_val(w, spec, rm);
            let rn_v = dim_val(w, spec, rn);
            let out_11 = w.emit_reshape(out_val, &WireType::Tile(dst_tag, vec![1, 1]));
            let tv = w.view_2d(out_buf as u64, dst_tag, rm_v, rn_v);
            let pv = w.part_view(tv, &[1, 1], dst_tag, &d2, &s2, None);
            let _ = w.store_view(out_11, pv, &[row, c0], tok);
        }
        Shape::BatchedMat(bd, rm, rn) => {
            let bv = dim_val(w, spec, bd);
            let rm_v = dim_val(w, spec, rm);
            let rn_v = dim_val(w, spec, rn);
            let out_111 = w.emit_reshape(out_val, &WireType::Tile(dst_tag, vec![1, 1, 1]));
            let tv = w.view_3d(out_buf as u64, dst_tag, bv, rm_v, rn_v);
            let pv = w.part_view(tv, &[1, 1, 1], dst_tag, &d3, &s3, None);
            let _ = w.store_view(out_111, pv, &[c0, row, c0], tok);
        }
    }
}

fn emit_topk(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::TopK {
        rows,
        cols,
        k,
        largest,
        in_buf,
        val_buf,
        idx_buf,
    } = &spec.pattern
    else {
        return;
    };
    let (in_buf, val_buf, idx_buf) = (*in_buf, *val_buf, *idx_buf);
    let blk = red_blk(spec.schedule);
    let blk_i = blk as i32;
    let blk_l = blk as i64;
    let row = pid_x;
    let rows_v = dim_val(w, spec, *rows);
    let cols_v = dim_val(w, spec, *cols);
    let k_v = dim_val(w, spec, *k);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let blk_v = w.const_i32(blk_i);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let num_tiles = w.emit_divi(cols_v, blk_v, ROUND_POSINF, &i32_0d);
    let in_views = hoist_rowviews(w, spec, &[in_buf], *cols, blk_i, false);
    let iota_blk = w.emit_iota(blk_l);
    let cols_blk = w.bcast_scalar(cols_v, TypeTag::I32, &[blk_l]);
    let op = if *largest {
        ReduceOp::Max
    } else {
        ReduceOp::Min
    };
    let id_tile = w.splat_f32(red_id(op), &[blk_l]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![blk_l]);
    let i32_blk = WireType::Tile(TypeTag::I32, vec![blk_l]);
    let i1_blk = WireType::Tile(TypeTag::I1, vec![blk_l]);
    let in_expr = Expr::BufRowCol(in_buf);

    let _ = w.emit_for(c0, k_v, c1, &[(tok0, WireType::Token)], |w, rank, iter| {
        let tok_rank = iter[0];
        // Pass 1: masked block scan + warp reduce -> best value this rank.
        let scan1 = w.emit_for(
            c0,
            num_tiles,
            c1,
            &[(id_tile, acc_ty.clone()), (tok_rank, WireType::Token)],
            |w, j, iter| {
                let acc = iter[0];
                let tok_cur = iter[1];
                let col_base = w.emit_muli(j, blk_v, &i32_0d);
                let col_bcast = w.bcast_scalar(col_base, TypeTag::I32, &[blk_l]);
                let col_i32 = w.emit_addi(col_bcast, iota_blk, &i32_blk);
                let in_bounds = w.emit_cmpi(PRED_LT, col_i32, cols_blk, &[blk_l]);
                let mut ctx = ExprCtx::new(
                    vec![blk_l],
                    ExprMode::Row1d {
                        blk: blk_l,
                        cols_v,
                        row,
                        col_tile: j,
                        c0,
                        views: &in_views,
                    },
                    tok_cur,
                    None,
                    None,
                );
                ctx.col_i32 = Some(col_i32);
                ctx.in_bounds = Some(in_bounds);
                let x = lower_expr(w, spec, &mut ctx, &in_expr);
                let (keep, tok1) = keep_mask(
                    w, spec, idx_buf, row, k_v, rank, col_i32, in_bounds, blk_l, c0, c1, ctx.tok,
                );
                let masked = w.emit_select(keep, x, id_tile, &acc_ty);
                let acc_next = red_comb(w, op, acc, masked, &acc_ty);
                vec![acc_next, tok1]
            },
        );
        let best_val = w.emit_reduce(scan1[0], 0, &[], op, DType::F32);
        let tok_after_val = scan1[1];
        let best_blk = w.bcast_scalar(best_val, TypeTag::F32, &[blk_l]);

        // Pass 2: masked argmin scan -> smallest index attaining best_val.
        let scan2 = w.emit_for(
            c0,
            num_tiles,
            c1,
            &[
                (cols_blk, i32_blk.clone()),
                (tok_after_val, WireType::Token),
            ],
            |w, j, iter| {
                let acc = iter[0];
                let tok_cur = iter[1];
                let col_base = w.emit_muli(j, blk_v, &i32_0d);
                let col_bcast = w.bcast_scalar(col_base, TypeTag::I32, &[blk_l]);
                let col_i32 = w.emit_addi(col_bcast, iota_blk, &i32_blk);
                let in_bounds = w.emit_cmpi(PRED_LT, col_i32, cols_blk, &[blk_l]);
                let mut ctx = ExprCtx::new(
                    vec![blk_l],
                    ExprMode::Row1d {
                        blk: blk_l,
                        cols_v,
                        row,
                        col_tile: j,
                        c0,
                        views: &in_views,
                    },
                    tok_cur,
                    None,
                    None,
                );
                ctx.col_i32 = Some(col_i32);
                ctx.in_bounds = Some(in_bounds);
                let x = lower_expr(w, spec, &mut ctx, &in_expr);
                let (keep, tok1) = keep_mask(
                    w, spec, idx_buf, row, k_v, rank, col_i32, in_bounds, blk_l, c0, c1, ctx.tok,
                );
                let eq = w.emit_cmpf(PRED_EQ, x, best_blk, &[blk_l]);
                let hit = w.emit_andi(keep, eq, &i1_blk);
                let cand = w.emit_select(hit, col_i32, cols_blk, &i32_blk);
                let acc_next = w.emit_mini(acc, cand, &i32_blk);
                vec![acc_next, tok1]
            },
        );
        let argidx = w.emit_reduce(scan2[0], 0, &[], ReduceOp::Min, DType::I32);
        let mut tok = scan2[1];

        // Store value and index at [row, rank].
        let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
        let s2 = [DYNAMIC_DIM, 1i64];
        let val_1 = w.emit_reshape(best_val, &WireType::Tile(TypeTag::F32, vec![1]));
        let val_11 = w.emit_reshape(val_1, &WireType::Tile(TypeTag::F32, vec![1, 1]));
        let tv = w.view_2d(val_buf as u64, TypeTag::F32, rows_v, k_v);
        let pv = w.part_view(tv, &[1, 1], TypeTag::F32, &d2, &s2, None);
        tok = w.store_view(val_11, pv, &[row, rank], tok);

        let argidx_1 = w.emit_reshape(argidx, &WireType::Tile(TypeTag::I32, vec![1]));
        let idx_1 = w.emit_itof(argidx_1, false, &WireType::Tile(TypeTag::F32, vec![1]));
        let idx_11 = w.emit_reshape(idx_1, &WireType::Tile(TypeTag::F32, vec![1, 1]));
        let tv = w.view_2d(idx_buf as u64, TypeTag::F32, rows_v, k_v);
        let pv = w.part_view(tv, &[1, 1], TypeTag::F32, &d2, &s2, None);
        tok = w.store_view(idx_11, pv, &[row, rank], tok);

        vec![tok]
    });
}

fn emit_axisred(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, pid_y: u64, tok0: u64) {
    let Pattern::AxisReduce {
        outer,
        reduce,
        inner,
        ops,
        map_in,
        out_bufs,
    } = &spec.pattern
    else {
        return;
    };
    let blk = axis_blk(spec.schedule);
    let blk_i = blk as i32;
    let blk_l = blk as i64;
    let inner_tile = pid_x;
    let o = pid_y;
    let nr = dim_val(w, spec, *reduce);
    let ni = dim_val(w, spec, *inner);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);

    let d1 = [DYNAMIC_DIM];
    let s1 = [1i64];
    let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
    let s2 = [DYNAMIC_DIM, 1i64];
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];

    let mut in_bufs = Vec::new();
    for expr in map_in {
        collect_bufs(expr, &mut in_bufs);
    }
    let mut views = BTreeMap::new();
    for &b in &in_bufs {
        let tag = dtype_tag(spec.bufs[b].dtype);
        let entry = match spec.bufs[b].shape {
            Shape::Scalar => {
                let tv = w.tensor_view(b as u64, tag, &[1], &[1], &[], &[]);
                let pv = w.part_view(tv, &[1], tag, &[1], &[1], Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Scalar,
                }
            }
            Shape::Vec(d) if d.same_in(*inner, &spec.dims) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(b as u64, tag, dv);
                let pv = w.part_view(tv, &[blk_i], tag, &d1, &s1, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::InnerVec,
                }
            }
            Shape::Vec(d) if d.same_in(*reduce, &spec.dims) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(b as u64, tag, dv);
                let pv = w.part_view(tv, &[1], tag, &d1, &s1, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::RedVec,
                }
            }
            Shape::Vec(d) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(b as u64, tag, dv);
                let pv = w.part_view(tv, &[1], tag, &d1, &s1, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::OuterVec,
                }
            }
            Shape::Mat(a, d) if a == *outer && d == *inner => {
                let av = dim_val(w, spec, a);
                let dv = dim_val(w, spec, d);
                let tv = w.view_2d(b as u64, tag, av, dv);
                let pv = w.part_view(tv, &[1, blk_i], tag, &d2, &s2, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::OuterInner,
                }
            }
            Shape::Mat(a, d) => {
                let av = dim_val(w, spec, a);
                let dv = dim_val(w, spec, d);
                let tv = w.view_2d(b as u64, tag, av, dv);
                let pv = w.part_view(tv, &[1, blk_i], tag, &d2, &s2, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Mat2d,
                }
            }
            Shape::BatchedMat(bd, rm, rn) => {
                let bv = dim_val(w, spec, bd);
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let tv = w.view_3d(b as u64, tag, bv, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, 1, blk_i], tag, &d3, &s3, Some(PAD_ZERO));
                ViewEntry {
                    pv,
                    kind: ViewKind::Batch3d,
                }
            }
        };
        views.insert(b, entry);
    }

    let acc_ty = WireType::Tile(TypeTag::F32, vec![blk_l]);
    let mut inits = Vec::with_capacity(ops.len() + 1);
    for &rop in ops {
        inits.push((w.splat_f32(red_id(rop), &[blk_l]), acc_ty.clone()));
    }
    inits.push((tok0, WireType::Token));

    let res = w.emit_for(c0, nr, c1, &inits, |w, r, iter| {
        let mut ctx = ExprCtx::new(
            vec![blk_l],
            ExprMode::Axis1d {
                blk: blk_l,
                nr,
                ni,
                o,
                r,
                inner_tile,
                c0,
                views: &views,
            },
            iter[ops.len()],
            None,
            None,
        );
        let mut next = Vec::with_capacity(ops.len() + 1);
        for (i, (&rop, expr)) in ops.iter().zip(map_in).enumerate() {
            let v = lower_expr(w, spec, &mut ctx, expr);
            next.push(red_comb(w, rop, iter[i], v, &acc_ty));
        }
        next.push(ctx.tok);
        next
    });

    let mut tok = res[ops.len()];
    for (i, &obuf) in out_bufs.iter().enumerate() {
        let dst_dt = spec.bufs[obuf].dtype;
        let dst_tag = dtype_tag(dst_dt);
        let out_v = w.cast_from(res[i], dst_dt, &[blk_l]);
        match spec.bufs[obuf].shape {
            Shape::Mat(a, b) => {
                let av = dim_val(w, spec, a);
                let bv = dim_val(w, spec, b);
                let out_2d = w.emit_reshape(out_v, &WireType::Tile(dst_tag, vec![1, blk_l]));
                let tv = w.view_2d(obuf as u64, dst_tag, av, bv);
                let pv = w.part_view(tv, &[1, blk_i], dst_tag, &d2, &s2, None);
                tok = w.store_view(out_2d, pv, &[o, inner_tile], tok);
            }
            Shape::Vec(d) => {
                let dv = dim_val(w, spec, d);
                let tv = w.view_1d(obuf as u64, dst_tag, dv);
                let pv = w.part_view(tv, &[blk_i], dst_tag, &d1, &s1, None);
                tok = w.store_view(out_v, pv, &[inner_tile], tok);
            }
            Shape::BatchedMat(bd, rm, rn) => {
                let bv = dim_val(w, spec, bd);
                let rm_v = dim_val(w, spec, rm);
                let rn_v = dim_val(w, spec, rn);
                let out_3d = w.emit_reshape(out_v, &WireType::Tile(dst_tag, vec![1, 1, blk_l]));
                let tv = w.view_3d(obuf as u64, dst_tag, bv, rm_v, rn_v);
                let pv = w.part_view(tv, &[1, 1, blk_i], dst_tag, &d3, &s3, None);
                tok = w.store_view(out_3d, pv, &[c0, o, inner_tile], tok);
            }
            Shape::Scalar => {
                let r0 = w.emit_reduce(res[i], 0, &[], ops[i], DType::F32);
                let r1 = w.emit_reshape(r0, &WireType::Tile(TypeTag::F32, vec![1]));
                let s_out = w.cast_from(r1, dst_dt, &[1]);
                let tv = w.tensor_view(obuf as u64, dst_tag, &[1], &[1], &[], &[]);
                let pv = w.part_view(tv, &[1], dst_tag, &[1], &[1], None);
                tok = w.store_view(s_out, pv, &[c0], tok);
            }
        }
    }
}

fn emit_attn(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, pid_y: u64, tok0: u64) {
    let Pattern::FlashAttn {
        seq_q,
        seq_kv,
        heads,
        head_dim,
        causal,
        q_buf,
        k_buf,
        v_buf,
        out_buf,
    } = &spec.pattern
    else {
        return;
    };
    let sc = spec.schedule;
    let (bm, bn, dtile) = attn_tile(sc);
    let (bm_i, bn_i, dt_i) = (bm as i32, bn as i32, dtile as i32);
    let (bm_l, bn_l, dt_l) = (bm as i64, bn as i64, dtile as i64);

    let q_tile = pid_x;
    let head = pid_y;
    let sq_v = dim_val(w, spec, *seq_q);
    let sk_v = dim_val(w, spec, *seq_kv);
    let h_v = dim_val(w, spec, *heads);
    let d_v = dim_val(w, spec, *head_dim);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let lat = sc.load_latency.max(2);

    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    let q_dt = spec.bufs[*q_buf].dtype;
    let k_dt = spec.bufs[*k_buf].dtype;
    let v_dt = spec.bufs[*v_buf].dtype;
    let o_dt = spec.bufs[*out_buf].dtype;
    let qk_tag = mma_pair(q_dt, k_dt);
    let pv_tag = mma_pair(v_dt, v_dt);
    let q_tag = dtype_tag(q_dt);
    let k_tag = dtype_tag(k_dt);
    let v_tag = dtype_tag(v_dt);
    let o_tag = dtype_tag(o_dt);

    let tv_q = w.view_3d(*q_buf as u64, q_tag, h_v, sq_v, d_v);
    let pv_q = w.part_view(tv_q, &[1, bm_i, dt_i], q_tag, &d3, &s3, Some(PAD_ZERO));
    let tv_k = w.view_3d(*k_buf as u64, k_tag, h_v, sk_v, d_v);
    let pv_k = w.part_view(tv_k, &[1, bn_i, dt_i], k_tag, &d3, &s3, Some(PAD_ZERO));
    let tv_v = w.view_3d(*v_buf as u64, v_tag, h_v, sk_v, d_v);
    let pv_v = w.part_view(tv_v, &[1, bn_i, dt_i], v_tag, &d3, &s3, Some(PAD_ZERO));
    let tv_o = w.view_3d(*out_buf as u64, o_tag, h_v, sq_v, d_v);
    let pv_o = w.part_view(tv_o, &[1, bm_i, dt_i], o_tag, &d3, &s3, None);

    let (raw_q, tok1) = w.load_view(
        pv_q,
        &[head, q_tile, c0],
        tok0,
        &WireType::Tile(q_tag, vec![1, bm_l, dt_l]),
        true,
        lat,
    );
    let tq_r = w.emit_reshape(raw_q, &WireType::Tile(q_tag, vec![bm_l, dt_l]));
    let tq_mma = if q_tag == qk_tag {
        tq_r
    } else {
        let tq = w.cast_f32(tq_r, q_dt, &[bm_l, dt_l]);
        to_mma(w, tq, qk_tag, &[bm_l, dt_l])
    };

    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());
    let qk_ty = WireType::Tile(TypeTag::F32, vec![bm_l, bn_l]);
    let m_ty = WireType::Tile(TypeTag::F32, vec![bm_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![bm_l, dt_l]);
    let i32_qk = WireType::Tile(TypeTag::I32, vec![bm_l, bn_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![bm_l, bn_l]);

    let scale_s = if !spec.scalars.is_empty() {
        param_val(w, spec, 0)
    } else {
        let df = w.emit_itof(d_v, false, &f32_0d);
        w.emit_unaryf(Opcode::Rsqrt, df, &f32_0d)
    };
    let log2e = w.const_f32(LOG2_E);
    let qk_scale_s = w.emit_binf(Opcode::MulF, scale_s, log2e, &f32_0d);
    let qk_scale = w.bcast_scalar(qk_scale_s, TypeTag::F32, &[bm_l, bn_l]);

    let bm_c = w.const_i32(bm_i);
    let offs_m_base = w.emit_muli(q_tile, bm_c, &i32_0d);
    let offs_m_bcast = w.bcast_scalar(offs_m_base, TypeTag::I32, &[bm_l]);
    let iota_m = w.emit_iota(bm_l);
    let offs_m_1d = w.emit_addi(
        offs_m_bcast,
        iota_m,
        &WireType::Tile(TypeTag::I32, vec![bm_l]),
    );
    let offs_m_col = w.emit_reshape(offs_m_1d, &WireType::Tile(TypeTag::I32, vec![bm_l, 1]));
    let offs_m = w.emit_bcast(offs_m_col, &i32_qk);
    let iota_n_1d = w.emit_iota(bn_l);
    let iota_n_row = w.emit_reshape(iota_n_1d, &WireType::Tile(TypeTag::I32, vec![1, bn_l]));
    let iota_n = w.emit_bcast(iota_n_row, &i32_qk);
    let sk_2d = w.bcast_scalar(sk_v, TypeTag::I32, &[bm_l, bn_l]);
    let causal_lim = if *causal {
        let shift = w.emit_subi(sk_v, sq_v, &i32_0d);
        let shift_2d = w.bcast_scalar(shift, TypeTag::I32, &[bm_l, bn_l]);
        Some(w.emit_addi(offs_m, shift_2d, &i32_qk))
    } else {
        None
    };

    let neg_inf_qk = w.splat_f32(f32::NEG_INFINITY, &[bm_l, bn_l]);
    let neg_inf_m = w.splat_f32(f32::NEG_INFINITY, &[bm_l, 1]);
    let zero_m = w.splat_f32(0.0, &[bm_l, 1]);
    let zero_qk = w.zero_tile(DType::F32, &[bm_l, bn_l]);
    let acc0 = w.zero_tile(DType::F32, &[bm_l, dt_l]);
    let bn_v = w.const_i32(bn_i);
    let j_lim_s = if *causal {
        let bm_m1 = w.const_i32(bm_i - 1);
        let q_top = w.emit_addi(offs_m_base, bm_m1, &i32_0d);
        let sq_m1 = w.emit_subi(sq_v, c1, &i32_0d);
        let sq_pos = w.emit_cmpi(PRED_GT, sq_m1, c0, &[]);
        let sq_cl = w.emit_select(sq_pos, sq_m1, c0, &i32_0d);
        let q_max = w.emit_mini(q_top, sq_cl, &i32_0d);
        let dk_sq = w.emit_subi(sk_v, sq_v, &i32_0d);
        let qp1 = w.emit_addi(q_max, c1, &i32_0d);
        let lim = w.emit_addi(dk_sq, qp1, &i32_0d);
        let lim_gt0 = w.emit_cmpi(PRED_GT, lim, c0, &[]);
        let lim_nn = w.emit_select(lim_gt0, lim, c0, &i32_0d);
        w.emit_mini(sk_v, lim_nn, &i32_0d)
    } else {
        sk_v
    };
    let num_kv = w.emit_divi(j_lim_s, bn_v, ROUND_POSINF, &i32_0d);

    let loop_out = w.emit_for(
        c0,
        num_kv,
        c1,
        &[
            (neg_inf_m, m_ty.clone()),
            (zero_m, m_ty.clone()),
            (acc0, acc_ty.clone()),
        ],
        |w, j, iter| {
            let m_i = iter[0];
            let l_i = iter[1];
            let acc_cur = iter[2];

            let (raw_k, _) = w.load_view(
                pv_k,
                &[head, j, c0],
                tok1,
                &WireType::Tile(k_tag, vec![1, bn_l, dt_l]),
                true,
                lat,
            );
            let tk_r = w.emit_reshape(raw_k, &WireType::Tile(k_tag, vec![bn_l, dt_l]));
            let tk_mma = if k_tag == qk_tag {
                w.emit_permute(tk_r, &[1, 0], &WireType::Tile(qk_tag, vec![dt_l, bn_l]))
            } else {
                let tk_f = w.cast_f32(tk_r, k_dt, &[bn_l, dt_l]);
                let tk_t = w.emit_permute(
                    tk_f,
                    &[1, 0],
                    &WireType::Tile(TypeTag::F32, vec![dt_l, bn_l]),
                );
                to_mma(w, tk_t, qk_tag, &[dt_l, bn_l])
            };
            let qk = w.emit_mmaf(tq_mma, tk_mma, zero_qk, &qk_ty);
            let qk_scaled = w.emit_binf(Opcode::MulF, qk, qk_scale, &qk_ty);

            let n_base = w.emit_muli(j, bn_v, &i32_0d);
            let n_bcast = w.bcast_scalar(n_base, TypeTag::I32, &[bm_l, bn_l]);
            let offs_n = w.emit_addi(n_bcast, iota_n, &i32_qk);
            let mut mask = w.emit_cmpi(PRED_LT, offs_n, sk_2d, &[bm_l, bn_l]);
            if let Some(lim) = causal_lim {
                let c_ok = w.emit_cmpi(PRED_LE, offs_n, lim, &[bm_l, bn_l]);
                mask = w.emit_andi(mask, c_ok, &i1_qk);
            }
            let qk_masked = w.emit_select(mask, qk_scaled, neg_inf_qk, &qk_ty);

            let rmax_1d = w.emit_reduce(qk_masked, 1, &[bm_l], ReduceOp::Max, DType::F32);
            let row_max = w.emit_reshape(rmax_1d, &m_ty);
            let m_ij = w.emit_binf(Opcode::MaxF, m_i, row_max, &m_ty);

            // Guard `-inf - (-inf) = NaN` when an entire query row is masked
            // out.
            let m_valid = w.emit_cmpf(PRED_GT, m_ij, neg_inf_m, &[bm_l, 1]);
            let m_safe = w.emit_select(m_valid, m_ij, zero_m, &m_ty);

            let m_qk = w.emit_bcast(m_safe, &qk_ty);
            let qk_shift = w.emit_binf(Opcode::SubF, qk_masked, m_qk, &qk_ty);
            let p = w.emit_unaryf(Opcode::Exp2, qk_shift, &qk_ty);

            let l_1d = w.emit_reduce(p, 1, &[bm_l], ReduceOp::Sum, DType::F32);
            let l_ij = w.emit_reshape(l_1d, &m_ty);
            let m_diff = w.emit_binf(Opcode::SubF, m_i, m_safe, &m_ty);
            let alpha = w.emit_unaryf(Opcode::Exp2, m_diff, &m_ty);
            let l_next = w.emit_fma(l_i, alpha, l_ij, &m_ty);

            let alpha_acc = w.emit_bcast(alpha, &acc_ty);
            let acc_s = w.emit_binf(Opcode::MulF, acc_cur, alpha_acc, &acc_ty);

            let (raw_v, _) = w.load_view(
                pv_v,
                &[head, j, c0],
                tok1,
                &WireType::Tile(v_tag, vec![1, bn_l, dt_l]),
                true,
                lat,
            );
            let tv_r = w.emit_reshape(raw_v, &WireType::Tile(v_tag, vec![bn_l, dt_l]));
            let p_mma = to_mma(w, p, pv_tag, &[bm_l, bn_l]);
            let tv_mma = if v_tag == pv_tag {
                tv_r
            } else {
                let tv = w.cast_f32(tv_r, v_dt, &[bn_l, dt_l]);
                to_mma(w, tv, pv_tag, &[bn_l, dt_l])
            };
            let acc_next = w.emit_mmaf(p_mma, tv_mma, acc_s, &acc_ty);

            vec![m_ij, l_next, acc_next]
        },
    );

    let l_final = loop_out[1];
    let acc_final = loop_out[2];
    let tok_final = tok1;

    let one_m = w.splat_f32(1.0, &[bm_l, 1]);
    let l_pos = w.emit_cmpf(PRED_GT, l_final, zero_m, &[bm_l, 1]);
    let l_safe = w.emit_select(l_pos, l_final, one_m, &m_ty);
    let inv_raw = w.emit_binf(Opcode::DivF, one_m, l_safe, &m_ty);
    let inv_l = w.emit_select(l_pos, inv_raw, zero_m, &m_ty);
    let inv_acc = w.emit_bcast(inv_l, &acc_ty);
    let out_f32 = w.emit_binf(Opcode::MulF, acc_final, inv_acc, &acc_ty);

    let out_c = w.cast_from(out_f32, o_dt, &[bm_l, dt_l]);
    let out_3d = w.emit_reshape(out_c, &WireType::Tile(o_tag, vec![1, bm_l, dt_l]));
    let tok_o = w.store_view(out_3d, pv_o, &[head, q_tile, c0], tok_final);
    if spec.bufs.len() > 4 {
        let m_final = loop_out[0];
        let log2e_m = w.splat_f32(LOG2_E, &[bm_l, 1]);
        let ln_l = w.emit_unaryf(Opcode::Log, l_safe, &m_ty);
        let log2_l = w.emit_binf(Opcode::MulF, ln_l, log2e_m, &m_ty);
        let lse_raw = w.emit_binf(Opcode::AddF, m_final, log2_l, &m_ty);
        let big_m = w.splat_f32(1.0e30, &[bm_l, 1]);
        let lse_safe = w.emit_select(l_pos, lse_raw, big_m, &m_ty);
        let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
        let s2 = [DYNAMIC_DIM, 1i64];
        let tv_l = w.view_2d(4u64, TypeTag::F32, h_v, sq_v);
        let pv_l = w.part_view(tv_l, &[1, bm_i], TypeTag::F32, &d2, &s2, None);
        let lse_2d = w.emit_reshape(lse_safe, &WireType::Tile(TypeTag::F32, vec![1, bm_l]));
        let _ = w.store_view(lse_2d, pv_l, &[head, q_tile], tok_o);
    }
}

fn read_i32(w: &mut BodyWriter<'_>, buf: u64, idx: u64, tok: u64) -> (u64, u64) {
    let ptr_ty = WireType::PtrTile(TypeTag::I32, Vec::new());
    let ptr = w.emit_offset(buf, idx, &ptr_ty);
    w.load_ptr(ptr, tok, &WireType::Tile(TypeTag::I32, Vec::new()))
}

fn iota_2d(w: &mut BodyWriter<'_>, rows: i64, cols: i64) -> (u64, u64) {
    let i32_2d = WireType::Tile(TypeTag::I32, vec![rows, cols]);
    let ir = w.emit_iota(rows);
    let r_col = w.emit_reshape(ir, &WireType::Tile(TypeTag::I32, vec![rows, 1]));
    let r_2d = w.emit_bcast(r_col, &i32_2d);
    let ic = w.emit_iota(cols);
    let c_row = w.emit_reshape(ic, &WireType::Tile(TypeTag::I32, vec![1, cols]));
    let c_2d = w.emit_bcast(c_row, &i32_2d);
    (r_2d, c_2d)
}

#[allow(clippy::too_many_arguments)]
fn load_tile(
    w: &mut BodyWriter<'_>,
    buf: usize,
    dt: DType,
    row_2d: u64,
    stride: u64,
    col_2d: u64,
    mask: u64,
    rows: i64,
    cols: i64,
    tok: u64,
) -> (u64, u64) {
    let tag = dtype_tag(dt);
    let shape = [rows, cols];
    let i32_2d = WireType::Tile(TypeTag::I32, shape.into());
    let stride_2d = w.bcast_scalar(stride, TypeTag::I32, &shape);
    let base = w.emit_muli(row_2d, stride_2d, &i32_2d);
    let idx = w.emit_addi(base, col_2d, &i32_2d);
    let ptr_b = w.bcast_ptr(buf as u64, tag, &shape);
    let ptr = w.emit_offset(ptr_b, idx, &WireType::PtrTile(tag, shape.into()));
    let pad = w.zero_tile(dt, &shape);
    let (raw, tok1) = w.load_masked(ptr, mask, pad, tok, &WireType::Tile(tag, shape.into()));
    (w.cast_f32(raw, dt, &shape), tok1)
}

#[allow(clippy::too_many_arguments)]
fn store_tile(
    w: &mut BodyWriter<'_>,
    buf: usize,
    dt: DType,
    val_f32: u64,
    row_2d: u64,
    stride: u64,
    col_2d: u64,
    mask: u64,
    rows: i64,
    cols: i64,
    tok: u64,
) -> u64 {
    let tag = dtype_tag(dt);
    let shape = [rows, cols];
    let i32_2d = WireType::Tile(TypeTag::I32, shape.into());
    let stride_2d = w.bcast_scalar(stride, TypeTag::I32, &shape);
    let base = w.emit_muli(row_2d, stride_2d, &i32_2d);
    let idx = w.emit_addi(base, col_2d, &i32_2d);
    let ptr_b = w.bcast_ptr(buf as u64, tag, &shape);
    let ptr = w.emit_offset(ptr_b, idx, &WireType::PtrTile(tag, shape.into()));
    let val_c = w.cast_from(val_f32, dt, &shape);
    w.store_masked(ptr, val_c, mask, tok)
}

fn to_mma(w: &mut BodyWriter<'_>, val_f32: u64, tag: TypeTag, shape: &[i64]) -> u64 {
    let mma_tag = match tag {
        TypeTag::F16 | TypeTag::BF16 => tag,
        _ => TypeTag::TF32,
    };
    w.emit_ftof(val_f32, &WireType::Tile(mma_tag, shape.into()))
}

fn mma_pair(a: DType, b: DType) -> TypeTag {
    if a == b && matches!(a, DType::F16 | DType::Bf16) {
        dtype_tag(a)
    } else {
        TypeTag::TF32
    }
}

fn emit_ragged(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, pid_y: u64, tok0: u64) {
    let Pattern::RaggedGemm {
        experts,
        tokens,
        n,
        k,
        trans_b,
        accum,
        a_buf,
        b_buf,
        c_buf,
        off_buf,
        tok_buf,
        alpha_param,
    } = &spec.pattern
    else {
        return;
    };
    let sc = spec.schedule;
    let is_splitk = spec.name.starts_with("bgemm_sk_");
    let (bm, bn, bk_raw) = ragged_tile(sc);
    let bk = if is_splitk { bk_raw.min(64) } else { bk_raw };
    let (bm_i, bn_i, bk_i) = (bm as i32, bn as i32, bk as i32);
    let (bm_l, bn_l, bk_l) = (bm as i64, bn as i64, bk as i64);
    let a_dt = spec.bufs[*a_buf].dtype;
    let b_dt = spec.bufs[*b_buf].dtype;
    let c_dt = spec.bufs[*c_buf].dtype;
    let b_tag = dtype_tag(b_dt);
    let mma_tag = if a_dt == b_dt && matches!(a_dt, DType::F16 | DType::Bf16) {
        dtype_tag(a_dt)
    } else {
        TypeTag::TF32
    };
    let lat = sc.load_latency.max(2);

    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    let e_v = dim_val(w, spec, *experts);
    let tok_v = dim_val(w, spec, *tokens);
    let n_v = dim_val(w, spec, *n);
    let k_v = dim_val(w, spec, *k);
    let rows_a = match spec.bufs[*a_buf].shape {
        Shape::Mat(r, _) => dim_val(w, spec, r),
        _ => tok_v,
    };
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());

    // Locate the unique (expert, row_start, row_end) matching tile `pid_y`.
    let scan = w.emit_for(
        c0,
        e_v,
        c1,
        &[
            (c0, i32_0d.clone()),
            (c0, i32_0d.clone()),
            (c0, i32_0d.clone()),
            (c0, i32_0d.clone()),
            (c0, i32_0d.clone()),
            (tok0, WireType::Token),
        ],
        |w, e, it| {
            let tiles_bef = it[0];
            let found = it[1];
            let exp_out = it[2];
            let cr_out = it[3];
            let ce_out = it[4];
            let t_cur = it[5];
            let (st, t1) = read_i32(w, *off_buf as u64, e, t_cur);
            let e_p1 = w.emit_addi(e, c1, &i32_0d);
            let (en, t2) = read_i32(w, *off_buf as u64, e_p1, t1);
            let diff = w.emit_subi(en, st, &i32_0d);
            let has_tok = w.emit_cmpi(PRED_GT, diff, c0, &[]);
            let cnt = w.emit_select(has_tok, diff, c0, &i32_0d);
            let bm_s = w.const_i32(bm_i);
            let nt = w.emit_divi(cnt, bm_s, ROUND_POSINF, &i32_0d);
            let through = w.emit_addi(tiles_bef, nt, &i32_0d);
            let not_found = w.emit_cmpi(PRED_EQ, found, c0, &[]);
            let in_range = w.emit_cmpi(PRED_LT, pid_y, through, &[]);
            let i1_0d = WireType::Tile(TypeTag::I1, Vec::new());
            let hit = w.emit_andi(not_found, in_range, &i1_0d);
            let local_t = w.emit_subi(pid_y, tiles_bef, &i32_0d);
            let local_r = w.emit_muli(local_t, bm_s, &i32_0d);
            let cr_cand = w.emit_addi(st, local_r, &i32_0d);
            vec![
                through,
                w.emit_select(hit, c1, found, &i32_0d),
                w.emit_select(hit, e, exp_out, &i32_0d),
                w.emit_select(hit, cr_cand, cr_out, &i32_0d),
                w.emit_select(hit, en, ce_out, &i32_0d),
                t2,
            ]
        },
    );
    let found = scan[1];
    let expert = scan[2];
    let cr = scan[3];
    let c_end = scan[4];
    let tok1 = scan[5];
    let found_gt0 = w.emit_cmpi(PRED_GT, found, c0, &[]);
    let trip = w.emit_select(found_gt0, c1, c0, &i32_0d);

    let _ = w.emit_for(c0, trip, c1, &[(tok1, WireType::Token)], |w, _, it| {
        let tok_in = it[0];
        let i32_1m = WireType::Tile(TypeTag::I32, vec![bm_l]);
        let iota_m = w.emit_iota(bm_l);
        let cr_1m = w.bcast_scalar(cr, TypeTag::I32, &[bm_l]);
        let ce_1m = w.bcast_scalar(c_end, TypeTag::I32, &[bm_l]);
        let rows_m = w.emit_addi(cr_1m, iota_m, &i32_1m);
        let row_ok_m = w.emit_cmpi(PRED_LT, rows_m, ce_1m, &[bm_l]);
        let ptr_t = w.bcast_ptr(*tok_buf as u64, TypeTag::I32, &[bm_l]);
        let tok_ptr = w.emit_offset(ptr_t, rows_m, &WireType::PtrTile(TypeTag::I32, vec![bm_l]));
        let z_1m = w.splat_i32(0, &[bm_l]);
        let (tok_row, tok2) = w.load_masked(tok_ptr, row_ok_m, z_1m, tok_in, &i32_1m);
        let a_ge0 = w.emit_cmpi(PRED_GE, tok_row, z_1m, &[bm_l]);
        let rows_a_1m = w.bcast_scalar(rows_a, TypeTag::I32, &[bm_l]);
        let a_lt = w.emit_cmpi(PRED_LT, tok_row, rows_a_1m, &[bm_l]);
        let i1_1m = WireType::Tile(TypeTag::I1, vec![bm_l]);
        let a_in_bounds = w.emit_andi(a_ge0, a_lt, &i1_1m);
        let a_ok_m = w.emit_andi(row_ok_m, a_in_bounds, &i1_1m);

        let a_shape = [bm_l, bk_l];
        let tok_col = w.emit_reshape(tok_row, &WireType::Tile(TypeTag::I32, vec![bm_l, 1]));
        let tok_2d = w.emit_bcast(tok_col, &WireType::Tile(TypeTag::I32, a_shape.into()));
        let aok_col = w.emit_reshape(a_ok_m, &WireType::Tile(TypeTag::I1, vec![bm_l, 1]));
        let aok_2d = w.emit_bcast(aok_col, &WireType::Tile(TypeTag::I1, a_shape.into()));
        let (_, k_iota) = iota_2d(w, bm_l, bk_l);
        let bk_2d = w.splat_i32(bk_i, &a_shape);
        let k_lim = w.bcast_scalar(k_v, TypeTag::I32, &a_shape);

        let pv_b = if *trans_b {
            let tv = w.view_3d(*b_buf as u64, b_tag, e_v, n_v, k_v);
            w.part_view(tv, &[1, bn_i, bk_i], b_tag, &d3, &s3, Some(PAD_ZERO))
        } else {
            let tv = w.view_3d(*b_buf as u64, b_tag, e_v, k_v, n_v);
            w.part_view(tv, &[1, bk_i, bn_i], b_tag, &d3, &s3, Some(PAD_ZERO))
        };

        let bk_s = w.const_i32(bk_i);
        let n_kt = w.emit_divi(k_v, bk_s, ROUND_POSINF, &i32_0d);
        let acc_ty = WireType::Tile(TypeTag::F32, vec![bm_l, bn_l]);
        let acc0 = w.zero_tile(DType::F32, &[bm_l, bn_l]);
        let k_loop = w.emit_for(
            c0,
            n_kt,
            c1,
            &[(acc0, acc_ty.clone()), (tok2, WireType::Token)],
            |w, kt, iter| {
                let acc_cur = iter[0];
                let t_cur = iter[1];
                let k0_base = w.emit_muli(kt, bk_s, &i32_0d);
                let k0_2d = w.bcast_scalar(k0_base, TypeTag::I32, &a_shape);
                let k_col =
                    w.emit_addi(k0_2d, k_iota, &WireType::Tile(TypeTag::I32, a_shape.into()));
                let k_ok = w.emit_cmpi(PRED_LT, k_col, k_lim, &a_shape);
                let a_mask =
                    w.emit_andi(aok_2d, k_ok, &WireType::Tile(TypeTag::I1, a_shape.into()));
                let _ = bk_2d;
                let (ta_f, t_a) = load_tile(
                    w, *a_buf, a_dt, tok_2d, k_v, k_col, a_mask, bm_l, bk_l, t_cur,
                );
                let (tb_f, t_b) = if *trans_b {
                    let (raw, tb_t) = w.load_view(
                        pv_b,
                        &[expert, pid_x, kt],
                        t_a,
                        &WireType::Tile(b_tag, vec![1, bn_l, bk_l]),
                        false,
                        lat,
                    );
                    let r = w.emit_reshape(raw, &WireType::Tile(b_tag, vec![bn_l, bk_l]));
                    let rf = w.cast_f32(r, b_dt, &[bn_l, bk_l]);
                    (
                        w.emit_permute(
                            rf,
                            &[1, 0],
                            &WireType::Tile(TypeTag::F32, vec![bk_l, bn_l]),
                        ),
                        tb_t,
                    )
                } else {
                    let (raw, tb_t) = w.load_view(
                        pv_b,
                        &[expert, kt, pid_x],
                        t_a,
                        &WireType::Tile(b_tag, vec![1, bk_l, bn_l]),
                        false,
                        lat,
                    );
                    let r = w.emit_reshape(raw, &WireType::Tile(b_tag, vec![bk_l, bn_l]));
                    (w.cast_f32(r, b_dt, &[bk_l, bn_l]), tb_t)
                };
                let ta_m = to_mma(w, ta_f, mma_tag, &[bm_l, bk_l]);
                let tb_m = to_mma(w, tb_f, mma_tag, &[bk_l, bn_l]);
                let acc_next = w.emit_mmaf(ta_m, tb_m, acc_cur, &acc_ty);
                vec![acc_next, t_b]
            },
        );
        let mut out_f32 = k_loop[0];
        let mut tok3 = k_loop[1];
        if let Some(ai) = alpha_param {
            let a_s = param_val(w, spec, *ai);
            let a_2d = w.bcast_scalar(a_s, TypeTag::F32, &[bm_l, bn_l]);
            out_f32 = w.emit_binf(Opcode::MulF, out_f32, a_2d, &acc_ty);
        }

        let c_shape = [bm_l, bn_l];
        let (rm_2d, cn_2d) = iota_2d(w, bm_l, bn_l);
        let cr_2d = w.bcast_scalar(cr, TypeTag::I32, &c_shape);
        let ce_2d = w.bcast_scalar(c_end, TypeTag::I32, &c_shape);
        let row_c = w.emit_addi(cr_2d, rm_2d, &WireType::Tile(TypeTag::I32, c_shape.into()));
        let rok_c = w.emit_cmpi(PRED_LT, row_c, ce_2d, &c_shape);
        let bn_s = w.const_i32(bn_i);
        let n0_base = w.emit_muli(pid_x, bn_s, &i32_0d);
        let n0_2d = w.bcast_scalar(n0_base, TypeTag::I32, &c_shape);
        let col_c = w.emit_addi(n0_2d, cn_2d, &WireType::Tile(TypeTag::I32, c_shape.into()));
        let n_lim = w.bcast_scalar(n_v, TypeTag::I32, &c_shape);
        let cok_c = w.emit_cmpi(PRED_LT, col_c, n_lim, &c_shape);
        let c_mask = w.emit_andi(rok_c, cok_c, &WireType::Tile(TypeTag::I1, c_shape.into()));
        if *accum {
            let (c_old, tok_c) =
                load_tile(w, *c_buf, c_dt, row_c, n_v, col_c, c_mask, bm_l, bn_l, tok3);
            tok3 = tok_c;
            out_f32 = w.emit_binf(Opcode::AddF, out_f32, c_old, &acc_ty);
        }
        let tok4 = store_tile(
            w, *c_buf, c_dt, out_f32, row_c, n_v, col_c, c_mask, bm_l, bn_l, tok3,
        );
        vec![tok4]
    });
}

fn emit_csr(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, pid_y: u64, tok0: u64) {
    let Pattern::CsrAccum {
        slots: _,
        width,
        vocab,
        dst_buf,
        uniq_buf,
        src_buf,
        off_buf,
        cnt_buf,
        rows_buf,
        scale_param,
    } = &spec.pattern
    else {
        return;
    };
    let src_dt = spec.bufs[*src_buf].dtype;
    let dst_dt = spec.bufs[*dst_buf].dtype;
    let src_tag = dtype_tag(src_dt);
    let dst_tag = dtype_tag(dst_dt);
    let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
    let s2 = [DYNAMIC_DIM, 1i64];
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());

    let slot = pid_y;
    let (cnt_v, tok1) = read_i32(w, *cnt_buf as u64, slot, tok0);
    let (first_v, tok2) = read_i32(w, *off_buf as u64, slot, tok1);
    let (tok_dst, tok3) = read_i32(w, *uniq_buf as u64, slot, tok2);
    let has_cnt = w.emit_cmpi(PRED_GT, cnt_v, c0, &[]);
    let trip = w.emit_select(has_cnt, c1, c0, &i32_0d);

    let w_v = dim_val(w, spec, *width);
    let v_v = dim_val(w, spec, *vocab);
    let tok_src = match spec.bufs[*src_buf].shape {
        Shape::Mat(t, _) => dim_val(w, spec, t),
        _ => w_v,
    };
    let scale_s = param_val(w, spec, *scale_param);

    let _ = w.emit_for(c0, trip, c1, &[(tok3, WireType::Token)], |w, _, it| {
        let t_start = it[0];
        let tv_s = w.view_2d(*src_buf as u64, src_tag, tok_src, w_v);
        let pv_s = w.part_view(tv_s, &[1, 32], src_tag, &d2, &s2, Some(PAD_ZERO));
        let vec_ty = WireType::Tile(TypeTag::F32, vec![32]);
        let acc0 = w.zero_tile(DType::F32, &[32]);
        let red = w.emit_for(
            c0,
            cnt_v,
            c1,
            &[(acc0, vec_ty.clone()), (t_start, WireType::Token)],
            |w, p, iter| {
                let acc_cur = iter[0];
                let t_cur = iter[1];
                let r_pos = w.emit_addi(first_v, p, &i32_0d);
                let (row_p, t_r) = read_i32(w, *rows_buf as u64, r_pos, t_cur);
                let (raw_s, t_s) = w.load_view(
                    pv_s,
                    &[row_p, pid_x],
                    t_r,
                    &WireType::Tile(src_tag, vec![1, 32]),
                    false,
                    0,
                );
                let s_1d = w.emit_reshape(raw_s, &WireType::Tile(src_tag, vec![32]));
                let s_f32 = w.cast_f32(s_1d, src_dt, &[32]);
                let acc_next = w.emit_binf(Opcode::AddF, acc_cur, s_f32, &vec_ty);
                vec![acc_next, t_s]
            },
        );
        let sum_f32 = red[0];
        let t_after = red[1];
        let sc_1d = w.bcast_scalar(scale_s, TypeTag::F32, &[32]);
        let scaled = w.emit_binf(Opcode::MulF, sum_f32, sc_1d, &vec_ty);
        let tv_d = w.view_2d(*dst_buf as u64, dst_tag, w_v, v_v);
        let pv_d_rd = w.part_view(tv_d, &[32, 1], dst_tag, &d2, &s2, Some(PAD_ZERO));
        let pv_d_wr = w.part_view(tv_d, &[32, 1], dst_tag, &d2, &s2, None);
        let (d_raw, t_d) = w.load_view(
            pv_d_rd,
            &[pid_x, tok_dst],
            t_after,
            &WireType::Tile(dst_tag, vec![32, 1]),
            false,
            0,
        );
        let d_1d = w.emit_reshape(d_raw, &WireType::Tile(dst_tag, vec![32]));
        let d_f32 = w.cast_f32(d_1d, dst_dt, &[32]);
        let upd = w.emit_binf(Opcode::AddF, d_f32, scaled, &vec_ty);
        let out_c = w.cast_from(upd, dst_dt, &[32]);
        let out_2d = w.emit_reshape(out_c, &WireType::Tile(dst_tag, vec![32, 1]));
        let t_end = w.store_view(out_2d, pv_d_wr, &[pid_x, tok_dst], t_d);
        vec![t_end]
    });
}

fn attn_scale(w: &mut BodyWriter<'_>, spec: &KernelSpec, scale: Option<usize>, d_v: u64) -> u64 {
    if let Some(p) = scale {
        param_val(w, spec, p)
    } else {
        let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());
        let df = w.emit_itof(d_v, false, &f32_0d);
        w.emit_unaryf(Opcode::Rsqrt, df, &f32_0d)
    }
}

fn emit_sparse(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, pid_y: u64, tok0: u64) {
    let Pattern::BlockSparseAttn {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        causal,
        q_buf,
        k_buf,
        v_buf,
        sel_buf,
        cnt_buf,
        out_buf,
        scale_param,
    } = &spec.pattern
    else {
        return;
    };
    let td = sparse_tile(spec.schedule);
    let (td_i, td_l, dt_l) = (td as i32, td as i64, ATTN_DTILE as i64);
    let dt_i = ATTN_DTILE as i32;
    let q_dt = spec.bufs[*q_buf].dtype;
    let k_dt = spec.bufs[*k_buf].dtype;
    let v_dt = spec.bufs[*v_buf].dtype;
    let o_dt = spec.bufs[*out_buf].dtype;
    let qk_tag = mma_pair(q_dt, k_dt);
    let pv_tag = mma_pair(v_dt, v_dt);
    let q_tag = dtype_tag(q_dt);
    let k_tag = dtype_tag(k_dt);
    let v_tag = dtype_tag(v_dt);
    let o_tag = dtype_tag(o_dt);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());

    let h_v = dim_val(w, spec, *heads);
    let kvh_raw = dim_val(w, spec, *kv_heads);
    let kvh_gt0 = w.emit_cmpi(PRED_GT, kvh_raw, c0, &[]);
    let kvh_v = w.emit_select(kvh_gt0, kvh_raw, c1, &i32_0d);
    let h_gt0 = w.emit_cmpi(PRED_GT, h_v, c0, &[]);
    let h_safe = w.emit_select(h_gt0, h_v, c1, &i32_0d);
    let sq_v = dim_val(w, spec, *seq_q);
    let sk_v = dim_val(w, spec, *seq_kv);
    let d_v = dim_val(w, spec, *head_dim);
    let bs_raw = dim_val(w, spec, *block_size);
    let bs_gt0 = w.emit_cmpi(PRED_GT, bs_raw, c0, &[]);
    let bs_v = w.emit_select(bs_gt0, bs_raw, c1, &i32_0d);
    let selk_v = dim_val(w, spec, *sel_k);
    let y_kvh = w.emit_muli(pid_y, kvh_v, &i32_0d);
    let kvh = w.emit_divi(y_kvh, h_safe, ROUND_ZERO, &i32_0d);

    let scale_s = attn_scale(w, spec, *scale_param, d_v);
    let log2e_s = w.const_f32(LOG2_E);
    let qk_scale_s = w.emit_binf(Opcode::MulF, scale_s, log2e_s, &f32_0d);

    // PartView loads like `emit_attn`: the selected block rows are
    // contiguous, so K/V tiles load at tile index `j0 / td` instead of
    // gathering per element (which spilled registers at td=32). Rows
    // before `b_start` in a partial leading tile are masked out below.
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    let tv_q = w.view_3d(*q_buf as u64, q_tag, h_v, sq_v, d_v);
    let pv_q = w.part_view(tv_q, &[1, td_i, dt_i], q_tag, &d3, &s3, Some(PAD_ZERO));
    let tv_k = w.view_3d(*k_buf as u64, k_tag, kvh_v, sk_v, d_v);
    let pv_k = w.part_view(tv_k, &[1, td_i, dt_i], k_tag, &d3, &s3, Some(PAD_ZERO));
    let tv_v = w.view_3d(*v_buf as u64, v_tag, kvh_v, sk_v, d_v);
    let pv_v = w.part_view(tv_v, &[1, td_i, dt_i], v_tag, &d3, &s3, Some(PAD_ZERO));
    let tv_o = w.view_3d(*out_buf as u64, o_tag, h_v, sq_v, d_v);
    let pv_o = w.part_view(tv_o, &[1, td_i, dt_i], o_tag, &d3, &s3, None);
    let lat = spec.schedule.load_latency.max(2);

    let (raw_q, tok1) = w.load_view(
        pv_q,
        &[pid_y, pid_x, c0],
        tok0,
        &WireType::Tile(q_tag, vec![1, td_l, dt_l]),
        true,
        lat,
    );
    let tq_r = w.emit_reshape(raw_q, &WireType::Tile(q_tag, vec![td_l, dt_l]));
    let tq_mma = if q_tag == qk_tag {
        tq_r
    } else {
        let tq = w.cast_f32(tq_r, q_dt, &[td_l, dt_l]);
        to_mma(w, tq, qk_tag, &[td_l, dt_l])
    };

    let td_s = w.const_i32(td_i);
    let q0 = w.emit_muli(pid_x, td_s, &i32_0d);
    let sq_m1 = w.emit_subi(sq_v, c1, &i32_0d);
    let td_m1 = w.const_i32(td_i - 1);
    let q_cand = w.emit_addi(q0, td_m1, &i32_0d);
    let sq_pos = w.emit_cmpi(PRED_GT, sq_m1, c0, &[]);
    let sq_clamped = w.emit_select(sq_pos, sq_m1, c0, &i32_0d);
    let q_last = w.emit_mini(q_cand, sq_clamped, &i32_0d);
    let qb_lo = w.emit_divi(q0, bs_v, ROUND_ZERO, &i32_0d);
    let qb_hi = w.emit_divi(q_last, bs_v, ROUND_ZERO, &i32_0d);
    let qb_hi_p1 = w.emit_addi(qb_hi, c1, &i32_0d);
    let q0_lt_sq = w.emit_cmpi(PRED_LT, q0, sq_v, &[]);
    let trip = w.emit_select(q0_lt_sq, qb_hi_p1, qb_lo, &i32_0d);

    let qk_ty = WireType::Tile(TypeTag::F32, vec![td_l, td_l]);
    let m_ty = WireType::Tile(TypeTag::F32, vec![td_l, 1]);
    let acc_ty = WireType::Tile(TypeTag::F32, vec![td_l, dt_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![td_l, td_l]);
    let neg_inf_qk = w.splat_f32(f32::NEG_INFINITY, &[td_l, td_l]);
    let neg_inf_m = w.splat_f32(f32::NEG_INFINITY, &[td_l, 1]);
    let zero_m = w.splat_f32(0.0, &[td_l, 1]);
    let zero_qk = w.zero_tile(DType::F32, &[td_l, td_l]);
    let acc0 = w.zero_tile(DType::F32, &[td_l, dt_l]);

    let outer = w.emit_for(
        qb_lo,
        trip,
        c1,
        &[
            (neg_inf_m, m_ty.clone()),
            (zero_m, m_ty.clone()),
            (acc0, acc_ty.clone()),
            (tok1, WireType::Token),
        ],
        |w, qb, oit| {
            let (cnt_raw, t_c) = read_i32(w, *cnt_buf as u64, qb, oit[3]);
            let cnt_b = w.emit_mini(cnt_raw, selk_v, &i32_0d);
            let (offs_m_qk2, _) = iota_2d(w, td_l, td_l);
            let q0_qk2 = w.bcast_scalar(q0, TypeTag::I32, &[td_l, td_l]);
            let qrows_qk2 = w.emit_addi(
                q0_qk2,
                offs_m_qk2,
                &WireType::Tile(TypeTag::I32, vec![td_l, td_l]),
            );
            let bs_qk2 = w.bcast_scalar(bs_v, TypeTag::I32, &[td_l, td_l]);
            let q_blk_qk2 = w.emit_divi(
                qrows_qk2,
                bs_qk2,
                ROUND_ZERO,
                &WireType::Tile(TypeTag::I32, vec![td_l, td_l]),
            );
            let sq_qk2 = w.bcast_scalar(sq_v, TypeTag::I32, &[td_l, td_l]);
            let qok_qk2 = w.emit_cmpi(PRED_LT, qrows_qk2, sq_qk2, &[td_l, td_l]);
            let qb_2d = w.bcast_scalar(qb, TypeTag::I32, &[td_l, td_l]);
            let eq_qb = w.emit_cmpi(PRED_EQ, q_blk_qk2, qb_2d, &[td_l, td_l]);
            let row_qb = w.emit_andi(qok_qk2, eq_qb, &i1_qk);
            let qb_off = w.emit_muli(qb, selk_v, &i32_0d);
            w.emit_for(
                c0,
                cnt_b,
                c1,
                &[
                    (oit[0], m_ty.clone()),
                    (oit[1], m_ty.clone()),
                    (oit[2], acc_ty.clone()),
                    (t_c, WireType::Token),
                ],
                |w, sb, sit| {
                    let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
                    let (blk, t_s) = read_i32(w, *sel_buf as u64, s_pos, sit[3]);
                    let b_start = w.emit_muli(blk, bs_v, &i32_0d);
                    let b_end_cand = w.emit_addi(b_start, bs_v, &i32_0d);
                    let b_end = w.emit_mini(b_end_cand, sk_v, &i32_0d);
                    let b_span = w.emit_subi(b_end, b_start, &i32_0d);
                    let b_pos = w.emit_cmpi(PRED_GT, b_span, c0, &[]);
                    let b_nn = w.emit_select(b_pos, b_span, c0, &i32_0d);
                    let n_sub = w.emit_divi(b_nn, td_s, ROUND_POSINF, &i32_0d);
                    w.emit_for(
                        c0,
                        n_sub,
                        c1,
                        &[
                            (sit[0], m_ty.clone()),
                            (sit[1], m_ty.clone()),
                            (sit[2], acc_ty.clone()),
                            (t_s, WireType::Token),
                        ],
                        |w, sub, nit| {
                            let m_i = nit[0];
                            let l_i = nit[1];
                            let acc_cur = nit[2];
                            let sub_off = w.emit_muli(sub, td_s, &i32_0d);
                            let j0 = w.emit_addi(b_start, sub_off, &i32_0d);
                            let tile_j = w.emit_divi(j0, td_s, ROUND_ZERO, &i32_0d);
                            let (raw_k, _) = w.load_view(
                                pv_k,
                                &[kvh, tile_j, c0],
                                nit[3],
                                &WireType::Tile(k_tag, vec![1, td_l, dt_l]),
                                true,
                                lat,
                            );
                            let tk_r =
                                w.emit_reshape(raw_k, &WireType::Tile(k_tag, vec![td_l, dt_l]));
                            let tk_mma = if k_tag == qk_tag {
                                w.emit_permute(
                                    tk_r,
                                    &[1, 0],
                                    &WireType::Tile(qk_tag, vec![dt_l, td_l]),
                                )
                            } else {
                                let tk_f = w.cast_f32(tk_r, k_dt, &[td_l, dt_l]);
                                let tk_t = w.emit_permute(
                                    tk_f,
                                    &[1, 0],
                                    &WireType::Tile(TypeTag::F32, vec![dt_l, td_l]),
                                );
                                to_mma(w, tk_t, qk_tag, &[dt_l, td_l])
                            };
                            let qk = w.emit_mmaf(tq_mma, tk_mma, zero_qk, &qk_ty);
                            let qk_scale = w.bcast_scalar(qk_scale_s, TypeTag::F32, &[td_l, td_l]);
                            let qk_s = w.emit_binf(Opcode::MulF, qk, qk_scale, &qk_ty);

                            let (offs_m_qk, offs_n_rel) = iota_2d(w, td_l, td_l);
                            let causal_lim = if *causal {
                                let q0_qk = w.bcast_scalar(q0, TypeTag::I32, &[td_l, td_l]);
                                let qrows_qk = w.emit_addi(
                                    q0_qk,
                                    offs_m_qk,
                                    &WireType::Tile(TypeTag::I32, vec![td_l, td_l]),
                                );
                                let shift = w.emit_subi(sk_v, sq_v, &i32_0d);
                                let shift_qk = w.bcast_scalar(shift, TypeTag::I32, &[td_l, td_l]);
                                Some(w.emit_addi(
                                    qrows_qk,
                                    shift_qk,
                                    &WireType::Tile(TypeTag::I32, vec![td_l, td_l]),
                                ))
                            } else {
                                None
                            };

                            let jbase = w.emit_muli(tile_j, td_s, &i32_0d);
                            let j0_qk = w.bcast_scalar(jbase, TypeTag::I32, &[td_l, td_l]);
                            let offs_n = w.emit_addi(
                                j0_qk,
                                offs_n_rel,
                                &WireType::Tile(TypeTag::I32, vec![td_l, td_l]),
                            );
                            let bend_qk = w.bcast_scalar(b_end, TypeTag::I32, &[td_l, td_l]);
                            let on_ok = w.emit_cmpi(PRED_LT, offs_n, bend_qk, &[td_l, td_l]);
                            let bstart_qk = w.bcast_scalar(b_start, TypeTag::I32, &[td_l, td_l]);
                            let start_ok = w.emit_cmpi(PRED_GE, offs_n, bstart_qk, &[td_l, td_l]);
                            let mut mask = w.emit_andi(row_qb, on_ok, &i1_qk);
                            mask = w.emit_andi(mask, start_ok, &i1_qk);
                            if let Some(lim) = causal_lim {
                                let c_ok = w.emit_cmpi(PRED_LE, offs_n, lim, &[td_l, td_l]);
                                mask = w.emit_andi(mask, c_ok, &i1_qk);
                            }
                            let qk_masked = w.emit_select(mask, qk_s, neg_inf_qk, &qk_ty);
                            let rmax_1d =
                                w.emit_reduce(qk_masked, 1, &[td_l], ReduceOp::Max, DType::F32);
                            let rmax = w.emit_reshape(rmax_1d, &m_ty);
                            let m_ij = w.emit_binf(Opcode::MaxF, m_i, rmax, &m_ty);
                            let m_valid = w.emit_cmpf(PRED_GT, m_ij, neg_inf_m, &[td_l, 1]);
                            let m_safe = w.emit_select(m_valid, m_ij, zero_m, &m_ty);
                            let ms_qk = w.emit_bcast(m_safe, &qk_ty);
                            let qk_sub = w.emit_binf(Opcode::SubF, qk_masked, ms_qk, &qk_ty);
                            let p = w.emit_unaryf(Opcode::Exp2, qk_sub, &qk_ty);
                            let l_1d = w.emit_reduce(p, 1, &[td_l], ReduceOp::Sum, DType::F32);
                            let l_ij = w.emit_reshape(l_1d, &m_ty);
                            let m_diff = w.emit_binf(Opcode::SubF, m_i, m_safe, &m_ty);
                            let alpha = w.emit_unaryf(Opcode::Exp2, m_diff, &m_ty);
                            let l_next = w.emit_fma(l_i, alpha, l_ij, &m_ty);
                            let alpha_acc = w.emit_bcast(alpha, &acc_ty);
                            let acc_s = w.emit_binf(Opcode::MulF, acc_cur, alpha_acc, &acc_ty);
                            let (raw_v, t_v) = w.load_view(
                                pv_v,
                                &[kvh, tile_j, c0],
                                nit[3],
                                &WireType::Tile(v_tag, vec![1, td_l, dt_l]),
                                true,
                                lat,
                            );
                            let tv_r =
                                w.emit_reshape(raw_v, &WireType::Tile(v_tag, vec![td_l, dt_l]));
                            let p_mma = to_mma(w, p, pv_tag, &[td_l, td_l]);
                            let tv_mma = if v_tag == pv_tag {
                                tv_r
                            } else {
                                let tv = w.cast_f32(tv_r, v_dt, &[td_l, dt_l]);
                                to_mma(w, tv, pv_tag, &[td_l, dt_l])
                            };
                            let acc_next = w.emit_mmaf(p_mma, tv_mma, acc_s, &acc_ty);
                            vec![m_ij, l_next, acc_next, t_v]
                        },
                    )
                },
            )
        },
    );

    let l_final = outer[1];
    let acc_final = outer[2];
    let tok_end = outer[3];
    let one_m = w.splat_f32(1.0, &[td_l, 1]);
    let l_pos = w.emit_cmpf(PRED_GT, l_final, zero_m, &[td_l, 1]);
    let l_safe = w.emit_select(l_pos, l_final, one_m, &m_ty);
    let recip_l = w.emit_binf(Opcode::DivF, one_m, l_safe, &m_ty);
    let inv_l = w.emit_select(l_pos, recip_l, zero_m, &m_ty);
    let inv_l_acc = w.emit_bcast(inv_l, &acc_ty);
    let out_f32 = w.emit_binf(Opcode::MulF, acc_final, inv_l_acc, &acc_ty);
    let out_c = w.cast_from(out_f32, o_dt, &[td_l, dt_l]);
    let out_3d = w.emit_reshape(out_c, &WireType::Tile(o_tag, vec![1, td_l, dt_l]));
    let tok_o = w.store_view(out_3d, pv_o, &[pid_y, pid_x, c0], tok_end);
    if spec.bufs.len() > 6 {
        let m_final = outer[0];
        let log2e_m = w.splat_f32(LOG2_E, &[td_l, 1]);
        let ln_l = w.emit_unaryf(Opcode::Log, l_safe, &m_ty);
        let log2_l = w.emit_binf(Opcode::MulF, ln_l, log2e_m, &m_ty);
        let lse_raw = w.emit_binf(Opcode::AddF, m_final, log2_l, &m_ty);
        let big_m = w.splat_f32(1.0e30, &[td_l, 1]);
        let lse_safe = w.emit_select(l_pos, lse_raw, big_m, &m_ty);
        let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
        let s2 = [DYNAMIC_DIM, 1i64];
        let tv_l = w.view_2d(6u64, TypeTag::F32, h_safe, sq_v);
        let pv_l = w.part_view(tv_l, &[1, td_i], TypeTag::F32, &d2, &s2, None);
        let lse_2d = w.emit_reshape(lse_safe, &WireType::Tile(TypeTag::F32, vec![1, td_l]));
        let _ = w.store_view(lse_2d, pv_l, &[pid_y, pid_x], tok_o);
    }
}

struct PullCtx {
    causal: bool,
    q_buf: usize,
    k_buf: usize,
    v_buf: usize,
    do_buf: usize,
    q_dt: DType,
    k_dt: DType,
    v_dt: DType,
    do_dt: DType,
    qk_tag: TypeTag,
    dov_tag: TypeTag,
    sq_v: u64,
    sk_v: u64,
    d_v: u64,
    bs_v: u64,
    td_s: u64,
    td_l: i64,
    dt_l: i64,
    lat: u32,
    fast_tma: bool,
    c0: u64,
    qk_sc: u64,
}

fn make_pvn(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    dims: [u64; 3],
    rn: i64,
    pad: Option<u8>,
) -> u64 {
    let tag = dtype_tag(dt);
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    let ptr = if ctx.fast_tma {
        w.assume_div(buf as u64, tag, 16)
    } else {
        buf as u64
    };
    let tv = w.view_3d(ptr, tag, dims[0], dims[1], dims[2]);
    w.part_view(tv, &[1, rn as i32, ctx.dt_l as i32], tag, &d3, &s3, pad)
}

fn make_pv3(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    dims: [u64; 3],
    pad: Option<u8>,
) -> u64 {
    make_pvn(w, ctx, buf, dt, dims, ctx.td_l, pad)
}

fn make_pvr(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    rows: u64,
    cols: u64,
    rn: i64,
) -> u64 {
    let d2 = [DYNAMIC_DIM, DYNAMIC_DIM];
    let s2 = [DYNAMIC_DIM, 1i64];
    let ptr = if ctx.fast_tma {
        w.assume_div(buf as u64, TypeTag::F32, 16)
    } else {
        buf as u64
    };
    let tv = w.view_2d(ptr, TypeTag::F32, rows, cols);
    w.part_view(tv, &[1, rn as i32], TypeTag::F32, &d2, &s2, Some(PAD_ZERO))
}

fn read_pvn(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    pv: u64,
    dt: DType,
    idxs: [u64; 3],
    rn: i64,
    tok: u64,
) -> (u64, u64) {
    let tag = dtype_tag(dt);
    let (raw, t_out) = w.load_view(
        pv,
        &idxs,
        tok,
        &WireType::Tile(tag, vec![1, rn, ctx.dt_l]),
        true,
        ctx.lat,
    );
    let r = w.emit_reshape(raw, &WireType::Tile(tag, vec![rn, ctx.dt_l]));
    (r, t_out)
}

fn mma_n(w: &mut BodyWriter<'_>, ctx: &PullCtx, raw: u64, dt: DType, mma: TypeTag, rn: i64) -> u64 {
    if dtype_tag(dt) == mma {
        raw
    } else {
        let f = w.cast_f32(raw, dt, &[rn, ctx.dt_l]);
        to_mma(w, f, mma, &[rn, ctx.dt_l])
    }
}

fn mma_tile(w: &mut BodyWriter<'_>, ctx: &PullCtx, raw: u64, dt: DType, mma: TypeTag) -> u64 {
    mma_n(w, ctx, raw, dt, mma, ctx.td_l)
}

fn perm_n(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    raw: u64,
    dt: DType,
    mma: TypeTag,
    rn: i64,
) -> u64 {
    if dtype_tag(dt) == mma {
        w.emit_permute(raw, &[1, 0], &WireType::Tile(mma, vec![ctx.dt_l, rn]))
    } else {
        let f = w.cast_f32(raw, dt, &[rn, ctx.dt_l]);
        let t = w.emit_permute(
            f,
            &[1, 0],
            &WireType::Tile(TypeTag::F32, vec![ctx.dt_l, rn]),
        );
        to_mma(w, t, mma, &[ctx.dt_l, rn])
    }
}

fn perm_mma(w: &mut BodyWriter<'_>, ctx: &PullCtx, raw: u64, dt: DType, mma: TypeTag) -> u64 {
    perm_n(w, ctx, raw, dt, mma, ctx.td_l)
}

fn write_pv3(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    pv: u64,
    dt: DType,
    val_f32: u64,
    idxs: [u64; 3],
    tok: u64,
) -> u64 {
    let tag = dtype_tag(dt);
    let val_c = w.cast_from(val_f32, dt, &[ctx.td_l, ctx.dt_l]);
    let val_3 = w.emit_reshape(val_c, &WireType::Tile(tag, vec![1, ctx.td_l, ctx.dt_l]));
    w.store_view(val_3, pv, &idxs, tok)
}

fn read_pvr(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    pv: u64,
    head: u64,
    tile: u64,
    rn: i64,
    tok: u64,
) -> (u64, u64) {
    let row_ty = WireType::Tile(TypeTag::F32, vec![1, rn]);
    w.load_view(pv, &[head, tile], tok, &row_ty, true, ctx.lat)
}

fn load_kvt(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    dims: [u64; 3],
    idxs: [u64; 3],
    tok: u64,
) -> (u64, u64) {
    let pv = make_pv3(w, ctx, buf, dt, dims, Some(PAD_ZERO));
    read_pvn(w, ctx, pv, dt, idxs, ctx.td_l, tok)
}

fn store_kvt(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    val_f32: u64,
    dims: [u64; 3],
    idxs: [u64; 3],
    tok: u64,
) -> u64 {
    let pv = make_pv3(w, ctx, buf, dt, dims, None);
    write_pv3(w, ctx, pv, dt, val_f32, idxs, tok)
}

fn load_lse(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    rows: u64,
    cols: u64,
    head: u64,
    q_tile: u64,
    tok: u64,
) -> (u64, u64) {
    let pv = make_pvr(w, ctx, buf, rows, cols, ctx.td_l);
    let (v_1d, t_out) = read_pvr(w, ctx, pv, head, q_tile, ctx.td_l, tok);
    let col_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, 1]);
    (w.emit_reshape(v_1d, &col_ty), t_out)
}

#[allow(clippy::too_many_arguments)]
fn load_raw1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    row0: u64,
    row_lim: u64,
    head_off: u64,
    tok: u64,
) -> (u64, u64) {
    let (td_l, dt_l) = (ctx.td_l, ctx.dt_l);
    let i32_r = WireType::Tile(TypeTag::I32, vec![td_l, 1]);
    let i32_c = WireType::Tile(TypeTag::I32, vec![1, dt_l]);
    let i32_2d = WireType::Tile(TypeTag::I32, vec![td_l, dt_l]);
    let i1_2d = WireType::Tile(TypeTag::I1, vec![td_l, dt_l]);

    let ir = w.emit_iota(td_l);
    let r_i = w.emit_reshape(ir, &i32_r);
    let r0_r = w.bcast_scalar(row0, TypeTag::I32, &[td_l, 1]);
    let rows = w.emit_addi(r0_r, r_i, &i32_r);
    let rlim_r = w.bcast_scalar(row_lim, TypeTag::I32, &[td_l, 1]);
    let r_ok = w.emit_cmpi(PRED_LT, rows, rlim_r, &[td_l, 1]);
    let h_r = w.bcast_scalar(head_off, TypeTag::I32, &[td_l, 1]);
    let r_abs = w.emit_addi(h_r, rows, &i32_r);
    let d_r = w.bcast_scalar(ctx.d_v, TypeTag::I32, &[td_l, 1]);
    let row_off = w.emit_muli(r_abs, d_r, &i32_r);

    let ic = w.emit_iota(dt_l);
    let c_i = w.emit_reshape(ic, &i32_c);
    let d_c = w.bcast_scalar(ctx.d_v, TypeTag::I32, &[1, dt_l]);
    let c_ok = w.emit_cmpi(PRED_LT, c_i, d_c, &[1, dt_l]);

    let row_2d = w.emit_bcast(row_off, &i32_2d);
    let col_2d = w.emit_bcast(c_i, &i32_2d);
    let idx = w.emit_addi(row_2d, col_2d, &i32_2d);
    let rok_2d = w.emit_bcast(r_ok, &i1_2d);
    let cok_2d = w.emit_bcast(c_ok, &i1_2d);
    let mask = w.emit_andi(rok_2d, cok_2d, &i1_2d);

    let tag = dtype_tag(dt);
    let shape = [td_l, dt_l];
    let ptr_b = w.bcast_ptr(buf as u64, tag, &shape);
    let ptr = w.emit_offset(ptr_b, idx, &WireType::PtrTile(tag, shape.into()));
    let pad = w.zero_tile(dt, &shape);
    w.load_masked(ptr, mask, pad, tok, &WireType::Tile(tag, shape.into()))
}

#[allow(clippy::too_many_arguments)]
fn load_vec1d(
    w: &mut BodyWriter<'_>,
    buf: usize,
    row0: u64,
    row_lim: u64,
    head_off: u64,
    td_l: i64,
    pad_val: f32,
    tok: u64,
) -> (u64, u64) {
    let i32_c = WireType::Tile(TypeTag::I32, vec![1, td_l]);
    let f32_c = WireType::Tile(TypeTag::F32, vec![1, td_l]);
    let ic = w.emit_iota(td_l);
    let c_i = w.emit_reshape(ic, &i32_c);
    let r0_c = w.bcast_scalar(row0, TypeTag::I32, &[1, td_l]);
    let rows = w.emit_addi(r0_c, c_i, &i32_c);
    let rlim_c = w.bcast_scalar(row_lim, TypeTag::I32, &[1, td_l]);
    let mask = w.emit_cmpi(PRED_LT, rows, rlim_c, &[1, td_l]);
    let h_c = w.bcast_scalar(head_off, TypeTag::I32, &[1, td_l]);
    let idx = w.emit_addi(h_c, rows, &i32_c);
    let ptr_b = w.bcast_ptr(buf as u64, TypeTag::F32, &[1, td_l]);
    let ptr = w.emit_offset(ptr_b, idx, &WireType::PtrTile(TypeTag::F32, vec![1, td_l]));
    let pad = w.splat_f32(pad_val, &[1, td_l]);
    w.load_masked(ptr, mask, pad, tok, &f32_c)
}

fn load_t1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    buf: usize,
    dt: DType,
    row0: u64,
    row_lim: u64,
    head_off: u64,
    tok: u64,
) -> (u64, u64) {
    let (raw, tok1) = load_raw1d(w, ctx, buf, dt, row0, row_lim, head_off, tok);
    (w.cast_f32(raw, dt, &[ctx.td_l, ctx.dt_l]), tok1)
}

fn qdo_1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    h_sq: u64,
    q0: u64,
    q_lim: u64,
    tok: u64,
) -> (u64, u64, u64) {
    let (tq_f, t_q) = load_t1d(w, ctx, ctx.q_buf, ctx.q_dt, q0, q_lim, h_sq, tok);
    let (tdo_f, t_do) = load_t1d(w, ctx, ctx.do_buf, ctx.do_dt, q0, q_lim, h_sq, t_q);
    let tq_m = to_mma(w, tq_f, ctx.qk_tag, &[ctx.td_l, ctx.dt_l]);
    let tdo_m = to_mma(w, tdo_f, ctx.dov_tag, &[ctx.td_l, ctx.dt_l]);
    (tq_m, tdo_m, t_do)
}

fn vdp_1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    k0: u64,
    k_lim: u64,
    kv_off: u64,
    tdo_m: u64,
    tok: u64,
) -> (u64, u64) {
    let (tv_f, t_v) = load_t1d(w, ctx, ctx.v_buf, ctx.v_dt, k0, k_lim, kv_off, tok);
    let tv_t = w.emit_permute(
        tv_f,
        &[1, 0],
        &WireType::Tile(TypeTag::F32, vec![ctx.dt_l, ctx.td_l]),
    );
    let vt_m = to_mma(w, tv_t, ctx.dov_tag, &[ctx.dt_l, ctx.td_l]);
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let z = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let dp = w.emit_mmaf(tdo_m, vt_m, z, &qk_ty);
    (dp, t_v)
}

fn kqk_1d(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    k0: u64,
    k_lim: u64,
    kv_off: u64,
    tq_m: u64,
    keep_nt: bool,
    tok: u64,
) -> (u64, Option<u64>, u64) {
    let (tk_f, t_k) = load_t1d(w, ctx, ctx.k_buf, ctx.k_dt, k0, k_lim, kv_off, tok);
    let tk_nt = if keep_nt {
        Some(to_mma(w, tk_f, ctx.qk_tag, &[ctx.td_l, ctx.dt_l]))
    } else {
        None
    };
    let tk_t = w.emit_permute(
        tk_f,
        &[1, 0],
        &WireType::Tile(TypeTag::F32, vec![ctx.dt_l, ctx.td_l]),
    );
    let kt_m = to_mma(w, tk_t, ctx.qk_tag, &[ctx.dt_l, ctx.td_l]);
    let qk_ty = WireType::Tile(TypeTag::F32, vec![ctx.td_l, ctx.td_l]);
    let z = w.zero_tile(DType::F32, &[ctx.td_l, ctx.td_l]);
    let qk = w.emit_mmaf(tq_m, kt_m, z, &qk_ty);
    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[ctx.td_l, ctx.td_l]);
    let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &qk_ty);
    (s_ij, tk_nt, t_k)
}

fn pull_mask(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    q0: u64,
    q_lim: u64,
    k0: u64,
    k_lim: u64,
    qb_opt: Option<u64>,
) -> u64 {
    let i32_r = WireType::Tile(TypeTag::I32, vec![ctx.td_l, 1]);
    let i32_c = WireType::Tile(TypeTag::I32, vec![1, ctx.td_l]);
    let i32_qk = WireType::Tile(TypeTag::I32, vec![ctx.td_l, ctx.td_l]);
    let i1_qk = WireType::Tile(TypeTag::I1, vec![ctx.td_l, ctx.td_l]);

    let ir = w.emit_iota(ctx.td_l);
    let qm = w.emit_reshape(ir, &i32_r);
    let q0_r = w.bcast_scalar(q0, TypeTag::I32, &[ctx.td_l, 1]);
    let qrows = w.emit_addi(q0_r, qm, &i32_r);
    let ql_r = w.bcast_scalar(q_lim, TypeTag::I32, &[ctx.td_l, 1]);
    let mut qok = w.emit_cmpi(PRED_LT, qrows, ql_r, &[ctx.td_l, 1]);
    if let Some(qb) = qb_opt {
        let bs_r = w.bcast_scalar(ctx.bs_v, TypeTag::I32, &[ctx.td_l, 1]);
        let qblk = w.emit_divi(qrows, bs_r, ROUND_ZERO, &i32_r);
        let qb_r = w.bcast_scalar(qb, TypeTag::I32, &[ctx.td_l, 1]);
        let eq = w.emit_cmpi(PRED_EQ, qblk, qb_r, &[ctx.td_l, 1]);
        qok = w.emit_andi(qok, eq, &WireType::Tile(TypeTag::I1, vec![ctx.td_l, 1]));
    }

    let ic = w.emit_iota(ctx.td_l);
    let kn = w.emit_reshape(ic, &i32_c);
    let k0_c = w.bcast_scalar(k0, TypeTag::I32, &[1, ctx.td_l]);
    let kcols = w.emit_addi(k0_c, kn, &i32_c);
    let kl_c = w.bcast_scalar(k_lim, TypeTag::I32, &[1, ctx.td_l]);
    let kok = w.emit_cmpi(PRED_LT, kcols, kl_c, &[1, ctx.td_l]);

    let qok_2d = w.emit_bcast(qok, &i1_qk);
    let kok_2d = w.emit_bcast(kok, &i1_qk);
    let mut mask = w.emit_andi(qok_2d, kok_2d, &i1_qk);
    if ctx.causal {
        let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
        let sh = w.emit_subi(ctx.sk_v, ctx.sq_v, &i32_0d);
        let sh_r = w.bcast_scalar(sh, TypeTag::I32, &[ctx.td_l, 1]);
        let lim = w.emit_addi(qrows, sh_r, &i32_r);
        let kcols_2d = w.emit_bcast(kcols, &i32_qk);
        let lim_2d = w.emit_bcast(lim, &i32_qk);
        let c_ok = w.emit_cmpi(PRED_LE, kcols_2d, lim_2d, &[ctx.td_l, ctx.td_l]);
        mask = w.emit_andi(mask, c_ok, &i1_qk);
    }
    mask
}

#[allow(clippy::too_many_arguments)]
fn rect_mask(
    w: &mut BodyWriter<'_>,
    ctx: &PullCtx,
    q0: u64,
    q_lim: u64,
    qn: i64,
    k0: u64,
    k_lim: u64,
    kn: i64,
    trans: bool,
) -> u64 {
    let (rn, cn) = if trans { (kn, qn) } else { (qn, kn) };
    let (r0, r_lim, c0, c_lim) = if trans {
        (k0, k_lim, q0, q_lim)
    } else {
        (q0, q_lim, k0, k_lim)
    };
    let i32_r = WireType::Tile(TypeTag::I32, vec![rn, 1]);
    let i32_c = WireType::Tile(TypeTag::I32, vec![1, cn]);
    let i32_2d = WireType::Tile(TypeTag::I32, vec![rn, cn]);
    let i1_2d = WireType::Tile(TypeTag::I1, vec![rn, cn]);

    let ir = w.emit_iota(rn);
    let rm = w.emit_reshape(ir, &i32_r);
    let r0_t = w.bcast_scalar(r0, TypeTag::I32, &[rn, 1]);
    let r_idx = w.emit_addi(r0_t, rm, &i32_r);
    let rl_t = w.bcast_scalar(r_lim, TypeTag::I32, &[rn, 1]);
    let r_ok = w.emit_cmpi(PRED_LT, r_idx, rl_t, &[rn, 1]);

    let ic = w.emit_iota(cn);
    let cm = w.emit_reshape(ic, &i32_c);
    let c0_t = w.bcast_scalar(c0, TypeTag::I32, &[1, cn]);
    let c_idx = w.emit_addi(c0_t, cm, &i32_c);
    let cl_t = w.bcast_scalar(c_lim, TypeTag::I32, &[1, cn]);
    let c_ok = w.emit_cmpi(PRED_LT, c_idx, cl_t, &[1, cn]);

    let rok_2d = w.emit_bcast(r_ok, &i1_2d);
    let cok_2d = w.emit_bcast(c_ok, &i1_2d);
    let mut mask = w.emit_andi(rok_2d, cok_2d, &i1_2d);
    if ctx.causal {
        let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
        let sh = w.emit_subi(ctx.sk_v, ctx.sq_v, &i32_0d);
        if trans {
            let sh_c = w.bcast_scalar(sh, TypeTag::I32, &[1, cn]);
            let lim = w.emit_addi(c_idx, sh_c, &i32_c);
            let k_2d = w.emit_bcast(r_idx, &i32_2d);
            let lim_2d = w.emit_bcast(lim, &i32_2d);
            let c_le = w.emit_cmpi(PRED_LE, k_2d, lim_2d, &[rn, cn]);
            mask = w.emit_andi(mask, c_le, &i1_2d);
        } else {
            let sh_r = w.bcast_scalar(sh, TypeTag::I32, &[rn, 1]);
            let lim = w.emit_addi(r_idx, sh_r, &i32_r);
            let k_2d = w.emit_bcast(c_idx, &i32_2d);
            let lim_2d = w.emit_bcast(lim, &i32_2d);
            let c_le = w.emit_cmpi(PRED_LE, k_2d, lim_2d, &[rn, cn]);
            mask = w.emit_andi(mask, c_le, &i1_2d);
        }
    }
    mask
}

fn finish_lse(w: &mut BodyWriter<'_>, m_f: u64, l_f: u64, dn_f: u64, td_l: i64) -> (u64, u64, u64) {
    let m_ty = WireType::Tile(TypeTag::F32, vec![td_l, 1]);
    let zero_m = w.splat_f32(0.0, &[td_l, 1]);
    let one_m = w.splat_f32(1.0, &[td_l, 1]);
    let l_pos = w.emit_cmpf(PRED_GT, l_f, zero_m, &[td_l, 1]);
    let l_safe = w.emit_select(l_pos, l_f, one_m, &m_ty);
    let recip_l = w.emit_binf(Opcode::DivF, one_m, l_safe, &m_ty);
    let inv_l_m = w.emit_select(l_pos, recip_l, zero_m, &m_ty);
    let d_m = w.emit_binf(Opcode::MulF, dn_f, inv_l_m, &m_ty);
    let m_safe_f = w.emit_select(l_pos, m_f, zero_m, &m_ty);
    (m_safe_f, inv_l_m, d_m)
}

fn span_sub(w: &mut BodyWriter<'_>, b_start: u64, b_end: u64, ctx: &PullCtx) -> u64 {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let span = w.emit_subi(b_end, b_start, &i32_0d);
    let pos = w.emit_cmpi(PRED_GT, span, ctx.c0, &[]);
    let nn = w.emit_select(pos, span, ctx.c0, &i32_0d);
    w.emit_divi(nn, ctx.td_s, ROUND_POSINF, &i32_0d)
}

fn pull_dq(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, pid_y: u64, tok0: u64, td: u32) {
    let Pattern::SparseAttnPull {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        causal,
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        dq_buf,
        scale_param,
        ..
    } = &spec.pattern
    else {
        return;
    };
    let dense = *sel_buf == *cnt_buf && spec.bufs.len() >= 10;
    let has_lse = !dense && spec.bufs.len() >= 11;
    let (td_i, td_l, dt_l) = (td as i32, td as i64, ATTN_DTILE as i64);
    let (q_dt, k_dt, v_dt) = (
        spec.bufs[*q_buf].dtype,
        spec.bufs[*k_buf].dtype,
        spec.bufs[*v_buf].dtype,
    );
    let (do_dt, dq_dt) = (spec.bufs[*do_buf].dtype, spec.bufs[*dq_buf].dtype);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());

    let h_v = dim_val(w, spec, *heads);
    let kvh_raw = dim_val(w, spec, *kv_heads);
    let kvh_gt0 = w.emit_cmpi(PRED_GT, kvh_raw, c0, &[]);
    let kvh_v = w.emit_select(kvh_gt0, kvh_raw, c1, &i32_0d);
    let h_gt0 = w.emit_cmpi(PRED_GT, h_v, c0, &[]);
    let h_safe = w.emit_select(h_gt0, h_v, c1, &i32_0d);
    let sq_v = dim_val(w, spec, *seq_q);
    let sk_v = dim_val(w, spec, *seq_kv);
    let d_v = dim_val(w, spec, *head_dim);
    let bs_raw = dim_val(w, spec, *block_size);
    let bs_gt0 = w.emit_cmpi(PRED_GT, bs_raw, c0, &[]);
    let bs_v = w.emit_select(bs_gt0, bs_raw, c1, &i32_0d);
    let selk_v = dim_val(w, spec, *sel_k);
    let y_kvh = w.emit_muli(pid_y, kvh_v, &i32_0d);
    let kvh = w.emit_divi(y_kvh, h_safe, ROUND_ZERO, &i32_0d);

    let scale_s = attn_scale(w, spec, *scale_param, d_v);
    let log2e_s = w.const_f32(LOG2_E);
    let qk_sc = w.emit_binf(Opcode::MulF, scale_s, log2e_s, &f32_0d);
    let td_s = w.const_i32(td_i);
    let q0 = w.emit_muli(pid_x, td_s, &i32_0d);
    let qk_tag = mma_pair(q_dt, k_dt);
    let dov_tag = mma_pair(do_dt, v_dt);
    let fast_tma = (dense || has_lse) && qk_tag != TypeTag::TF32 && dov_tag != TypeTag::TF32;
    // Dense TF32 pull spills at lat=0 on sm_89 (tile-parity audit);
    // request the flash-style pipelining hint on dense paths.
    let lat = if fast_tma || dense { 2 } else { 0 };

    let ctx = PullCtx {
        causal: *causal,
        q_buf: *q_buf,
        k_buf: *k_buf,
        v_buf: *v_buf,
        do_buf: *do_buf,
        q_dt,
        k_dt,
        v_dt,
        do_dt,
        qk_tag,
        dov_tag,
        sq_v,
        sk_v,
        d_v,
        bs_v,
        td_s,
        td_l,
        dt_l,
        lat,
        fast_tma,
        c0,
        qk_sc,
    };

    let active_q = w.emit_cmpi(PRED_LT, q0, sq_v, &[]);
    let active_h = w.emit_cmpi(PRED_LT, pid_y, h_v, &[]);
    let active = w.emit_andi(active_q, active_h, &WireType::Tile(TypeTag::I1, Vec::new()));
    let trip = w.emit_select(active, c1, c0, &i32_0d);

    let _ = w.emit_for(c0, trip, c1, &[(tok0, WireType::Token)], |w, _, it| {
        let t_in = it[0];
        let kv_base_s = w.emit_muli(kvh, sk_v, &i32_0d);
        let (tq_raw, t_q) = load_kvt(
            w,
            &ctx,
            *q_buf,
            q_dt,
            [h_safe, sq_v, d_v],
            [pid_y, pid_x, c0],
            t_in,
        );
        let (tdo_raw, t_do) = load_kvt(
            w,
            &ctx,
            *do_buf,
            do_dt,
            [h_safe, sq_v, d_v],
            [pid_y, pid_x, c0],
            t_q,
        );
        let tq_m = mma_tile(w, &ctx, tq_raw, q_dt, ctx.qk_tag);
        let tdo_m = mma_tile(w, &ctx, tdo_raw, do_dt, ctx.dov_tag);
        let qk_ty = WireType::Tile(TypeTag::F32, vec![td_l, td_l]);
        let m_ty = WireType::Tile(TypeTag::F32, vec![td_l, 1]);
        let acc_ty = WireType::Tile(TypeTag::F32, vec![td_l, dt_l]);
        let acc0 = w.zero_tile(DType::F32, &[td_l, dt_l]);

        let (dq_acc, t_done) = if dense {
            let (lse_q, t_l1) = load_lse(w, &ctx, 8, h_safe, sq_v, pid_y, pid_x, t_do);
            let (d_q, t_l2) = load_lse(w, &ctx, 9, h_safe, sq_v, pid_y, pid_x, t_l1);
            let j_lim_s = if *causal {
                let td_m1 = w.const_i32(td_i - 1);
                let q_top = w.emit_addi(q0, td_m1, &i32_0d);
                let sq_m1 = w.emit_subi(sq_v, c1, &i32_0d);
                let q_max = w.emit_mini(q_top, sq_m1, &i32_0d);
                let dk_sq = w.emit_subi(sk_v, sq_v, &i32_0d);
                let qp1 = w.emit_addi(q_max, c1, &i32_0d);
                let lim = w.emit_addi(dk_sq, qp1, &i32_0d);
                let lim_gt0 = w.emit_cmpi(PRED_GT, lim, c0, &[]);
                let lim_nn = w.emit_select(lim_gt0, lim, c0, &i32_0d);
                w.emit_mini(sk_v, lim_nn, &i32_0d)
            } else {
                sk_v
            };
            let low_prec = ctx.qk_tag != TypeTag::TF32 && ctx.dov_tag != TypeTag::TF32;
            if low_prec {
                let tn = td.min(32);
                let tn_l = tn as i64;
                let tn_s = w.const_i32(tn as i32);
                let n_kv = w.emit_divi(j_lim_s, tn_s, ROUND_POSINF, &i32_0d);
                let mn_ty = WireType::Tile(TypeTag::F32, vec![td_l, tn_l]);
                let pv_k = make_pvn(
                    w,
                    &ctx,
                    *k_buf,
                    k_dt,
                    [kvh_v, sk_v, d_v],
                    tn_l,
                    Some(PAD_ZERO),
                );
                let pv_v = make_pvn(
                    w,
                    &ctx,
                    *v_buf,
                    v_dt,
                    [kvh_v, sk_v, d_v],
                    tn_l,
                    Some(PAD_ZERO),
                );
                let res = w.emit_for(c0, n_kv, c1, &[(acc0, acc_ty.clone())], |w, jt, nit| {
                    let j0 = w.emit_muli(jt, tn_s, &i32_0d);
                    let mask = rect_mask(w, &ctx, q0, sq_v, td_l, j0, sk_v, tn_l, false);
                    let (tk_raw, _) = read_pvn(w, &ctx, pv_k, k_dt, [kvh, jt, c0], tn_l, t_l2);
                    let (tv_raw, _) = read_pvn(w, &ctx, pv_v, v_dt, [kvh, jt, c0], tn_l, t_l2);
                    let tk_nt_m = mma_n(w, &ctx, tk_raw, k_dt, ctx.qk_tag, tn_l);
                    let kt_m = perm_n(w, &ctx, tk_raw, k_dt, ctx.qk_tag, tn_l);
                    let vt_m = perm_n(w, &ctx, tv_raw, v_dt, ctx.dov_tag, tn_l);
                    let z_qk = w.zero_tile(DType::F32, &[td_l, tn_l]);
                    let qk = w.emit_mmaf(tq_m, kt_m, z_qk, &mn_ty);
                    let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[td_l, tn_l]);
                    let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &mn_ty);
                    let lse_qk = w.emit_bcast(lse_q, &mn_ty);
                    let s_sub = w.emit_binf(Opcode::SubF, s_ij, lse_qk, &mn_ty);
                    let p_raw = w.emit_unaryf(Opcode::Exp2, s_sub, &mn_ty);
                    let z_p = w.zero_tile(DType::F32, &[td_l, tn_l]);
                    let p = w.emit_select(mask, p_raw, z_p, &mn_ty);
                    let z_dp = w.zero_tile(DType::F32, &[td_l, tn_l]);
                    let dp_ij = w.emit_mmaf(tdo_m, vt_m, z_dp, &mn_ty);
                    let d_qk = w.emit_bcast(d_q, &mn_ty);
                    let dp_sub = w.emit_binf(Opcode::SubF, dp_ij, d_qk, &mn_ty);
                    let ds = w.emit_binf(Opcode::MulF, p, dp_sub, &mn_ty);
                    let ds_m = to_mma(w, ds, ctx.qk_tag, &[td_l, tn_l]);
                    let acc_next = w.emit_mmaf(ds_m, tk_nt_m, nit[0], &acc_ty);
                    vec![acc_next]
                });
                (res[0], t_l2)
            } else {
                let n_kv = w.emit_divi(j_lim_s, td_s, ROUND_POSINF, &i32_0d);
                let z_qk = w.zero_tile(DType::F32, &[td_l, td_l]);
                let z_p = w.zero_tile(DType::F32, &[td_l, td_l]);
                let z_dp = w.zero_tile(DType::F32, &[td_l, td_l]);
                let res = w.emit_for(
                    c0,
                    n_kv,
                    c1,
                    &[(acc0, acc_ty.clone()), (t_l2, WireType::Token)],
                    |w, jt, nit| {
                        let j0 = w.emit_muli(jt, td_s, &i32_0d);
                        let (tk_r1, t_k1) = load_kvt(
                            w,
                            &ctx,
                            *k_buf,
                            k_dt,
                            [kvh_v, sk_v, d_v],
                            [kvh, jt, c0],
                            nit[1],
                        );
                        let kt_m = perm_mma(w, &ctx, tk_r1, k_dt, ctx.qk_tag);
                        let qk = w.emit_mmaf(tq_m, kt_m, z_qk, &qk_ty);
                        let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[td_l, td_l]);
                        let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &qk_ty);
                        let lse_qk = w.emit_bcast(lse_q, &qk_ty);
                        let s_sub = w.emit_binf(Opcode::SubF, s_ij, lse_qk, &qk_ty);
                        let p_raw = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
                        let mask = pull_mask(w, &ctx, q0, sq_v, j0, sk_v, None);
                        let p = w.emit_select(mask, p_raw, z_p, &qk_ty);
                        let (tv_r, t_v) = load_kvt(
                            w,
                            &ctx,
                            *v_buf,
                            v_dt,
                            [kvh_v, sk_v, d_v],
                            [kvh, jt, c0],
                            t_k1,
                        );
                        let vt_m = perm_mma(w, &ctx, tv_r, v_dt, ctx.dov_tag);
                        let dp_ij = w.emit_mmaf(tdo_m, vt_m, z_dp, &qk_ty);
                        let d_qk = w.emit_bcast(d_q, &qk_ty);
                        let dp_sub = w.emit_binf(Opcode::SubF, dp_ij, d_qk, &qk_ty);
                        let ds = w.emit_binf(Opcode::MulF, p, dp_sub, &qk_ty);
                        let ds_m = to_mma(w, ds, ctx.qk_tag, &[td_l, td_l]);
                        let (tk_r2, t_k2) = load_kvt(
                            w,
                            &ctx,
                            *k_buf,
                            k_dt,
                            [kvh_v, sk_v, d_v],
                            [kvh, jt, c0],
                            t_v,
                        );
                        let tk_nt_m = mma_tile(w, &ctx, tk_r2, k_dt, ctx.qk_tag);
                        let acc_next = w.emit_mmaf(ds_m, tk_nt_m, nit[0], &acc_ty);
                        vec![acc_next, t_k2]
                    },
                );
                (res[0], res[1])
            }
        } else if has_lse {
            let (lse_q, t_l1) = load_lse(w, &ctx, 9, h_safe, sq_v, pid_y, pid_x, t_do);
            let (d_q, t_l2) = load_lse(w, &ctx, 10, h_safe, sq_v, pid_y, pid_x, t_l1);
            let sq_m1 = w.emit_subi(sq_v, c1, &i32_0d);
            let td_m1 = w.const_i32(td_i - 1);
            let q_cand = w.emit_addi(q0, td_m1, &i32_0d);
            let sq_pos = w.emit_cmpi(PRED_GT, sq_m1, c0, &[]);
            let sq_clamped = w.emit_select(sq_pos, sq_m1, c0, &i32_0d);
            let q_last = w.emit_mini(q_cand, sq_clamped, &i32_0d);
            let qb_lo = w.emit_divi(q0, bs_v, ROUND_ZERO, &i32_0d);
            let qb_hi = w.emit_divi(q_last, bs_v, ROUND_ZERO, &i32_0d);
            let qb_hi_p1 = w.emit_addi(qb_hi, c1, &i32_0d);
            let p2 = w.emit_for(
                qb_lo,
                qb_hi_p1,
                c1,
                &[(acc0, acc_ty.clone()), (t_l2, WireType::Token)],
                |w, qb, oit| {
                    let (cnt_raw, t_c) = read_i32(w, *cnt_buf as u64, qb, oit[1]);
                    let cnt_b = w.emit_mini(cnt_raw, selk_v, &i32_0d);
                    let qb_off = w.emit_muli(qb, selk_v, &i32_0d);
                    w.emit_for(
                        c0,
                        cnt_b,
                        c1,
                        &[(oit[0], acc_ty.clone()), (t_c, WireType::Token)],
                        |w, sb, sit| {
                            let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
                            let (blk, t_s) = read_i32(w, *sel_buf as u64, s_pos, sit[1]);
                            let b_start = w.emit_muli(blk, bs_v, &i32_0d);
                            let b_end_cand = w.emit_addi(b_start, bs_v, &i32_0d);
                            let b_end = w.emit_mini(b_end_cand, sk_v, &i32_0d);
                            let n_sub = span_sub(w, b_start, b_end, &ctx);
                            w.emit_for(
                                c0,
                                n_sub,
                                c1,
                                &[(sit[0], acc_ty.clone()), (t_s, WireType::Token)],
                                |w, sub, nit| {
                                    let sub_off = w.emit_muli(sub, td_s, &i32_0d);
                                    let j0 = w.emit_addi(b_start, sub_off, &i32_0d);
                                    let (tk_raw, t_k) = load_raw1d(
                                        w, &ctx, *k_buf, k_dt, j0, b_end, kv_base_s, nit[1],
                                    );
                                    let kt_m = perm_mma(w, &ctx, tk_raw, k_dt, ctx.qk_tag);
                                    let z_qk = w.zero_tile(DType::F32, &[td_l, td_l]);
                                    let qk = w.emit_mmaf(tq_m, kt_m, z_qk, &qk_ty);
                                    let qk_sc =
                                        w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[td_l, td_l]);
                                    let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &qk_ty);
                                    let lse_qk = w.emit_bcast(lse_q, &qk_ty);
                                    let s_sub = w.emit_binf(Opcode::SubF, s_ij, lse_qk, &qk_ty);
                                    let p_raw = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
                                    let mask = pull_mask(w, &ctx, q0, sq_v, j0, b_end, Some(qb));
                                    let z_p = w.zero_tile(DType::F32, &[td_l, td_l]);
                                    let p = w.emit_select(mask, p_raw, z_p, &qk_ty);
                                    let (tv_raw, t_v) = load_raw1d(
                                        w, &ctx, *v_buf, v_dt, j0, b_end, kv_base_s, t_k,
                                    );
                                    let vt_m = perm_mma(w, &ctx, tv_raw, v_dt, ctx.dov_tag);
                                    let z_dp = w.zero_tile(DType::F32, &[td_l, td_l]);
                                    let dp_ij = w.emit_mmaf(tdo_m, vt_m, z_dp, &qk_ty);
                                    let d_qk = w.emit_bcast(d_q, &qk_ty);
                                    let dp_sub = w.emit_binf(Opcode::SubF, dp_ij, d_qk, &qk_ty);
                                    let ds = w.emit_binf(Opcode::MulF, p, dp_sub, &qk_ty);
                                    let ds_m = to_mma(w, ds, ctx.qk_tag, &[td_l, td_l]);
                                    let tk_nt_m = mma_tile(w, &ctx, tk_raw, k_dt, ctx.qk_tag);
                                    let acc_next = w.emit_mmaf(ds_m, tk_nt_m, nit[0], &acc_ty);
                                    vec![acc_next, t_v]
                                },
                            )
                        },
                    )
                },
            );
            (p2[0], p2[1])
        } else {
            let sq_m1 = w.emit_subi(sq_v, c1, &i32_0d);
            let td_m1 = w.const_i32(td_i - 1);
            let q_cand = w.emit_addi(q0, td_m1, &i32_0d);
            let sq_pos = w.emit_cmpi(PRED_GT, sq_m1, c0, &[]);
            let sq_clamped = w.emit_select(sq_pos, sq_m1, c0, &i32_0d);
            let q_last = w.emit_mini(q_cand, sq_clamped, &i32_0d);
            let qb_lo = w.emit_divi(q0, bs_v, ROUND_ZERO, &i32_0d);
            let qb_hi = w.emit_divi(q_last, bs_v, ROUND_ZERO, &i32_0d);
            let qb_hi_p1 = w.emit_addi(qb_hi, c1, &i32_0d);
            let neg_inf_m = w.splat_f32(f32::NEG_INFINITY, &[td_l, 1]);
            let zero_m = w.splat_f32(0.0, &[td_l, 1]);
            let p1 = w.emit_for(
                qb_lo,
                qb_hi_p1,
                c1,
                &[
                    (neg_inf_m, m_ty.clone()),
                    (zero_m, m_ty.clone()),
                    (zero_m, m_ty.clone()),
                    (t_do, WireType::Token),
                ],
                |w, qb, oit| {
                    let (cnt_raw, t_c) = read_i32(w, *cnt_buf as u64, qb, oit[3]);
                    let cnt_b = w.emit_mini(cnt_raw, selk_v, &i32_0d);
                    let qb_off = w.emit_muli(qb, selk_v, &i32_0d);
                    w.emit_for(
                        c0,
                        cnt_b,
                        c1,
                        &[
                            (oit[0], m_ty.clone()),
                            (oit[1], m_ty.clone()),
                            (oit[2], m_ty.clone()),
                            (t_c, WireType::Token),
                        ],
                        |w, sb, sit| {
                            let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
                            let (blk, t_s) = read_i32(w, *sel_buf as u64, s_pos, sit[3]);
                            let b_start = w.emit_muli(blk, bs_v, &i32_0d);
                            let b_end_cand = w.emit_addi(b_start, bs_v, &i32_0d);
                            let b_end = w.emit_mini(b_end_cand, sk_v, &i32_0d);
                            let n_sub = span_sub(w, b_start, b_end, &ctx);
                            w.emit_for(
                                c0,
                                n_sub,
                                c1,
                                &[
                                    (sit[0], m_ty.clone()),
                                    (sit[1], m_ty.clone()),
                                    (sit[2], m_ty.clone()),
                                    (t_s, WireType::Token),
                                ],
                                |w, sub, nit| {
                                    let (m_i, l_i, d_i) = (nit[0], nit[1], nit[2]);
                                    let sub_off = w.emit_muli(sub, td_s, &i32_0d);
                                    let j0 = w.emit_addi(b_start, sub_off, &i32_0d);
                                    let (s_ij, _, t_k) =
                                        kqk_1d(w, &ctx, j0, b_end, kv_base_s, tq_m, false, nit[3]);
                                    let mask = pull_mask(w, &ctx, q0, sq_v, j0, b_end, Some(qb));
                                    let neg_inf_qk = w.splat_f32(f32::NEG_INFINITY, &[td_l, td_l]);
                                    let s_m = w.emit_select(mask, s_ij, neg_inf_qk, &qk_ty);
                                    let rmax_1d =
                                        w.emit_reduce(s_m, 1, &[td_l], ReduceOp::Max, DType::F32);
                                    let rmax = w.emit_reshape(rmax_1d, &m_ty);
                                    let m_ij = w.emit_binf(Opcode::MaxF, m_i, rmax, &m_ty);
                                    let m_gt = w.emit_cmpf(PRED_GT, m_ij, neg_inf_m, &[td_l, 1]);
                                    let m_safe = w.emit_select(m_gt, m_ij, zero_m, &m_ty);
                                    let ms_qk = w.emit_bcast(m_safe, &qk_ty);
                                    let s_sub = w.emit_binf(Opcode::SubF, s_m, ms_qk, &qk_ty);
                                    let p = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
                                    let p_sum =
                                        w.emit_reduce(p, 1, &[td_l], ReduceOp::Sum, DType::F32);
                                    let ts = w.emit_reshape(p_sum, &m_ty);
                                    let m_diff = w.emit_binf(Opcode::SubF, m_i, m_safe, &m_ty);
                                    let alpha = w.emit_unaryf(Opcode::Exp2, m_diff, &m_ty);
                                    let l_next = w.emit_fma(l_i, alpha, ts, &m_ty);
                                    let (dp_ij, t_v) =
                                        vdp_1d(w, &ctx, j0, b_end, kv_base_s, tdo_m, t_k);
                                    let p_dp = w.emit_binf(Opcode::MulF, p, dp_ij, &qk_ty);
                                    let td_1d =
                                        w.emit_reduce(p_dp, 1, &[td_l], ReduceOp::Sum, DType::F32);
                                    let td_sum = w.emit_reshape(td_1d, &m_ty);
                                    let d_next = w.emit_fma(d_i, alpha, td_sum, &m_ty);
                                    vec![m_ij, l_next, d_next, t_v]
                                },
                            )
                        },
                    )
                },
            );
            let (m_safe_f, inv_l_m, d_m) = finish_lse(w, p1[0], p1[1], p1[2], td_l);
            let t_p1 = p1[3];

            let p2 = w.emit_for(
                qb_lo,
                qb_hi_p1,
                c1,
                &[(acc0, acc_ty.clone()), (t_p1, WireType::Token)],
                |w, qb, oit| {
                    let (cnt_raw, t_c) = read_i32(w, *cnt_buf as u64, qb, oit[1]);
                    let cnt_b = w.emit_mini(cnt_raw, selk_v, &i32_0d);
                    let qb_off = w.emit_muli(qb, selk_v, &i32_0d);
                    w.emit_for(
                        c0,
                        cnt_b,
                        c1,
                        &[(oit[0], acc_ty.clone()), (t_c, WireType::Token)],
                        |w, sb, sit| {
                            let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
                            let (blk, t_s) = read_i32(w, *sel_buf as u64, s_pos, sit[1]);
                            let b_start = w.emit_muli(blk, bs_v, &i32_0d);
                            let b_end_cand = w.emit_addi(b_start, bs_v, &i32_0d);
                            let b_end = w.emit_mini(b_end_cand, sk_v, &i32_0d);
                            let n_sub = span_sub(w, b_start, b_end, &ctx);
                            w.emit_for(
                                c0,
                                n_sub,
                                c1,
                                &[(sit[0], acc_ty.clone()), (t_s, WireType::Token)],
                                |w, sub, nit| {
                                    let sub_off = w.emit_muli(sub, td_s, &i32_0d);
                                    let j0 = w.emit_addi(b_start, sub_off, &i32_0d);
                                    let (dp_ij, t_v) =
                                        vdp_1d(w, &ctx, j0, b_end, kv_base_s, tdo_m, nit[1]);
                                    let (s_ij, tk_nt_opt, t_k) =
                                        kqk_1d(w, &ctx, j0, b_end, kv_base_s, tq_m, true, t_v);
                                    let tk_nt_m = tk_nt_opt.expect("keep_nt");
                                    let mask = pull_mask(w, &ctx, q0, sq_v, j0, b_end, Some(qb));
                                    let zero_qk = w.zero_tile(DType::F32, &[td_l, td_l]);
                                    let m_qk = w.emit_bcast(m_safe_f, &qk_ty);
                                    let inv_l_qk = w.emit_bcast(inv_l_m, &qk_ty);
                                    let d_qk = w.emit_bcast(d_m, &qk_ty);
                                    let s_sub = w.emit_binf(Opcode::SubF, s_ij, m_qk, &qk_ty);
                                    let exp_s = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
                                    let p_raw = w.emit_binf(Opcode::MulF, exp_s, inv_l_qk, &qk_ty);
                                    let p = w.emit_select(mask, p_raw, zero_qk, &qk_ty);
                                    let dp_sub = w.emit_binf(Opcode::SubF, dp_ij, d_qk, &qk_ty);
                                    let ds = w.emit_binf(Opcode::MulF, p, dp_sub, &qk_ty);
                                    let ds_m = to_mma(w, ds, ctx.qk_tag, &[td_l, td_l]);
                                    let acc_next = w.emit_mmaf(ds_m, tk_nt_m, nit[0], &acc_ty);
                                    vec![acc_next, t_k]
                                },
                            )
                        },
                    )
                },
            );
            (p2[0], p2[1])
        };

        let scale_qd = w.bcast_scalar(scale_s, TypeTag::F32, &[td_l, dt_l]);
        let dq_scaled = w.emit_binf(Opcode::MulF, dq_acc, scale_qd, &acc_ty);
        let tok_out = store_kvt(
            w,
            &ctx,
            *dq_buf,
            dq_dt,
            dq_scaled,
            [h_safe, sq_v, d_v],
            [pid_y, pid_x, c0],
            t_done,
        );
        vec![tok_out]
    });
}

fn pull_dkv(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, pid_y: u64, tok0: u64, td: u32) {
    let Pattern::SparseAttnPull {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        causal,
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        dk_buf,
        dv_buf,
        scale_param,
        ..
    } = &spec.pattern
    else {
        return;
    };
    let dense = *sel_buf == *cnt_buf && spec.bufs.len() >= 10;
    let has_lse = !dense && spec.bufs.len() >= 11;
    let split_h = match spec.bufs[*dk_buf].shape {
        Shape::BatchedMat(d0, _, _) => {
            d0.same_in(*heads, &spec.dims) && !heads.same_in(*kv_heads, &spec.dims)
        }
        _ => false,
    };
    let (td_i, td_l, dt_l) = (td as i32, td as i64, ATTN_DTILE as i64);
    let (q_dt, k_dt, v_dt) = (
        spec.bufs[*q_buf].dtype,
        spec.bufs[*k_buf].dtype,
        spec.bufs[*v_buf].dtype,
    );
    let (do_dt, dk_dt, dv_dt) = (
        spec.bufs[*do_buf].dtype,
        spec.bufs[*dk_buf].dtype,
        spec.bufs[*dv_buf].dtype,
    );
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let f32_0d = WireType::Tile(TypeTag::F32, Vec::new());

    let h_v = dim_val(w, spec, *heads);
    let h_gt0 = w.emit_cmpi(PRED_GT, h_v, c0, &[]);
    let h_safe = w.emit_select(h_gt0, h_v, c1, &i32_0d);
    let kvh_raw = dim_val(w, spec, *kv_heads);
    let kvh_gt0 = w.emit_cmpi(PRED_GT, kvh_raw, c0, &[]);
    let kvh_v = w.emit_select(kvh_gt0, kvh_raw, c1, &i32_0d);
    let sq_v = dim_val(w, spec, *seq_q);
    let sk_v = dim_val(w, spec, *seq_kv);
    let d_v = dim_val(w, spec, *head_dim);
    let bs_raw = dim_val(w, spec, *block_size);
    let bs_gt0 = w.emit_cmpi(PRED_GT, bs_raw, c0, &[]);
    let bs_v = w.emit_select(bs_gt0, bs_raw, c1, &i32_0d);
    let selk_v = dim_val(w, spec, *sel_k);

    let scale_s = attn_scale(w, spec, *scale_param, d_v);
    let log2e_s = w.const_f32(LOG2_E);
    let qk_sc = w.emit_binf(Opcode::MulF, scale_s, log2e_s, &f32_0d);
    let td_s = w.const_i32(td_i);
    let kv0 = w.emit_muli(pid_x, td_s, &i32_0d);
    let kvh = if split_h {
        let y_kvh = w.emit_muli(pid_y, kvh_v, &i32_0d);
        w.emit_divi(y_kvh, h_safe, ROUND_ZERO, &i32_0d)
    } else {
        pid_y
    };
    let qk_tag = mma_pair(q_dt, k_dt);
    let dov_tag = mma_pair(do_dt, v_dt);
    let fast_tma = (dense || has_lse) && qk_tag != TypeTag::TF32 && dov_tag != TypeTag::TF32;
    // Dense TF32 pull spills at lat=0 on sm_89 (tile-parity audit);
    // request the flash-style pipelining hint on dense paths.
    let lat = if fast_tma || dense { 2 } else { 0 };

    let ctx = PullCtx {
        causal: *causal,
        q_buf: *q_buf,
        k_buf: *k_buf,
        v_buf: *v_buf,
        do_buf: *do_buf,
        q_dt,
        k_dt,
        v_dt,
        do_dt,
        qk_tag,
        dov_tag,
        sq_v,
        sk_v,
        d_v,
        bs_v,
        td_s,
        td_l,
        dt_l,
        lat,
        fast_tma,
        c0,
        qk_sc,
    };

    let active_kv = w.emit_cmpi(PRED_LT, kv0, sk_v, &[]);
    let active_kvh = if split_h {
        w.emit_cmpi(PRED_LT, pid_y, h_v, &[])
    } else {
        w.emit_cmpi(PRED_LT, kvh, kvh_v, &[])
    };
    let active = w.emit_andi(
        active_kv,
        active_kvh,
        &WireType::Tile(TypeTag::I1, Vec::new()),
    );
    let trip = w.emit_select(active, c1, c0, &i32_0d);

    let _ = w.emit_for(c0, trip, c1, &[(tok0, WireType::Token)], |w, _, it| {
        let t_in = it[0];
        let kvh_sk = w.emit_muli(kvh, sk_v, &i32_0d);
        let (h_lo, h_hi) = if split_h {
            (pid_y, w.emit_addi(pid_y, c1, &i32_0d))
        } else {
            let kvh_m1 = w.emit_subi(kvh_v, c1, &i32_0d);
            let kh_prod = w.emit_muli(kvh, h_v, &i32_0d);
            let kh_num = w.emit_addi(kh_prod, kvh_m1, &i32_0d);
            let lo = w.emit_divi(kh_num, kvh_v, ROUND_ZERO, &i32_0d);
            let kvh_p1 = w.emit_addi(kvh, c1, &i32_0d);
            let kp_prod = w.emit_muli(kvh_p1, h_v, &i32_0d);
            let kp_num = w.emit_addi(kp_prod, kvh_m1, &i32_0d);
            let hi_raw = w.emit_divi(kp_num, kvh_v, ROUND_ZERO, &i32_0d);
            (lo, w.emit_mini(h_v, hi_raw, &i32_0d))
        };
        let qi_start = if *causal {
            let dk_sq = w.emit_subi(sq_v, sk_v, &i32_0d);
            let s = w.emit_addi(kv0, dk_sq, &i32_0d);
            let s_gt0 = w.emit_cmpi(PRED_GT, s, c0, &[]);
            w.emit_select(s_gt0, s, c0, &i32_0d)
        } else {
            c0
        };

        let acc_ty = WireType::Tile(TypeTag::F32, vec![td_l, dt_l]);
        let qk_ty = WireType::Tile(TypeTag::F32, vec![td_l, td_l]);
        let acc0 = w.zero_tile(DType::F32, &[td_l, dt_l]);

        let (dk_acc, dv_acc, tok_end) = if dense {
            let low_prec = ctx.qk_tag != TypeTag::TF32 && ctx.dov_tag != TypeTag::TF32;
            if low_prec {
                let tn = td.min(32);
                let tn_l = tn as i64;
                let tn_s = w.const_i32(tn as i32);
                let qt_start = w.emit_divi(qi_start, tn_s, ROUND_ZERO, &i32_0d);
                let n_qt = w.emit_divi(sq_v, tn_s, ROUND_POSINF, &i32_0d);
                let mn_ty = WireType::Tile(TypeTag::F32, vec![td_l, tn_l]);
                let pv_k = make_pv3(w, &ctx, *k_buf, k_dt, [kvh_v, sk_v, d_v], Some(PAD_ZERO));
                let pv_v = make_pv3(w, &ctx, *v_buf, v_dt, [kvh_v, sk_v, d_v], Some(PAD_ZERO));
                let pv_q = make_pvn(
                    w,
                    &ctx,
                    *q_buf,
                    q_dt,
                    [h_safe, sq_v, d_v],
                    tn_l,
                    Some(PAD_ZERO),
                );
                let pv_do = make_pvn(
                    w,
                    &ctx,
                    *do_buf,
                    do_dt,
                    [h_safe, sq_v, d_v],
                    tn_l,
                    Some(PAD_ZERO),
                );
                let pv_l = make_pvr(w, &ctx, 8, h_safe, sq_v, tn_l);
                let pv_d = make_pvr(w, &ctx, 9, h_safe, sq_v, tn_l);
                let (tk_raw, t_k) = read_pvn(w, &ctx, pv_k, k_dt, [kvh, pid_x, c0], td_l, t_in);
                let (tv_raw, t_v) = read_pvn(w, &ctx, pv_v, v_dt, [kvh, pid_x, c0], td_l, t_k);
                let k_m = mma_tile(w, &ctx, tk_raw, k_dt, ctx.qk_tag);
                let v_m = mma_tile(w, &ctx, tv_raw, v_dt, ctx.dov_tag);
                let h_loop = w.emit_for(
                    h_lo,
                    h_hi,
                    c1,
                    &[(acc0, acc_ty.clone()), (acc0, acc_ty.clone())],
                    |w, h, hit| {
                        w.emit_for(
                            qt_start,
                            n_qt,
                            c1,
                            &[(hit[0], acc_ty.clone()), (hit[1], acc_ty.clone())],
                            |w, qt, qit| {
                                let q0 = w.emit_muli(qt, tn_s, &i32_0d);
                                let mask_t =
                                    rect_mask(w, &ctx, q0, sq_v, tn_l, kv0, sk_v, td_l, true);
                                let (tq_raw, _) =
                                    read_pvn(w, &ctx, pv_q, q_dt, [h, qt, c0], tn_l, t_v);
                                let (tdo_raw, _) =
                                    read_pvn(w, &ctx, pv_do, do_dt, [h, qt, c0], tn_l, t_v);
                                let (lse_r, _) = read_pvr(w, &ctx, pv_l, h, qt, tn_l, t_v);
                                let (d_r, _) = read_pvr(w, &ctx, pv_d, h, qt, tn_l, t_v);
                                let tq_m = mma_n(w, &ctx, tq_raw, q_dt, ctx.qk_tag, tn_l);
                                let tdo_m = mma_n(w, &ctx, tdo_raw, do_dt, ctx.dov_tag, tn_l);
                                let qt_m = perm_n(w, &ctx, tq_raw, q_dt, ctx.qk_tag, tn_l);
                                let dot_m = perm_n(w, &ctx, tdo_raw, do_dt, ctx.dov_tag, tn_l);
                                let z_st = w.zero_tile(DType::F32, &[td_l, tn_l]);
                                let st_raw = w.emit_mmaf(k_m, qt_m, z_st, &mn_ty);
                                let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[td_l, tn_l]);
                                let st_ij = w.emit_binf(Opcode::MulF, st_raw, qk_sc, &mn_ty);
                                let lse_t = w.emit_bcast(lse_r, &mn_ty);
                                let st_sub = w.emit_binf(Opcode::SubF, st_ij, lse_t, &mn_ty);
                                let pt_raw = w.emit_unaryf(Opcode::Exp2, st_sub, &mn_ty);
                                let z_p = w.zero_tile(DType::F32, &[td_l, tn_l]);
                                let pt = w.emit_select(mask_t, pt_raw, z_p, &mn_ty);
                                let pt_m = to_mma(w, pt, ctx.dov_tag, &[td_l, tn_l]);
                                let dv_next = w.emit_mmaf(pt_m, tdo_m, qit[1], &acc_ty);
                                let z_dp = w.zero_tile(DType::F32, &[td_l, tn_l]);
                                let dpt_ij = w.emit_mmaf(v_m, dot_m, z_dp, &mn_ty);
                                let d_t = w.emit_bcast(d_r, &mn_ty);
                                let dpt_sub = w.emit_binf(Opcode::SubF, dpt_ij, d_t, &mn_ty);
                                let dst = w.emit_binf(Opcode::MulF, pt, dpt_sub, &mn_ty);
                                let dst_m = to_mma(w, dst, ctx.qk_tag, &[td_l, tn_l]);
                                let dk_next = w.emit_mmaf(dst_m, tq_m, qit[0], &acc_ty);
                                vec![dk_next, dv_next]
                            },
                        )
                    },
                );
                (h_loop[0], h_loop[1], t_v)
            } else {
                let qt_start = w.emit_divi(qi_start, td_s, ROUND_ZERO, &i32_0d);
                let n_qt = w.emit_divi(sq_v, td_s, ROUND_POSINF, &i32_0d);
                let z_qk = w.zero_tile(DType::F32, &[td_l, td_l]);
                let z_p = w.zero_tile(DType::F32, &[td_l, td_l]);
                let z_dp = w.zero_tile(DType::F32, &[td_l, td_l]);
                // K/V tiles are qt-invariant: load once (dense TF32 dkv
                // phase alone spills 8 B at td=32/lat=2, tile-parity audit).
                let (tk_r, t_k0) = load_kvt(
                    w,
                    &ctx,
                    *k_buf,
                    k_dt,
                    [kvh_v, sk_v, d_v],
                    [kvh, pid_x, c0],
                    t_in,
                );
                let kt_m = perm_mma(w, &ctx, tk_r, k_dt, ctx.qk_tag);
                let (tv_r, t_v0) = load_kvt(
                    w,
                    &ctx,
                    *v_buf,
                    v_dt,
                    [kvh_v, sk_v, d_v],
                    [kvh, pid_x, c0],
                    t_k0,
                );
                let vt_m = perm_mma(w, &ctx, tv_r, v_dt, ctx.dov_tag);
                let h_loop = w.emit_for(
                    h_lo,
                    h_hi,
                    c1,
                    &[
                        (acc0, acc_ty.clone()),
                        (acc0, acc_ty.clone()),
                        (t_v0, WireType::Token),
                    ],
                    |w, h, hit| {
                        w.emit_for(
                            qt_start,
                            n_qt,
                            c1,
                            &[
                                (hit[0], acc_ty.clone()),
                                (hit[1], acc_ty.clone()),
                                (hit[2], WireType::Token),
                            ],
                            |w, qt, qit| {
                                let q0 = w.emit_muli(qt, td_s, &i32_0d);
                                let (tq_r, t_q) = load_kvt(
                                    w,
                                    &ctx,
                                    *q_buf,
                                    q_dt,
                                    [h_safe, sq_v, d_v],
                                    [h, qt, c0],
                                    qit[2],
                                );
                                let tq_m = mma_tile(w, &ctx, tq_r, q_dt, ctx.qk_tag);
                                let qk = w.emit_mmaf(tq_m, kt_m, z_qk, &qk_ty);
                                let qk_sc = w.bcast_scalar(ctx.qk_sc, TypeTag::F32, &[td_l, td_l]);
                                let s_ij = w.emit_binf(Opcode::MulF, qk, qk_sc, &qk_ty);
                                let (lse_q, t_l1) = load_lse(w, &ctx, 8, h_safe, sq_v, h, qt, t_q);
                                let lse_qk = w.emit_bcast(lse_q, &qk_ty);
                                let s_sub = w.emit_binf(Opcode::SubF, s_ij, lse_qk, &qk_ty);
                                let p_raw = w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
                                let mask = pull_mask(w, &ctx, q0, sq_v, kv0, sk_v, None);
                                let p = w.emit_select(mask, p_raw, z_p, &qk_ty);
                                let (tdo_r, t_do) = load_kvt(
                                    w,
                                    &ctx,
                                    *do_buf,
                                    do_dt,
                                    [h_safe, sq_v, d_v],
                                    [h, qt, c0],
                                    t_l1,
                                );
                                let tdo_m = mma_tile(w, &ctx, tdo_r, do_dt, ctx.dov_tag);
                                let pt = w.emit_permute(p, &[1, 0], &qk_ty);
                                let pt_m = to_mma(w, pt, ctx.dov_tag, &[td_l, td_l]);
                                let dv_next = w.emit_mmaf(pt_m, tdo_m, qit[1], &acc_ty);
                                let dp_ij = w.emit_mmaf(tdo_m, vt_m, z_dp, &qk_ty);
                                let (d_q, t_l2) = load_lse(w, &ctx, 9, h_safe, sq_v, h, qt, t_do);
                                let dq_qk = w.emit_bcast(d_q, &qk_ty);
                                let dp_sub = w.emit_binf(Opcode::SubF, dp_ij, dq_qk, &qk_ty);
                                let ds = w.emit_binf(Opcode::MulF, p, dp_sub, &qk_ty);
                                let dst = w.emit_permute(ds, &[1, 0], &qk_ty);
                                let dst_m = to_mma(w, dst, ctx.qk_tag, &[td_l, td_l]);
                                let dk_next = w.emit_mmaf(dst_m, tq_m, qit[0], &acc_ty);
                                vec![dk_next, dv_next, t_l2]
                            },
                        )
                    },
                );
                (h_loop[0], h_loop[1], h_loop[2])
            }
        } else if has_lse {
            let (tk_r, t_k) = load_kvt(
                w,
                &ctx,
                *k_buf,
                k_dt,
                [kvh_v, sk_v, d_v],
                [kvh, pid_x, c0],
                t_in,
            );
            let (tv_r, t_v) = load_kvt(
                w,
                &ctx,
                *v_buf,
                v_dt,
                [kvh_v, sk_v, d_v],
                [kvh, pid_x, c0],
                t_k,
            );
            let k_m = mma_tile(w, &ctx, tk_r, k_dt, ctx.qk_tag);
            let v_m = mma_tile(w, &ctx, tv_r, v_dt, ctx.dov_tag);
            let qb_start = w.emit_divi(qi_start, bs_v, ROUND_ZERO, &i32_0d);
            let n_qb = w.emit_divi(sq_v, bs_v, ROUND_POSINF, &i32_0d);
            let m_ty = WireType::Tile(TypeTag::F32, vec![td_l, 1]);
            let row_1k_ty = WireType::Tile(TypeTag::F32, vec![1, td_l]);
            let zero_1k = w.zero_tile(DType::F32, &[1, td_l]);
            let qb_loop = w.emit_for(
                qb_start,
                n_qb,
                c1,
                &[
                    (acc0, acc_ty.clone()),
                    (acc0, acc_ty.clone()),
                    (t_v, WireType::Token),
                ],
                |w, q_blk, qbit| {
                    let (cnt_raw, t_c) = read_i32(w, *cnt_buf as u64, q_blk, qbit[2]);
                    let cnt_b = w.emit_mini(cnt_raw, selk_v, &i32_0d);
                    let qb_off = w.emit_muli(q_blk, selk_v, &i32_0d);
                    let mult_res = w.emit_for(
                        c0,
                        cnt_b,
                        c1,
                        &[(zero_1k, row_1k_ty.clone()), (t_c, WireType::Token)],
                        |w, sb, mit| {
                            let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
                            let (blk, t_s) = read_i32(w, *sel_buf as u64, s_pos, mit[1]);
                            let bs_b = w.emit_muli(blk, bs_v, &i32_0d);
                            let be_cand = w.emit_addi(bs_b, bs_v, &i32_0d);
                            let be_b = w.emit_mini(be_cand, sk_v, &i32_0d);
                            let iota_1d = w.emit_iota(td_l);
                            let iota_k1 = w.emit_reshape(
                                iota_1d,
                                &WireType::Tile(TypeTag::I32, vec![1, td_l]),
                            );
                            let kv0_1k = w.bcast_scalar(kv0, TypeTag::I32, &[1, td_l]);
                            let kj_1k = w.emit_addi(
                                kv0_1k,
                                iota_k1,
                                &WireType::Tile(TypeTag::I32, vec![1, td_l]),
                            );
                            let bs_1k = w.bcast_scalar(bs_b, TypeTag::I32, &[1, td_l]);
                            let ge_bs = w.emit_cmpi(PRED_GE, kj_1k, bs_1k, &[1, td_l]);
                            let be_1k = w.bcast_scalar(be_b, TypeTag::I32, &[1, td_l]);
                            let lt_be = w.emit_cmpi(PRED_LT, kj_1k, be_1k, &[1, td_l]);
                            let in_b = w.emit_andi(
                                ge_bs,
                                lt_be,
                                &WireType::Tile(TypeTag::I1, vec![1, td_l]),
                            );
                            let one_1k = w.splat_f32(1.0, &[1, td_l]);
                            let zero_1k_l = w.zero_tile(DType::F32, &[1, td_l]);
                            let inc = w.emit_select(in_b, one_1k, zero_1k_l, &row_1k_ty);
                            let sum_next = w.emit_binf(Opcode::AddF, mit[0], inc, &row_1k_ty);
                            vec![sum_next, t_s]
                        },
                    );
                    let k_mult_1k = mult_res[0];
                    let t_mult = mult_res[1];
                    let k_mult_col = w.emit_reshape(k_mult_1k, &m_ty);
                    let max_m = w.emit_reduce(k_mult_1k, 1, &[1], ReduceOp::Max, DType::F32);
                    let max_0d = w.emit_reshape(max_m, &f32_0d);
                    let zero_f = w.const_f32(0.0);
                    let max_pos = w.emit_cmpf(PRED_GT, max_0d, zero_f, &[]);
                    let any_hit = w.emit_select(max_pos, c1, c0, &i32_0d);
                    let q0_blk = w.emit_muli(q_blk, bs_v, &i32_0d);
                    let q1_cand = w.emit_addi(q0_blk, bs_v, &i32_0d);
                    let q1_blk = w.emit_mini(q1_cand, sq_v, &i32_0d);
                    let q_span = w.emit_subi(q1_blk, q0_blk, &i32_0d);
                    let qs_pos = w.emit_cmpi(PRED_GT, q_span, c0, &[]);
                    let qs_nn = w.emit_select(qs_pos, q_span, c0, &i32_0d);
                    let n_qsub = w.emit_divi(qs_nn, td_s, ROUND_POSINF, &i32_0d);
                    let d_out_t = w.emit_for(
                        c0,
                        any_hit,
                        c1,
                        &[
                            (qbit[0], acc_ty.clone()),
                            (qbit[1], acc_ty.clone()),
                            (t_mult, WireType::Token),
                        ],
                        |w, _, ait| {
                            w.emit_for(
                                h_lo,
                                h_hi,
                                c1,
                                &[
                                    (ait[0], acc_ty.clone()),
                                    (ait[1], acc_ty.clone()),
                                    (ait[2], WireType::Token),
                                ],
                                |w, h, hit| {
                                    let h_sq = w.emit_muli(h, sq_v, &i32_0d);
                                    w.emit_for(
                                        c0,
                                        n_qsub,
                                        c1,
                                        &[
                                            (hit[0], acc_ty.clone()),
                                            (hit[1], acc_ty.clone()),
                                            (hit[2], WireType::Token),
                                        ],
                                        |w, qsub, qit| {
                                            let qs_off = w.emit_muli(qsub, td_s, &i32_0d);
                                            let q0 = w.emit_addi(q0_blk, qs_off, &i32_0d);
                                            let (tq_raw, t_q) = load_raw1d(
                                                w, &ctx, *q_buf, q_dt, q0, q1_blk, h_sq, qit[2],
                                            );
                                            let (lse_r, t_l1) = load_vec1d(
                                                w, 9, q0, q1_blk, h_sq, td_l, 1.0e30, t_q,
                                            );
                                            let qt_m = perm_mma(w, &ctx, tq_raw, q_dt, ctx.qk_tag);
                                            let z_st = w.zero_tile(DType::F32, &[td_l, td_l]);
                                            let st_raw = w.emit_mmaf(k_m, qt_m, z_st, &qk_ty);
                                            let qk_sc = w.bcast_scalar(
                                                ctx.qk_sc,
                                                TypeTag::F32,
                                                &[td_l, td_l],
                                            );
                                            let st_ij =
                                                w.emit_binf(Opcode::MulF, st_raw, qk_sc, &qk_ty);
                                            let lse_t = w.emit_bcast(lse_r, &qk_ty);
                                            let st_sub =
                                                w.emit_binf(Opcode::SubF, st_ij, lse_t, &qk_ty);
                                            let pt_unw =
                                                w.emit_unaryf(Opcode::Exp2, st_sub, &qk_ty);
                                            let km_2d = w.emit_bcast(k_mult_col, &qk_ty);
                                            let pt_mul =
                                                w.emit_binf(Opcode::MulF, pt_unw, km_2d, &qk_ty);
                                            let mask_t = rect_mask(
                                                w, &ctx, q0, q1_blk, td_l, kv0, sk_v, td_l, true,
                                            );
                                            let z_p = w.zero_tile(DType::F32, &[td_l, td_l]);
                                            let pt = w.emit_select(mask_t, pt_mul, z_p, &qk_ty);
                                            let (tdo_raw, t_do) = load_raw1d(
                                                w, &ctx, *do_buf, do_dt, q0, q1_blk, h_sq, t_l1,
                                            );
                                            let tdo_m =
                                                mma_tile(w, &ctx, tdo_raw, do_dt, ctx.dov_tag);
                                            let pt_m = to_mma(w, pt, ctx.dov_tag, &[td_l, td_l]);
                                            let dv_next = w.emit_mmaf(pt_m, tdo_m, qit[1], &acc_ty);
                                            let dot_m =
                                                perm_mma(w, &ctx, tdo_raw, do_dt, ctx.dov_tag);
                                            let z_dp = w.zero_tile(DType::F32, &[td_l, td_l]);
                                            let dpt_ij = w.emit_mmaf(v_m, dot_m, z_dp, &qk_ty);
                                            let (d_r, t_l2) = load_vec1d(
                                                w, 10, q0, q1_blk, h_sq, td_l, 0.0, t_do,
                                            );
                                            let d_t = w.emit_bcast(d_r, &qk_ty);
                                            let dpt_sub =
                                                w.emit_binf(Opcode::SubF, dpt_ij, d_t, &qk_ty);
                                            let dst =
                                                w.emit_binf(Opcode::MulF, pt, dpt_sub, &qk_ty);
                                            let dst_m = to_mma(w, dst, ctx.qk_tag, &[td_l, td_l]);
                                            let tq_m = mma_tile(w, &ctx, tq_raw, q_dt, ctx.qk_tag);
                                            let dk_next = w.emit_mmaf(dst_m, tq_m, qit[0], &acc_ty);
                                            vec![dk_next, dv_next, t_l2]
                                        },
                                    )
                                },
                            )
                        },
                    );
                    vec![d_out_t[0], d_out_t[1], d_out_t[2]]
                },
            );
            (qb_loop[0], qb_loop[1], qb_loop[2])
        } else {
            let qb_start = w.emit_divi(qi_start, bs_v, ROUND_ZERO, &i32_0d);
            let n_qb = w.emit_divi(sq_v, bs_v, ROUND_POSINF, &i32_0d);
            let m_ty = WireType::Tile(TypeTag::F32, vec![td_l, 1]);
            let row_1k_ty = WireType::Tile(TypeTag::F32, vec![1, td_l]);
            let zero_1k = w.zero_tile(DType::F32, &[1, td_l]);
            let neg_inf_m = w.splat_f32(f32::NEG_INFINITY, &[td_l, 1]);
            let zero_m = w.splat_f32(0.0, &[td_l, 1]);
            let qb_loop = w.emit_for(
                qb_start,
                n_qb,
                c1,
                &[
                    (acc0, acc_ty.clone()),
                    (acc0, acc_ty.clone()),
                    (t_in, WireType::Token),
                ],
                |w, q_blk, qbit| {
                    let (cnt_raw, t_c) = read_i32(w, *cnt_buf as u64, q_blk, qbit[2]);
                    let cnt_b = w.emit_mini(cnt_raw, selk_v, &i32_0d);
                    let qb_off = w.emit_muli(q_blk, selk_v, &i32_0d);
                    let mult_res = w.emit_for(
                        c0,
                        cnt_b,
                        c1,
                        &[(zero_1k, row_1k_ty.clone()), (t_c, WireType::Token)],
                        |w, sb, mit| {
                            let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
                            let (blk, t_s) = read_i32(w, *sel_buf as u64, s_pos, mit[1]);
                            let bs_b = w.emit_muli(blk, bs_v, &i32_0d);
                            let be_cand = w.emit_addi(bs_b, bs_v, &i32_0d);
                            let be_b = w.emit_mini(be_cand, sk_v, &i32_0d);
                            let iota_1d = w.emit_iota(td_l);
                            let iota_k1 = w.emit_reshape(
                                iota_1d,
                                &WireType::Tile(TypeTag::I32, vec![1, td_l]),
                            );
                            let kv0_1k = w.bcast_scalar(kv0, TypeTag::I32, &[1, td_l]);
                            let kj_1k = w.emit_addi(
                                kv0_1k,
                                iota_k1,
                                &WireType::Tile(TypeTag::I32, vec![1, td_l]),
                            );
                            let bs_1k = w.bcast_scalar(bs_b, TypeTag::I32, &[1, td_l]);
                            let ge_bs = w.emit_cmpi(PRED_GE, kj_1k, bs_1k, &[1, td_l]);
                            let be_1k = w.bcast_scalar(be_b, TypeTag::I32, &[1, td_l]);
                            let lt_be = w.emit_cmpi(PRED_LT, kj_1k, be_1k, &[1, td_l]);
                            let in_b = w.emit_andi(
                                ge_bs,
                                lt_be,
                                &WireType::Tile(TypeTag::I1, vec![1, td_l]),
                            );
                            let one_1k = w.splat_f32(1.0, &[1, td_l]);
                            let zero_1k_l = w.zero_tile(DType::F32, &[1, td_l]);
                            let inc = w.emit_select(in_b, one_1k, zero_1k_l, &row_1k_ty);
                            let sum_next = w.emit_binf(Opcode::AddF, mit[0], inc, &row_1k_ty);
                            vec![sum_next, t_s]
                        },
                    );
                    let k_mult_1k = mult_res[0];
                    let t_mult = mult_res[1];
                    let max_m = w.emit_reduce(k_mult_1k, 1, &[1], ReduceOp::Max, DType::F32);
                    let max_0d = w.emit_reshape(max_m, &f32_0d);
                    let zero_f = w.const_f32(0.0);
                    let max_pos = w.emit_cmpf(PRED_GT, max_0d, zero_f, &[]);
                    let any_hit = w.emit_select(max_pos, c1, c0, &i32_0d);
                    let q0_blk = w.emit_muli(q_blk, bs_v, &i32_0d);
                    let q1_cand = w.emit_addi(q0_blk, bs_v, &i32_0d);
                    let q1_blk = w.emit_mini(q1_cand, sq_v, &i32_0d);
                    let q_span = w.emit_subi(q1_blk, q0_blk, &i32_0d);
                    let qs_pos = w.emit_cmpi(PRED_GT, q_span, c0, &[]);
                    let qs_nn = w.emit_select(qs_pos, q_span, c0, &i32_0d);
                    let n_qsub = w.emit_divi(qs_nn, td_s, ROUND_POSINF, &i32_0d);
                    let d_out_t = w.emit_for(
                        c0,
                        any_hit,
                        c1,
                        &[
                            (qbit[0], acc_ty.clone()),
                            (qbit[1], acc_ty.clone()),
                            (t_mult, WireType::Token),
                        ],
                        |w, _, ait| {
                            w.emit_for(
                                h_lo,
                                h_hi,
                                c1,
                                &[
                                    (ait[0], acc_ty.clone()),
                                    (ait[1], acc_ty.clone()),
                                    (ait[2], WireType::Token),
                                ],
                                |w, h, hit| {
                                    let h_sq = w.emit_muli(h, sq_v, &i32_0d);
                                    w.emit_for(
                                        c0,
                                        n_qsub,
                                        c1,
                                        &[
                                            (hit[0], acc_ty.clone()),
                                            (hit[1], acc_ty.clone()),
                                            (hit[2], WireType::Token),
                                        ],
                                        |w, qsub, qit| {
                                            let qs_off = w.emit_muli(qsub, td_s, &i32_0d);
                                            let q0 = w.emit_addi(q0_blk, qs_off, &i32_0d);
                                            let (tq_m, tdo_m, t_do) =
                                                qdo_1d(w, &ctx, h_sq, q0, q1_blk, qit[2]);

                                            let sm_res = w.emit_for(
                                                c0,
                                                cnt_b,
                                                c1,
                                                &[
                                                    (neg_inf_m, m_ty.clone()),
                                                    (zero_m, m_ty.clone()),
                                                    (zero_m, m_ty.clone()),
                                                    (t_do, WireType::Token),
                                                ],
                                                |w, sb, sit| {
                                                    let s_pos = w.emit_addi(qb_off, sb, &i32_0d);
                                                    let (blk, t_s) =
                                                        read_i32(w, *sel_buf as u64, s_pos, sit[3]);
                                                    let bs_b = w.emit_muli(blk, bs_v, &i32_0d);
                                                    let be_cand = w.emit_addi(bs_b, bs_v, &i32_0d);
                                                    let be_b = w.emit_mini(be_cand, sk_v, &i32_0d);
                                                    let n_sub = span_sub(w, bs_b, be_b, &ctx);
                                                    w.emit_for(
                                                        c0,
                                                        n_sub,
                                                        c1,
                                                        &[
                                                            (sit[0], m_ty.clone()),
                                                            (sit[1], m_ty.clone()),
                                                            (sit[2], m_ty.clone()),
                                                            (t_s, WireType::Token),
                                                        ],
                                                        |w, sub, nit| {
                                                            let (m_i, l_i, d_i) =
                                                                (nit[0], nit[1], nit[2]);
                                                            let sub_o =
                                                                w.emit_muli(sub, td_s, &i32_0d);
                                                            let j0 =
                                                                w.emit_addi(bs_b, sub_o, &i32_0d);
                                                            let (s_ij, _, t_k) = kqk_1d(
                                                                w, &ctx, j0, be_b, kvh_sk, tq_m,
                                                                false, nit[3],
                                                            );
                                                            let mk = pull_mask(
                                                                w, &ctx, q0, q1_blk, j0, be_b, None,
                                                            );
                                                            let neg_inf_qk = w.splat_f32(
                                                                f32::NEG_INFINITY,
                                                                &[td_l, td_l],
                                                            );
                                                            let s_m = w.emit_select(
                                                                mk, s_ij, neg_inf_qk, &qk_ty,
                                                            );
                                                            let rm_1d = w.emit_reduce(
                                                                s_m,
                                                                1,
                                                                &[td_l],
                                                                ReduceOp::Max,
                                                                DType::F32,
                                                            );
                                                            let rm = w.emit_reshape(rm_1d, &m_ty);
                                                            let m_ij = w.emit_binf(
                                                                Opcode::MaxF,
                                                                m_i,
                                                                rm,
                                                                &m_ty,
                                                            );
                                                            let m_gt = w.emit_cmpf(
                                                                PRED_GT,
                                                                m_ij,
                                                                neg_inf_m,
                                                                &[td_l, 1],
                                                            );
                                                            let m_safe = w.emit_select(
                                                                m_gt, m_ij, zero_m, &m_ty,
                                                            );
                                                            let ms_qk =
                                                                w.emit_bcast(m_safe, &qk_ty);
                                                            let s_sub = w.emit_binf(
                                                                Opcode::SubF,
                                                                s_m,
                                                                ms_qk,
                                                                &qk_ty,
                                                            );
                                                            let p = w.emit_unaryf(
                                                                Opcode::Exp2,
                                                                s_sub,
                                                                &qk_ty,
                                                            );
                                                            let p_sum = w.emit_reduce(
                                                                p,
                                                                1,
                                                                &[td_l],
                                                                ReduceOp::Sum,
                                                                DType::F32,
                                                            );
                                                            let ts = w.emit_reshape(p_sum, &m_ty);
                                                            let m_diff = w.emit_binf(
                                                                Opcode::SubF,
                                                                m_i,
                                                                m_safe,
                                                                &m_ty,
                                                            );
                                                            let alpha = w.emit_unaryf(
                                                                Opcode::Exp2,
                                                                m_diff,
                                                                &m_ty,
                                                            );
                                                            let l_next =
                                                                w.emit_fma(l_i, alpha, ts, &m_ty);
                                                            let (dp_ij, t_v) = vdp_1d(
                                                                w, &ctx, j0, be_b, kvh_sk, tdo_m,
                                                                t_k,
                                                            );
                                                            let p_dp = w.emit_binf(
                                                                Opcode::MulF,
                                                                p,
                                                                dp_ij,
                                                                &qk_ty,
                                                            );
                                                            let td_1d = w.emit_reduce(
                                                                p_dp,
                                                                1,
                                                                &[td_l],
                                                                ReduceOp::Sum,
                                                                DType::F32,
                                                            );
                                                            let tds = w.emit_reshape(td_1d, &m_ty);
                                                            let d_next =
                                                                w.emit_fma(d_i, alpha, tds, &m_ty);
                                                            vec![m_ij, l_next, d_next, t_v]
                                                        },
                                                    )
                                                },
                                            );
                                            let (m_safe_f, inv_l_m, d_m) = finish_lse(
                                                w, sm_res[0], sm_res[1], sm_res[2], td_l,
                                            );
                                            let (tk_r, t_k) = load_kvt(
                                                w,
                                                &ctx,
                                                *k_buf,
                                                k_dt,
                                                [kvh_v, sk_v, d_v],
                                                [kvh, pid_x, c0],
                                                sm_res[3],
                                            );
                                            let kt_m = perm_mma(w, &ctx, tk_r, k_dt, ctx.qk_tag);
                                            let zero_qk = w.zero_tile(DType::F32, &[td_l, td_l]);
                                            let qk_tgt = w.emit_mmaf(tq_m, kt_m, zero_qk, &qk_ty);
                                            let qk_sc = w.bcast_scalar(
                                                ctx.qk_sc,
                                                TypeTag::F32,
                                                &[td_l, td_l],
                                            );
                                            let s_tgt =
                                                w.emit_binf(Opcode::MulF, qk_tgt, qk_sc, &qk_ty);
                                            let mk_tgt =
                                                pull_mask(w, &ctx, q0, q1_blk, kv0, sk_v, None);
                                            let ms_qk = w.emit_bcast(m_safe_f, &qk_ty);
                                            let s_sub =
                                                w.emit_binf(Opcode::SubF, s_tgt, ms_qk, &qk_ty);
                                            let exp_tgt =
                                                w.emit_unaryf(Opcode::Exp2, s_sub, &qk_ty);
                                            let invl_qk = w.emit_bcast(inv_l_m, &qk_ty);
                                            let p_unw =
                                                w.emit_binf(Opcode::MulF, exp_tgt, invl_qk, &qk_ty);
                                            let k_mult_qk = w.emit_bcast(k_mult_1k, &qk_ty);
                                            let p_tgt =
                                                w.emit_binf(Opcode::MulF, p_unw, k_mult_qk, &qk_ty);
                                            let p_eff =
                                                w.emit_select(mk_tgt, p_tgt, zero_qk, &qk_ty);
                                            let pt = w.emit_permute(p_eff, &[1, 0], &qk_ty);
                                            let pt_m = to_mma(w, pt, ctx.dov_tag, &[td_l, td_l]);
                                            let dv_next = w.emit_mmaf(pt_m, tdo_m, qit[1], &acc_ty);
                                            let (tv_r, t_v) = load_kvt(
                                                w,
                                                &ctx,
                                                *v_buf,
                                                v_dt,
                                                [kvh_v, sk_v, d_v],
                                                [kvh, pid_x, c0],
                                                t_k,
                                            );
                                            let vt_m = perm_mma(w, &ctx, tv_r, v_dt, ctx.dov_tag);
                                            let dp_tgt = w.emit_mmaf(tdo_m, vt_m, zero_qk, &qk_ty);
                                            let d_qk = w.emit_bcast(d_m, &qk_ty);
                                            let dp_sub =
                                                w.emit_binf(Opcode::SubF, dp_tgt, d_qk, &qk_ty);
                                            let ds_eff =
                                                w.emit_binf(Opcode::MulF, p_eff, dp_sub, &qk_ty);
                                            let dst = w.emit_permute(ds_eff, &[1, 0], &qk_ty);
                                            let dst_m = to_mma(w, dst, ctx.qk_tag, &[td_l, td_l]);
                                            let dk_next = w.emit_mmaf(dst_m, tq_m, qit[0], &acc_ty);
                                            vec![dk_next, dv_next, t_v]
                                        },
                                    )
                                },
                            )
                        },
                    );
                    vec![d_out_t[0], d_out_t[1], d_out_t[2]]
                },
            );
            (qb_loop[0], qb_loop[1], qb_loop[2])
        };

        let scale_qd = w.bcast_scalar(scale_s, TypeTag::F32, &[td_l, dt_l]);
        let dk_scaled = w.emit_binf(Opcode::MulF, dk_acc, scale_qd, &acc_ty);
        let (out_h_dim, out_h_idx) = if split_h {
            (h_safe, pid_y)
        } else {
            (kvh_v, kvh)
        };
        let t_dk = store_kvt(
            w,
            &ctx,
            *dk_buf,
            dk_dt,
            dk_scaled,
            [out_h_dim, sk_v, d_v],
            [out_h_idx, pid_x, c0],
            tok_end,
        );
        let t_dv = store_kvt(
            w,
            &ctx,
            *dv_buf,
            dv_dt,
            dv_acc,
            [out_h_dim, sk_v, d_v],
            [out_h_idx, pid_x, c0],
            t_dk,
        );
        vec![t_dv]
    });
}
fn emit_pull(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    pid_y: u64,
    pid_z: u64,
    tok0: u64,
) {
    let td = pull_outer(spec);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let is_dq = w.emit_cmpi(PRED_EQ, pid_z, c0, &[]);
    let trip_dq = w.emit_select(is_dq, c1, c0, &WireType::Tile(TypeTag::I32, Vec::new()));
    let _ = w.emit_for(c0, trip_dq, c1, &[], |w, _, _| {
        pull_dq(w, spec, pid_x, pid_y, tok0, td);
        Vec::new()
    });
    let is_dkv = w.emit_cmpi(PRED_GT, pid_z, c0, &[]);
    let trip_dkv = w.emit_select(is_dkv, c1, c0, &WireType::Tile(TypeTag::I32, Vec::new()));
    let _ = w.emit_for(c0, trip_dkv, c1, &[], |w, _, _| {
        pull_dkv(w, spec, pid_x, pid_y, tok0, td);
        Vec::new()
    });
}

fn emit_diag(w: &mut BodyWriter<'_>, d_v: u64) -> u64 {
    let i32_1d = WireType::Tile(TypeTag::I32, vec![32]);
    let i32_sq = WireType::Tile(TypeTag::I32, vec![32, 32]);
    let iota = w.emit_iota(32);
    let d_1d = w.bcast_scalar(d_v, TypeTag::I32, &[32]);
    let in_d = w.emit_cmpi(PRED_LT, iota, d_1d, &[32]);
    let neg1 = w.splat_i32(-1, &[32]);
    let r_ok = w.emit_select(in_d, iota, neg1, &i32_1d);
    let r_col = w.emit_reshape(r_ok, &WireType::Tile(TypeTag::I32, vec![32, 1]));
    let c_row = w.emit_reshape(iota, &WireType::Tile(TypeTag::I32, vec![1, 32]));
    let r_idx = w.emit_bcast(r_col, &i32_sq);
    let c_idx = w.emit_bcast(c_row, &i32_sq);
    w.emit_cmpi(PRED_EQ, r_idx, c_idx, &[32, 32])
}

/// Exact 24-bit IEEE-754 FP32 matrix multiply via 3-slice TF32 Ozaki splitting
/// (`fast == false`, 6 `mma.tf32` ops) or 2-slice Markidis splitting
/// (`fast == true` when `spec.schedule.relax_fp`, 3 `mma.tf32` ops). Default
/// `ozaki6` eliminates 10-bit TF32 cancellation inside `[32, 32]` SRAM
/// `spd_tiny` on ill-conditioned Gram and duplicate-neighbor Kriging matrices
/// (`cond >= 1e4`) across `sm_80`/`sm_90`/`sm_100`.
fn emit_tmm(w: &mut BodyWriter<'_>, a: u64, b: u64, fast: bool) -> u64 {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![32, 32]);
    let tf_ty = WireType::Tile(TypeTag::TF32, vec![32, 32]);
    let a_hi = w.emit_ftof(a, &tf_ty);
    let b_hi = w.emit_ftof(b, &tf_ty);
    let a_hi_f = w.emit_ftof(a_hi, &sq_ty);
    let b_hi_f = w.emit_ftof(b_hi, &sq_ty);
    let a_r1 = w.emit_binf(Opcode::SubF, a, a_hi_f, &sq_ty);
    let b_r1 = w.emit_binf(Opcode::SubF, b, b_hi_f, &sq_ty);
    let a_md = w.emit_ftof(a_r1, &tf_ty);
    let b_md = w.emit_ftof(b_r1, &tf_ty);
    let z = w.zero_tile(DType::F32, &[32, 32]);
    if fast {
        let c0 = w.emit_mmaf(a_hi, b_md, z, &sq_ty);
        let c1 = w.emit_mmaf(a_md, b_hi, c0, &sq_ty);
        return w.emit_mmaf(a_hi, b_hi, c1, &sq_ty);
    }
    let a_md_f = w.emit_ftof(a_md, &sq_ty);
    let b_md_f = w.emit_ftof(b_md, &sq_ty);
    let a_r2 = w.emit_binf(Opcode::SubF, a_r1, a_md_f, &sq_ty);
    let b_r2 = w.emit_binf(Opcode::SubF, b_r1, b_md_f, &sq_ty);
    let a_lo = w.emit_ftof(a_r2, &tf_ty);
    let b_lo = w.emit_ftof(b_r2, &tf_ty);
    let c0 = w.emit_mmaf(a_md, b_md, z, &sq_ty);
    let c1 = w.emit_mmaf(a_hi, b_lo, c0, &sq_ty);
    let c2 = w.emit_mmaf(a_lo, b_hi, c1, &sq_ty);
    let c3 = w.emit_mmaf(a_hi, b_md, c2, &sq_ty);
    let c4 = w.emit_mmaf(a_md, b_hi, c3, &sq_ty);
    w.emit_mmaf(a_hi, b_hi, c4, &sq_ty)
}

fn emit_spd(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::SmallSpd {
        batch,
        dim,
        steps,
        g_buf,
        q_buf,
        inv_buf,
        ridge_param,
        tol_param,
    } = &spec.pattern
    else {
        return;
    };
    let d3 = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
    let s3 = [DYNAMIC_DIM, DYNAMIC_DIM, 1i64];
    let b_v = dim_val(w, spec, *batch);
    let d_v = dim_val(w, spec, *dim);
    let steps_v = dim_val(w, spec, *steps);
    let ridge_v = param_val(w, spec, *ridge_param);
    let tol_v = param_val(w, spec, *tol_param);
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);

    let sq_ty = WireType::Tile(TypeTag::F32, vec![32, 32]);
    let out_ty = WireType::Tile(TypeTag::F32, vec![1, 32, 32]);
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());

    let tv_g = w.view_3d(*g_buf as u64, TypeTag::F32, b_v, d_v, d_v);
    let pv_g = w.part_view(tv_g, &[1, 32, 32], TypeTag::F32, &d3, &s3, Some(PAD_ZERO));
    let (raw_g, tok1) = w.load_view(pv_g, &[pid_x, c0, c0], tok0, &out_ty, false, 1);

    // `PAD_ZERO` keeps `[d..32, d..32]` strictly `0` through symmetrization and
    // all norms. Sanitize any non-finite input entry to identity `(r == c ? 1 :
    // 0)` inside `[0..d, 0..d]`, matching `cpu.rs` and `metal.rs`.
    let g = w.emit_reshape(raw_g, &sq_ty);
    let g_t = w.emit_permute(g, &[1, 0], &sq_ty);
    let half = w.splat_f32(0.5, &[32, 32]);
    let g_sum = w.emit_binf(Opcode::AddF, g, g_t, &sq_ty);
    let sym_raw = w.emit_binf(Opcode::MulF, half, g_sum, &sq_ty);

    let z0 = w.zero_tile(DType::F32, &[32, 32]);
    let diag0 = emit_diag(w, d_v);
    let one_sq = w.splat_f32(1.0, &[32, 32]);
    let inf_sq = w.splat_f32(f32::INFINITY, &[32, 32]);
    let sym_abs0 = w.emit_unaryf(Opcode::AbsF, sym_raw, &sq_ty);
    let sym_fin = w.emit_cmpf(PRED_LT, sym_abs0, inf_sq, &[32, 32]);
    let sym_fb = w.emit_select(diag0, one_sq, z0, &sq_ty);
    let sym_g = w.emit_select(sym_fin, sym_raw, sym_fb, &sq_ty);

    let g_pos = w.emit_binf(Opcode::MaxF, sym_g, z0, &sq_ty);
    let diag_pos = w.emit_select(diag0, g_pos, z0, &sq_ty);
    let tr_row = w.emit_reduce(diag_pos, 1, &[32], ReduceOp::Sum, DType::F32);
    let tr = w.emit_reduce(tr_row, 0, &[], ReduceOp::Sum, DType::F32);
    let g_abs = w.emit_unaryf(Opcode::AbsF, sym_g, &sq_ty);
    let row_l1 = w.emit_reduce(g_abs, 1, &[32], ReduceOp::Sum, DType::F32);
    let inf_g = w.emit_reduce(row_l1, 0, &[], ReduceOp::Max, DType::F32);
    let g_sq_m = w.emit_binf(Opcode::MulF, sym_g, sym_g, &sq_ty);
    let sq_row = w.emit_reduce(g_sq_m, 1, &[32], ReduceOp::Sum, DType::F32);
    let sq_g = w.emit_reduce(sq_row, 0, &[], ReduceOp::Sum, DType::F32);

    let df_raw = w.emit_itof(d_v, true, &f0d);
    let f1 = w.const_f32(1.0);
    let f0 = w.const_f32(0.0);
    let df = w.emit_binf(Opcode::MaxF, df_raw, f1, &f0d);
    let f_smin = w.const_f32(1.0e-24);
    let has_s = w.emit_cmpf(PRED_GT, inf_g, f_smin, &[]);
    let scale = w.emit_select(has_s, inf_g, f1, &f0d);
    let inv_s = w.emit_binf(Opcode::DivF, f1, scale, &f0d);
    let rsqrt_s = w.emit_unaryf(Opcode::Rsqrt, scale, &f0d);
    let tr_s = w.emit_binf(Opcode::MulF, tr, inv_s, &f0d);
    let inf_s = w.emit_binf(Opcode::MulF, inf_g, inv_s, &f0d);
    let inv_s2 = w.emit_binf(Opcode::MulF, inv_s, inv_s, &f0d);
    let sq_s = w.emit_binf(Opcode::MulF, sq_g, inv_s2, &f0d);
    let mean_d = w.emit_binf(Opcode::DivF, tr_s, df, &f0d);
    let tau_raw = w.emit_binf(Opcode::MulF, ridge_v, mean_d, &f0d);
    let f_eps9 = w.const_f32(1.0e-9);
    let f_two = w.const_f32(2.0);
    let f_eps12 = w.const_f32(1.0e-12);
    let tau = w.emit_binf(Opcode::MaxF, tau_raw, f_eps9, &f0d);
    let u_inf = w.emit_binf(Opcode::AddF, inf_s, tau, &f0d);
    let tau_tr = w.emit_binf(Opcode::MulF, tau, tr_s, &f0d);
    let two_t = w.emit_binf(Opcode::MulF, f_two, tau_tr, &f0d);
    let tau2 = w.emit_binf(Opcode::MulF, tau, tau, &f0d);
    let dt2 = w.emit_binf(Opcode::MulF, df, tau2, &f0d);
    let frob_a = w.emit_binf(Opcode::AddF, sq_s, two_t, &f0d);
    let frob_b = w.emit_binf(Opcode::AddF, frob_a, dt2, &f0d);
    let frob_c = w.emit_binf(Opcode::MaxF, frob_b, f0, &f0d);
    let u_frob = w.emit_unaryf(Opcode::Sqrt, frob_c, &f0d);
    let u_min = w.emit_binf(Opcode::MinF, u_inf, u_frob, &f0d);
    let u0 = w.emit_binf(Opcode::MaxF, u_min, f_eps12, &f0d);
    let q0 = w.emit_unaryf(Opcode::Rsqrt, u0, &f0d);

    let tv_q = w.view_3d(*q_buf as u64, TypeTag::F32, b_v, d_v, d_v);
    let pv_q_wr = w.part_view(tv_q, &[1, 32, 32], TypeTag::F32, &d3, &s3, None);
    let pv_q_rd = w.part_view(tv_q, &[1, 32, 32], TypeTag::F32, &d3, &s3, Some(PAD_ZERO));
    let tv_k = w.view_3d(*inv_buf as u64, TypeTag::F32, b_v, d_v, d_v);
    let pv_k_wr0 = w.part_view(tv_k, &[1, 32, 32], TypeTag::F32, &d3, &s3, None);
    let pv_k_rd = w.part_view(tv_k, &[1, 32, 32], TypeTag::F32, &d3, &s3, Some(PAD_ZERO));

    // Keep `S` and `Q` in registers across the Newton-Schulz loop when
    // `fast_mm` (`markidis3`, `regs ~ 178`), eliminating 3 global loads and 1
    // global store per iteration. For `ozaki6` (`fast_mm = false`), stage `S`
    // and `Q` in L1-coherent buffers to preserve `local = 0 B`.
    let diag1 = emit_diag(w, d_v);
    let inv_s_m = w.bcast_scalar(inv_s, TypeTag::F32, &[32, 32]);
    let sym_s = w.emit_binf(Opcode::MulF, sym_g, inv_s_m, &sq_ty);
    let tau_m = w.bcast_scalar(tau, TypeTag::F32, &[32, 32]);
    let g_plus = w.emit_binf(Opcode::AddF, sym_s, tau_m, &sq_ty);
    let s_mat = w.emit_select(diag1, g_plus, sym_s, &sq_ty);

    let z1 = w.zero_tile(DType::F32, &[32, 32]);
    let q0_m = w.bcast_scalar(q0, TypeTag::F32, &[32, 32]);
    let q_init = w.emit_select(diag1, q0_m, z1, &sq_ty);

    let rsqrt_df = w.emit_unaryf(Opcode::Rsqrt, df, &f0d);
    let f_half = w.const_f32(0.5);
    let fast_mm = spec.schedule.relax_fp;

    let (q_fin, tok_end) = if fast_mm {
        let out = w.emit_for(
            c0,
            steps_v,
            c1,
            &[(q_init, sq_ty.clone())],
            |w, _iv, iter| {
                let q = iter[0];
                let q_next = spd_step(w, q, s_mat, q, d_v, f0, f1, f_half, rsqrt_df, tol_v, true);
                vec![q_next]
            },
        );
        let qf = out[0];
        let rs_m = w.bcast_scalar(rsqrt_s, TypeTag::F32, &[32, 32]);
        let qf_out = w.emit_binf(Opcode::MulF, qf, rs_m, &sq_ty);
        let qf_3d = w.emit_reshape(qf_out, &out_ty);
        let tok_q = w.store_view(qf_3d, pv_q_wr, &[pid_x, c0, c0], tok1);
        (qf, tok_q)
    } else {
        let s_3d = w.emit_reshape(s_mat, &out_ty);
        let tok_s = w.store_view(s_3d, pv_k_wr0, &[pid_x, c0, c0], tok1);
        let q_init_3d = w.emit_reshape(q_init, &out_ty);
        let tok_q = w.store_view(q_init_3d, pv_q_wr, &[pid_x, c0, c0], tok_s);
        let out = w.emit_for(
            c0,
            steps_v,
            c1,
            &[(tok_q, WireType::Token)],
            |w, _iv, iter| {
                let tok_in = iter[0];
                let (raw_q, tok_a) =
                    w.load_view(pv_q_rd, &[pid_x, c0, c0], tok_in, &out_ty, false, 1);
                let (raw_s, tok_b) =
                    w.load_view(pv_k_rd, &[pid_x, c0, c0], tok_a, &out_ty, false, 1);
                let q = w.emit_reshape(raw_q, &sq_ty);
                let s = w.emit_reshape(raw_s, &sq_ty);
                let (raw_q2, tok_c) =
                    w.load_view(pv_q_rd, &[pid_x, c0, c0], tok_b, &out_ty, false, 1);
                let q2 = w.emit_reshape(raw_q2, &sq_ty);
                let q_next = spd_step(w, q, s, q2, d_v, f0, f1, f_half, rsqrt_df, tol_v, false);
                let q_next_3d = w.emit_reshape(q_next, &out_ty);
                let tok_out = w.store_view(q_next_3d, pv_q_wr, &[pid_x, c0, c0], tok_c);
                vec![tok_out]
            },
        );
        let tok_after = out[0];
        let (raw_qf, tok_qf) = w.load_view(pv_q_rd, &[pid_x, c0, c0], tok_after, &out_ty, false, 1);
        let qf = w.emit_reshape(raw_qf, &sq_ty);
        let rs_m = w.bcast_scalar(rsqrt_s, TypeTag::F32, &[32, 32]);
        let qf_out = w.emit_binf(Opcode::MulF, qf, rs_m, &sq_ty);
        let qf_3d = w.emit_reshape(qf_out, &out_ty);
        let tok_qw = w.store_view(qf_3d, pv_q_wr, &[pid_x, c0, c0], tok_qf);
        (qf, tok_qw)
    };
    let q_ft = w.emit_permute(q_fin, &[1, 0], &sq_ty);
    let k_hat = emit_tmm(w, q_ft, q_fin, fast_mm);
    let k_inv = w.emit_binf(Opcode::MulF, k_hat, inv_s_m, &sq_ty);
    let k_3d = w.emit_reshape(k_inv, &out_ty);
    let pv_k_end = w.part_view(tv_k, &[1, 32, 32], TypeTag::F32, &d3, &s3, None);
    let _ = w.store_view(k_3d, pv_k_end, &[pid_x, c0, c0], tok_end);
}

#[allow(clippy::too_many_arguments)]
fn spd_step(
    w: &mut BodyWriter<'_>,
    q: u64,
    s: u64,
    q2: u64,
    d_v: u64,
    f0: u64,
    f1: u64,
    f_half: u64,
    rsqrt_df: u64,
    tol_v: u64,
    fast_mm: bool,
) -> u64 {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![32, 32]);
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    // Preserve unsymmetrized `Q` (matching `cpu.rs` and `metal.rs`):
    // orthogonal gauge drift `Q = U S^{-1/2}` leaves both `Q S Q^T = I`
    // and `Q^T Q = S^{-1}` invariant, whereas symmetrizing `Q` couples
    // `lambda_min^{-1/2}` into `lambda_max^{-1/2}` by `~sqrt(cond)/2`
    // per step and diverges on ill-conditioned Gram/Kriging matrices.
    let t = emit_tmm(w, q, s, fast_mm);
    let q_t = w.emit_permute(q, &[1, 0], &sq_ty);
    let a = emit_tmm(w, t, q_t, fast_mm);
    let at = w.emit_permute(a, &[1, 0], &sq_ty);
    let a_sum = w.emit_binf(Opcode::AddF, a, at, &sq_ty);
    let h_l = w.splat_f32(0.5, &[32, 32]);
    let sym_a = w.emit_binf(Opcode::MulF, h_l, a_sum, &sq_ty);

    let a_abs = w.emit_unaryf(Opcode::AbsF, sym_a, &sq_ty);
    let a_l1 = w.emit_reduce(a_abs, 1, &[32], ReduceOp::Sum, DType::F32);
    let a_inf = w.emit_reduce(a_l1, 0, &[], ReduceOp::Max, DType::F32);
    let a_sq_m = w.emit_binf(Opcode::MulF, sym_a, sym_a, &sq_ty);
    let a_sq_r = w.emit_reduce(a_sq_m, 1, &[32], ReduceOp::Sum, DType::F32);
    let a_sq = w.emit_reduce(a_sq_r, 0, &[], ReduceOp::Sum, DType::F32);
    let a_pos = w.emit_binf(Opcode::MaxF, a_sq, f0, &f0d);
    let a_frob = w.emit_unaryf(Opcode::Sqrt, a_pos, &f0d);

    let d_m1 = emit_diag(w, d_v);
    let o_l = w.splat_f32(1.0, &[32, 32]);
    let sym_m1 = w.emit_binf(Opcode::SubF, sym_a, o_l, &sq_ty);
    let diff = w.emit_select(d_m1, sym_m1, sym_a, &sq_ty);
    let e_sq_m = w.emit_binf(Opcode::MulF, diff, diff, &sq_ty);
    let e_sq_r = w.emit_reduce(e_sq_m, 1, &[32], ReduceOp::Sum, DType::F32);
    let e_sq = w.emit_reduce(e_sq_r, 0, &[], ReduceOp::Sum, DType::F32);

    let e_pos = w.emit_binf(Opcode::MaxF, e_sq, f0, &f0d);
    let ef = w.emit_unaryf(Opcode::Sqrt, e_pos, &f0d);
    let one_ef = w.emit_binf(Opcode::AddF, f1, ef, &f0d);
    let ub_fe = w.emit_binf(Opcode::MinF, a_frob, one_ef, &f0d);
    let ub = w.emit_binf(Opcode::MinF, a_inf, ub_fe, &f0d);
    let denom = w.emit_binf(Opcode::MaxF, f1, ub, &f0d);
    let eta_raw = w.emit_binf(Opcode::DivF, f_half, denom, &f0d);
    let rms = w.emit_binf(Opcode::MulF, ef, rsqrt_df, &f0d);
    let done = w.emit_cmpf(PRED_LE, rms, tol_v, &[]);
    let tol_pos = w.emit_cmpf(PRED_GT, tol_v, f0, &[]);
    let f_inf = w.const_f32(f32::INFINITY);
    let abs_ainf = w.emit_unaryf(Opcode::AbsF, a_inf, &f0d);
    let abs_asq = w.emit_unaryf(Opcode::AbsF, a_sq, &f0d);
    let abs_esq = w.emit_unaryf(Opcode::AbsF, e_sq, &f0d);
    let ainf_ok = w.emit_cmpf(PRED_LT, abs_ainf, f_inf, &[]);
    let asq_ok = w.emit_cmpf(PRED_LT, abs_asq, f_inf, &[]);
    let esq_ok = w.emit_cmpf(PRED_LT, abs_esq, f_inf, &[]);
    let i1_0d = WireType::Tile(TypeTag::I1, Vec::new());
    let fin_ab = w.emit_andi(ainf_ok, asq_ok, &i1_0d);
    let step_fin = w.emit_andi(fin_ab, esq_ok, &i1_0d);
    let eta_fin = w.emit_select(step_fin, eta_raw, f0, &f0d);
    let eta_chk = w.emit_select(done, f0, eta_fin, &f0d);
    let eta = w.emit_select(tol_pos, eta_chk, eta_fin, &f0d);
    let eta_sq = w.bcast_scalar(eta, TypeTag::F32, &[32, 32]);
    let z_sq = w.zero_tile(DType::F32, &[32, 32]);
    let active_sq = w.emit_cmpf(PRED_GT, eta_sq, z_sq, &[32, 32]);

    // `M = I_d - eta * (sym_a - I_d) = (1 + eta) * I_d - eta * sym_a`.
    let neg_eta = w.emit_binf(Opcode::SubF, f0, eta, &f0d);
    let one_plus = w.emit_binf(Opcode::AddF, f1, eta, &f0d);
    let neg_m = w.bcast_scalar(neg_eta, TypeTag::F32, &[32, 32]);
    let scaled = w.emit_binf(Opcode::MulF, neg_m, sym_a, &sq_ty);
    let d_m2 = emit_diag(w, d_v);
    let op_m = w.bcast_scalar(one_plus, TypeTag::F32, &[32, 32]);
    let m_diag = w.emit_binf(Opcode::AddF, op_m, scaled, &sq_ty);
    let m_mat = w.emit_select(d_m2, m_diag, scaled, &sq_ty);

    let q_cand = emit_tmm(w, m_mat, q2, fast_mm);
    let inf_l = w.splat_f32(f32::INFINITY, &[32, 32]);
    let q_abs = w.emit_unaryf(Opcode::AbsF, q_cand, &sq_ty);
    let q_fin = w.emit_cmpf(PRED_LT, q_abs, inf_l, &[32, 32]);
    let i1_sq = WireType::Tile(TypeTag::I1, vec![32, 32]);
    let take = w.emit_andi(active_sq, q_fin, &i1_sq);
    w.emit_select(take, q_cand, q2, &sq_ty)
}

fn emit_body(w: &mut BodyWriter<'_>, spec: &KernelSpec) {
    let (pid_x, pid_y, pid_z) = w.block_id();
    let tok0 = w.make_token();

    match &spec.pattern {
        Pattern::Map { .. } => emit_map(w, spec, pid_x, pid_y, tok0),
        Pattern::Gemm { .. } => emit_gemm(w, spec, pid_x, pid_y, pid_z, tok0),
        Pattern::RowReduce { .. } => emit_rowred(w, spec, pid_x, tok0),
        Pattern::AxisReduce { .. } => emit_axisred(w, spec, pid_x, pid_y, tok0),
        Pattern::FlashAttn { .. } => emit_attn(w, spec, pid_x, pid_y, tok0),
        Pattern::RaggedGemm { .. } => emit_ragged(w, spec, pid_x, pid_y, tok0),
        Pattern::CsrAccum { .. } => emit_csr(w, spec, pid_x, pid_y, tok0),
        Pattern::BlockSparseAttn { .. } => emit_sparse(w, spec, pid_x, pid_y, tok0),
        Pattern::SparseAttnPull { .. } => emit_pull(w, spec, pid_x, pid_y, pid_z, tok0),
        Pattern::SmallSpd { .. } => emit_spd(w, spec, pid_x, tok0),
        Pattern::TopK { .. } => emit_topk(w, spec, pid_x, tok0),
        // SEGMENT-TODO: real emitter lands in the SegmentReduce slice.
        Pattern::SegmentReduce { .. } => emit_segment(w, spec, pid_x, tok0),
        Pattern::Scan { .. } => emit_scan(w, spec, pid_x, tok0),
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
    write_varint(&mut w, specs.len() as u64);
    for &spec in specs {
        let name_idx = state.strings.intern(spec.name);
        let mut inputs = Vec::with_capacity(spec.bufs.len() + spec.dims.len() + spec.scalars.len());
        for b in &spec.bufs {
            inputs.push(WireType::PtrTile(dtype_tag(b.dtype), Vec::new()));
        }
        for _ in &spec.dims {
            inputs.push(WireType::Tile(TypeTag::I32, Vec::new()));
        }
        for p in &spec.scalars {
            inputs.push(WireType::Tile(dtype_tag(p.dtype), Vec::new()));
        }
        let arg_count = inputs.len() as u64;
        let sig_idx = state.types.intern(&WireType::Func {
            inputs,
            results: Vec::new(),
        });

        write_varint(&mut w, name_idx);
        write_varint(&mut w, sig_idx);
        w.push(FLAG_KERNEL | FLAG_HINTS);
        let di_idx = state.begin_fn();
        write_varint(&mut w, di_idx);
        write_hints(&mut w, state, spec, sm);

        let mut bw = BodyWriter::new(state, arg_count, sm, dim_div);
        emit_body(&mut bw, spec);
        let body = bw.buf;
        write_varint(&mut w, body.len() as u64);
        w.extend_from_slice(&body);
    }
    align_pos(&mut w, 8);
    write_section(out, Section::Func, &w, 8);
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
    let prod_idx = state.strings.intern(PRODUCER);
    let arch_key = format!("sm_{sm}");
    state.strings.intern(&arch_key);
    state.strings.intern("occupancy");
    state.strings.intern("num_cta_in_cga");
    state.strings.intern("max_divisibility");
    state.types.intern(&WireType::Scalar(TypeTag::I32));

    let mut out = Vec::new();
    write_header(&mut out, ver);
    write_funcs(&mut out, &mut state, specs, sm, dim_div);
    write_consts(&mut out, &state.consts);
    write_debug(&mut out, &state.debug);
    write_types(&mut out, &state.types, ver);
    write_strings(&mut out, &state.strings);
    if ver >= TileIrVersion::V13_3 {
        let mut prod = Vec::new();
        write_varint(&mut prod, prod_idx);
        write_section(&mut out, Section::Producer, &prod, 1);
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

/// Parse and structurally verify a binary `.tileir` bytecode stream header and
/// every section framing/alignment record through `EndOfBytecode`.
pub fn decode_header(bytes: &[u8]) -> Result<TileHeader, String> {
    if bytes.len() < 12 {
        return Err(String::from("truncated tileir header"));
    }
    if bytes[..8] != TILEIR_MAGIC {
        return Err(String::from("invalid tileir magic"));
    }
    let major = bytes[8];
    let minor = bytes[9];
    let tag = u16::from_le_bytes([bytes[10], bytes[11]]);

    let mut pos = 12usize;
    let mut sections: u32 = 0;
    loop {
        let hdr = read_byte(bytes, &mut pos)?;
        let id = hdr & 0x7F;
        let has_align = (hdr & 0x80) != 0;
        let sec =
            Section::from_code(id).ok_or_else(|| format!("unknown tileir section id {id}"))?;
        if sec == Section::EndOfBytecode {
            if has_align {
                return Err(String::from("tileir end marker cannot carry alignment"));
            }
            if pos != bytes.len() {
                return Err(String::from("trailing bytes after tileir end marker"));
            }
            return Ok(TileHeader {
                major,
                minor,
                tag,
                sections,
            });
        }
        let len_u64 = read_varint(bytes, &mut pos)?;
        let len =
            usize::try_from(len_u64).map_err(|_| String::from("tileir section length overflow"))?;
        if has_align {
            let align_u64 = read_varint(bytes, &mut pos)?;
            if !align_u64.is_power_of_two() {
                return Err(format!("invalid tileir section alignment {align_u64}"));
            }
            let align = usize::try_from(align_u64)
                .map_err(|_| String::from("tileir alignment overflow"))?;
            if align >= 2 {
                let pad = (align - (pos % align)) % align;
                for _ in 0..pad {
                    let b = read_byte(bytes, &mut pos)?;
                    if b != ALIGN_BYTE {
                        return Err(format!(
                            "tileir bad alignment pad 0x{b:02X} (expected 0x{ALIGN_BYTE:02X})"
                        ));
                    }
                }
            }
        }
        let end = pos
            .checked_add(len)
            .ok_or_else(|| String::from("tileir section bounds overflow"))?;
        if end > bytes.len() {
            return Err(String::from("truncated tileir section payload"));
        }
        pos = end;
        sections = sections
            .checked_add(1)
            .ok_or_else(|| String::from("tileir section count overflow"))?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bin_varint() {
        let mut buf = Vec::new();
        for v in [0u64, 1, 127, 128, 300, 16384, u32::MAX as u64, u64::MAX] {
            buf.clear();
            write_varint(&mut buf, v);
            let mut pos = 0;
            assert_eq!(read_varint(&buf, &mut pos).unwrap(), v);
            assert_eq!(pos, buf.len());
        }

        buf.clear();
        write_svarint(&mut buf, -1);
        assert_eq!(buf, [0x01]);
        buf.clear();
        write_svarint(&mut buf, 1);
        assert_eq!(buf, [0x02]);

        buf.clear();
        buf.push(0x01);
        align_pos(&mut buf, 4);
        assert_eq!(buf, [0x01, ALIGN_BYTE, ALIGN_BYTE, ALIGN_BYTE]);
    }

    #[test]
    fn part_pad() {
        for ver in [
            TileIrVersion::V13_2,
            TileIrVersion::V13_3,
            TileIrVersion::V13_4,
        ] {
            let mut pool = TypePool::new();
            let pv_z = WireType::PartView {
                tile: vec![16, 64],
                elem: TypeTag::F32,
                shape: vec![DYNAMIC_DIM, DYNAMIC_DIM],
                strides: vec![DYNAMIC_DIM, 1],
                map: vec![0, 1],
                pad: Some(PAD_ZERO),
            };
            let pv_n = WireType::PartView {
                tile: vec![16, 64],
                elem: TypeTag::F32,
                shape: vec![DYNAMIC_DIM, DYNAMIC_DIM],
                strides: vec![DYNAMIC_DIM, 1],
                map: vec![0, 1],
                pad: None,
            };
            pool.intern(&pv_z);
            pool.intern(&pv_n);
            let mut bz = Vec::new();
            let mut bn = Vec::new();
            encode_type(&pv_z, &pool, &mut bz, ver);
            encode_type(&pv_n, &pool, &mut bn, ver);
            assert_eq!(bz[0], TypeTag::PartitionView.code() as u8);
            assert_eq!(bn[0], TypeTag::PartitionView.code() as u8);
            if ver >= TileIrVersion::V13_3 {
                assert_eq!(bz[1], 1);
                assert_eq!(bn[1], 0);
                assert_eq!(bz.last().copied(), Some(PAD_ZERO));
                assert_eq!(bz.len(), bn.len() + 1);
            } else {
                assert_eq!(bz[bz.len() - 2..], [1, PAD_ZERO]);
                assert_eq!(bn.last().copied(), Some(0));
                assert_eq!(bz.len(), bn.len() + 1);
            }
        }
    }

    #[test]
    fn for_debug() {
        let mut state = ModuleState::new(TileIrVersion::V13_3);
        let _ = state.begin_fn();
        let mut bw = BodyWriter::new(&mut state, 1, 100, 1);
        let lb = bw.const_i32(0);
        let ub = bw.const_i32(4);
        let step = bw.const_i32(1);
        let init = bw.splat_f32(0.0, &[16]);
        let ty = WireType::Tile(TypeTag::F32, vec![16]);
        let before_val = bw.next_val;
        let out = bw.emit_for(lb, ub, step, &[(init, ty.clone())], |w, _iv, iter| {
            let red = w.emit_reduce(iter[0], 0, &[], ReduceOp::Sum, DType::F32);
            let b = w.bcast_scalar(red, TypeTag::F32, &[16]);
            let next = w.emit_binf(Opcode::AddF, iter[0], b, &ty);
            vec![next]
        });
        assert_eq!(out, vec![before_val]);
        assert_eq!(bw.next_val, before_val + 1);
        // Debug entries: 1 fn + 3 const_i32 + (const_f32 + reshape + bcast) +
        // 1 For + (1 Reduce + 2 combiner ops) + (reshape + bcast) + AddF +
        // Continue = 15.
        assert_eq!(state.debug[0].len(), 15);
    }

    #[test]
    fn segment_bin() {
        let spec = super::super::super::ops::segment_reduce(ReduceOp::Sum);
        let bc = emit_bytecode(&spec, 100, TileIrVersion::V13_2).unwrap();
        assert_eq!(&bc[..8], &TILEIR_MAGIC);
        assert_eq!(bc.last().copied(), Some(0x00));
        let hdr = decode_header(&bc).unwrap();
        assert_eq!((hdr.major, hdr.minor, hdr.tag), (13, 2, 0));
        assert!(hdr.sections >= 4);
        assert!(bc.len() > 256);
    }

    #[test]
    fn scan_bin() {
        let spec = super::super::super::ops::scan_lin();
        let bc = emit_bytecode(&spec, 100, TileIrVersion::V13_2).unwrap();
        assert_eq!(&bc[..8], &TILEIR_MAGIC);
        assert_eq!(bc.last().copied(), Some(0x00));
        let hdr = decode_header(&bc).unwrap();
        assert_eq!((hdr.major, hdr.minor, hdr.tag), (13, 2, 0));
        assert!(hdr.sections >= 4);
        assert!(bc.len() > 256);
    }
}
