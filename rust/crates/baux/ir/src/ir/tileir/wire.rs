//! Tile IR binary wire constants, opcode/type/section tags, and LEB128 framing.

use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{DType, ReduceOp};

/// 8-byte Tile IR bytecode file magic (`cutile-ir/src/bytecode/enums.rs`).
pub const TILEIR_MAGIC: [u8; 8] = [0x7F, b'T', b'i', b'l', b'e', b'I', b'R', 0x00];

/// Alignment padding sentinel (`cutile-ir/src/bytecode/enums.rs`).
pub(super) const ALIGN_BYTE: u8 = 0xCB;

/// MLIR `ShapedType::kDynamic` marker (`cutile-ir/src/ir/types.rs`).
pub(super) const DYNAMIC_DIM: i64 = i64::MIN;

/// Shared dynamic shape/stride templates for 1D/2D/3D views.
pub(super) const D1: [i64; 1] = [DYNAMIC_DIM];
pub(super) const S1: [i64; 1] = [1];
pub(super) const D2: [i64; 2] = [DYNAMIC_DIM, DYNAMIC_DIM];
pub(super) const S2: [i64; 2] = [DYNAMIC_DIM, 1];
pub(super) const D3: [i64; 3] = [DYNAMIC_DIM, DYNAMIC_DIM, DYNAMIC_DIM];
pub(super) const S3: [i64; 3] = [DYNAMIC_DIM, DYNAMIC_DIM, 1];

/// Producer identifier embedded in `Section::Producer` (`V13_3+`).
pub(super) const PRODUCER: &str = "baux-tileir";

/// Debug table unknown-location tag (`DebugTag::Unknown = 0`).
pub(super) const DEBUG_UNKNOWN: u8 = 0x00;

/// Kernel entry flag (`FunctionFlag::KindKernel = 0x02`).
pub(super) const FLAG_KERNEL: u8 = 0x02;

/// Optimization hints flag (`FunctionFlag::HasOptimizationHints = 0x04`).
pub(super) const FLAG_HINTS: u8 = 0x04;

/// PartitionView zero-padding tag (`PaddingValue::Zero = 0`).
pub(super) const PAD_ZERO: u8 = 0;

/// Default 2D tile rows for `Pattern::Map`.
pub(super) const MAP_TM: u32 = 16;

/// Default 2D tile cols for `Pattern::Map`.
pub(super) const MAP_TN: u32 = 64;

/// Head-dimension tile width for `Pattern::FlashAttn`.
pub(super) const ATTN_DTILE: u32 = 64;

/// Comparison predicates (`cutile-ir/src/ir/attr.rs`).
pub(super) const PRED_EQ: u64 = 0;
pub(super) const PRED_LT: u64 = 2;
pub(super) const PRED_LE: u64 = 3;
pub(super) const PRED_GT: u64 = 4;
pub(super) const PRED_GE: u64 = 5;

/// Integer division rounding modes (`cutile-ir/src/ir/attr.rs`).
pub(super) const ROUND_ZERO: u64 = 1;
pub(super) const ROUND_POSINF: u64 = 3;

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
pub(super) enum Section {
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
    pub(super) const fn code(self) -> u8 {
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

    pub(super) const fn from_code(byte: u8) -> Option<Self> {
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
pub(super) enum TypeTag {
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

const TYPE_CODES: [u64; 15] = [0, 3, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19];

impl TypeTag {
    pub(super) const fn code(self) -> u64 {
        TYPE_CODES[self as usize]
    }
}

/// Frozen Tile IR attribute tags (`cutile-ir/src/bytecode/enums.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AttrTag {
    Integer,
    Float,
    Bool,
    DivBy,
    Dictionary,
    OptHints,
}

impl AttrTag {
    pub(super) const fn code(self) -> u64 {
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
pub(super) enum Opcode {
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

const OP_CODES: [u64; 50] = [
    0x00, 0x02, 0x03, 0x04, 0x06, 0x0B, 0x0E, 0x0F, 0x10, 0x11, 0x14, 0x15, 0x17, 0x18, 0x28, 0x29,
    0x2A, 0x2B, 0x30, 0x3A, 0x3B, 0x3D, 0x3E, 0x3F, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4C, 0x4E, 0x4F, 0x51, 0x53, 0x58, 0x5A, 0x5B, 0x5C, 0x5D, 0x5F, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x6A, 0x6D,
];

impl Opcode {
    pub(super) const fn code(self) -> u64 {
        OP_CODES[self as usize]
    }
}

pub(super) const fn dtype_tag(dt: DType) -> TypeTag {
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

pub(super) const fn is_float(dt: DType) -> bool {
    matches!(
        dt,
        DType::F32 | DType::F16 | DType::Bf16 | DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1
    )
}

pub(super) const fn ceil_div(a: u32, b: u32) -> u32 {
    if a == 0 || b == 0 { 0 } else { a.div_ceil(b) }
}

pub(super) fn mma_pair(a: DType, b: DType) -> TypeTag {
    if a == b && matches!(a, DType::F16 | DType::Bf16) {
        dtype_tag(a)
    } else {
        TypeTag::TF32
    }
}

pub(super) const fn red_id(op: ReduceOp) -> f32 {
    match op {
        ReduceOp::Sum => 0.0,
        ReduceOp::Max => f32::NEG_INFINITY,
        ReduceOp::Min => f32::INFINITY,
    }
}

pub(super) fn write_varint(buf: &mut Vec<u8>, mut val: u64) {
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

pub(super) fn read_byte(data: &[u8], pos: &mut usize) -> Result<u8, String> {
    let b = *data
        .get(*pos)
        .ok_or_else(|| String::from("unexpected end of tileir bytecode"))?;
    *pos += 1;
    Ok(b)
}

pub(super) fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, String> {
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

pub(super) fn write_svarint(buf: &mut Vec<u8>, val: i64) {
    let v = val as u64;
    let enc = (v << 1) ^ ((val >> 63) as u64);
    write_varint(buf, enc);
}

pub(super) fn put_u32(buf: &mut Vec<u8>, val: u32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

pub(super) fn put_i32(buf: &mut Vec<u8>, val: i32) {
    buf.extend_from_slice(&val.to_le_bytes());
}

pub(super) fn put_i64(buf: &mut Vec<u8>, val: i64) {
    buf.extend_from_slice(&val.to_le_bytes());
}

pub(super) fn put_u64(buf: &mut Vec<u8>, val: u64) {
    buf.extend_from_slice(&val.to_le_bytes());
}

pub(super) fn patch_u32(buf: &mut [u8], pos: usize, val: u32) {
    buf[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
}

pub(super) fn patch_u64(buf: &mut [u8], pos: usize, val: u64) {
    buf[pos..pos + 8].copy_from_slice(&val.to_le_bytes());
}

pub(super) fn align_pos(buf: &mut Vec<u8>, align: usize) {
    if align < 2 {
        return;
    }
    let pad = (align - (buf.len() % align)) % align;
    for _ in 0..pad {
        buf.push(ALIGN_BYTE);
    }
}

pub(super) fn write_section(out: &mut Vec<u8>, sec: Section, payload: &[u8], align: u64) {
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
