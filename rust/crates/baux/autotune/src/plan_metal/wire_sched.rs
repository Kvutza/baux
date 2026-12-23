use ::uop::uop::{DType, OpHint, TileSchedule};

const fn hint_tag(h: OpHint) -> &'static str {
    match h {
        OpHint::None => "none",
        OpHint::SplitK => "splitk",
        OpHint::SplitKSum => "splitksum",
        OpHint::CastTrans => "casttrans",
        OpHint::CastVec => "castvec",
        OpHint::GqaSum => "gqasum",
        OpHint::MoeSum => "moesum",
        OpHint::Symmetric => "symmetric",
    }
}

fn parse_hint(raw: &str) -> Result<OpHint, String> {
    match raw {
        "none" => Ok(OpHint::None),
        "splitk" => Ok(OpHint::SplitK),
        "splitksum" => Ok(OpHint::SplitKSum),
        "casttrans" => Ok(OpHint::CastTrans),
        "castvec" => Ok(OpHint::CastVec),
        "gqasum" => Ok(OpHint::GqaSum),
        "moesum" => Ok(OpHint::MoeSum),
        "symmetric" => Ok(OpHint::Symmetric),
        other => Err(format!("unknown op hint '{other}'")),
    }
}

pub(super) const fn dtype_tag(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::Bf16 => "bf16",
        DType::Fp8E4M3 => "fp8e4m3",
        DType::Fp8E5M2 => "fp8e5m2",
        DType::Fp4E2M1 => "fp4e2m1",
        DType::U32 => "u32",
        DType::I32 => "i32",
    }
}

fn parse_dtype(raw: &str) -> Result<DType, String> {
    match raw {
        "f32" => Ok(DType::F32),
        "f16" => Ok(DType::F16),
        "bf16" => Ok(DType::Bf16),
        "fp8e4m3" => Ok(DType::Fp8E4M3),
        "fp8e5m2" => Ok(DType::Fp8E5M2),
        "fp4e2m1" => Ok(DType::Fp4E2M1),
        "u32" => Ok(DType::U32),
        "i32" => Ok(DType::I32),
        other => Err(format!("unknown stage dtype '{other}'")),
    }
}

fn parse_u32(val: &str, field: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|e| format!("invalid schedule field '{field}={val}': {e}"))
}

fn parse_bool(val: &str, field: &str) -> Result<bool, String> {
    match val {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!("invalid schedule bool '{field}={val}'")),
    }
}

/// Lossless canonical string encoding for every field of [`TileSchedule`]
/// stored inside [`ManifestEntry::winner`].
pub fn encode_sched(s: TileSchedule) -> String {
    format!(
        "bm={};bn={};bk={};sg={};sk={};th={};un={};vw={};to={};rf={};dt={};pd={};sw={};ll={};gf={};st={};em={};en={};cl={};mm={};wm={};dg={};sb={};cr={};bbm={};bbn={};hi={}",
        s.bm,
        s.bn,
        s.bk,
        s.sg,
        s.split_k,
        s.threads,
        s.unroll,
        s.vec_width,
        u8::from(s.use_tensorops),
        u8::from(s.relax_fp),
        dtype_tag(s.stage_dtype),
        s.smem_pad,
        s.swizzle_log,
        s.load_latency,
        s.group_fuse,
        s.stages,
        s.epi_m,
        s.epi_n,
        s.collective,
        u8::from(s.minor_m),
        u8::from(s.wg_m),
        u8::from(s.dynamic_grid),
        u8::from(s.sched_barrier),
        s.compute_regs,
        s.bwd_bm,
        s.bwd_bn,
        hint_tag(s.hint),
    )
}

fn apply_tile(s: &mut TileSchedule, k: &str, v: &str) -> Result<bool, String> {
    match k {
        "bm" => s.bm = parse_u32(v, k)?,
        "bn" => s.bn = parse_u32(v, k)?,
        "bk" => s.bk = parse_u32(v, k)?,
        "sg" => s.sg = parse_u32(v, k)?,
        "sk" => s.split_k = parse_u32(v, k)?,
        "th" => s.threads = parse_u32(v, k)?,
        "un" => s.unroll = parse_u32(v, k)?,
        "vw" => s.vec_width = parse_u32(v, k)?,
        "to" => s.use_tensorops = parse_bool(v, k)?,
        "rf" => s.relax_fp = parse_bool(v, k)?,
        "dt" => s.stage_dtype = parse_dtype(v)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_stage(s: &mut TileSchedule, k: &str, v: &str) -> Result<bool, String> {
    match k {
        "pd" => s.smem_pad = parse_u32(v, k)?,
        "sw" => s.swizzle_log = parse_u32(v, k)?,
        "ll" => s.load_latency = parse_u32(v, k)?,
        "gf" => s.group_fuse = parse_u32(v, k)?,
        "st" => s.stages = parse_u32(v, k)?,
        "em" => s.epi_m = parse_u32(v, k)?,
        "en" => s.epi_n = parse_u32(v, k)?,
        "cl" => s.collective = parse_u32(v, k)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn apply_flags(s: &mut TileSchedule, k: &str, v: &str) -> Result<bool, String> {
    match k {
        "mm" => s.minor_m = parse_bool(v, k)?,
        "wm" => s.wg_m = parse_bool(v, k)?,
        "dg" => s.dynamic_grid = parse_bool(v, k)?,
        "sb" => s.sched_barrier = parse_bool(v, k)?,
        "cr" => s.compute_regs = parse_u32(v, k)?,
        "bbm" => s.bwd_bm = parse_u32(v, k)?,
        "bbn" => s.bwd_bn = parse_u32(v, k)?,
        "hi" => s.hint = parse_hint(v)?,
        _ => return Ok(false),
    }
    Ok(true)
}

/// Parse a [`TileSchedule`] previously written by [`encode_sched`] (accepting
/// legacy 15/26-field and full 27-field records including `OpHint`).
pub fn parse_sched(raw: &str) -> Result<TileSchedule, String> {
    let mut s = TileSchedule::default();
    let mut seen = 0u32;
    for part in raw.split(';') {
        let Some((k, v)) = part.split_once('=') else {
            return Err(format!("malformed schedule entry '{part}'"));
        };
        if !apply_tile(&mut s, k, v)? && !apply_stage(&mut s, k, v)? && !apply_flags(&mut s, k, v)?
        {
            return Err(format!("unknown schedule key '{k}'"));
        }
        seen += 1;
    }
    if seen != 15 && seen != 26 && seen != 27 {
        return Err(format!(
            "incomplete schedule record ({seen} not in {{15, 26, 27}} fields)"
        ));
    }
    Ok(s)
}
