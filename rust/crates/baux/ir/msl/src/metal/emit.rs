//! Core Metal 4 MSL emission primitives, header selection, and kernel
//! predicates.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::super::uop::{Access, DType, KernelSpec, Pattern, ReduceOp, Shape};

pub(super) const HEAD: &str = crate::shaders::PRELUDE;
pub(super) const HEAD_SIMD: &str = crate::shaders::PRELUDE_SIMD;
pub(super) const HEAD_TOPS: &str = crate::shaders::PRELUDE_TOPS;
pub(super) const SNAKE: &str = crate::shaders::SNAKE;
pub(crate) const NEG: &str = "-3.4028235e38f";
pub(super) const POS: &str = "3.4028235e38f";

/// Threadgroup grid for one dispatch (`threads` per group).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    pub groups: [u32; 3],
    pub threads: u32,
}

pub(crate) const fn metal_ty(dt: DType) -> &'static str {
    match dt {
        DType::F32 => "float",
        DType::F16 => "half",
        DType::Bf16 => "bfloat",
        DType::Fp8E4M3 | DType::Fp8E5M2 | DType::Fp4E2M1 => "uchar",
        DType::U32 => "uint",
        DType::I32 => "int",
    }
}

pub(super) fn uses_simd(spec: &KernelSpec) -> bool {
    matches!(spec.pattern, Pattern::SmallSpd { .. })
}

pub(crate) fn vec_w(v: u32) -> u32 {
    if v >= 4 {
        4
    } else if v >= 2 {
        2
    } else {
        1
    }
}

pub(crate) fn flash_bm(spec: &KernelSpec) -> u32 {
    if matches!(spec.pattern, Pattern::FlashAttn { .. }) && spec.schedule.bm >= 64 {
        64
    } else {
        32
    }
}

pub(crate) fn flash_bn(spec: &KernelSpec) -> u32 {
    if matches!(spec.pattern, Pattern::FlashAttn { .. }) && spec.schedule.bn >= 64 {
        64
    } else {
        32
    }
}

pub(crate) fn flash_tops(spec: &KernelSpec) -> bool {
    // `32x32` cooperative matmul2d holds 1024 accumulator floats across `NSG`
    // simdgroups; fewer than 4 simdgroups (`threads < 128`) exceeds Apple
    // Silicon's 96-GPR budget (>=16 floats/lane) and spills to stack.
    if spec.schedule.threads < 128 {
        return false;
    }
    let ok = |dt: DType| matches!(dt, DType::F16 | DType::Bf16 | DType::F32);
    match &spec.pattern {
        Pattern::FlashAttn {
            q_buf,
            k_buf,
            v_buf,
            ..
        } => {
            let dt = spec.bufs[*q_buf].dtype;
            ok(dt) && spec.bufs[*k_buf].dtype == dt && spec.bufs[*v_buf].dtype == dt
        }
        Pattern::BlockSparseAttn {
            q_buf,
            k_buf,
            v_buf,
            ..
        } => {
            if !spec.schedule.use_tensorops {
                return false;
            }
            let dt = spec.bufs[*q_buf].dtype;
            ok(dt) && spec.bufs[*k_buf].dtype == dt && spec.bufs[*v_buf].dtype == dt
        }
        Pattern::SparseAttnPull {
            q_buf,
            k_buf,
            v_buf,
            do_buf,
            sel_buf,
            cnt_buf,
            ..
        } => {
            let ok_shape = (*sel_buf == *cnt_buf && spec.bufs.len() >= 10)
                || (spec.schedule.use_tensorops
                    && *sel_buf != *cnt_buf
                    && (spec.bufs.len() == 11 || spec.bufs.len() == 13));
            if !ok_shape {
                return false;
            }
            let dt = spec.bufs[*q_buf].dtype;
            ok(dt)
                && spec.bufs[*k_buf].dtype == dt
                && spec.bufs[*v_buf].dtype == dt
                && spec.bufs[*do_buf].dtype == dt
        }
        _ => false,
    }
}

pub(super) fn uses_tops(spec: &KernelSpec) -> bool {
    if flash_tops(spec) {
        return true;
    }
    if !spec.schedule.use_tensorops {
        return false;
    }
    let Pattern::Gemm {
        accum,
        a_buf,
        b_buf,
        c_buf,
        alpha_param,
        epilogue,
        ..
    } = &spec.pattern
    else {
        return false;
    };
    if *accum && (alpha_param.is_some() || epilogue.is_some()) {
        return false;
    }
    if epilogue.as_ref().is_some_and(|e| e.needs_coords())
        && tiles(spec.schedule.bm) * tiles(spec.schedule.bn) > 4096
    {
        return false;
    }
    let ok = |i: usize| matches!(spec.bufs[i].dtype, DType::F16 | DType::Bf16 | DType::F32);
    let a_dt = spec.bufs[*a_buf].dtype;
    let b_dt = spec.bufs[*b_buf].dtype;
    let c_dt = spec.bufs[*c_buf].dtype;
    if (a_dt == DType::F32 || b_dt == DType::F32) && c_dt != DType::F32 {
        return false;
    }
    ok(*a_buf) && ok(*b_buf) && ok(*c_buf)
}

pub(super) fn use_trans(spec: &KernelSpec) -> bool {
    spec.schedule.hint == super::super::uop::OpHint::CastTrans && spec.bufs.len() == 2
}

pub(super) fn use_vec(spec: &KernelSpec) -> bool {
    spec.schedule.hint == super::super::uop::OpHint::CastVec
        && spec.bufs.len() == 2
        && vec_w(spec.schedule.vec_width) == 4
}

pub(super) fn use_splitk(spec: &KernelSpec) -> bool {
    spec.schedule.hint == super::super::uop::OpHint::SplitK && spec.bufs.len() == 3
}

pub(super) fn use_sksum(spec: &KernelSpec) -> bool {
    spec.schedule.hint == super::super::uop::OpHint::SplitKSum && spec.bufs.len() == 2
}

pub(super) fn use_gqasum(spec: &KernelSpec) -> bool {
    spec.schedule.hint == super::super::uop::OpHint::GqaSum && spec.bufs.len() == 4
}

pub(super) fn use_moesum(spec: &KernelSpec) -> bool {
    spec.schedule.hint == super::super::uop::OpHint::MoeSum
        && spec.bufs.len() == 2
        && matches!(spec.pattern, Pattern::AxisReduce { .. })
}

pub(crate) fn fill(tpl: &str, kv: &[(&str, &str)]) -> String {
    let mut s = tpl.to_string();
    for (k, v) in kv {
        s = s.replace(k, v);
    }
    s
}

pub(crate) fn tiles(n: u32) -> u32 {
    n.max(1).div_ceil(8) * 8
}

pub(crate) fn buf(spec: &KernelSpec, i: usize) -> String {
    format!("b_{}", spec.bufs[i].name)
}

pub(super) fn load(spec: &KernelSpec, i: usize, at: &str) -> String {
    format!("float({}[{at}])", buf(spec, i))
}

pub(crate) fn store(spec: &KernelSpec, i: usize, at: &str, val: &str) -> String {
    format!(
        "{}[{at}] = {}({val});",
        buf(spec, i),
        metal_ty(spec.bufs[i].dtype)
    )
}

pub(crate) fn red_op(op: ReduceOp) -> (&'static str, &'static str) {
    match op {
        ReduceOp::Sum => ("0.0f", "{a} + {b}"),
        ReduceOp::Max => (NEG, "max({a}, {b})"),
        ReduceOp::Min => (POS, "min({a}, {b})"),
    }
}

pub(super) fn arg_struct(spec: &KernelSpec) -> String {
    let mut fields: Vec<String> = spec.dims.iter().map(|d| format!("    uint {d};")).collect();
    fields.extend(
        spec.scalars
            .iter()
            .map(|p| format!("    {} {};", metal_ty(p.dtype), p.name)),
    );
    if fields.is_empty() {
        fields.push(String::from("    uint pad;"));
    }
    format!("struct {}Arg {{\n{}\n}};\n\n", spec.name, fields.join("\n"))
}

pub(crate) fn signature_ex(spec: &KernelSpec, extra: &[&str], non_const: &[usize]) -> String {
    let mut params: Vec<String> = spec
        .bufs
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let cv = if b.access == Access::Read && !non_const.contains(&i) {
                "const "
            } else {
                ""
            };
            format!(
                "    device {cv}{}* b_{} [[buffer({i})]]",
                metal_ty(b.dtype),
                b.name
            )
        })
        .collect();
    params.push(format!(
        "    constant {}Arg& arg [[buffer({})]]",
        spec.name,
        spec.bufs.len()
    ));
    params.extend(extra.iter().map(|e| format!("    {e}")));
    format!("kernel void {}(\n{}\n) {{\n", spec.name, params.join(",\n"))
}

pub(crate) fn signature(spec: &KernelSpec, extra: &[&str]) -> String {
    signature_ex(spec, extra, &[])
}

pub(crate) fn stride(spec: &KernelSpec, i: usize, elems: &str) -> String {
    match spec.bufs[i].shape {
        Shape::BatchedMat(..) => elems.to_string(),
        _ => "0u".to_string(),
    }
}
