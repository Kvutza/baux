//! Specialized Metal 4 kernels: small SPD whitener, casts, reductions, Sink4,
//! and mHC4.

use alloc::format;
use alloc::string::String;

use super::super::uop::{KernelSpec, MhcOp, Pattern};
use super::emit::{buf, fill, signature};

const CAST_TRANS: &str = include_str!("../cast_trans.metal");
const CAST_VEC: &str = include_str!("../cast_vec.metal");
const SPLITK_SUM: &str = include_str!("../splitk_sum.metal");

/// Single-threadgroup (`128` threads, `16 KB` SRAM, `simdgroup_float8x8`)
/// `[Li24]` left-Lie SPD whitener + inverse for `dim <= 32` (`0 B` spills, `0`
/// FP atomics, early exit on `rms <= tol`).
pub(super) fn small_spd(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::SmallSpd {
        batch,
        dim,
        steps,
        g_buf,
        q_buf,
        inv_buf,
        ridge_param,
        tol_param,
    } = p
    else {
        return String::new();
    };
    let mut s = signature(
        spec,
        &[
            "uint tid [[thread_index_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
            "uint b [[threadgroup_position_in_grid]]",
        ],
    );
    s.push_str(&fill(
        include_str!("../spd.metal"),
        &[
            ("@B@", &batch.expr_in(&spec.dims)),
            ("@D@", &dim.expr_in(&spec.dims)),
            ("@STEPS@", &steps.expr_in(&spec.dims)),
            ("@G@", &buf(spec, *g_buf)),
            ("@Q@", &buf(spec, *q_buf)),
            ("@INV@", &buf(spec, *inv_buf)),
            (
                "@RIDGE@",
                &format!("arg.{}", spec.scalars[*ridge_param].name),
            ),
            ("@TOL@", &format!("arg.{}", spec.scalars[*tol_param].name)),
        ],
    ));
    s
}

pub(super) fn cast_trans(spec: &KernelSpec) -> String {
    let mut s = signature(
        spec,
        &[
            "uint3 tg [[threadgroup_position_in_grid]]",
            "uint tid [[thread_index_in_threadgroup]]",
        ],
    );
    s.push_str(&fill(
        CAST_TRANS,
        &[
            ("@OUTTY@", spec.bufs[1].dtype.metal()),
            ("@SRC@", &buf(spec, 0)),
            ("@DST@", &buf(spec, 1)),
        ],
    ));
    s
}

pub(super) fn cast_vec(spec: &KernelSpec) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    s.push_str(&fill(
        CAST_VEC,
        &[
            ("@OUTTY@", spec.bufs[1].dtype.metal()),
            ("@SRC@", &buf(spec, 0)),
            ("@DST@", &buf(spec, 1)),
        ],
    ));
    s
}

pub(super) fn splitk_sum(spec: &KernelSpec) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    s.push_str(&fill(
        SPLITK_SUM,
        &[("@PART@", &buf(spec, 0)), ("@OUT@", &buf(spec, 1))],
    ));
    s
}

pub(super) fn gqa_sum(spec: &KernelSpec) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    s.push_str(&fill(
        include_str!("../gqa_sum.metal"),
        &[
            ("@DK_IN@", &buf(spec, 0)),
            ("@DV_IN@", &buf(spec, 1)),
            ("@DK_OUT@", &buf(spec, 2)),
            ("@DV_OUT@", &buf(spec, 3)),
            ("@DK_TY@", spec.bufs[2].dtype.metal()),
            ("@DV_TY@", spec.bufs[3].dtype.metal()),
        ],
    ));
    s
}

pub(super) fn moe_sum(spec: &KernelSpec) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    s.push_str(&format!(
        "    ulong inner = max(1ul, ulong(arg.inner));\n\
         \x20   ulong red_n = ulong(arg.reduce);\n\
         \x20   ulong total = ulong(arg.outer) * inner;\n\
         \x20   ulong oi = ulong(gid);\n\
         \x20   if (oi >= total) return;\n\
         \x20   ulong o = oi / inner;\n\
         \x20   ulong j = oi - o * inner;\n\
         \x20   float acc = 0.0f;\n\
         \x20   for (ulong r = 0ul; r < red_n; ++r) {{\n\
         \x20       acc += float({}[(o * red_n + r) * inner + j]);\n\
         \x20   }}\n\
         \x20   {}[oi] = {}(acc);\n\
         }}\n",
        buf(spec, 0),
        buf(spec, 1),
        spec.bufs[1].dtype.metal(),
    ));
    s
}

fn sink4_fwd(spec: &KernelSpec, nt: &str, steps: u32) -> String {
    let (m0, ctrl, hres, hr, hc) = (
        buf(spec, 0),
        buf(spec, 1),
        buf(spec, 2),
        buf(spec, 3),
        buf(spec, 4),
    );
    format!(
        "    uint nt = {nt};\n\
         \x20   if (row >= nt) return;\n\
         \x20   float lam = clamp(float({ctrl}[3]), 0.0f, 1.0f);\n\
         \x20   float m[16];\n\
         \x20   ulong base = ulong(row) * 16ul;\n\
         \x20   for (uint i = 0; i < 16; ++i) m[i] = float({m0}[base + i]);\n\
         \x20   for (uint k = 0; k < {steps}u; ++k) {{\n\
         \x20       float r_mat[16];\n\
         \x20       for (uint r = 0; r < 4; ++r) {{\n\
         \x20           uint b = r * 4;\n\
         \x20           float rs = max(m[b] + m[b+1] + m[b+2] + m[b+3], 1.0e-20f);\n\
         \x20           float inv = 1.0f / rs;\n\
         \x20           for (uint c = 0; c < 4; ++c) r_mat[b+c] = m[b+c] * inv;\n\
         \x20       }}\n\
         \x20       ulong off = (ulong(k) * ulong(nt) + ulong(row)) * 16ul;\n\
         \x20       for (uint i = 0; i < 16; ++i) {hr}[off + i] = r_mat[i];\n\
         \x20       for (uint c = 0; c < 4; ++c) {{\n\
         \x20           float cs = max(r_mat[c] + r_mat[4+c] + r_mat[8+c] + r_mat[12+c], 1.0e-20f);\n\
         \x20           float inv = 1.0f / cs;\n\
         \x20           for (uint r = 0; r < 4; ++r) m[r*4+c] = r_mat[r*4+c] * inv;\n\
         \x20       }}\n\
         \x20       for (uint i = 0; i < 16; ++i) {hc}[off + i] = m[i];\n\
         \x20   }}\n\
         \x20   float one_m = 1.0f - lam;\n\
         \x20   for (uint i = 0; i < 16; ++i) {{\n\
         \x20       float eye = ((i / 4) == (i % 4)) ? 1.0f : 0.0f;\n\
         \x20       {hres}[base + i] = fma(lam, m[i], one_m * eye);\n\
         \x20   }}\n\
         }}\n"
    )
}

fn sink4_bwd(spec: &KernelSpec, nt: &str, steps: u32) -> String {
    let (dhres, m0, ctrl, hr, hc, drmat, dlam) = (
        buf(spec, 0),
        buf(spec, 1),
        buf(spec, 2),
        buf(spec, 3),
        buf(spec, 4),
        buf(spec, 5),
        buf(spec, 6),
    );
    format!(
        "    uint nt = {nt};\n\
         \x20   if (row >= nt) return;\n\
         \x20   float raw_lam = float({ctrl}[3]);\n\
         \x20   float in_r = (raw_lam > 0.0f && raw_lam < 1.0f) ? 1.0f : 0.0f;\n\
         \x20   float lam = clamp(raw_lam, 0.0f, 1.0f);\n\
         \x20   ulong base = ulong(row) * 16ul;\n\
         \x20   ulong fin_off = (ulong({steps}u - 1u) * ulong(nt) + ulong(row)) * 16ul;\n\
         \x20   float dl = 0.0f;\n\
         \x20   float dm[16];\n\
         \x20   for (uint i = 0; i < 16; ++i) {{\n\
         \x20       float eye = ((i / 4) == (i % 4)) ? 1.0f : 0.0f;\n\
         \x20       float dh = float({dhres}[base + i]);\n\
         \x20       dl = fma(dh, float({hc}[fin_off + i]) - eye, dl);\n\
         \x20       dm[i] = lam * dh;\n\
         \x20   }}\n\
         \x20   {dlam}[row] = in_r * dl;\n\
         \x20   for (int k = {steps} - 1; k >= 0; --k) {{\n\
         \x20       ulong off = (ulong(uint(k)) * ulong(nt) + ulong(row)) * 16ul;\n\
         \x20       float yr[16], yc[16], dm_r[16];\n\
         \x20       for (uint i = 0; i < 16; ++i) {{ yr[i] = float({hr}[off+i]); yc[i] = float({hc}[off+i]); }}\n\
         \x20       for (uint c = 0; c < 4; ++c) {{\n\
         \x20           float csum = max(yr[c] + yr[4+c] + yr[8+c] + yr[12+c], 1.0e-20f);\n\
         \x20           float cdot = yc[c]*dm[c] + yc[4+c]*dm[4+c] + yc[8+c]*dm[8+c] + yc[12+c]*dm[12+c];\n\
         \x20           float inv = 1.0f / csum;\n\
         \x20           for (uint r = 0; r < 4; ++r) dm_r[r*4+c] = (dm[r*4+c] - cdot) * inv;\n\
         \x20       }}\n\
         \x20       float xr[16];\n\
         \x20       if (k == 0) {{\n\
         \x20           for (uint i = 0; i < 16; ++i) xr[i] = float({m0}[base + i]);\n\
         \x20       }} else {{\n\
         \x20           ulong po = (ulong(uint(k - 1)) * ulong(nt) + ulong(row)) * 16ul;\n\
         \x20           for (uint i = 0; i < 16; ++i) xr[i] = float({hc}[po + i]);\n\
         \x20       }}\n\
         \x20       for (uint r = 0; r < 4; ++r) {{\n\
         \x20           uint b = r * 4;\n\
         \x20           float rsum = max(xr[b] + xr[b+1] + xr[b+2] + xr[b+3], 1.0e-20f);\n\
         \x20           float rdot = yr[b]*dm_r[b] + yr[b+1]*dm_r[b+1] + yr[b+2]*dm_r[b+2] + yr[b+3]*dm_r[b+3];\n\
         \x20           float inv = 1.0f / rsum;\n\
         \x20           for (uint c = 0; c < 4; ++c) dm[b+c] = (dm_r[b+c] - rdot) * inv;\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   for (uint i = 0; i < 16; ++i) {drmat}[base + i] = dm[i] * float({m0}[base + i]);\n\
         }}\n"
    )
}

pub(super) fn sink4(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::Sink4 {
        tokens,
        steps,
        backward,
    } = p
    else {
        return String::new();
    };
    let nt = tokens.expr_in(&spec.dims);
    let mut s = signature(spec, &["uint row [[thread_position_in_grid]]"]);
    if !*backward {
        s.push_str(&sink4_fwd(spec, &nt, *steps));
    } else {
        s.push_str(&sink4_bwd(spec, &nt, *steps));
    }
    s
}

fn mhc_fwd(spec: &KernelSpec, nt: &str, nd: &str) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    let (st, br, hr, hp, out) = (
        buf(spec, 0),
        buf(spec, 1),
        buf(spec, 2),
        buf(spec, 3),
        buf(spec, 4),
    );
    let out_ty = spec.bufs[4].dtype.metal();
    s.push_str(&format!(
        "    uint nt = {nt};\n\
         \x20   uint nd = {nd};\n\
         \x20   ulong total = ulong(nt) * ulong(nd);\n\
         \x20   if (ulong(gid) >= total) return;\n\
         \x20   uint row = gid / nd;\n\
         \x20   uint col = gid % nd;\n\
         \x20   ulong sb = ulong(row) * ulong(nd) * 4ul + ulong(col);\n\
         \x20   ulong hb = ulong(row) * 16ul;\n\
         \x20   ulong pb = ulong(row) * 4ul;\n\
         \x20   float s0 = float({st}[sb]);\n\
         \x20   float s1 = float({st}[sb + nd]);\n\
         \x20   float s2 = float({st}[sb + 2ul * nd]);\n\
         \x20   float s3 = float({st}[sb + 3ul * nd]);\n\
         \x20   float bv = float({br}[ulong(row) * ulong(nd) + ulong(col)]);\n\
         \x20   for (uint i = 0; i < 4; ++i) {{\n\
         \x20       ulong r = hb + ulong(i) * 4ul;\n\
         \x20       float acc = float({hp}[pb + i]) * bv;\n\
         \x20       acc = fma(float({hr}[r]), s0, acc);\n\
         \x20       acc = fma(float({hr}[r + 1ul]), s1, acc);\n\
         \x20       acc = fma(float({hr}[r + 2ul]), s2, acc);\n\
         \x20       acc = fma(float({hr}[r + 3ul]), s3, acc);\n\
         \x20       {out}[sb + ulong(i) * ulong(nd)] = {out_ty}(acc);\n\
         \x20   }}\n\
         }}\n"
    ));
    s
}

fn mhc_bwd(spec: &KernelSpec, nt: &str, nd: &str) -> String {
    let mut s = signature(
        spec,
        &[
            "uint row [[threadgroup_position_in_grid]]",
            "uint tid [[thread_index_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    let (dout, st, br, hr, hp, dst, dbr, dhp, dhr) = (
        buf(spec, 0),
        buf(spec, 1),
        buf(spec, 2),
        buf(spec, 3),
        buf(spec, 4),
        buf(spec, 5),
        buf(spec, 6),
        buf(spec, 7),
        buf(spec, 8),
    );
    let dst_ty = spec.bufs[5].dtype.metal();
    let dbr_ty = spec.bufs[6].dtype.metal();
    let tg = spec.schedule.threads.max(32);
    let nsg = (tg / 32).max(1);
    let sm_len = nsg * 20;
    s.push_str(&format!(
        "    uint nt = {nt};\n\
         \x20   uint nd = {nd};\n\
         \x20   if (row >= nt) return;\n\
         \x20   threadgroup float sm[{sm_len}];\n\
         \x20   ulong sb = ulong(row) * ulong(nd) * 4ul;\n\
         \x20   ulong bb = ulong(row) * ulong(nd);\n\
         \x20   ulong hb = ulong(row) * 16ul;\n\
         \x20   ulong pb = ulong(row) * 4ul;\n\
         \x20   float hp_v[4];\n\
         \x20   for (uint i = 0; i < 4; ++i) hp_v[i] = float({hp}[pb + i]);\n\
         \x20   float hr_v[16];\n\
         \x20   for (uint i = 0; i < 16; ++i) hr_v[i] = float({hr}[hb + i]);\n\
         \x20   float acc_p[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
         \x20   float acc_r[16];\n\
         \x20   for (uint i = 0; i < 16; ++i) acc_r[i] = 0.0f;\n\
         \x20   for (uint c = tid; c < nd; c += {tg}u) {{\n\
         \x20       float d0 = float({dout}[sb + c]);\n\
         \x20       float d1 = float({dout}[sb + nd + c]);\n\
         \x20       float d2 = float({dout}[sb + 2ul * nd + c]);\n\
         \x20       float d3 = float({dout}[sb + 3ul * nd + c]);\n\
         \x20       float bv = float({br}[bb + c]);\n\
         \x20       {dbr}[bb + c] = {dbr_ty}(fma(hp_v[0], d0, fma(hp_v[1], d1, fma(hp_v[2], d2, hp_v[3] * d3))));\n\
         \x20       acc_p[0] = fma(d0, bv, acc_p[0]);\n\
         \x20       acc_p[1] = fma(d1, bv, acc_p[1]);\n\
         \x20       acc_p[2] = fma(d2, bv, acc_p[2]);\n\
         \x20       acc_p[3] = fma(d3, bv, acc_p[3]);\n\
         \x20       for (uint j = 0; j < 4; ++j) {{\n\
         \x20           {dst}[sb + ulong(j) * ulong(nd) + c] = {dst_ty}(fma(hr_v[j], d0, fma(hr_v[4 + j], d1, fma(hr_v[8 + j], d2, hr_v[12 + j] * d3))));\n\
         \x20           float sj = float({st}[sb + ulong(j) * ulong(nd) + c]);\n\
         \x20           acc_r[j] = fma(d0, sj, acc_r[j]);\n\
         \x20           acc_r[4 + j] = fma(d1, sj, acc_r[4 + j]);\n\
         \x20           acc_r[8 + j] = fma(d2, sj, acc_r[8 + j]);\n\
         \x20           acc_r[12 + j] = fma(d3, sj, acc_r[12 + j]);\n\
         \x20       }}\n\
         \x20   }}\n\
         \x20   for (uint i = 0; i < 4; ++i) {{\n\
         \x20       float v = simd_sum(acc_p[i]);\n\
         \x20       if (lane == 0u) sm[sg * 20u + i] = v;\n\
         \x20   }}\n\
         \x20   for (uint i = 0; i < 16; ++i) {{\n\
         \x20       float v = simd_sum(acc_r[i]);\n\
         \x20       if (lane == 0u) sm[sg * 20u + 4u + i] = v;\n\
         \x20   }}\n\
         \x20   threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         \x20   if (tid < 20u) {{\n\
         \x20       float tot = 0.0f;\n\
         \x20       for (uint s = 0; s < {nsg}u; ++s) tot += sm[s * 20u + tid];\n\
         \x20       if (tid < 4u) {dhp}[pb + tid] = tot;\n\
         \x20       else {dhr}[hb + (tid - 4u)] = tot;\n\
         \x20   }}\n\
         }}\n"
    ));
    s
}

fn mhc_pull(spec: &KernelSpec, nt: &str, nd: &str) -> String {
    let mut s = signature(spec, &["uint gid [[thread_position_in_grid]]"]);
    let (dres, ddots, st, dmix, hpre, sc, dsc, out) = (
        buf(spec, 0),
        buf(spec, 1),
        buf(spec, 2),
        buf(spec, 3),
        buf(spec, 4),
        buf(spec, 5),
        buf(spec, 6),
        buf(spec, 7),
    );
    let p0 = spec.scalars[0].name;
    let out_ty = spec.bufs[7].dtype.metal();
    s.push_str(&format!(
        "    uint nt = {nt};\n\
         \x20   uint nd = {nd};\n\
         \x20   ulong total = ulong(nt) * ulong(nd);\n\
         \x20   if (ulong(gid) >= total) return;\n\
         \x20   uint row = gid / nd;\n\
         \x20   uint col = gid % nd;\n\
         \x20   ulong sb = ulong(row) * ulong(nd) * 4ul + ulong(col);\n\
         \x20   ulong pb = ulong(row) * 4ul;\n\
         \x20   float dm = float({dmix}[ulong(row) * ulong(nd) + ulong(col)]);\n\
         \x20   float sv = float({sc}[row]);\n\
         \x20   float alpha = arg.{p0} * float({dsc}[row]) * sv * sv * sv;\n\
         \x20   for (uint i = 0; i < 4; ++i) {{\n\
         \x20       ulong idx = sb + ulong(i) * ulong(nd);\n\
         \x20       float acc = float({dres}[idx]) + float({ddots}[idx]);\n\
         \x20       acc = fma(float({hpre}[pb + i]), dm, acc);\n\
         \x20       acc = fma(alpha, float({st}[idx]), acc);\n\
         \x20       {out}[idx] = {out_ty}(acc);\n\
         \x20   }}\n\
         }}\n"
    ));
    s
}

pub(super) fn mhcupd(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::MhcUpd { tokens, dim, op } = p else {
        return String::new();
    };
    let nt = tokens.expr_in(&spec.dims);
    let nd = dim.expr_in(&spec.dims);
    match op {
        MhcOp::Fwd => mhc_fwd(spec, &nt, &nd),
        MhcOp::Bwd => mhc_bwd(spec, &nt, &nd),
        MhcOp::Pull => mhc_pull(spec, &nt, &nd),
    }
}
