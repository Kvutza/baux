//! `Pattern::MhcUpd` emitter (`Fwd`, `Bwd`, and `Pull` variants).

use alloc::vec;

use super::super::uop::{DType, KernelSpec, MhcOp, Pattern};
use super::arith::{dim_val, param_val};
use super::mhc_bwd::mhc_bwd;
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

const HP_SH: [i64; 2] = [wire::DYNAMIC_DIM, 4];
const HP_ST: [i64; 2] = [4, 1];
const HR_SH: [i64; 3] = [wire::DYNAMIC_DIM, 4, 4];
const HR_ST: [i64; 3] = [16, 4, 1];

fn pv16_3d(w: &mut BodyWriter<'_>, buf: u64, dt: DType, dims: [u64; 3], pad: Option<u8>) -> u64 {
    let tag = wire::dtype_tag(dt);
    let tv = w.view_3d(buf, tag, dims[0], dims[1], dims[2]);
    w.part_view(tv, &[16, 1, 128], tag, &wire::DTHREE, &wire::STHREE, pad)
}

fn pv16_2d(w: &mut BodyWriter<'_>, buf: u64, dt: DType, dims: (u64, u64), pad: Option<u8>) -> u64 {
    let tag = wire::dtype_tag(dt);
    let tv = w.view_2d(buf, tag, dims.0, dims.1);
    w.part_view(tv, &[16, 128], tag, &wire::DTWO, &wire::STWO, pad)
}

fn fwd_views(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    td_v: (u64, u64),
    c4: u64,
) -> ([u64; 5], [DType; 3]) {
    let pad = Some(wire::PAD_ZERO);
    let d3 = [td_v.0, c4, td_v.1];
    let dts = [spec.bufs[0].dtype, spec.bufs[1].dtype, spec.bufs[4].dtype];
    let tv_hr = w.tensor_view(2, TypeTag::F32, &HR_SH, &HR_ST, &[td_v.0], &[]);
    let tv_hp = w.tensor_view(3, TypeTag::F32, &HP_SH, &HP_ST, &[td_v.0], &[]);
    let pvs = [
        pv16_3d(w, 0, dts[0], d3, pad),
        pv16_2d(w, 1, dts[1], td_v, pad),
        w.part_view(tv_hr, &[16, 1, 1], TypeTag::F32, &HR_SH, &HR_ST, pad),
        w.part_view(tv_hp, &[16, 1], TypeTag::F32, &HP_SH, &HP_ST, pad),
        pv16_3d(w, 4, dts[2], d3, None),
    ];
    (pvs, dts)
}

fn fwd_row(
    w: &mut BodyWriter<'_>,
    pvs: [u64; 3],
    state: (u64, &[u64; 4], DType),
    pos: ((u64, u64), [u64; 4], usize),
    mut tok: u64,
) -> u64 {
    let (br, sv, out_dt) = state;
    let (pid, ci, i) = pos;
    let t2 = WireType::Tile(TypeTag::F32, vec![16, 128]);
    let v_hp = WireType::Tile(TypeTag::F32, vec![16, 1]);
    let v_hr = WireType::Tile(TypeTag::F32, vec![16, 1, 1]);
    let out_t3 = WireType::Tile(wire::dtype_tag(out_dt), vec![16, 1, 128]);
    let (hp_v, t1) = w.load_view(pvs[1], &[pid.0, ci[i]], tok, &v_hp, false, 0);
    tok = t1;
    let hp_b = w.emit_bcast(hp_v, &t2);
    let mut acc = w.emit_binf(Opcode::MulF, hp_b, br, &t2);
    for j in 0..4 {
        let (hr_raw, t2k) = w.load_view(pvs[0], &[pid.0, ci[i], ci[j]], tok, &v_hr, false, 0);
        tok = t2k;
        let hr_c = w.emit_reshape(hr_raw, &v_hp);
        let hr_b = w.emit_bcast(hr_c, &t2);
        acc = w.emit_fma(hr_b, sv[j], acc, &t2);
    }
    let out2 = w.cast_from(acc, out_dt, &[16, 128]);
    let out3 = w.emit_reshape(out2, &out_t3);
    w.store_view(out3, pvs[2], &[pid.0, ci[i], pid.1], tok)
}

fn mhc_fwd(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    td_v: (u64, u64),
    ci: [u64; 4],
    c4: u64,
    pid: (u64, u64),
    tok0: u64,
) {
    let (pvs, dts) = fwd_views(w, spec, td_v, c4);
    let br_t2 = WireType::Tile(wire::dtype_tag(dts[1]), vec![16, 128]);
    let mut tok = tok0;
    let mut sv = [0u64; 4];
    for j in 0..4 {
        let (s, nt) = load_cast3(w, pvs[0], dts[0], [pid.0, ci[j], pid.1], tok);
        sv[j] = s;
        tok = nt;
    }
    let (br_raw, mut tok) = w.load_view(pvs[1], &[pid.0, pid.1], tok, &br_t2, false, 0);
    let br = w.cast_f32(br_raw, dts[1], &[16, 128]);
    for i in 0..4 {
        tok = fwd_row(
            w,
            [pvs[2], pvs[3], pvs[4]],
            (br, &sv, dts[2]),
            (pid, ci, i),
            tok,
        );
    }
}

fn pull_views(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    td_v: (u64, u64),
    c4: u64,
) -> ([u64; 8], [DType; 5]) {
    let pad = Some(wire::PAD_ZERO);
    let d3 = [td_v.0, c4, td_v.1];
    let dts = [
        spec.bufs[0].dtype,
        spec.bufs[1].dtype,
        spec.bufs[2].dtype,
        spec.bufs[3].dtype,
        spec.bufs[7].dtype,
    ];
    let tv_hp = w.tensor_view(4, TypeTag::F32, &HP_SH, &HP_ST, &[td_v.0], &[]);
    let tv_sc = w.view_1d(5, TypeTag::F32, td_v.0);
    let tv_dsc = w.view_1d(6, TypeTag::F32, td_v.0);
    let pvs = [
        pv16_3d(w, 0, dts[0], d3, pad),
        pv16_3d(w, 1, dts[1], d3, pad),
        pv16_3d(w, 2, dts[2], d3, pad),
        pv16_2d(w, 3, dts[3], td_v, pad),
        w.part_view(tv_hp, &[16, 1], TypeTag::F32, &HP_SH, &HP_ST, pad),
        w.part_view(tv_sc, &[16], TypeTag::F32, &wire::DONE, &wire::SONE, pad),
        w.part_view(tv_dsc, &[16], TypeTag::F32, &wire::DONE, &wire::SONE, pad),
        pv16_3d(w, 7, dts[4], d3, None),
    ];
    (pvs, dts)
}

fn pull_alpha(w: &mut BodyWriter<'_>, spec: &KernelSpec, sc_v: u64, dsc_v: u64) -> u64 {
    let t2 = WireType::Tile(TypeTag::F32, vec![16, 128]);
    let v_hp = WireType::Tile(TypeTag::F32, vec![16, 1]);
    let v_16 = WireType::Tile(TypeTag::F32, vec![16]);
    let p0 = param_val(w, spec, 0);
    let neg_inv = w.bcast_scalar(p0, TypeTag::F32, &[16]);
    let sc2 = w.emit_binf(Opcode::MulF, sc_v, sc_v, &v_16);
    let sc3 = w.emit_binf(Opcode::MulF, sc2, sc_v, &v_16);
    let a0 = w.emit_binf(Opcode::MulF, neg_inv, dsc_v, &v_16);
    let alpha1 = w.emit_binf(Opcode::MulF, a0, sc3, &v_16);
    let alpha_c = w.emit_reshape(alpha1, &v_hp);
    w.emit_bcast(alpha_c, &t2)
}

fn load_cast3(w: &mut BodyWriter<'_>, pv: u64, dt: DType, idxs: [u64; 3], tok: u64) -> (u64, u64) {
    let tag = wire::dtype_tag(dt);
    let (v3, nt) = w.load_view(
        pv,
        &idxs,
        tok,
        &WireType::Tile(tag, vec![16, 1, 128]),
        false,
        0,
    );
    let v2 = w.emit_reshape(v3, &WireType::Tile(tag, vec![16, 128]));
    (w.cast_f32(v2, dt, &[16, 128]), nt)
}

fn pull_store(
    w: &mut BodyWriter<'_>,
    vals: [u64; 6],
    out: (DType, u64),
    idx3: [u64; 3],
    tok7: u64,
) {
    let [r2, d2v, in2, dm, hp_v, alpha_b] = vals;
    let t2 = WireType::Tile(TypeTag::F32, vec![16, 128]);
    let out_t3 = WireType::Tile(wire::dtype_tag(out.0), vec![16, 1, 128]);
    let hp_b = w.emit_bcast(hp_v, &t2);
    let s0 = w.emit_binf(Opcode::AddF, r2, d2v, &t2);
    let s1v = w.emit_fma(hp_b, dm, s0, &t2);
    let s2v = w.emit_fma(alpha_b, in2, s1v, &t2);
    let o2 = w.cast_from(s2v, out.0, &[16, 128]);
    let o3 = w.emit_reshape(o2, &out_t3);
    let _ = w.store_view(o3, out.1, &idx3, tok7);
}

fn mhc_pull(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    td_v: (u64, u64),
    c4: u64,
    pid: [u64; 3],
    tok0: u64,
) {
    let v_hp = WireType::Tile(TypeTag::F32, vec![16, 1]);
    let v_16 = WireType::Tile(TypeTag::F32, vec![16]);
    let (pvs, dts) = pull_views(w, spec, td_v, c4);
    let dm_t2 = WireType::Tile(wire::dtype_tag(dts[3]), vec![16, 128]);

    let (dm_raw, tok1) = w.load_view(pvs[3], &[pid[0], pid[1]], tok0, &dm_t2, false, 0);
    let dm = w.cast_f32(dm_raw, dts[3], &[16, 128]);
    let (sc_v, tok2) = w.load_view(pvs[5], &[pid[0]], tok1, &v_16, false, 0);
    let (dsc_v, tok3) = w.load_view(pvs[6], &[pid[0]], tok2, &v_16, false, 0);
    let idx3 = [pid[0], pid[2], pid[1]];
    let (r2, tok4) = load_cast3(w, pvs[0], dts[0], idx3, tok3);
    let (d2v, tok5) = load_cast3(w, pvs[1], dts[1], idx3, tok4);
    let (in2, tok6) = load_cast3(w, pvs[2], dts[2], idx3, tok5);
    let (hp_v, tok7) = w.load_view(pvs[4], &[pid[0], pid[2]], tok6, &v_hp, false, 0);
    let alpha_b = pull_alpha(w, spec, sc_v, dsc_v);
    pull_store(
        w,
        [r2, d2v, in2, dm, hp_v, alpha_b],
        (dts[4], pvs[7]),
        idx3,
        tok7,
    );
}

pub(super) fn emit_mhcupd(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    pid_y: u64,
    pid_z: u64,
    tok0: u64,
) {
    let Pattern::MhcUpd { tokens, dim, op } = &spec.pattern else {
        return;
    };
    let td_v = (dim_val(w, spec, *tokens), dim_val(w, spec, *dim));
    let c0 = w.const_i32(0);
    let c1 = w.const_i32(1);
    let c4 = w.const_i32(4);
    let ci = [c0, c1, w.const_i32(2), w.const_i32(3)];
    if *op == MhcOp::Fwd {
        mhc_fwd(w, spec, td_v, ci, c4, (pid_x, pid_y), tok0);
    } else if *op == MhcOp::Bwd {
        mhc_bwd(w, spec, td_v, ci, c4, pid_x, tok0);
    } else {
        mhc_pull(w, spec, td_v, c4, [pid_x, pid_y, pid_z], tok0);
    }
}
