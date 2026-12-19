//! `Pattern::Sink4` forward and backward Sinkhorn-Knopp emitter.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, Dim, KernelSpec, Pattern, ReduceOp};
use super::arith::dim_val;
use super::mem::{iota_2d, read_f32};
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

struct SinkCtx {
    t_v: u64,
    c0: u64,
    c1: u64,
    c3: u64,
    c16: u64,
    st_v: u64,
    st_m1: u64,
    eps: u64,
    f0: u64,
    f1: u64,
    eye: u64,
}

fn sink_eye(w: &mut BodyWriter<'_>) -> u64 {
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let sq2 = WireType::Tile(TypeTag::F32, vec![4, 4]);
    let sq_1 = WireType::Tile(TypeTag::F32, vec![1, 4, 4]);
    let (ri, ci) = iota_2d(w, 4, 4);
    let diag = w.emit_cmpi(wire::PRED_EQ, ri, ci, &[4, 4]);
    let one4 = w.splat_f32(1.0, &[4, 4]);
    let zero4 = w.zero_tile(DType::F32, &[4, 4]);
    let eye2 = w.emit_select(diag, one4, zero4, &sq2);
    let eye1 = w.emit_reshape(eye2, &sq_1);
    w.emit_bcast(eye1, &sq)
}

fn sink_init(w: &mut BodyWriter<'_>, spec: &KernelSpec, tokens: Dim, steps: u32) -> SinkCtx {
    SinkCtx {
        t_v: dim_val(w, spec, tokens),
        c0: w.const_i32(0),
        c1: w.const_i32(1),
        c3: w.const_i32(3),
        c16: w.const_i32(16),
        st_v: w.const_i32(steps as i32),
        st_m1: w.const_i32((steps as i32) - 1),
        eps: w.splat_f32(1.0e-20, &[16, 4, 4]),
        f0: w.const_f32(0.0),
        f1: w.const_f32(1.0),
        eye: sink_eye(w),
    }
}

fn sink_fwdstep(
    w: &mut BodyWriter<'_>,
    sc: &SinkCtx,
    pvs: (u64, u64),
    pid_x: u64,
    k: u64,
    it: &[u64],
) -> Vec<u64> {
    let t3_16 = WireType::Tile(TypeTag::F32, vec![1, 16, 16]);
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let row4 = WireType::Tile(TypeTag::F32, vec![16, 4, 1]);
    let col4 = WireType::Tile(TypeTag::F32, vec![16, 1, 4]);
    let m = it[0];
    let rs1 = w.emit_reduce(m, 2, &[16, 4], ReduceOp::Sum, DType::F32);
    let rs_c = w.emit_reshape(rs1, &row4);
    let rs_b = w.emit_bcast(rs_c, &sq);
    let rs_s = w.emit_binf(Opcode::MaxF, rs_b, sc.eps, &sq);
    let r_mat = w.emit_binf(Opcode::DivF, m, rs_s, &sq);
    let r_3d = w.emit_reshape(r_mat, &t3_16);
    let t_r = w.store_view(r_3d, pvs.0, &[k, pid_x, sc.c0], it[1]);

    let cs1 = w.emit_reduce(r_mat, 1, &[16, 4], ReduceOp::Sum, DType::F32);
    let cs_r = w.emit_reshape(cs1, &col4);
    let cs_b = w.emit_bcast(cs_r, &sq);
    let cs_s = w.emit_binf(Opcode::MaxF, cs_b, sc.eps, &sq);
    let c_mat = w.emit_binf(Opcode::DivF, r_mat, cs_s, &sq);
    let c_3d = w.emit_reshape(c_mat, &t3_16);
    let t_c = w.store_view(c_3d, pvs.1, &[k, pid_x, sc.c0], t_r);
    vec![c_mat, t_c]
}

fn sink_fwdout(w: &mut BodyWriter<'_>, sc: &SinkCtx, lam: u64, m_fin: u64, pid_x: u64, tok: u64) {
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let t16 = WireType::Tile(TypeTag::F32, vec![16, 16]);
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let lam_m = w.bcast_scalar(lam, TypeTag::F32, &[16, 4, 4]);
    let one_m = w.emit_binf(Opcode::SubF, sc.f1, lam, &f0d);
    let one_m4 = w.bcast_scalar(one_m, TypeTag::F32, &[16, 4, 4]);
    let eye_s = w.emit_binf(Opcode::MulF, one_m4, sc.eye, &sq);
    let hres = w.emit_fma(lam_m, m_fin, eye_s, &sq);
    let hres_2d = w.emit_reshape(hres, &t16);
    let tv_o = w.view_2d(2, TypeTag::F32, sc.t_v, sc.c16);
    let pv_o = w.part_view(
        tv_o,
        &[16, 16],
        TypeTag::F32,
        &wire::DTWO,
        &wire::STWO,
        None,
    );
    let _ = w.store_view(hres_2d, pv_o, &[pid_x, sc.c0], tok);
}

fn sink_fwd(w: &mut BodyWriter<'_>, sc: &SinkCtx, pid_x: u64, tok0: u64) {
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let t16 = WireType::Tile(TypeTag::F32, vec![16, 16]);
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let tv_m0 = w.view_2d(0, TypeTag::F32, sc.t_v, sc.c16);
    let pv_m0 = w.part_view(
        tv_m0,
        &[16, 16],
        TypeTag::F32,
        &wire::DTWO,
        &wire::STWO,
        Some(wire::PAD_ZERO),
    );
    let (raw_m0, tok1) = w.load_view(pv_m0, &[pid_x, sc.c0], tok0, &t16, false, 0);
    let (raw_lam, tok2) = read_f32(w, 1, sc.c3, tok1);
    let lam_lo = w.emit_binf(Opcode::MaxF, raw_lam, sc.f0, &f0d);
    let lam = w.emit_binf(Opcode::MinF, lam_lo, sc.f1, &f0d);
    let m_init = w.emit_reshape(raw_m0, &sq);

    let tv_hr = w.view_3d(3, TypeTag::F32, sc.st_v, sc.t_v, sc.c16);
    let pv_hr = w.part_view(
        tv_hr,
        &[1, 16, 16],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        None,
    );
    let tv_hc = w.view_3d(4, TypeTag::F32, sc.st_v, sc.t_v, sc.c16);
    let pv_hc = w.part_view(
        tv_hc,
        &[1, 16, 16],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        None,
    );
    let res = w.emit_for(
        sc.c0,
        sc.st_v,
        sc.c1,
        &[(m_init, sq), (tok2, WireType::Token)],
        |w, k, it| sink_fwdstep(w, sc, (pv_hr, pv_hc), pid_x, k, it),
    );
    sink_fwdout(w, sc, lam, res[0], pid_x, res[1]);
}

fn sink_proj(w: &mut BodyWriter<'_>, x: u64, y: u64, dm: u64, eps: u64, axis: u64) -> u64 {
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let red_ty = if axis == 1 {
        WireType::Tile(TypeTag::F32, vec![16, 1, 4])
    } else {
        WireType::Tile(TypeTag::F32, vec![16, 4, 1])
    };
    let s1 = w.emit_reduce(x, axis, &[16, 4], ReduceOp::Sum, DType::F32);
    let s_r = w.emit_reshape(s1, &red_ty);
    let s_b = w.emit_bcast(s_r, &sq);
    let s_s = w.emit_binf(Opcode::MaxF, s_b, eps, &sq);
    let d_m = w.emit_binf(Opcode::MulF, y, dm, &sq);
    let d1 = w.emit_reduce(d_m, axis, &[16, 4], ReduceOp::Sum, DType::F32);
    let d_r = w.emit_reshape(d1, &red_ty);
    let d_b = w.emit_bcast(d_r, &sq);
    let dm_sub = w.emit_binf(Opcode::SubF, dm, d_b, &sq);
    w.emit_binf(Opcode::DivF, dm_sub, s_s, &sq)
}

fn sink_bwdstep(
    w: &mut BodyWriter<'_>,
    sc: &SinkCtx,
    pvs: (u64, u64),
    pid_m0: (u64, u64),
    rev: u64,
    it: &[u64],
) -> Vec<u64> {
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let t3_16 = WireType::Tile(TypeTag::F32, vec![1, 16, 16]);
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let k = w.emit_subi(sc.st_m1, rev, &i32_0d);
    let (yr_3, t1) = w.load_view(pvs.0, &[k, pid_m0.0, sc.c0], it[1], &t3_16, false, 0);
    let (yc_3, t2) = w.load_view(pvs.1, &[k, pid_m0.0, sc.c0], t1, &t3_16, false, 0);
    let yr = w.emit_reshape(yr_3, &sq);
    let yc = w.emit_reshape(yc_3, &sq);
    let dm_r = sink_proj(w, yr, yc, it[0], sc.eps, 1);

    let km1 = w.emit_subi(k, sc.c1, &i32_0d);
    let is_k0 = w.emit_cmpi(wire::PRED_EQ, k, sc.c0, &[]);
    let k_prev = w.emit_select(is_k0, sc.c0, km1, &i32_0d);
    let (hp_3, t3) = w.load_view(pvs.1, &[k_prev, pid_m0.0, sc.c0], t2, &t3_16, false, 0);
    let hc_prev = w.emit_reshape(hp_3, &sq);
    let is_k0_sq = w.bcast_scalar(is_k0, TypeTag::I1, &[16, 4, 4]);
    let xr = w.emit_select(is_k0_sq, pid_m0.1, hc_prev, &sq);
    let dm_nxt = sink_proj(w, xr, yr, dm_r, sc.eps, 2);
    vec![dm_nxt, t3]
}

fn sink_dlam(w: &mut BodyWriter<'_>, sc: &SinkCtx, vals: [u64; 3], pid_x: u64, tok4: u64) -> u64 {
    let [dhres, m_fin, raw_lam] = vals;
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let gt0 = w.emit_cmpf(wire::PRED_GT, raw_lam, sc.f0, &[]);
    let lt1 = w.emit_cmpf(wire::PRED_LT, raw_lam, sc.f1, &[]);
    let in_b = w.emit_andi(gt0, lt1, &WireType::Tile(TypeTag::I1, Vec::new()));
    let in_r = w.emit_select(in_b, sc.f1, sc.f0, &f0d);
    let diff = w.emit_binf(Opcode::SubF, m_fin, sc.eye, &sq);
    let prod = w.emit_binf(Opcode::MulF, dhres, diff, &sq);
    let s0 = w.emit_reduce(prod, 2, &[16, 4], ReduceOp::Sum, DType::F32);
    let s1_v = w.emit_reduce(s0, 1, &[16], ReduceOp::Sum, DType::F32);
    let in_r16 = w.bcast_scalar(in_r, TypeTag::F32, &[16]);
    let dl_16 = w.emit_binf(
        Opcode::MulF,
        in_r16,
        s1_v,
        &WireType::Tile(TypeTag::F32, vec![16]),
    );
    let tv_dl = w.view_1d(6, TypeTag::F32, sc.t_v);
    let pv_dl = w.part_view(tv_dl, &[16], TypeTag::F32, &wire::DONE, &wire::SONE, None);
    w.store_view(dl_16, pv_dl, &[pid_x], tok4)
}

fn sink_bwdload(
    w: &mut BodyWriter<'_>,
    sc: &SinkCtx,
    pid_x: u64,
    tok0: u64,
) -> ([u64; 5], (u64, u64)) {
    let t16 = WireType::Tile(TypeTag::F32, vec![16, 16]);
    let t3_16 = WireType::Tile(TypeTag::F32, vec![1, 16, 16]);
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let pad = Some(wire::PAD_ZERO);
    let tv_dh = w.view_2d(0, TypeTag::F32, sc.t_v, sc.c16);
    let pv_dh = w.part_view(
        tv_dh,
        &[16, 16],
        TypeTag::F32,
        &wire::DTWO,
        &wire::STWO,
        pad,
    );
    let (raw_dh, tok1) = w.load_view(pv_dh, &[pid_x, sc.c0], tok0, &t16, false, 0);
    let tv_m0 = w.view_2d(1, TypeTag::F32, sc.t_v, sc.c16);
    let pv_m0 = w.part_view(
        tv_m0,
        &[16, 16],
        TypeTag::F32,
        &wire::DTWO,
        &wire::STWO,
        pad,
    );
    let (raw_m0, tok2) = w.load_view(pv_m0, &[pid_x, sc.c0], tok1, &t16, false, 0);
    let (raw_lam, tok3) = read_f32(w, 2, sc.c3, tok2);
    let dhres = w.emit_reshape(raw_dh, &sq);
    let m0 = w.emit_reshape(raw_m0, &sq);

    let tv_hr = w.view_3d(3, TypeTag::F32, sc.st_v, sc.t_v, sc.c16);
    let pv_hr = w.part_view(
        tv_hr,
        &[1, 16, 16],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    );
    let tv_hc = w.view_3d(4, TypeTag::F32, sc.st_v, sc.t_v, sc.c16);
    let pv_hc = w.part_view(
        tv_hc,
        &[1, 16, 16],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        pad,
    );
    let (raw_fin, tok4) = w.load_view(pv_hc, &[sc.st_m1, pid_x, sc.c0], tok3, &t3_16, false, 0);
    let m_fin = w.emit_reshape(raw_fin, &sq);
    ([dhres, m0, raw_lam, m_fin, tok4], (pv_hr, pv_hc))
}

fn sink_bwd(w: &mut BodyWriter<'_>, sc: &SinkCtx, pid_x: u64, tok0: u64) {
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let t16 = WireType::Tile(TypeTag::F32, vec![16, 16]);
    let sq = WireType::Tile(TypeTag::F32, vec![16, 4, 4]);
    let ([dhres, m0, raw_lam, m_fin, tok4], pvs) = sink_bwdload(w, sc, pid_x, tok0);
    let tok5 = sink_dlam(w, sc, [dhres, m_fin, raw_lam], pid_x, tok4);

    let lam_lo = w.emit_binf(Opcode::MaxF, raw_lam, sc.f0, &f0d);
    let lam = w.emit_binf(Opcode::MinF, lam_lo, sc.f1, &f0d);
    let lam_m = w.bcast_scalar(lam, TypeTag::F32, &[16, 4, 4]);
    let dm_init = w.emit_binf(Opcode::MulF, lam_m, dhres, &sq);
    let res = w.emit_for(
        sc.c0,
        sc.st_v,
        sc.c1,
        &[(dm_init, sq.clone()), (tok5, WireType::Token)],
        |w, rev, it| sink_bwdstep(w, sc, pvs, (pid_x, m0), rev, it),
    );
    let d_rmat = w.emit_binf(Opcode::MulF, res[0], m0, &sq);
    let d_2d = w.emit_reshape(d_rmat, &t16);
    let tv_o = w.view_2d(5, TypeTag::F32, sc.t_v, sc.c16);
    let pv_o = w.part_view(
        tv_o,
        &[16, 16],
        TypeTag::F32,
        &wire::DTWO,
        &wire::STWO,
        None,
    );
    let _ = w.store_view(d_2d, pv_o, &[pid_x, sc.c0], res[1]);
}

pub(super) fn emit_sink4(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    let Pattern::Sink4 {
        tokens,
        steps,
        backward,
    } = &spec.pattern
    else {
        return;
    };
    let sc = sink_init(w, spec, *tokens, *steps);
    if !*backward {
        sink_fwd(w, &sc, pid_x, tok0);
    } else {
        sink_bwd(w, &sc, pid_x, tok0);
    }
}
