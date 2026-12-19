//! `Pattern::SmallSpd` emitter (Newton-Schulz inverse square root + inverse).

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, KernelSpec, Pattern, ReduceOp};
use super::arith::{dim_val, param_val};
use super::pool::WireType;
use super::spd_step::{SpdConst, emit_diag, emit_tmm, spd_step};
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

fn spd_sanit(w: &mut BodyWriter<'_>, raw_g: u64, d_v: u64, tn: i64) -> (u64, u64, u64) {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![tn, tn]);
    // `PAD_ZERO` keeps `[d..tn, d..tn]` strictly `0` through symmetrization and
    // all norms. Sanitize any non-finite input entry to identity `(r == c ? 1 :
    // 0)` inside `[0..d, 0..d]`, matching `cpu.rs` and `metal.rs`.
    let g = w.emit_reshape(raw_g, &sq_ty);
    let g_t = w.emit_permute(g, &[1, 0], &sq_ty);
    let half = w.splat_f32(0.5, &[tn, tn]);
    let g_sum = w.emit_binf(Opcode::AddF, g, g_t, &sq_ty);
    let sym_raw = w.emit_binf(Opcode::MulF, half, g_sum, &sq_ty);
    let z0 = w.zero_tile(DType::F32, &[tn, tn]);
    let diag0 = emit_diag(w, d_v, tn);
    let one_sq = w.splat_f32(1.0, &[tn, tn]);
    let inf_sq = w.splat_f32(f32::INFINITY, &[tn, tn]);
    let sym_abs0 = w.emit_unaryf(Opcode::AbsF, sym_raw, &sq_ty);
    let sym_fin = w.emit_cmpf(wire::PRED_LT, sym_abs0, inf_sq, &[tn, tn]);
    let sym_fb = w.emit_select(diag0, one_sq, z0, &sq_ty);
    let sym_g = w.emit_select(sym_fin, sym_raw, sym_fb, &sq_ty);
    (sym_g, z0, diag0)
}

fn spd_gnorms(w: &mut BodyWriter<'_>, sym_g: u64, z0: u64, diag0: u64, tn: i64) -> [u64; 3] {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![tn, tn]);
    let g_pos = w.emit_binf(Opcode::MaxF, sym_g, z0, &sq_ty);
    let diag_pos = w.emit_select(diag0, g_pos, z0, &sq_ty);
    let tr_row = w.emit_reduce(diag_pos, 1, &[tn], ReduceOp::Sum, DType::F32);
    let tr = w.emit_reduce(tr_row, 0, &[], ReduceOp::Sum, DType::F32);
    let g_abs = w.emit_unaryf(Opcode::AbsF, sym_g, &sq_ty);
    let row_l1 = w.emit_reduce(g_abs, 1, &[tn], ReduceOp::Sum, DType::F32);
    let inf_g = w.emit_reduce(row_l1, 0, &[], ReduceOp::Max, DType::F32);
    let g_sq_m = w.emit_binf(Opcode::MulF, sym_g, sym_g, &sq_ty);
    let sq_row = w.emit_reduce(g_sq_m, 1, &[tn], ReduceOp::Sum, DType::F32);
    let sq_g = w.emit_reduce(sq_row, 0, &[], ReduceOp::Sum, DType::F32);
    [tr, inf_g, sq_g]
}

fn spd_q0(w: &mut BodyWriter<'_>, scaled: [u64; 3], df: u64, ridge_v: u64, f0: u64) -> (u64, u64) {
    let [tr_s, inf_s, sq_s] = scaled;
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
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
    (tau, w.emit_unaryf(Opcode::Rsqrt, u0, &f0d))
}

fn spd_scale(
    w: &mut BodyWriter<'_>,
    sym_g: u64,
    zd: (u64, u64),
    d_v: u64,
    ridge_v: u64,
    tn: i64,
) -> [u64; 7] {
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let [tr, inf_g, sq_g] = spd_gnorms(w, sym_g, zd.0, zd.1, tn);
    let df_raw = w.emit_itof(d_v, true, &f0d);
    let f1 = w.const_f32(1.0);
    let f0 = w.const_f32(0.0);
    let df = w.emit_binf(Opcode::MaxF, df_raw, f1, &f0d);
    let f_smin = w.const_f32(1.0e-24);
    let has_s = w.emit_cmpf(wire::PRED_GT, inf_g, f_smin, &[]);
    let scale = w.emit_select(has_s, inf_g, f1, &f0d);
    let inv_s = w.emit_binf(Opcode::DivF, f1, scale, &f0d);
    let rsqrt_s = w.emit_unaryf(Opcode::Rsqrt, scale, &f0d);
    let tr_s = w.emit_binf(Opcode::MulF, tr, inv_s, &f0d);
    let inf_s = w.emit_binf(Opcode::MulF, inf_g, inv_s, &f0d);
    let inv_s2 = w.emit_binf(Opcode::MulF, inv_s, inv_s, &f0d);
    let sq_s = w.emit_binf(Opcode::MulF, sq_g, inv_s2, &f0d);
    let (tau, q0) = spd_q0(w, [tr_s, inf_s, sq_s], df, ridge_v, f0);
    [f0, f1, df, inv_s, rsqrt_s, tau, q0]
}

fn spd_iter(
    w: &mut BodyWriter<'_>,
    pvs: [u64; 4],
    pid_c0: (u64, u64),
    sc: &SpdConst,
    tok_in: u64,
) -> Vec<u64> {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![sc.tn, sc.tn]);
    let out_ty = WireType::Tile(TypeTag::F32, vec![1, sc.tn, sc.tn]);
    let idx = [pid_c0.0, pid_c0.1, pid_c0.1];
    let (raw_q, tok_a) = w.load_view(pvs[1], &idx, tok_in, &out_ty, false, 1);
    let (raw_s, tok_b) = w.load_view(pvs[3], &idx, tok_a, &out_ty, false, 1);
    let q = w.emit_reshape(raw_q, &sq_ty);
    let s = w.emit_reshape(raw_s, &sq_ty);
    let (raw_q2, tok_c) = w.load_view(pvs[1], &idx, tok_b, &out_ty, false, 1);
    let q2 = w.emit_reshape(raw_q2, &sq_ty);
    let q_next = spd_step(w, q, s, q2, sc);
    let q_next_3d = w.emit_reshape(q_next, &out_ty);
    vec![w.store_view(q_next_3d, pvs[0], &idx, tok_c)]
}

fn spd_staged(
    w: &mut BodyWriter<'_>,
    pvs: [u64; 4],
    mats: [u64; 3],
    ctrl: [u64; 4],
    sc: &SpdConst,
    tok1: u64,
) -> (u64, u64) {
    let [pid_x, c0, c1, steps_v] = ctrl;
    let sq_ty = WireType::Tile(TypeTag::F32, vec![sc.tn, sc.tn]);
    let out_ty = WireType::Tile(TypeTag::F32, vec![1, sc.tn, sc.tn]);
    let s_3d = w.emit_reshape(mats[0], &out_ty);
    let tok_s = w.store_view(s_3d, pvs[2], &[pid_x, c0, c0], tok1);
    let q_init_3d = w.emit_reshape(mats[1], &out_ty);
    let tok_q = w.store_view(q_init_3d, pvs[0], &[pid_x, c0, c0], tok_s);
    let out = w.emit_for(
        c0,
        steps_v,
        c1,
        &[(tok_q, WireType::Token)],
        |w, _, iter| spd_iter(w, pvs, (pid_x, c0), sc, iter[0]),
    );
    let (raw_qf, tok_qf) = w.load_view(pvs[1], &[pid_x, c0, c0], out[0], &out_ty, false, 1);
    let qf = w.emit_reshape(raw_qf, &sq_ty);
    let rs_m = w.bcast_scalar(mats[2], TypeTag::F32, &[sc.tn, sc.tn]);
    let qf_out = w.emit_binf(Opcode::MulF, qf, rs_m, &sq_ty);
    let qf_3d = w.emit_reshape(qf_out, &out_ty);
    let tok_qw = w.store_view(qf_3d, pvs[0], &[pid_x, c0, c0], tok_qf);
    (qf, tok_qw)
}

fn spd_loop(
    w: &mut BodyWriter<'_>,
    pvs: [u64; 4],
    mats: [u64; 3],
    ctrl: [u64; 4],
    sc: &SpdConst,
    tok1: u64,
) -> (u64, u64) {
    if !sc.fast_mm {
        return spd_staged(w, pvs, mats, ctrl, sc, tok1);
    }
    let [s_mat, q_init, rsqrt_s] = mats;
    let [pid_x, c0, c1, steps_v] = ctrl;
    let sq_ty = WireType::Tile(TypeTag::F32, vec![sc.tn, sc.tn]);
    let out_ty = WireType::Tile(TypeTag::F32, vec![1, sc.tn, sc.tn]);
    let out = w.emit_for(c0, steps_v, c1, &[(q_init, sq_ty.clone())], |w, _, iter| {
        vec![spd_step(w, iter[0], s_mat, iter[0], sc)]
    });
    let qf = out[0];
    let rs_m = w.bcast_scalar(rsqrt_s, TypeTag::F32, &[sc.tn, sc.tn]);
    let qf_out = w.emit_binf(Opcode::MulF, qf, rs_m, &sq_ty);
    let qf_3d = w.emit_reshape(qf_out, &out_ty);
    let tok_q = w.store_view(qf_3d, pvs[0], &[pid_x, c0, c0], tok1);
    (qf, tok_q)
}

fn spd_pvs(
    w: &mut BodyWriter<'_>,
    bufs: (usize, usize),
    dims: (u64, u64),
    tni: i32,
) -> (u64, [u64; 4]) {
    let tv_q = w.view_3d(bufs.0 as u64, TypeTag::F32, dims.0, dims.1, dims.1);
    let pv_q_wr = w.part_view(
        tv_q,
        &[1, tni, tni],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        None,
    );
    let pv_q_rd = w.part_view(
        tv_q,
        &[1, tni, tni],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        Some(wire::PAD_ZERO),
    );
    let tv_k = w.view_3d(bufs.1 as u64, TypeTag::F32, dims.0, dims.1, dims.1);
    let pv_k_wr0 = w.part_view(
        tv_k,
        &[1, tni, tni],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        None,
    );
    let pv_k_rd = w.part_view(
        tv_k,
        &[1, tni, tni],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        Some(wire::PAD_ZERO),
    );
    (tv_k, [pv_q_wr, pv_q_rd, pv_k_wr0, pv_k_rd])
}

fn spd_loadg(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    pid_x: u64,
    tn: i64,
    tok0: u64,
) -> ([u64; 8], (usize, usize), u64) {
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
        unreachable!("expected SmallSpd");
    };
    let tni = tn as i32;
    let b_v = dim_val(w, spec, *batch);
    let d_v = dim_val(w, spec, *dim);
    let steps_v = dim_val(w, spec, *steps);
    let ridge_v = param_val(w, spec, *ridge_param);
    let tol_v = param_val(w, spec, *tol_param);
    let (c0, c1) = (w.const_i32(0), w.const_i32(1));
    let out_ty = WireType::Tile(TypeTag::F32, vec![1, tn, tn]);
    let tv_g = w.view_3d(*g_buf as u64, TypeTag::F32, b_v, d_v, d_v);
    let pv_g = w.part_view(
        tv_g,
        &[1, tni, tni],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        Some(wire::PAD_ZERO),
    );
    let (raw_g, tok1) = w.load_view(pv_g, &[pid_x, c0, c0], tok0, &out_ty, false, 1);
    (
        [b_v, d_v, steps_v, ridge_v, tol_v, raw_g, c0, c1],
        (*q_buf, *inv_buf),
        tok1,
    )
}

fn spd_mats(w: &mut BodyWriter<'_>, sym_g: u64, scalars: [u64; 3], d_v: u64, tn: i64) -> [u64; 3] {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![tn, tn]);
    let diag1 = emit_diag(w, d_v, tn);
    let inv_s_m = w.bcast_scalar(scalars[0], TypeTag::F32, &[tn, tn]);
    let sym_s = w.emit_binf(Opcode::MulF, sym_g, inv_s_m, &sq_ty);
    let tau_m = w.bcast_scalar(scalars[1], TypeTag::F32, &[tn, tn]);
    let g_plus = w.emit_binf(Opcode::AddF, sym_s, tau_m, &sq_ty);
    let s_mat = w.emit_select(diag1, g_plus, sym_s, &sq_ty);
    let z1 = w.zero_tile(DType::F32, &[tn, tn]);
    let q0_m = w.bcast_scalar(scalars[2], TypeTag::F32, &[tn, tn]);
    let q_init = w.emit_select(diag1, q0_m, z1, &sq_ty);
    [inv_s_m, s_mat, q_init]
}

fn spd_finish(
    w: &mut BodyWriter<'_>,
    tv_k: u64,
    q_inv: (u64, u64),
    pid_c0: (u64, u64),
    sc: &SpdConst,
    tok_end: u64,
) {
    let tni = sc.tn as i32;
    let sq_ty = WireType::Tile(TypeTag::F32, vec![sc.tn, sc.tn]);
    let out_ty = WireType::Tile(TypeTag::F32, vec![1, sc.tn, sc.tn]);
    let q_ft = w.emit_permute(q_inv.0, &[1, 0], &sq_ty);
    let k_hat = emit_tmm(w, q_ft, q_inv.0, sc.fast_mm, sc.tn);
    let k_inv = w.emit_binf(Opcode::MulF, k_hat, q_inv.1, &sq_ty);
    let k_3d = w.emit_reshape(k_inv, &out_ty);
    let pv_k_end = w.part_view(
        tv_k,
        &[1, tni, tni],
        TypeTag::F32,
        &wire::DTHREE,
        &wire::STHREE,
        None,
    );
    let _ = w.store_view(k_3d, pv_k_end, &[pid_c0.0, pid_c0.1, pid_c0.1], tok_end);
}

pub(super) fn emit_spd(w: &mut BodyWriter<'_>, spec: &KernelSpec, pid_x: u64, tok0: u64) {
    if !matches!(spec.pattern, Pattern::SmallSpd { .. }) {
        return;
    }
    let tn: i64 = if spec.schedule.bn <= 16 { 16 } else { 32 };
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let (g_in, bufs, tok1) = spd_loadg(w, spec, pid_x, tn, tok0);
    let (sym_g, z0, diag0) = spd_sanit(w, g_in[5], g_in[1], tn);
    let s = spd_scale(w, sym_g, (z0, diag0), g_in[1], g_in[3], tn);
    let (tv_k, pvs) = spd_pvs(w, bufs, (g_in[0], g_in[1]), tn as i32);

    // Keep `S` and `Q` in registers across the Newton-Schulz loop when
    // `fast_mm` (`markidis3`, `regs ~ 178`), eliminating 3 global loads and 1
    // global store per iteration. For `ozaki6` (`fast_mm = false`), stage `S`
    // and `Q` in L1-coherent buffers to preserve `local = 0 B`.
    let mats = spd_mats(w, sym_g, [s[3], s[5], s[6]], g_in[1], tn);
    let rsqrt_df = w.emit_unaryf(Opcode::Rsqrt, s[2], &f0d);
    let sc = SpdConst {
        d_v: g_in[1],
        f0: s[0],
        f1: s[1],
        f_half: w.const_f32(0.5),
        rsqrt_df,
        tol_v: g_in[4],
        fast_mm: spec.schedule.relax_fp,
        tn,
    };
    let (q_fin, tok_end) = spd_loop(
        w,
        pvs,
        [mats[1], mats[2], s[4]],
        [pid_x, g_in[6], g_in[7], g_in[2]],
        &sc,
        tok1,
    );
    spd_finish(w, tv_k, (q_fin, mats[0]), (pid_x, g_in[6]), &sc, tok_end);
}
