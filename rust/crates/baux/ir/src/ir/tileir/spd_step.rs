//! Newton-Schulz iteration step and Ozaki/Markidis FP32 matmul for `SmallSpd`.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, ReduceOp};
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

pub(super) struct SpdConst {
    pub(super) d_v: u64,
    pub(super) f0: u64,
    pub(super) f1: u64,
    pub(super) f_half: u64,
    pub(super) rsqrt_df: u64,
    pub(super) tol_v: u64,
    pub(super) fast_mm: bool,
    pub(super) tn: i64,
}

pub(super) fn emit_diag(w: &mut BodyWriter<'_>, d_v: u64, tn: i64) -> u64 {
    let i32_1d = WireType::Tile(TypeTag::I32, vec![tn]);
    let i32_sq = WireType::Tile(TypeTag::I32, vec![tn, tn]);
    let iota = w.emit_iota(tn);
    let d_1d = w.bcast_scalar(d_v, TypeTag::I32, &[tn]);
    let in_d = w.emit_cmpi(wire::PRED_LT, iota, d_1d, &[tn]);
    let neg1 = w.splat_i32(-1, &[tn]);
    let r_ok = w.emit_select(in_d, iota, neg1, &i32_1d);
    let r_col = w.emit_reshape(r_ok, &WireType::Tile(TypeTag::I32, vec![tn, 1]));
    let c_row = w.emit_reshape(iota, &WireType::Tile(TypeTag::I32, vec![1, tn]));
    let r_idx = w.emit_bcast(r_col, &i32_sq);
    let c_idx = w.emit_bcast(c_row, &i32_sq);
    w.emit_cmpi(wire::PRED_EQ, r_idx, c_idx, &[tn, tn])
}

fn tmm_ozaki(w: &mut BodyWriter<'_>, slices: [u64; 6], z: u64, tn: i64) -> u64 {
    let [a_hi, b_hi, a_md, b_md, a_r1, b_r1] = slices;
    let sq_ty = WireType::Tile(TypeTag::F32, vec![tn, tn]);
    let tf_ty = WireType::Tile(TypeTag::TF32, vec![tn, tn]);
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

/// Exact 24-bit IEEE-754 FP32 matrix multiply via 3-slice TF32 Ozaki splitting
/// (`fast == false`, 6 `mma.tf32` ops) or 2-slice Markidis splitting
/// (`fast == true` when `spec.schedule.relax_fp`, 3 `mma.tf32` ops). Default
/// `ozaki6` eliminates 10-bit TF32 cancellation inside `[tn, tn]` SRAM
/// `spd_tiny` on ill-conditioned Gram and duplicate-neighbor Kriging matrices
/// (`cond >= 1e4`) across `sm_80`/`sm_90`/`sm_100`.
pub(super) fn emit_tmm(w: &mut BodyWriter<'_>, a: u64, b: u64, fast: bool, tn: i64) -> u64 {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![tn, tn]);
    let tf_ty = WireType::Tile(TypeTag::TF32, vec![tn, tn]);
    let a_hi = w.emit_ftof(a, &tf_ty);
    let b_hi = w.emit_ftof(b, &tf_ty);
    let a_hi_f = w.emit_ftof(a_hi, &sq_ty);
    let b_hi_f = w.emit_ftof(b_hi, &sq_ty);
    let a_r1 = w.emit_binf(Opcode::SubF, a, a_hi_f, &sq_ty);
    let b_r1 = w.emit_binf(Opcode::SubF, b, b_hi_f, &sq_ty);
    let a_md = w.emit_ftof(a_r1, &tf_ty);
    let b_md = w.emit_ftof(b_r1, &tf_ty);
    let z = w.zero_tile(DType::F32, &[tn, tn]);
    if fast {
        let c0 = w.emit_mmaf(a_hi, b_md, z, &sq_ty);
        let c1 = w.emit_mmaf(a_md, b_hi, c0, &sq_ty);
        return w.emit_mmaf(a_hi, b_hi, c1, &sq_ty);
    }
    tmm_ozaki(w, [a_hi, b_hi, a_md, b_md, a_r1, b_r1], z, tn)
}

fn spd_syma(w: &mut BodyWriter<'_>, q: u64, s: u64, sc: &SpdConst) -> u64 {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![sc.tn, sc.tn]);
    // Preserve unsymmetrized `Q` (matching `cpu.rs` and `metal.rs`):
    // orthogonal gauge drift `Q = U S^{-1/2}` leaves both `Q S Q^T = I`
    // and `Q^T Q = S^{-1}` invariant, whereas symmetrizing `Q` couples
    // `lambda_min^{-1/2}` into `lambda_max^{-1/2}` by `~sqrt(cond)/2`
    // per step and diverges on ill-conditioned Gram/Kriging matrices.
    let t = emit_tmm(w, q, s, sc.fast_mm, sc.tn);
    let q_t = w.emit_permute(q, &[1, 0], &sq_ty);
    let a = emit_tmm(w, t, q_t, sc.fast_mm, sc.tn);
    let at = w.emit_permute(a, &[1, 0], &sq_ty);
    let a_sum = w.emit_binf(Opcode::AddF, a, at, &sq_ty);
    let h_l = w.splat_f32(0.5, &[sc.tn, sc.tn]);
    w.emit_binf(Opcode::MulF, h_l, a_sum, &sq_ty)
}

fn spd_norms(w: &mut BodyWriter<'_>, sym_a: u64, sc: &SpdConst) -> [u64; 4] {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![sc.tn, sc.tn]);
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let a_abs = w.emit_unaryf(Opcode::AbsF, sym_a, &sq_ty);
    let a_l1 = w.emit_reduce(a_abs, 1, &[sc.tn], ReduceOp::Sum, DType::F32);
    let a_inf = w.emit_reduce(a_l1, 0, &[], ReduceOp::Max, DType::F32);
    let a_sq_m = w.emit_binf(Opcode::MulF, sym_a, sym_a, &sq_ty);
    let a_sq_r = w.emit_reduce(a_sq_m, 1, &[sc.tn], ReduceOp::Sum, DType::F32);
    let a_sq = w.emit_reduce(a_sq_r, 0, &[], ReduceOp::Sum, DType::F32);
    let a_pos = w.emit_binf(Opcode::MaxF, a_sq, sc.f0, &f0d);
    let a_frob = w.emit_unaryf(Opcode::Sqrt, a_pos, &f0d);

    let d_m1 = emit_diag(w, sc.d_v, sc.tn);
    let o_l = w.splat_f32(1.0, &[sc.tn, sc.tn]);
    let sym_m1 = w.emit_binf(Opcode::SubF, sym_a, o_l, &sq_ty);
    let diff = w.emit_select(d_m1, sym_m1, sym_a, &sq_ty);
    let e_sq_m = w.emit_binf(Opcode::MulF, diff, diff, &sq_ty);
    let e_sq_r = w.emit_reduce(e_sq_m, 1, &[sc.tn], ReduceOp::Sum, DType::F32);
    let e_sq = w.emit_reduce(e_sq_r, 0, &[], ReduceOp::Sum, DType::F32);
    [a_inf, a_sq, a_frob, e_sq]
}

fn spd_finite(w: &mut BodyWriter<'_>, a_inf: u64, a_sq: u64, e_sq: u64) -> u64 {
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let i1_0d = WireType::Tile(TypeTag::I1, Vec::new());
    let f_inf = w.const_f32(f32::INFINITY);
    let abs_ainf = w.emit_unaryf(Opcode::AbsF, a_inf, &f0d);
    let abs_asq = w.emit_unaryf(Opcode::AbsF, a_sq, &f0d);
    let abs_esq = w.emit_unaryf(Opcode::AbsF, e_sq, &f0d);
    let ainf_ok = w.emit_cmpf(wire::PRED_LT, abs_ainf, f_inf, &[]);
    let asq_ok = w.emit_cmpf(wire::PRED_LT, abs_asq, f_inf, &[]);
    let esq_ok = w.emit_cmpf(wire::PRED_LT, abs_esq, f_inf, &[]);
    let fin_ab = w.emit_andi(ainf_ok, asq_ok, &i1_0d);
    w.emit_andi(fin_ab, esq_ok, &i1_0d)
}

fn spd_eta(w: &mut BodyWriter<'_>, norms: [u64; 4], sc: &SpdConst) -> u64 {
    let [a_inf, a_sq, a_frob, e_sq] = norms;
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let e_pos = w.emit_binf(Opcode::MaxF, e_sq, sc.f0, &f0d);
    let ef = w.emit_unaryf(Opcode::Sqrt, e_pos, &f0d);
    let one_ef = w.emit_binf(Opcode::AddF, sc.f1, ef, &f0d);
    let ub_fe = w.emit_binf(Opcode::MinF, a_frob, one_ef, &f0d);
    let ub = w.emit_binf(Opcode::MinF, a_inf, ub_fe, &f0d);
    let denom = w.emit_binf(Opcode::MaxF, sc.f1, ub, &f0d);
    let eta_raw = w.emit_binf(Opcode::DivF, sc.f_half, denom, &f0d);
    let rms = w.emit_binf(Opcode::MulF, ef, sc.rsqrt_df, &f0d);
    let done = w.emit_cmpf(wire::PRED_LE, rms, sc.tol_v, &[]);
    let tol_pos = w.emit_cmpf(wire::PRED_GT, sc.tol_v, sc.f0, &[]);
    let step_fin = spd_finite(w, a_inf, a_sq, e_sq);
    let eta_fin = w.emit_select(step_fin, eta_raw, sc.f0, &f0d);
    let eta_chk = w.emit_select(done, sc.f0, eta_fin, &f0d);
    w.emit_select(tol_pos, eta_chk, eta_fin, &f0d)
}

pub(super) fn spd_step(w: &mut BodyWriter<'_>, q: u64, s: u64, q2: u64, sc: &SpdConst) -> u64 {
    let sq_ty = WireType::Tile(TypeTag::F32, vec![sc.tn, sc.tn]);
    let f0d = WireType::Tile(TypeTag::F32, Vec::new());
    let sym_a = spd_syma(w, q, s, sc);
    let norms = spd_norms(w, sym_a, sc);
    let eta = spd_eta(w, norms, sc);
    let eta_sq = w.bcast_scalar(eta, TypeTag::F32, &[sc.tn, sc.tn]);
    let z_sq = w.zero_tile(DType::F32, &[sc.tn, sc.tn]);
    let active_sq = w.emit_cmpf(wire::PRED_GT, eta_sq, z_sq, &[sc.tn, sc.tn]);

    // `M = I_d - eta * (sym_a - I_d) = (1 + eta) * I_d - eta * sym_a`.
    let neg_eta = w.emit_binf(Opcode::SubF, sc.f0, eta, &f0d);
    let one_plus = w.emit_binf(Opcode::AddF, sc.f1, eta, &f0d);
    let neg_m = w.bcast_scalar(neg_eta, TypeTag::F32, &[sc.tn, sc.tn]);
    let scaled = w.emit_binf(Opcode::MulF, neg_m, sym_a, &sq_ty);
    let d_m2 = emit_diag(w, sc.d_v, sc.tn);
    let op_m = w.bcast_scalar(one_plus, TypeTag::F32, &[sc.tn, sc.tn]);
    let m_diag = w.emit_binf(Opcode::AddF, op_m, scaled, &sq_ty);
    let m_mat = w.emit_select(d_m2, m_diag, scaled, &sq_ty);

    let q_cand = emit_tmm(w, m_mat, q2, sc.fast_mm, sc.tn);
    let inf_l = w.splat_f32(f32::INFINITY, &[sc.tn, sc.tn]);
    let q_abs = w.emit_unaryf(Opcode::AbsF, q_cand, &sq_ty);
    let q_fin = w.emit_cmpf(wire::PRED_LT, q_abs, inf_l, &[sc.tn, sc.tn]);
    let i1_sq = WireType::Tile(TypeTag::I1, vec![sc.tn, sc.tn]);
    let take = w.emit_andi(active_sq, q_fin, &i1_sq);
    w.emit_select(take, q_cand, q2, &sq_ty)
}
