//! `MhcOp::Bwd` backward pass emitter for `Pattern::MhcUpd`.

use alloc::vec;
use alloc::vec::Vec;

use super::super::uop::{DType, KernelSpec, ReduceOp};
use super::pool::WireType;
use super::wire::{self, Opcode, TypeTag};
use super::writer::BodyWriter;

const HP_SH: [i64; 2] = [wire::DYNAMIC_DIM, 4];
const HP_ST: [i64; 2] = [4, 1];
const HR_SH: [i64; 3] = [wire::DYNAMIC_DIM, 4, 4];
const HR_ST: [i64; 3] = [16, 4, 1];

struct BwdViews {
    do_dt: DType,
    st_dt: DType,
    br_dt: DType,
    dst_dt: DType,
    dbr_dt: DType,
    pv_do: u64,
    pv_st: u64,
    pv_br: u64,
    pv_hr: u64,
    pv_hp: u64,
    pv_dst: u64,
    pv_dbr: u64,
    pv_dhp: u64,
    pv_dhr: u64,
}

fn pv_3d(w: &mut BodyWriter<'_>, buf: u64, dt: DType, dims: [u64; 3], pad: Option<u8>) -> u64 {
    let tag = wire::dtype_tag(dt);
    let tv = w.view_3d(buf, tag, dims[0], dims[1], dims[2]);
    w.part_view(tv, &[8, 1, 128], tag, &wire::D3, &wire::S3, pad)
}

fn pv_2d(w: &mut BodyWriter<'_>, buf: u64, dt: DType, dims: (u64, u64), pad: Option<u8>) -> u64 {
    let tag = wire::dtype_tag(dt);
    let tv = w.view_2d(buf, tag, dims.0, dims.1);
    w.part_view(tv, &[8, 128], tag, &wire::D2, &wire::S2, pad)
}

fn bwd_views(w: &mut BodyWriter<'_>, spec: &KernelSpec, td_v: (u64, u64), c4: u64) -> BwdViews {
    let pad = Some(wire::PAD_ZERO);
    let d3 = [td_v.0, c4, td_v.1];
    let (do_dt, st_dt, br_dt) = (spec.bufs[0].dtype, spec.bufs[1].dtype, spec.bufs[2].dtype);
    let (dst_dt, dbr_dt) = (spec.bufs[5].dtype, spec.bufs[6].dtype);
    let tv_hr = w.tensor_view(3, TypeTag::F32, &HR_SH, &HR_ST, &[td_v.0], &[]);
    let tv_hp = w.tensor_view(4, TypeTag::F32, &HP_SH, &HP_ST, &[td_v.0], &[]);
    let tv_dhp = w.tensor_view(7, TypeTag::F32, &HP_SH, &HP_ST, &[td_v.0], &[]);
    let tv_dhr = w.tensor_view(8, TypeTag::F32, &HR_SH, &HR_ST, &[td_v.0], &[]);
    BwdViews {
        do_dt,
        st_dt,
        br_dt,
        dst_dt,
        dbr_dt,
        pv_do: pv_3d(w, 0, do_dt, d3, pad),
        pv_st: pv_3d(w, 1, st_dt, d3, pad),
        pv_br: pv_2d(w, 2, br_dt, td_v, pad),
        pv_hr: w.part_view(tv_hr, &[8, 1, 1], TypeTag::F32, &HR_SH, &HR_ST, pad),
        pv_hp: w.part_view(tv_hp, &[8, 1], TypeTag::F32, &HP_SH, &HP_ST, pad),
        pv_dst: pv_3d(w, 5, dst_dt, d3, None),
        pv_dbr: pv_2d(w, 6, dbr_dt, td_v, None),
        pv_dhp: w.part_view(tv_dhp, &[8, 1], TypeTag::F32, &HP_SH, &HP_ST, None),
        pv_dhr: w.part_view(tv_dhr, &[8, 1, 1], TypeTag::F32, &HR_SH, &HR_ST, None),
    }
}

fn bwd_loadh(
    w: &mut BodyWriter<'_>,
    v: &BwdViews,
    pid_x: u64,
    ci: [u64; 4],
    tok0: u64,
) -> ([u64; 4], [u64; 16], u64) {
    let v_hp = WireType::Tile(TypeTag::F32, vec![8, 1]);
    let v_hr = WireType::Tile(TypeTag::F32, vec![8, 1, 1]);
    let mut tok = tok0;
    let mut hp_v = [0u64; 4];
    for i in 0..4 {
        let (val, nt) = w.load_view(v.pv_hp, &[pid_x, ci[i]], tok, &v_hp, false, 0);
        hp_v[i] = val;
        tok = nt;
    }
    let mut hr_v = [0u64; 16];
    for i in 0..4 {
        for j in 0..4 {
            let (raw, nt) = w.load_view(v.pv_hr, &[pid_x, ci[i], ci[j]], tok, &v_hr, false, 0);
            hr_v[i * 4 + j] = w.emit_reshape(raw, &v_hp);
            tok = nt;
        }
    }
    (hp_v, hr_v, tok)
}

fn bwd_dst(
    w: &mut BodyWriter<'_>,
    v: &BwdViews,
    dv: &[u64; 4],
    hr_v: &[u64; 16],
    pos: (u64, u64, [u64; 4]),
    it: &[u64],
    mut lt: u64,
) -> ([u64; 16], u64) {
    let (pid_x, cb, ci) = pos;
    let t2 = WireType::Tile(TypeTag::F32, vec![8, 128]);
    let v_acc = WireType::Tile(TypeTag::F32, vec![8]);
    let st_tag = wire::dtype_tag(v.st_dt);
    let st_t3 = WireType::Tile(st_tag, vec![8, 1, 128]);
    let st_t2 = WireType::Tile(st_tag, vec![8, 128]);
    let dst_t3 = WireType::Tile(wire::dtype_tag(v.dst_dt), vec![8, 1, 128]);
    let mut hr_nxt = [0u64; 16];
    for j in 0..4 {
        let h0 = w.emit_bcast(hr_v[j], &t2);
        let mut oj = w.emit_binf(Opcode::MulF, h0, dv[0], &t2);
        for i in 1..4 {
            let hij = w.emit_bcast(hr_v[i * 4 + j], &t2);
            oj = w.emit_fma(hij, dv[i], oj, &t2);
        }
        let oj_cast = w.cast_from(oj, v.dst_dt, &[8, 128]);
        let oj3 = w.emit_reshape(oj_cast, &dst_t3);
        lt = w.store_view(oj3, v.pv_dst, &[pid_x, ci[j], cb], lt);

        let (sj3, nt) = w.load_view(v.pv_st, &[pid_x, ci[j], cb], lt, &st_t3, false, 0);
        let sj_raw = w.emit_reshape(sj3, &st_t2);
        let sj = w.cast_f32(sj_raw, v.st_dt, &[8, 128]);
        lt = nt;
        for i in 0..4 {
            let pr = w.emit_binf(Opcode::MulF, dv[i], sj, &t2);
            let rd = w.emit_reduce(pr, 1, &[8], ReduceOp::Sum, DType::F32);
            hr_nxt[i * 4 + j] = w.emit_binf(Opcode::AddF, it[4 + i * 4 + j], rd, &v_acc);
        }
    }
    (hr_nxt, lt)
}

fn bwd_dbr(
    w: &mut BodyWriter<'_>,
    v: &BwdViews,
    dv: &[u64; 4],
    hp_v: &[u64; 4],
    idx: (u64, u64),
    lt: u64,
) -> u64 {
    let t2 = WireType::Tile(TypeTag::F32, vec![8, 128]);
    let hp0 = w.emit_bcast(hp_v[0], &t2);
    let mut dbr = w.emit_binf(Opcode::MulF, hp0, dv[0], &t2);
    for i in 1..4 {
        let hpb = w.emit_bcast(hp_v[i], &t2);
        dbr = w.emit_fma(hpb, dv[i], dbr, &t2);
    }
    let dbr_out = w.cast_from(dbr, v.dbr_dt, &[8, 128]);
    w.store_view(dbr_out, v.pv_dbr, &[idx.0, idx.1], lt)
}

fn bwd_step(
    w: &mut BodyWriter<'_>,
    v: &BwdViews,
    hp_v: &[u64; 4],
    hr_v: &[u64; 16],
    pos: (u64, u64, [u64; 4]),
    it: &[u64],
) -> Vec<u64> {
    let (pid_x, cb, ci) = pos;
    let t2 = WireType::Tile(TypeTag::F32, vec![8, 128]);
    let v_acc = WireType::Tile(TypeTag::F32, vec![8]);
    let do_tag = wire::dtype_tag(v.do_dt);
    let do_t3 = WireType::Tile(do_tag, vec![8, 1, 128]);
    let do_t2 = WireType::Tile(do_tag, vec![8, 128]);
    let br_t2 = WireType::Tile(wire::dtype_tag(v.br_dt), vec![8, 128]);
    let mut lt = it[20];
    let mut dv = [0u64; 4];
    for i in 0..4 {
        let (raw, nt) = w.load_view(v.pv_do, &[pid_x, ci[i], cb], lt, &do_t3, false, 0);
        let r2 = w.emit_reshape(raw, &do_t2);
        dv[i] = w.cast_f32(r2, v.do_dt, &[8, 128]);
        lt = nt;
    }
    let (br_raw, nt) = w.load_view(v.pv_br, &[pid_x, cb], lt, &br_t2, false, 0);
    let br = w.cast_f32(br_raw, v.br_dt, &[8, 128]);
    lt = bwd_dbr(w, v, &dv, hp_v, (pid_x, cb), nt);

    let mut next = Vec::with_capacity(21);
    for i in 0..4 {
        let pr = w.emit_binf(Opcode::MulF, dv[i], br, &t2);
        let rd = w.emit_reduce(pr, 1, &[8], ReduceOp::Sum, DType::F32);
        next.push(w.emit_binf(Opcode::AddF, it[i], rd, &v_acc));
    }
    let (hr_nxt, lt) = bwd_dst(w, v, &dv, hr_v, pos, it, lt);
    next.extend_from_slice(&hr_nxt);
    next.push(lt);
    next
}

pub(super) fn mhc_bwd(
    w: &mut BodyWriter<'_>,
    spec: &KernelSpec,
    td_v: (u64, u64),
    ci: [u64; 4],
    c4: u64,
    pid_x: u64,
    tok0: u64,
) {
    let v_hp = WireType::Tile(TypeTag::F32, vec![8, 1]);
    let v_hr = WireType::Tile(TypeTag::F32, vec![8, 1, 1]);
    let v_acc = WireType::Tile(TypeTag::F32, vec![8]);
    let i32_0d = WireType::Tile(TypeTag::I32, Vec::new());
    let v = bwd_views(w, spec, td_v, c4);
    let (hp_v, hr_v, tok) = bwd_loadh(w, &v, pid_x, ci, tok0);

    let z8 = w.zero_tile(DType::F32, &[8]);
    let mut init: Vec<(u64, WireType)> = Vec::with_capacity(21);
    for _ in 0..20 {
        init.push((z8, v_acc.clone()));
    }
    init.push((tok, WireType::Token));
    let c128 = w.const_i32(128);
    let n_cb = w.emit_divi(td_v.1, c128, wire::ROUND_POSINF, &i32_0d);
    let fin = w.emit_for(ci[0], n_cb, ci[1], &init, |w, cb, it| {
        bwd_step(w, &v, &hp_v, &hr_v, (pid_x, cb, ci), it)
    });

    let mut st_tok = fin[20];
    for i in 0..4 {
        let v2 = w.emit_reshape(fin[i], &v_hp);
        st_tok = w.store_view(v2, v.pv_dhp, &[pid_x, ci[i]], st_tok);
    }
    for i in 0..4 {
        for j in 0..4 {
            let v3 = w.emit_reshape(fin[4 + i * 4 + j], &v_hr);
            st_tok = w.store_view(v3, v.pv_dhr, &[pid_x, ci[i], ci[j]], st_tok);
        }
    }
}
