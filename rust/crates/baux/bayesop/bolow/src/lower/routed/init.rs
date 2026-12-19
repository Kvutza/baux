//! Spherical weight initialization and static routing table uploads for MoE
//! and dense linear slots.

use alloc::vec;
use alloc::vec::Vec;

use super::route::RouteBatch;
use super::slots::{DenseSlots, MoeSlots, RouteTbl, SharedSlots};
use crate::lower::readout::{SplitRng, sphere_cols};
use crate::lower::update::init_cond;
use ::executor::target::{State, Target};
use semantics::real::Real;

const SWIGLU_VAR: f64 = 0.355_775_5;

pub fn init_slots<T: Target>(st: &mut State<T>, slot: DenseSlots) -> Result<(), T::Err> {
    init_cond(st, slot)
}

pub fn init_dense<T: Target>(
    st: &mut State<T>,
    rng: SplitRng,
    slot: DenseSlots,
    layers: u32,
) -> Result<SplitRng, T::Err> {
    let res_gain = (1.0 / Real::sqrt(2.0 * f64::from(layers.max(1)))) as f32;
    let col_norm = if slot.residual { res_gain } else { 1.0 };
    let (nrng, raw) = rng.normals((slot.in_dim as usize) * (slot.out_dim as usize), 1.0);
    let m = (slot.in_dim / slot.matrices.max(1)) as usize;
    let w = sphere_cols(raw, m, slot.out_dim as usize, col_norm);
    st.write_f32(slot.w, &w)?;
    init_slots(st, slot)?;
    Ok(nrng)
}

pub fn init_moe<T: Target>(
    st: &mut State<T>,
    rng: SplitRng,
    moe: MoeSlots,
    seq: u32,
    d_model: u32,
    layers: u32,
) -> Result<SplitRng, T::Err> {
    if let Some(mb) = moe.bufs {
        let r = (seq * moe.top_k) as usize;
        let ids: Vec<u32> = (0..r as u32).collect();
        st.write_u32(mb.id_tok, &ids)?;
    }

    let res_gain = 1.0 / Real::sqrt(2.0 * f64::from(layers.max(1)));
    let dn_norm = (res_gain / Real::sqrt(SWIGLU_VAR)) as f32;

    let (rng, gu_raw) = rng.normals(
        (moe.w_gu.in_dim as usize) * (moe.w_gu.out_dim as usize),
        1.0,
    );
    let (rng, dn_raw) = rng.normals(
        (moe.w_dn.in_dim as usize) * (moe.w_dn.out_dim as usize),
        1.0,
    );
    let gu_w = sphere_cols(gu_raw, d_model as usize, moe.w_gu.out_dim as usize, 1.0);
    let dn_w = sphere_cols(dn_raw, moe.ffn as usize, moe.w_dn.out_dim as usize, dn_norm);
    st.write_f32(moe.w_gu.w, &gu_w)?;
    st.write_f32(moe.w_dn.w, &dn_w)?;
    init_slots(st, moe.w_gu)?;
    init_slots(st, moe.w_dn)?;
    Ok(rng)
}

pub fn write_route<T: Target>(
    st: &mut State<T>,
    mb: super::slots::MoeBufs,
    route: &RouteBatch,
) -> Result<(), T::Err> {
    st.write_u32(mb.off, &route.off)?;
    st.write_u32(mb.tok, &route.tok)?;
    st.write_f32(mb.weights, &route.weights)?;
    st.write_u32(mb.tok_slots, &route.tok_slots)?;
    st.write_u32(mb.x_tidx, &route.x_tidx)?;
    st.write_u32(mb.r_tidx, &route.r_tidx)?;
    st.write_f32(mb.t_msk, &route.t_msk)
}

pub fn write_rtbl<T: Target>(
    st: &mut State<T>,
    rt: RouteTbl,
    t: u32,
    e: u32,
    top_k: u32,
) -> Result<(), T::Err> {
    let (bb, bc) = (rt.blk_b as usize, rt.blk_c as usize);
    let eu = e as usize;
    let tu = t as usize;
    let cb = bc * bb;
    let ecb = eu * cb;
    st.write_f32(rt.ones_ec, &vec![1.0f32; ecb])?;
    st.write_f32(rt.zero_eb, &vec![0.0f32; eu * bb])?;
    st.write_f32(rt.ones_be, &vec![1.0f32; bb * eu])?;
    st.write_f32(rt.zero_e, &vec![0.0f32; eu])?;

    let mut cb_t = Vec::with_capacity(cb);
    let mut cb_v = Vec::with_capacity(cb);
    for ci in 0..bc {
        for bi in 0..bb {
            let tp = bi * bc + ci;
            if tp < tu {
                cb_t.push(tp as u32);
                cb_v.push(1.0f32);
            } else {
                cb_t.push(0);
                cb_v.push(0.0f32);
            }
        }
    }
    st.write_u32(rt.cb_t, &cb_t)?;
    st.write_f32(rt.cb_v, &cb_v)?;

    let tok_b: Vec<u32> = (0..tu).map(|i| (i / bc) as u32).collect();
    let tok_c: Vec<u32> = (0..tu).map(|i| (i % bc) as u32).collect();
    st.write_u32(rt.tok_b, &tok_b)?;
    st.write_u32(rt.tok_c, &tok_c)?;

    let rt_t: Vec<u32> = (0..(tu * top_k as usize))
        .map(|i| (i / (top_k as usize)) as u32)
        .collect();
    st.write_u32(rt.rt_t, &rt_t)
}

pub fn init_shared<T: Target>(
    st: &mut State<T>,
    rng: SplitRng,
    sh: SharedSlots,
    layers: u32,
) -> Result<SplitRng, T::Err> {
    let res_gain = 1.0 / Real::sqrt(2.0 * f64::from(layers.max(1)));
    let dn_norm = (res_gain / Real::sqrt(SWIGLU_VAR)) as f32;
    let (rng, gu_raw) = rng.normals(
        (sh.w_sgu.in_dim as usize) * (sh.w_sgu.out_dim as usize),
        1.0,
    );
    let (rng, dn_raw) = rng.normals(
        (sh.w_sdn.in_dim as usize) * (sh.w_sdn.out_dim as usize),
        1.0,
    );
    let gu_w = sphere_cols(
        gu_raw,
        sh.w_sgu.in_dim as usize,
        sh.w_sgu.out_dim as usize,
        1.0,
    );
    let dn_w = sphere_cols(
        dn_raw,
        sh.w_sdn.in_dim as usize,
        sh.w_sdn.out_dim as usize,
        dn_norm,
    );
    st.write_f32(sh.w_sgu.w, &gu_w)?;
    st.write_f32(sh.w_sdn.w, &dn_w)?;
    init_slots(st, sh.w_sgu)?;
    init_slots(st, sh.w_sdn)?;
    Ok(rng)
}

pub fn init_router<T: Target>(
    st: &mut State<T>,
    rng: SplitRng,
    slot: DenseSlots,
) -> Result<SplitRng, T::Err> {
    let e = slot.out_dim;
    let rt_norm = if e > 1 {
        (1.0 / Real::sqrt(2.0 * Real::ln(f64::from(e)))) as f32
    } else {
        1.0
    };
    let (rng, raw) = rng.normals((slot.in_dim as usize) * (slot.out_dim as usize), 1.0);
    let w = sphere_cols(raw, slot.in_dim as usize, slot.out_dim as usize, rt_norm);
    st.write_f32(slot.w, &w)?;
    init_slots(st, slot)?;
    Ok(rng)
}
