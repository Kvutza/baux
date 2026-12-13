//! CPU reference evaluator for small SPD matrix whitener and inverse
//! (`SmallSpd`).

use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::Dim;
use super::eval::{Run, dim};
use baux_semantics::real::Real;

fn matmul(a: &[f32], b: &[f32], out: &mut [f32], d: usize, trans_b: bool) {
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0.0f32;
            for k in 0..d {
                let bv = if trans_b { b[j * d + k] } else { b[k * d + j] };
                acc += a[i * d + k] * bv;
            }
            out[i * d + j] = acc;
        }
    }
}

fn spd_init(g_slice: &[f32], d: usize, ridge: f32) -> (Vec<f32>, Vec<f32>, f32, f32) {
    let dd = d * d;
    let mut s = alloc::vec![0.0f32; dd];
    let (mut tr, mut inf_g, mut sq_g) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..d {
        let mut rl1 = 0.0f32;
        for j in 0..d {
            let v = 0.5 * (g_slice[i * d + j] + g_slice[j * d + i]);
            let v = if v.is_finite() {
                v
            } else if i == j {
                1.0
            } else {
                0.0
            };
            s[i * d + j] = v;
            rl1 += <f32 as Real>::abs(v);
            sq_g += v * v;
            if i == j && v > 0.0 {
                tr += v;
            }
        }
        if rl1 > inf_g {
            inf_g = rl1;
        }
    }
    let df = <f32 as Real>::from_idx(d.max(1));
    let scale = if inf_g > 1.0e-24 { inf_g } else { 1.0 };
    let inv_s = 1.0 / scale;
    let rsqrt_s = 1.0 / <f32 as Real>::sqrt(scale);
    let tr_s = tr * inv_s;
    let tau = (ridge * (tr_s / df)).max(1.0e-9);
    let u_inf = inf_g * inv_s + tau;
    let sq_s = sq_g * inv_s * inv_s;
    let u_frob = <f32 as Real>::sqrt((sq_s + 2.0 * tau * tr_s + df * tau * tau).max(0.0));
    let q0 = 1.0 / <f32 as Real>::sqrt(u_inf.min(u_frob).max(1.0e-12));
    for v in &mut s {
        *v *= inv_s;
    }
    let mut q = alloc::vec![0.0f32; dd];
    for i in 0..d {
        s[i * d + i] += tau;
        q[i * d + i] = q0;
    }
    (s, q, inv_s, rsqrt_s)
}

fn spd_sym(a: &[f32], t: &mut [f32], d: usize) -> (f32, f32, f32) {
    let (mut a_inf, mut a_sq, mut e_sq) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..d {
        let mut rl1 = 0.0f32;
        for j in 0..d {
            let sv = 0.5 * (a[i * d + j] + a[j * d + i]);
            t[i * d + j] = sv;
            rl1 += <f32 as Real>::abs(sv);
            a_sq += sv * sv;
            let ev = sv - if i == j { 1.0 } else { 0.0 };
            e_sq += ev * ev;
        }
        if rl1 > a_inf {
            a_inf = rl1;
        }
    }
    (a_inf, a_sq, e_sq)
}

fn spd_step(
    s: &[f32],
    q: &mut [f32],
    t: &mut [f32],
    a: &mut [f32],
    m: &mut [f32],
    d: usize,
    tol: f32,
) -> bool {
    matmul(q, s, t, d, false);
    matmul(t, q, a, d, true);
    let (a_inf, a_sq, e_sq) = spd_sym(a, t, d);
    let df = <f32 as Real>::from_idx(d.max(1));
    let ef = <f32 as Real>::sqrt(e_sq.max(0.0));
    let rms = ef / <f32 as Real>::sqrt(df);
    if tol > 0.0 && rms <= tol {
        return true;
    }
    let ub = a_inf.min(<f32 as Real>::sqrt(a_sq.max(0.0)).min(1.0 + ef));
    let eta = if a_inf.is_finite() && a_sq.is_finite() && e_sq.is_finite() {
        0.5 / ub.max(1.0)
    } else {
        0.0
    };
    for i in 0..d {
        for j in 0..d {
            let eye = if i == j { 1.0 } else { 0.0 };
            m[i * d + j] = eye - eta * (t[i * d + j] - eye);
        }
    }
    matmul(m, q, t, d, false);
    q.copy_from_slice(t);
    false
}

fn spd_finish(
    q: &[f32],
    q_out: &mut [f32],
    inv_out: &mut [f32],
    d: usize,
    inv_s: f32,
    rsqrt_s: f32,
) {
    for i in 0..d {
        for j in 0..d {
            let mut acc = 0.0f32;
            for k in 0..d {
                acc += q[k * d + i] * q[k * d + j];
            }
            q_out[i * d + j] = q[i * d + j] * rsqrt_s;
            inv_out[i * d + j] = acc * inv_s;
        }
    }
}

pub(super) fn eval_spd(
    run: &mut Run<'_>,
    sizes: [Dim; 3],
    idx: [usize; 3],
    params: [usize; 2],
) -> Result<(), String> {
    let [batch, dim_sym, steps_sym] = sizes;
    let [g_buf, q_buf, inv_buf] = idx;
    let [ridge_param, tol_param] = params;
    let nb = dim(batch, &run.spec.dims, run.env)?;
    let d = dim(dim_sym, &run.spec.dims, run.env)?;
    let steps = dim(steps_sym, &run.spec.dims, run.env)?;
    let (ridge, tol) = (run.scalars[ridge_param], run.scalars[tol_param]);
    let dd = d * d;
    let mut q_all = alloc::vec![0.0f32; nb * dd];
    let mut inv_all = alloc::vec![0.0f32; nb * dd];
    let g_src = &run.bufs[g_buf];
    let mut t = alloc::vec![0.0f32; dd];
    let mut a = alloc::vec![0.0f32; dd];
    let mut m = alloc::vec![0.0f32; dd];
    for b in 0..nb {
        let off = b * dd;
        let (s, mut q, inv_s, rsqrt_s) = spd_init(&g_src[off..off + dd], d, ridge);
        for _ in 0..steps {
            if spd_step(&s, &mut q, &mut t, &mut a, &mut m, d, tol) {
                break;
            }
        }
        spd_finish(
            &q,
            &mut q_all[off..off + dd],
            &mut inv_all[off..off + dd],
            d,
            inv_s,
            rsqrt_s,
        );
    }
    run.bufs[q_buf] = q_all;
    run.bufs[inv_buf] = inv_all;
    Ok(())
}
