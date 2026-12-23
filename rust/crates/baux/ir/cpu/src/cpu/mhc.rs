//! CPU reference evaluators for Sinkhorn-Knopp 4x4 (`Sink4`) and mHC4 update
//! (`MhcUpd`).

use alloc::string::String;
use alloc::vec::Vec;

use super::super::uop::{Dim, MhcOp};
use super::eval::{Run, dim};

fn sink4_fwd(bufs: &mut [Vec<f32>], nt: usize, st: usize) {
    let m0 = &bufs[0];
    let lam = bufs[1][3].clamp(0.0, 1.0);
    let mut hres = alloc::vec![0.0f32; nt * 16];
    let mut hist_r = alloc::vec![0.0f32; st * nt * 16];
    let mut hist_c = alloc::vec![0.0f32; st * nt * 16];
    for ti in 0..nt {
        let mut m = [0.0f32; 16];
        m.copy_from_slice(&m0[ti * 16..ti * 16 + 16]);
        for k in 0..st {
            let mut r_mat = [0.0f32; 16];
            for r in 0..4 {
                let b = r * 4;
                let rs = (m[b] + m[b + 1] + m[b + 2] + m[b + 3]).max(1.0e-20);
                for c in 0..4 {
                    r_mat[b + c] = m[b + c] / rs;
                }
            }
            let off = (k * nt + ti) * 16;
            hist_r[off..off + 16].copy_from_slice(&r_mat);
            for c in 0..4 {
                let cs = (r_mat[c] + r_mat[4 + c] + r_mat[8 + c] + r_mat[12 + c]).max(1.0e-20);
                for r in 0..4 {
                    m[r * 4 + c] = r_mat[r * 4 + c] / cs;
                }
            }
            hist_c[off..off + 16].copy_from_slice(&m);
        }
        let one_m = 1.0 - lam;
        for i in 0..16 {
            let eye = if (i / 4) == (i % 4) { 1.0 } else { 0.0 };
            hres[ti * 16 + i] = lam * m[i] + one_m * eye;
        }
    }
    bufs[2] = hres;
    bufs[3] = hist_r;
    bufs[4] = hist_c;
}

fn sink4_step(xr: &[f32], yr: &[f32], yc: &[f32], dm: &mut [f32; 16]) {
    let mut dm_r = [0.0f32; 16];
    for c in 0..4 {
        let csum = (yr[c] + yr[4 + c] + yr[8 + c] + yr[12 + c]).max(1.0e-20);
        let cdot =
            yc[c] * dm[c] + yc[4 + c] * dm[4 + c] + yc[8 + c] * dm[8 + c] + yc[12 + c] * dm[12 + c];
        for r in 0..4 {
            dm_r[r * 4 + c] = (dm[r * 4 + c] - cdot) / csum;
        }
    }
    for r in 0..4 {
        let b = r * 4;
        let rsum = (xr[b] + xr[b + 1] + xr[b + 2] + xr[b + 3]).max(1.0e-20);
        let rdot = yr[b] * dm_r[b]
            + yr[b + 1] * dm_r[b + 1]
            + yr[b + 2] * dm_r[b + 2]
            + yr[b + 3] * dm_r[b + 3];
        for c in 0..4 {
            dm[b + c] = (dm_r[b + c] - rdot) / rsum;
        }
    }
}

fn sink4_bwd(bufs: &mut [Vec<f32>], nt: usize, st: usize) {
    let (dhres, m0, hist_r, hist_c) = (&bufs[0], &bufs[1], &bufs[3], &bufs[4]);
    let raw_lam = bufs[2][3];
    let in_range = if raw_lam > 0.0 && raw_lam < 1.0 {
        1.0f32
    } else {
        0.0f32
    };
    let lam = raw_lam.clamp(0.0, 1.0);
    let mut d_rmat = alloc::vec![0.0f32; nt * 16];
    let mut dlam = alloc::vec![0.0f32; nt];
    for (ti, dlam_i) in dlam.iter_mut().enumerate().take(nt) {
        let base = ti * 16;
        let fin_off = ((st - 1) * nt + ti) * 16;
        let mut dl = 0.0f32;
        let mut dm = [0.0f32; 16];
        for i in 0..16 {
            let eye = if (i / 4) == (i % 4) { 1.0 } else { 0.0 };
            let dh = dhres[base + i];
            dl += dh * (hist_c[fin_off + i] - eye);
            dm[i] = lam * dh;
        }
        *dlam_i = in_range * dl;
        for k in (0..st).rev() {
            let off = (k * nt + ti) * 16;
            let xr = if k == 0 {
                &m0[base..base + 16]
            } else {
                let po = ((k - 1) * nt + ti) * 16;
                &hist_c[po..po + 16]
            };
            sink4_step(xr, &hist_r[off..off + 16], &hist_c[off..off + 16], &mut dm);
        }
        for i in 0..16 {
            d_rmat[base + i] = dm[i] * m0[base + i];
        }
    }
    bufs[5] = d_rmat;
    bufs[6] = dlam;
}

pub(super) fn eval_sink4(
    run: &mut Run<'_>,
    tokens: Dim,
    steps: u32,
    backward: bool,
) -> Result<(), String> {
    let nt = dim(tokens, &run.spec.dims, run.env)?;
    let st = steps as usize;
    if !backward {
        sink4_fwd(run.bufs, nt, st);
    } else {
        sink4_bwd(run.bufs, nt, st);
    }
    Ok(())
}

fn mhc_fwd(bufs: &mut [Vec<f32>], nt: usize, nd: usize) {
    let d4 = nd * 4;
    let (st_in, br, hres, hpost) = (&bufs[0], &bufs[1], &bufs[2], &bufs[3]);
    let mut out = alloc::vec![0.0f32; nt * d4];
    for ti in 0..nt {
        let (sb, bb, hb, pb) = (ti * d4, ti * nd, ti * 16, ti * 4);
        for c in 0..nd {
            let s0 = st_in[sb + c];
            let s1 = st_in[sb + nd + c];
            let s2 = st_in[sb + 2 * nd + c];
            let s3 = st_in[sb + 3 * nd + c];
            let bv = br[bb + c];
            for i in 0..4 {
                let r = hb + i * 4;
                out[sb + i * nd + c] = hres[r] * s0
                    + hres[r + 1] * s1
                    + hres[r + 2] * s2
                    + hres[r + 3] * s3
                    + hpost[pb + i] * bv;
            }
        }
    }
    bufs[4] = out;
}

fn mhc_token(
    src: [&[f32]; 5],
    dst: &mut [f32],
    dbr: &mut [f32],
    nd: usize,
) -> ([f32; 4], [f32; 16]) {
    let [dout, st_in, br, hres, hpost] = src;
    let mut hp = [0.0f32; 4];
    let mut hr = [0.0f32; 16];
    for c in 0..nd {
        let (d0, d1, d2, d3) = (dout[c], dout[nd + c], dout[2 * nd + c], dout[3 * nd + c]);
        let bv = br[c];
        dbr[c] = hpost[0] * d0 + hpost[1] * d1 + hpost[2] * d2 + hpost[3] * d3;
        hp[0] += d0 * bv;
        hp[1] += d1 * bv;
        hp[2] += d2 * bv;
        hp[3] += d3 * bv;
        for j in 0..4 {
            dst[j * nd + c] =
                hres[j] * d0 + hres[4 + j] * d1 + hres[8 + j] * d2 + hres[12 + j] * d3;
            let sj = st_in[j * nd + c];
            hr[j] += d0 * sj;
            hr[4 + j] += d1 * sj;
            hr[8 + j] += d2 * sj;
            hr[12 + j] += d3 * sj;
        }
    }
    (hp, hr)
}

fn mhc_bwd(bufs: &mut [Vec<f32>], nt: usize, nd: usize) {
    let d4 = nd * 4;
    let mut dst = alloc::vec![0.0f32; nt * d4];
    let mut dbr = alloc::vec![0.0f32; nt * nd];
    let mut dhp = alloc::vec![0.0f32; nt * 4];
    let mut dhr = alloc::vec![0.0f32; nt * 16];
    for ti in 0..nt {
        let (sb, bb, hb, pb) = (ti * d4, ti * nd, ti * 16, ti * 4);
        let (hp, hr) = mhc_token(
            [
                &bufs[0][sb..sb + d4],
                &bufs[1][sb..sb + d4],
                &bufs[2][bb..bb + nd],
                &bufs[3][hb..hb + 16],
                &bufs[4][pb..pb + 4],
            ],
            &mut dst[sb..sb + d4],
            &mut dbr[bb..bb + nd],
            nd,
        );
        dhp[pb..pb + 4].copy_from_slice(&hp);
        dhr[hb..hb + 16].copy_from_slice(&hr);
    }
    bufs[5] = dst;
    bufs[6] = dbr;
    bufs[7] = dhp;
    bufs[8] = dhr;
}

fn mhc_combine(bufs: &mut [Vec<f32>], scalars: &[f32], nt: usize, nd: usize) {
    let d4 = nd * 4;
    let (d_res, d_dots, st_in, d_mix) = (&bufs[0], &bufs[1], &bufs[2], &bufs[3]);
    let (hpre, sc, d_sc) = (&bufs[4], &bufs[5], &bufs[6]);
    let neg_inv = scalars[0];
    let mut out = alloc::vec![0.0f32; nt * d4];
    for ti in 0..nt {
        let (sb, bb, pb) = (ti * d4, ti * nd, ti * 4);
        let sv = sc[ti];
        let alpha = neg_inv * d_sc[ti] * sv * sv * sv;
        for c in 0..nd {
            let dm = d_mix[bb + c];
            for s in 0..4 {
                let idx = sb + s * nd + c;
                out[idx] = d_res[idx] + d_dots[idx] + hpre[pb + s] * dm + alpha * st_in[idx];
            }
        }
    }
    bufs[7] = out;
}

pub(super) fn eval_mhcupd(
    run: &mut Run<'_>,
    tokens: Dim,
    d_sym: Dim,
    op: MhcOp,
) -> Result<(), String> {
    let nt = dim(tokens, &run.spec.dims, run.env)?;
    let nd = dim(d_sym, &run.spec.dims, run.env)?;
    match op {
        MhcOp::Fwd => mhc_fwd(run.bufs, nt, nd),
        MhcOp::Bwd => mhc_bwd(run.bufs, nt, nd),
        MhcOp::Pull => mhc_combine(run.bufs, run.scalars, nt, nd),
    }
    Ok(())
}
