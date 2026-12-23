//! Stage 3 Oracle Probe: Chained Single-Hop Bayesian Operator Transport (`vi =
//! 6 -> 0`) via Statistical Linear Regression (SLR; García-Fernández, Svensson
//! & Särkkä, IEEE TAC 2017) + exact existing BO-EP local nonlinear inversions
//! (`em_pisa`, `boep_cell`, `boep_rcell`, `em_router_tgt`) + `mHC-4` 4-stream
//! linear factor algebra. Strictly ZERO `W^T`, ZERO autograd, ZERO finite
//! differences.

use super::super::*;
use super::oracle::{cholesky_solve, cross_f32, gemm_f32, global_ridge, to_half};
use crate::moe::bayes_op::state::metal_src;
use baux::semantics::abi::{EmArg, GemmArg};
use metal::objc::rc::autoreleasepool;
use rayon::prelude::*;

const WAKE_METAL: &str = include_str!("../../wake.metal");

#[derive(Clone, Copy, PartialEq, Eq)]
enum MoeMode {
    SharedOnly,
    SharedAndRouted,
    FullDecomp,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Solver {
    CholF64,
    CholF32,
    NsDiag(usize),
}

#[derive(Clone, Copy)]
struct ChainCfg {
    mode: MoeMode,
    ridge: f64,
    solver: Solver,
    name: &'static str,
}

pub(super) struct ChainOut {
    pub(super) battn: Vec<Vec<f32>>,
    pub(super) xout: Vec<Vec<f32>>,
    pub(super) bmoe: Vec<Vec<f32>>,
    pub(super) xsdown: Vec<Vec<f32>>,
    pub(super) x0: Vec<f32>,
}

fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        d += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na > 0.0 && nb > 0.0 {
        d / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    }
}

fn emb_cos(pred: &[f32], gold: &[f32], toks: &[u32], d: usize) -> f64 {
    let mut map: std::collections::HashMap<u32, (Vec<f64>, Vec<f64>)> =
        std::collections::HashMap::new();
    for (r, &tok) in toks.iter().enumerate() {
        let e = map
            .entry(tok)
            .or_insert_with(|| (vec![0.0; d], vec![0.0; d]));
        let base = r * d;
        for c in 0..d {
            e.0[c] += f64::from(pred[base + c]);
            e.1[c] += f64::from(gold[base + c]);
        }
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (p, g) in map.values() {
        for c in 0..d {
            dot += p[c] * g[c];
            na += p[c] * p[c];
            nb += g[c] * g[c];
        }
    }
    if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        0.0
    }
}

/// Diagonal-equilibrated Newton-Schulz inverse (`D^{-1/2} A D^{-1/2}`, `Y_0 =
/// (1/||M||_F) I`) matching CUDA `sm_80` FP32/TF32 GPU precision.
fn ns_diag(rt: &Runtime, a: &[f64], n: usize, iters: usize) -> Result<Vec<f64>, String> {
    let inv_s: Vec<f32> = (0..n)
        .map(|i| (a[i * n + i].max(1.0e-12) as f32).sqrt().recip())
        .collect();
    let mut m = vec![0.0f32; n * n];
    let mut fq = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let v = (a[i * n + j] as f32) * inv_s[i] * inv_s[j];
            m[i * n + j] = v;
            fq += f64::from(v) * f64::from(v);
        }
    }
    let inv_f = (fq.sqrt().max(1.0e-12) as f32).recip();
    let mut y = vec![0.0f32; n * n];
    for i in 0..n {
        y[i * n + i] = inv_f;
    }
    for _ in 0..iters {
        let mut ay = gemm_f32(rt, &m, &y, n, n, n)?;
        for i in 0..n {
            for j in 0..n {
                ay[i * n + j] = if i == j {
                    2.0 - ay[i * n + j]
                } else {
                    -ay[i * n + j]
                };
            }
        }
        y = gemm_f32(rt, &y, &ay, n, n, n)?;
    }
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = f64::from(y[i * n + j] * inv_s[i] * inv_s[j]);
        }
    }
    Ok(out)
}

/// Exact FP32 Cholesky solve (simulates single-CTA / blocked CUDA FP32 `potrf +
/// trsm`).
fn chol_f32(a: &[f64], b: &[f64], n: usize, nrhs: usize) -> Vec<f64> {
    let mut l = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j] as f32;
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1.0e-12).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut x: Vec<f32> = b.iter().map(|&v| v as f32).collect();
    for i in 0..n {
        let inv = 1.0f32 / l[i * n + i];
        for r in 0..nrhs {
            let mut sum = x[i * nrhs + r];
            for k in 0..i {
                sum -= l[i * n + k] * x[k * nrhs + r];
            }
            x[i * nrhs + r] = sum * inv;
        }
    }
    for i in (0..n).rev() {
        let inv = 1.0f32 / l[i * n + i];
        for r in 0..nrhs {
            let mut sum = x[i * nrhs + r];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k * nrhs + r];
            }
            x[i * nrhs + r] = sum * inv;
        }
    }
    x.into_iter().map(f64::from).collect()
}

fn solve_slr(
    rt: Option<&Runtime>,
    gram: &mut [f64],
    rhs: &[f64],
    m: usize,
    n: usize,
    ridge: f64,
    solver: Solver,
) -> Result<Vec<f64>, String> {
    let tr: f64 = (0..m).map(|i| gram[i * m + i].max(0.0)).sum();
    let tau = (ridge * (tr / m as f64)).max(1.0e-9);
    for i in 0..m {
        gram[i * m + i] += tau;
    }
    match solver {
        Solver::CholF64 => Ok(cholesky_solve(gram, rhs, m, n).unwrap_or_else(|| vec![0.0; m * n])),
        Solver::CholF32 => Ok(chol_f32(gram, rhs, m, n)),
        Solver::NsDiag(iters) => {
            let inv = ns_diag(rt.expect("ns runtime"), gram, m, iters)?;
            let inv_f: Vec<f32> = inv.iter().map(|&v| v as f32).collect();
            let rhs_f: Vec<f32> = rhs.iter().map(|&v| v as f32).collect();
            let prod = gemm_f32(rt.expect("ns runtime"), &inv_f, &rhs_f, m, m, n)?;
            Ok(prod.into_iter().map(f64::from).collect())
        }
    }
}

/// Pure forward-activation SLR pullback: fits `A = (X^T X/T + tau I)^{-1} (X^T
/// Y/T)` from `(X, Y)` alone (zero `W^T`) and returns `delta_x = delta_y @
/// A^T`.
fn slr_pull(
    rt: &Runtime,
    x: &[f32],
    y: &[f32],
    dy: &[f32],
    dims: (usize, usize, usize),
    ridge: f64,
    solver: Solver,
) -> Result<Vec<f32>, String> {
    let (rows, m, n) = dims;
    let inv_t = 1.0f32 / rows.max(1) as f32;
    let mut gxx = cross_f32(rt, x, x, rows, m, m, inv_t)?;
    let gxy = cross_f32(rt, x, y, rows, m, n, inv_t)?;
    let a = solve_slr(Some(rt), &mut gxx, &gxy, m, n, ridge, solver)?;
    let mut at = vec![0.0f32; n * m];
    for i in 0..m {
        for j in 0..n {
            at[j * m + i] = a[i * n + j] as f32;
        }
    }
    gemm_f32(rt, dy, &at, rows, n, m)
}

fn slr_small(
    x: &[f32],
    y: &[f32],
    dy: &[f32],
    dims: (usize, usize, usize),
    ridge: f64,
) -> Vec<f32> {
    let (rows, m, n) = dims;
    if rows == 0 {
        return Vec::new();
    }
    if rows < m {
        // Exact dual Woodbury: (X^T X + tau I)^{-1} X^T Y = X^T (X X^T + tau
        // I)^{-1} Y => delta_X = (delta_Y Y^T) (X X^T + tau I)^{-1} X.
        let mut kmat = vec![0.0f64; rows * rows];
        let mut tr = 0.0f64;
        for i in 0..rows {
            let xi = &x[i * m..(i + 1) * m];
            for j in 0..=i {
                let xj = &x[j * m..(j + 1) * m];
                let mut dot = 0.0f64;
                for c in 0..m {
                    dot += f64::from(xi[c]) * f64::from(xj[c]);
                }
                kmat[i * rows + j] = dot;
                kmat[j * rows + i] = dot;
            }
            tr += kmat[i * rows + i].max(0.0);
        }
        let tau = (ridge * (tr / m as f64)).max(1.0e-9);
        for i in 0..rows {
            kmat[i * rows + i] += tau;
        }
        let mut y_dt = vec![0.0f64; rows * rows];
        for i in 0..rows {
            let yi = &y[i * n..(i + 1) * n];
            for j in 0..rows {
                let dj = &dy[j * n..(j + 1) * n];
                let mut dot = 0.0f64;
                for c in 0..n {
                    dot += f64::from(yi[c]) * f64::from(dj[c]);
                }
                y_dt[i * rows + j] = dot;
            }
        }
        let w = cholesky_solve(&kmat, &y_dt, rows, rows).unwrap_or_else(|| vec![0.0; rows * rows]);
        let mut dx = vec![0.0f32; rows * m];
        for r in 0..rows {
            let out = &mut dx[r * m..(r + 1) * m];
            for k in 0..rows {
                let wk = w[k * rows + r];
                let xk = &x[k * m..(k + 1) * m];
                for c in 0..m {
                    out[c] += (wk * f64::from(xk[c])) as f32;
                }
            }
        }
        return dx;
    }
    let inv_t = 1.0 / rows as f64;
    let mut gxx = vec![0.0f64; m * m];
    let mut gxy = vec![0.0f64; m * n];
    for r in 0..rows {
        let xr = &x[r * m..(r + 1) * m];
        let yr = &y[r * n..(r + 1) * n];
        for i in 0..m {
            let xi = f64::from(xr[i]) * inv_t;
            let gx = &mut gxx[i * m..(i + 1) * m];
            for j in 0..m {
                gx[j] += xi * f64::from(xr[j]);
            }
            let gy = &mut gxy[i * n..(i + 1) * n];
            for j in 0..n {
                gy[j] += xi * f64::from(yr[j]);
            }
        }
    }
    let a = solve_slr(None, &mut gxx, &gxy, m, n, ridge, Solver::CholF64).unwrap_or_default();
    let mut dx = vec![0.0f32; rows * m];
    for r in 0..rows {
        let dr = &dy[r * n..(r + 1) * n];
        let out = &mut dx[r * m..(r + 1) * m];
        for i in 0..m {
            let ai = &a[i * n..(i + 1) * n];
            let mut acc = 0.0f64;
            for j in 0..n {
                acc += f64::from(dr[j]) * ai[j];
            }
            out[i] = acc as f32;
        }
    }
    dx
}

fn from_h16(h: u16) -> f32 {
    let s = (u32::from(h & 0x8000)) << 16;
    let e = u32::from((h >> 10) & 0x1f);
    let m = u32::from(h & 0x03ff);
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            let (mut ex, mut ma) = (127u32 - 14, m);
            while (ma & 0x0400) == 0 {
                ma <<= 1;
                ex -= 1;
            }
            s | (ex << 23) | ((ma & 0x03ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub(super) fn rope_phases(rows: usize) -> Vec<[f32; 2]> {
    let mut ph = Vec::with_capacity(rows * 32);
    for t in 0..rows {
        for p in 0..32 {
            let a = (t as f32) * 10000.0f32.powf(-2.0 * (p as f32) / 64.0);
            ph.push([a.cos(), a.sin()]);
        }
    }
    ph
}

pub(super) fn unrope_qkv(y_qkv: &[u16], ph: &[[f32; 2]], rows: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * 640];
    out.par_chunks_mut(640).enumerate().for_each(|(t, dst)| {
        let src = &y_qkv[t * 640..(t + 1) * 640];
        let p_row = &ph[t * 32..(t + 1) * 32];
        for h in 0..9 {
            let base = h * 64;
            for p in 0..32 {
                let (xr, yr) = (from_h16(src[base + p]), from_h16(src[base + p + 32]));
                let [c, s] = p_row[p];
                dst[base + p] = xr * c + yr * s;
                dst[base + p + 32] = -xr * s + yr * c;
            }
        }
        for c in 576..640 {
            dst[c] = from_h16(src[c]);
        }
    });
    out
}

pub(super) fn rms_pull(
    dx: &[f32],
    x: &[f32],
    gamma: &[f32],
    inv_rms: &[f32],
    rows: usize,
) -> Vec<f32> {
    let d = WIDTH as usize;
    let mut dm = vec![0.0f32; rows * d];
    dm.par_chunks_mut(d).enumerate().for_each(|(r, dst)| {
        let (dr, xr, ir) = (
            &dx[r * d..(r + 1) * d],
            &x[r * d..(r + 1) * d],
            f64::from(inv_rms[r]),
        );
        let mut dot = 0.0f64;
        for c in 0..d {
            let g = f64::from(gamma[c]);
            let u = if g.abs() > 1.0e-6 {
                f64::from(xr[c]) / g
            } else {
                0.0
            };
            dot += (g * f64::from(dr[c])) * u;
        }
        let corr = dot / d as f64;
        for c in 0..d {
            let g = f64::from(gamma[c]);
            let u = if g.abs() > 1.0e-6 {
                f64::from(xr[c]) / g
            } else {
                0.0
            };
            dst[c] = (ir * (g * f64::from(dr[c]) - corr * u)) as f32;
        }
    });
    dm
}

pub(super) fn branch_msg(streams: &[f32], coefs: &[f32], rows: usize) -> Vec<f32> {
    let d = WIDTH as usize;
    let mut b = vec![0.0f32; rows * d];
    b.par_chunks_mut(d).enumerate().for_each(|(r, dst)| {
        let cf = &coefs[r * 24 + 20..r * 24 + 24];
        let sb = r * 4 * d;
        for c in 0..d {
            let mut acc = 0.0f32;
            for s in 0..4 {
                acc += cf[s] * streams[sb + s * d + c];
            }
            dst[c] = acc;
        }
    });
    b
}

pub(super) fn stream_step(streams: &[f32], dm: &[f32], coefs: &[f32], rows: usize) -> Vec<f32> {
    let d = WIDTH as usize;
    let mut out = vec![0.0f32; rows * 4 * d];
    out.par_chunks_mut(4 * d).enumerate().for_each(|(r, dst)| {
        let hpre = &coefs[r * 24..r * 24 + 4];
        let hres = &coefs[r * 24 + 4..r * 24 + 20];
        let src = &streams[r * 4 * d..(r + 1) * 4 * d];
        let dmr = &dm[r * d..(r + 1) * d];
        for sp in 0..4 {
            let pre = hpre[sp];
            for c in 0..d {
                let mut acc = pre * dmr[c];
                for s in 0..4 {
                    acc += hres[s * 4 + sp] * src[s * d + c];
                }
                dst[sp * d + c] = acc;
            }
        }
    });
    out
}

pub(super) fn gpu_pisa(
    rt: &Runtime,
    y_qkv: &[u16],
    blocks: &[u32],
    d_xout: &[f32],
    ph: &[[f32; 2]],
    rows: usize,
) -> Result<Vec<f32>, String> {
    let b_src = metal_src();
    let b_emq = rt.metal4_precise(&b_src, "b_emq", "boep_em_q", &[])?;
    let b_emkp = rt.metal4_precise(&b_src, "b_emkp", "boep_em_kv_part", &[])?;
    let b_emkr = rt.metal4_precise(&b_src, "b_emkr", "boep_em_kv_reduce", &[])?;
    let blks = rows / 64;
    let yq_b = rt.buffer_with(y_qkv);
    let blk_b = rt.buffer_with(blocks);
    let do_h: Vec<u16> = d_xout.iter().map(|&v| to_half(v)).collect();
    let do_hb = rt.buffer_with(&do_h);
    let do_b = rt.buffer_with(d_xout);
    let ph_b = rt.buffer_with(ph);
    let tp_b = rt.buffer::<f32>(rows * 640);
    let qs_b = rt.buffer::<[f32; 2]>(rows * 8);
    let bc_b = rt.buffer_with(&vec![0u32; blks]);
    let bq_b = rt.buffer::<u32>(blks * rows);
    let kvp_b = rt.buffer::<f32>(16 * rows * 128);
    let arg = EmArg {
        row_start: 0,
        chunk_rows: rows as u32,
        kv_stride: 640,
        kv_col_offset: 512,
        scatter_kv: 1,
        reserved: 0,
    };
    let ab = std::mem::size_of::<EmArg>() as u64;
    let (tg128, tg256) = (
        metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
        metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    let cmd = rt.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&b_emq);
    enc.set_buffer(0, Some(&yq_b), 0);
    enc.set_buffer(1, Some(&yq_b), 0);
    enc.set_buffer(2, Some(&blk_b), 0);
    enc.set_buffer(3, Some(&do_b), 0);
    enc.set_buffer(4, Some(&ph_b), 0);
    enc.set_buffer(5, Some(&tp_b), 0);
    enc.set_buffer(6, Some(&qs_b), 0);
    enc.set_buffer(7, Some(&bc_b), 0);
    enc.set_buffer(8, Some(&bq_b), 0);
    enc.set_bytes(9, ab, std::ptr::from_ref(&arg).cast());
    enc.dispatch_thread_groups(
        metal::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        tg128,
    );

    enc.set_compute_pipeline_state(&b_emkp);
    enc.set_buffer(0, Some(&yq_b), 0);
    enc.set_buffer(1, Some(&yq_b), 0);
    enc.set_buffer(2, Some(&do_hb), 0);
    enc.set_buffer(3, Some(&qs_b), 0);
    enc.set_buffer(4, Some(&bc_b), 0);
    enc.set_buffer(5, Some(&bq_b), 0);
    enc.set_buffer(6, Some(&kvp_b), 0);
    enc.set_bytes(7, ab, std::ptr::from_ref(&arg).cast());
    enc.dispatch_thread_groups(
        metal::MTLSize {
            width: blks as u64,
            height: 2,
            depth: 8,
        },
        tg256,
    );

    enc.set_compute_pipeline_state(&b_emkr);
    enc.set_buffer(0, Some(&kvp_b), 0);
    enc.set_buffer(1, Some(&ph_b), 0);
    enc.set_buffer(2, Some(&bc_b), 0);
    enc.set_buffer(3, Some(&tp_b), 0);
    enc.set_bytes(4, ab, std::ptr::from_ref(&arg).cast());
    enc.dispatch_thread_groups(
        metal::MTLSize {
            width: (rows as u64).div_ceil(8),
            height: 1,
            depth: 1,
        },
        tg256,
    );
    enc.end_encoding();
    complete(cmd)?;
    Ok(crate::apple_gpu::buffer_slice::<f32>(&tp_b, rows * 640)?.to_vec())
}

pub(super) fn gpu_cell(
    rt: &Runtime,
    pre_gu: &[f32],
    z: &[f32],
    dz: &[f32],
    rows: usize,
) -> Result<Vec<f32>, String> {
    let pipe = rt.metal4_precise(&metal_src(), "b_cell", "boep_cell", &[])?;
    let zh: Vec<u16> = z.iter().map(|&v| to_half(v)).collect();
    let pb = rt.buffer_with(pre_gu);
    let zb = rt.buffer_with(&zh);
    let db = rt.buffer_with(dz);
    let ob = rt.buffer::<f32>(rows * 512);
    let arg = GemmArg {
        rows: rows as u32,
        m_dim: 256,
        n_dim: 512,
        k_dim: 0,
        offset: 0,
        aux: 0,
        accum: 0,
        scale: 1.0e-2,
    };
    let cmd = rt.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipe);
    enc.set_buffer(0, Some(&pb), 0);
    enc.set_buffer(1, Some(&zb), 0);
    enc.set_buffer(2, Some(&db), 0);
    enc.set_buffer(3, Some(&ob), 0);
    enc.set_bytes(
        4,
        std::mem::size_of::<GemmArg>() as u64,
        std::ptr::from_ref(&arg).cast(),
    );
    enc.dispatch_thread_groups(
        metal::MTLSize {
            width: 256 / 4,
            height: 1,
            depth: 1,
        },
        metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.end_encoding();
    complete(cmd)?;
    Ok(crate::apple_gpu::buffer_slice::<f32>(&ob, rows * 512)?.to_vec())
}

fn gpu_rcell(
    rt: &Runtime,
    tr: &train::VisitTrace,
    dr_act: &[f32],
    rows: usize,
) -> Result<Vec<f32>, String> {
    let pipe = rt.metal4_precise(&metal_src(), "b_rcell", "boep_rcell", &[])?;
    let assign = rows * 3;
    let pb = rt.buffer_with(&tr.r_pre_gu);
    let ab = rt.buffer_with(&tr.r_act);
    let db = rt.buffer_with(dr_act);
    let ob = rt.buffer_with(&tr.r_off);
    let lb = rt.buffer_with(&tr.r_load);
    let out = rt.buffer_with(&vec![0.0f32; assign * 512]);
    let arg = GemmArg {
        rows: rows as u32,
        m_dim: 256,
        n_dim: 512,
        k_dim: 0,
        offset: 0,
        aux: 0,
        accum: 0,
        scale: 1.0e-2,
    };
    let cmd = rt.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipe);
    enc.set_buffer(0, Some(&pb), 0);
    enc.set_buffer(1, Some(&ab), 0);
    enc.set_buffer(2, Some(&db), 0);
    enc.set_buffer(3, Some(&ob), 0);
    enc.set_buffer(4, Some(&lb), 0);
    enc.set_buffer(5, Some(&out), 0);
    enc.set_bytes(
        6,
        std::mem::size_of::<GemmArg>() as u64,
        std::ptr::from_ref(&arg).cast(),
    );
    enc.dispatch_thread_groups(
        metal::MTLSize {
            width: 256,
            height: 64,
            depth: 1,
        },
        metal::MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    enc.end_encoding();
    complete(cmd)?;
    Ok(crate::apple_gpu::buffer_slice::<f32>(&out, assign * 512)?.to_vec())
}

fn gpu_router(
    rt: &Runtime,
    tr: &train::VisitTrace,
    dbmoe: &[f32],
    rows: usize,
) -> Result<Vec<f32>, String> {
    let pipe = rt.metal4_precise(WAKE_METAL, "em_rt", "em_router_tgt", &[])?;
    let rob = rt.buffer_with(&tr.r_out);
    let rrb = rt.buffer_with(&tr.r_rows);
    let reb = rt.buffer_with(&tr.r_exp);
    let rwb = rt.buffer_with(&tr.r_rwt);
    let db = rt.buffer_with(dbmoe);
    let out = rt.buffer::<f32>(rows * 64);
    let arg = GemmArg {
        rows: rows as u32,
        m_dim: 512,
        n_dim: 64,
        k_dim: 512,
        offset: 0,
        aux: 0,
        accum: 0,
        scale: 1.0,
    };
    let cmd = rt.queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipe);
    enc.set_buffer(0, Some(&rob), 0);
    enc.set_buffer(1, Some(&rrb), 0);
    enc.set_buffer(2, Some(&reb), 0);
    enc.set_buffer(3, Some(&rwb), 0);
    enc.set_buffer(4, Some(&db), 0);
    enc.set_buffer(5, Some(&out), 0);
    enc.set_bytes(
        6,
        std::mem::size_of::<GemmArg>() as u64,
        std::ptr::from_ref(&arg).cast(),
    );
    enc.dispatch_thread_groups(
        metal::MTLSize {
            width: rows as u64,
            height: 1,
            depth: 1,
        },
        metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    enc.end_encoding();
    complete(cmd)?;
    Ok(crate::apple_gpu::buffer_slice::<f32>(&out, rows * 64)?.to_vec())
}

fn routed_pull(
    rt: &Runtime,
    tr: &train::VisitTrace,
    dbmoe: &[f32],
    rows: usize,
    ridge: f64,
) -> Result<Vec<f32>, String> {
    let (d, sw, gu) = (WIDTH as usize, 256usize, 512usize);
    let assign = rows * 3;
    let per_exp: Vec<(usize, usize, Vec<f32>)> = (0..64usize)
        .into_par_iter()
        .map(|e| {
            let (off, load) = (tr.r_off[e] as usize, tr.r_load[e] as usize);
            if load == 0 {
                return (off, 0, Vec::new());
            }
            let mut x_act = vec![0.0f32; load * sw];
            let mut y_out = vec![0.0f32; load * d];
            let mut dy = vec![0.0f32; load * d];
            for i in 0..load {
                let slot = off + i;
                let tok = tr.r_tok[slot] as usize;
                let wt = from_h16(tr.r_wt[slot]);
                for c in 0..sw {
                    x_act[i * sw + c] = from_h16(tr.r_act[slot * sw + c]);
                }
                for c in 0..d {
                    y_out[i * d + c] = from_h16(tr.r_out[slot * d + c]);
                    dy[i * d + c] = wt * dbmoe[tok * d + c];
                }
            }
            (
                off,
                load,
                slr_small(&x_act, &y_out, &dy, (load, sw, d), ridge),
            )
        })
        .collect();
    let mut dr_act = vec![0.0f32; assign * sw];
    for (off, load, vals) in per_exp {
        if load > 0 {
            dr_act[off * sw..(off + load) * sw].copy_from_slice(&vals);
        }
    }
    let dr_gu = gpu_rcell(rt, tr, &dr_act, rows)?;
    let dx_parts: Vec<(usize, usize, Vec<f32>)> = (0..64usize)
        .into_par_iter()
        .map(|e| {
            let (off, load) = (tr.r_off[e] as usize, tr.r_load[e] as usize);
            if load == 0 {
                return (off, 0, Vec::new());
            }
            let mut xm = vec![0.0f32; load * d];
            for i in 0..load {
                let tok = tr.r_tok[off + i] as usize;
                xm[i * d..(i + 1) * d].copy_from_slice(&tr.x_moe[tok * d..(tok + 1) * d]);
            }
            let ygu = &tr.r_pre_gu[off * gu..(off + load) * gu];
            let dgu = &dr_gu[off * gu..(off + load) * gu];
            (off, load, slr_small(&xm, ygu, dgu, (load, d, gu), ridge))
        })
        .collect();
    let mut dx_moe = vec![0.0f32; rows * d];
    for (off, load, vals) in dx_parts {
        for i in 0..load {
            let tok = tr.r_tok[off + i] as usize;
            for c in 0..d {
                dx_moe[tok * d + c] += vals[i * d + c];
            }
        }
    }
    Ok(dx_moe)
}

fn run_chain(
    rt: &Runtime,
    cap: &train::CapturedSites,
    ph: &[[f32; 2]],
    cfg: ChainCfg,
) -> Result<ChainOut, String> {
    let (rows, d, visits) = (cap.rows, WIDTH as usize, cap.traces.len());
    let dm_fin = rms_pull(
        &cap.delta_raw,
        &cap.x_ro,
        &cap.gamma_fn,
        &cap.inv_rms_fin,
        rows,
    );
    let mut streams = vec![0.0f32; rows * 4 * d];
    for r in 0..rows {
        for s in 0..4 {
            for c in 0..d {
                streams[(r * 4 + s) * d + c] = 0.25 * dm_fin[r * d + c];
            }
        }
    }
    let (mut battn, mut xout) = (vec![Vec::new(); visits], vec![Vec::new(); visits]);
    let (mut bmoe, mut xsdown) = (vec![Vec::new(); visits], vec![Vec::new(); visits]);
    for vi in (0..visits).rev() {
        let tr = &cap.traces[vi];
        let dbm = branch_msg(&streams, &tr.coef_moe, rows);
        let dxs = slr_pull(
            rt,
            &cap.x_sdown[vi],
            &tr.y_sdown,
            &dbm,
            (rows, 256, d),
            cfg.ridge,
            cfg.solver,
        )?;
        let d_pre = gpu_cell(rt, &tr.pre_gu, &cap.x_sdown[vi], &dxs, rows)?;
        let mut dxm = slr_pull(
            rt,
            &tr.x_moe,
            &tr.pre_gu,
            &d_pre,
            (rows, d, 512),
            cfg.ridge,
            cfg.solver,
        )?;
        if cfg.mode == MoeMode::SharedAndRouted || cfg.mode == MoeMode::FullDecomp {
            let dx_r = routed_pull(rt, tr, &dbm, rows, cfg.ridge.max(1.0e-2))?;
            for (a, b) in dxm.iter_mut().zip(&dx_r) {
                *a += *b;
            }
        }
        if cfg.mode == MoeMode::FullDecomp {
            let mut drt = gpu_router(rt, tr, &dbm, rows)?;
            // Exact normalized-sigmoid router factor (1 - sigm(s_{t,e}))
            for (i, v) in drt.iter_mut().enumerate() {
                if *v != 0.0 {
                    let s = f64::from(tr.route_scores[i]);
                    let sig = 1.0 / (1.0 + (-s).exp());
                    *v *= (1.0 - sig) as f32;
                }
            }
            let dx_rt = slr_pull(
                rt,
                &tr.x_moe,
                &tr.route_scores,
                &drt,
                (rows, d, 64),
                cfg.ridge,
                cfg.solver,
            )?;
            for (a, b) in dxm.iter_mut().zip(&dx_rt) {
                *a += *b;
            }
        }
        let dmm = rms_pull(&dxm, &tr.x_moe, &tr.gamma_moe, &tr.inv_rms_moe, rows);
        streams = stream_step(&streams, &dmm, &tr.coef_moe, rows);
        bmoe[vi] = dbm;
        xsdown[vi] = dxs;

        let dba = branch_msg(&streams, &tr.coef_att, rows);
        let dxo = slr_pull(
            rt,
            &cap.x_out[vi],
            &tr.y_proj,
            &dba,
            (rows, d, d),
            cfg.ridge,
            cfg.solver,
        )?;
        let d_qkv = gpu_pisa(rt, &tr.y_qkv, &tr.pisa_blocks, &dxo, ph, rows)?;
        let y_qkv_pre = unrope_qkv(&tr.y_qkv, ph, rows);
        let dxq = slr_pull(
            rt,
            &tr.x_qkv,
            &y_qkv_pre,
            &d_qkv,
            (rows, d, 640),
            cfg.ridge,
            cfg.solver,
        )?;
        let dma = rms_pull(&dxq, &tr.x_qkv, &tr.gamma_att, &tr.inv_rms_att, rows);
        streams = stream_step(&streams, &dma, &tr.coef_att, rows);
        battn[vi] = dba;
        xout[vi] = dxo;
    }
    let mut x0 = vec![0.0f32; rows * d];
    for r in 0..rows {
        for c in 0..d {
            x0[r * d + c] = (0..4).map(|s| streams[(r * 4 + s) * d + c]).sum();
        }
    }
    Ok(ChainOut {
        battn,
        xout,
        bmoe,
        xsdown,
        x0,
    })
}

pub(super) fn report_row(label: &str, cap: &train::CapturedSites, out: &ChainOut, ms: f64) {
    let d = WIDTH as usize;
    let c_x0 = cos(&out.x0, &cap.g_x0);
    let c_emb = emb_cos(&out.x0, &cap.g_x0, &cap.tokens, d);
    let ba: Vec<f64> = (0..7)
        .map(|v| cos(&out.battn[v], &cap.traces[v].g_battn))
        .collect();
    let xo: Vec<f64> = (0..7).map(|v| cos(&out.xout[v], &cap.g_xout[v])).collect();
    let bm: Vec<f64> = (0..7)
        .map(|v| cos(&out.bmoe[v], &cap.traces[v].g_bmoe))
        .collect();
    let sd: Vec<f64> = (0..7)
        .map(|v| cos(&out.xsdown[v], &cap.g_xsdown[v]))
        .collect();
    let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
    let all = (c_x0 + xo.iter().sum::<f64>() + sd.iter().sum::<f64>()) / 15.0;
    println!(
        "{label:<26} | all={all:+.4} | x0={c_x0:+.4} (emb={c_emb:+.4}) | battn[0,3,6]=[{:+.3},{:+.3},{:+.3}] (m={:+.4}) | xout[0,3,6]=[{:+.3},{:+.3},{:+.3}] (m={:+.4}) | bmoe m={:+.4} | sd[0,3,6]=[{:+.3},{:+.3},{:+.3}] (m={:+.4}) | {ms:.0}ms",
        ba[0],
        ba[3],
        ba[6],
        mean(&ba),
        xo[0],
        xo[3],
        xo[6],
        mean(&xo),
        mean(&bm),
        sd[0],
        sd[3],
        sd[6],
        mean(&sd),
    );
}

fn eval_baseline(cap: &train::CapturedSites) -> ChainOut {
    let (rows, d, visits) = (cap.rows, WIDTH as usize, cap.traces.len());
    let (_, x0) = global_ridge(&cap.x_ro, &cap.x0, &cap.delta_perp, rows, d, d, 0.40);
    let mut xout = Vec::with_capacity(visits);
    let mut xsdown = Vec::with_capacity(visits);
    let mut battn = Vec::with_capacity(visits);
    let mut bmoe = Vec::with_capacity(visits);
    for vi in 0..visits {
        xout.push(global_ridge(&cap.x_ro, &cap.x_out[vi], &cap.delta_perp, rows, d, d, 0.40).1);
        xsdown.push(
            global_ridge(
                &cap.x_ro,
                &cap.x_sdown[vi],
                &cap.delta_perp,
                rows,
                d,
                256,
                0.40,
            )
            .1,
        );
        battn.push(cap.delta_perp.clone());
        bmoe.push(cap.delta_perp.clone());
    }
    ChainOut {
        battn,
        xout,
        bmoe,
        xsdown,
        x0,
    }
}

fn probe_weights(
    rt: &Runtime,
    label: &str,
    init: &CandidateWeights,
    batch: &crate::pretrain_data::CausalBatch,
) -> Result<(), String> {
    let arch = ResidualArchitecture::Mhc4;
    let trainer = train::Trainer::new(rt, init, CONTEXT)?;
    let dec = decode::Decoder::with_visits(rt, CONTEXT, false, arch.layer_steps().len())?;
    let sc = block_decode::BlockDecoder::with_architecture(rt, CONTEXT, arch)?;
    let cap = trainer.capture_sites(rt, &dec, &sc, batch)?;
    let ph = rope_phases(cap.rows);
    println!(
        "\n==================== CHAINED SINGLE-HOP SLR PROBE: {label} (nll={:.4}) ====================",
        cap.nll
    );
    let t0 = Instant::now();
    let base = eval_baseline(&cap);
    report_row(
        "BASE 7-hop GlobalRidge",
        &cap,
        &base,
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    let cfgs = [
        ChainCfg {
            mode: MoeMode::SharedOnly,
            ridge: 1.0e-3,
            solver: Solver::CholF64,
            name: "SharedOnly Chol64 r=1e-3",
        },
        ChainCfg {
            mode: MoeMode::SharedOnly,
            ridge: 1.0e-3,
            solver: Solver::CholF32,
            name: "SharedOnly Chol32 r=1e-3",
        },
        ChainCfg {
            mode: MoeMode::SharedOnly,
            ridge: 1.0e-2,
            solver: Solver::CholF32,
            name: "SharedOnly Chol32 r=1e-2",
        },
        ChainCfg {
            mode: MoeMode::SharedOnly,
            ridge: 1.0e-2,
            solver: Solver::NsDiag(14),
            name: "SharedOnly DiagNS14 1e-2",
        },
        ChainCfg {
            mode: MoeMode::SharedOnly,
            ridge: 1.0e-2,
            solver: Solver::NsDiag(18),
            name: "SharedOnly DiagNS18 1e-2",
        },
        ChainCfg {
            mode: MoeMode::SharedAndRouted,
            ridge: 1.0e-2,
            solver: Solver::CholF32,
            name: "Shared+Routed r=1e-2",
        },
        ChainCfg {
            mode: MoeMode::FullDecomp,
            ridge: 1.0e-2,
            solver: Solver::CholF32,
            name: "Full+SigRt    r=1e-2",
        },
    ];
    for cfg in cfgs {
        let ts = Instant::now();
        let out = run_chain(rt, &cap, &ph, cfg)?;
        report_row(cfg.name, &cap, &out, ts.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(())
}

#[test]
#[ignore = "Stage 3 Chained Single-Hop SLR vs 7-hop GlobalRidge oracle alignment probe"]
fn chain_probe() -> Result<(), String> {
    autoreleasepool(|| {
        let rt = Runtime::shared()?;
        let corpus = crate::moe::bayes_op::corpus_dir("fineweb_slowrun_100m_v1")?;
        let train_set = crate::pretrain_data::CorpusSet::load(&corpus.join("train.bauxptn"))?;
        let batch = train_set.causal_batch(CONTEXT as usize, 0, 0)?.batch;
        let init0 = CandidateWeights::initialized(
            &rt,
            baux::semantics::key::AffineKey::entropy()
                .prng()
                .next_u64()
                .1,
            crate::config::ModelInitialization::Mhc4,
            ResidualArchitecture::Mhc4,
        )?;
        probe_weights(&rt, "ROUND0_INIT", &init0, &batch)?;
        let ckpt = std::path::Path::new(".cache/baux/checkpoints/boep-10m-fineweb.safetensors");
        if ckpt.is_file() {
            let trained = CandidateWeights::initialized(
                &rt,
                0,
                crate::config::ModelInitialization::Mhc4,
                ResidualArchitecture::Mhc4,
            )?;
            load_checkpoint(&trained, ckpt)?;
            probe_weights(&rt, "BOEP_10M_FINEWEB", &trained, &batch)?;
        }
        Ok(())
    })
}
