//! KPOP Round 2 falsification probe on Apple M4 Metal 4 over
//! `BOEP_10M_FINEWEB`:
//!
//! 1. Diagnose `[Li24]` step trace on `v6_xout` and `spike1688 (d=1024 vs
//!    2048)`.
//! 2. Compare apples-to-apples on `batch 2` (`nll=5.8837`):
//!    - Oracle: exact `Chol64 (r=1e-3)`
//!    - H3-SolNorm: `[Li24]` `P_X^2` + `[HS52]` PCG stopping on true
//!      solution-step metric `||Z_k||_F / ||B_k||_F <= tol` (eliminating
//!      `sigma_i` blindness!)
//!    - H2-Kacz: `[GR15]` Matrix-Free Block Kaczmarz (`b=64`, zero `d x d`
//!      matrix, zero ridge) at `1024`, `2048`, and `4096` rows/step (warm).

use super::super::*;
use super::chain::{
    ChainOut, branch_msg, gpu_cell, gpu_pisa, report_row, rms_pull, rope_phases, stream_step,
    unrope_qkv,
};
use super::oracle::{cholesky_solve, cross_f32, gemm_f32};
use metal::objc::rc::autoreleasepool;
use rayon::prelude::*;

fn sym_mat(a: &mut [f64], d: usize) {
    for i in 0..d {
        for j in (i + 1)..d {
            let v = 0.5 * (a[i * d + j] + a[j * d + i]);
            a[i * d + j] = v;
            a[j * d + i] = v;
        }
    }
}

fn matmul_f64(
    rt: &Runtime,
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f64>, String> {
    let af: Vec<f32> = a.iter().map(|&v| v as f32).collect();
    let bf: Vec<f32> = b.iter().map(|&v| v as f32).collect();
    Ok(gemm_f32(rt, &af, &bf, m, k, n)?
        .into_iter()
        .map(f64::from)
        .collect())
}

fn spd_bounds(a: &[f64], d: usize) -> (f64, f64) {
    let mut inf_n = 0.0f64;
    let mut frob2 = 0.0f64;
    for i in 0..d {
        let mut rsum = 0.0f64;
        for j in 0..d {
            let v = a[i * d + j];
            rsum += v.abs();
            frob2 += v * v;
        }
        inf_n = inf_n.max(rsum);
    }
    (inf_n, frob2.sqrt())
}

fn li24_step(
    rt: &Runtime,
    p: &[f64],
    s: &[f64],
    d: usize,
    tight: bool,
) -> Result<(Vec<f64>, f64, f64, f64), String> {
    let ps = matmul_f64(rt, p, s, d, d, d)?;
    let mut a = matmul_f64(rt, &ps, p, d, d, d)?;
    sym_mat(&mut a, d);
    let (inf_n, frob_n) = spd_bounds(&a, d);
    let u_bound = if tight { inf_n.min(frob_n) } else { inf_n };
    let eta = 0.25 / u_bound.max(1.0);
    let mut m = vec![0.0f64; d * d];
    let mut err2 = 0.0f64;
    for i in 0..d {
        for j in 0..d {
            let e = a[i * d + j] - if i == j { 1.0 } else { 0.0 };
            err2 += e * e;
            m[i * d + j] = (if i == j { 1.0 } else { 0.0 }) - eta * e;
        }
    }
    let mp = matmul_f64(rt, &m, p, d, d, d)?;
    let mut p_new = matmul_f64(rt, &mp, &m, d, d, d)?;
    sym_mat(&mut p_new, d);
    Ok((p_new, (err2 / d as f64).sqrt(), inf_n, frob_n))
}

fn li24_init(
    rt: &Runtime,
    s: &[f64],
    d: usize,
    tol: f64,
    max_steps: usize,
    tight: bool,
    trace: bool,
) -> Result<(Vec<f64>, usize, f64), String> {
    let (inf_n, frob_n) = spd_bounds(s, d);
    let u0 = (if tight { inf_n.min(frob_n) } else { inf_n }).max(1.0e-12);
    let mut p = vec![0.0f64; d * d];
    let scale = u0.sqrt().recip();
    for i in 0..d {
        p[i * d + i] = scale;
    }
    let mut err = 1.0;
    for it in 1..=max_steps {
        let (pn, e, in_a, fr_a) = li24_step(rt, &p, s, d, tight)?;
        p = pn;
        err = e;
        if trace && matches!(it, 1 | 5 | 10 | 14 | 20 | 35 | 60) {
            println!("    it={it:>2} err={err:.5} ||A||_inf={in_a:.3} ||A||_F={fr_a:.3}");
        }
        if err <= tol {
            return Ok((p, it, err));
        }
    }
    Ok((p, max_steps, err))
}

fn add_ridge(g: &[f64], d: usize, ridge: f64) -> Vec<f64> {
    let tr: f64 = (0..d).map(|i| g[i * d + i].max(0.0)).sum();
    let tau = (ridge * (tr / d as f64)).max(1.0e-9);
    let mut s = g.to_vec();
    for i in 0..d {
        s[i * d + i] += tau;
    }
    s
}

/// Solution-norm certified `[HS52]` PCG solving `B A = C` (`B, C: n x m`,
/// `A: m x m` SPD) with preconditioner `P2 = P_X^2`.
/// Stops when `||R P2||_F / max(||B||_F, ||C P2||_F) <= tol`, weighting all `m`
/// modes uniformly rather than suppressing tail modes by `sigma_i`.
fn pcg_solnorm(
    rt: &Runtime,
    a: &[f64],
    c: &[f64],
    b_init: &[f64],
    p2: &[f64],
    dims: (usize, usize),
    tol: f64,
    max_k: usize,
) -> Result<(Vec<f64>, usize, f64), String> {
    let (n, m) = dims;
    let c_p2 = matmul_f64(rt, c, p2, n, m, m)?;
    let cp2_n2: f64 = c_p2.iter().map(|&v| v * v).sum();
    let mut b = b_init.to_vec();
    let ba = matmul_f64(rt, &b, a, n, m, m)?;
    let mut r: Vec<f64> = c.iter().zip(&ba).map(|(&x, &y)| x - y).collect();
    let mut z = matmul_f64(rt, &r, p2, n, m, m)?;
    let mut rz: Vec<f64> = (0..n)
        .map(|row| {
            let o = row * m;
            (0..m).map(|j| r[o + j] * z[o + j]).sum::<f64>()
        })
        .collect();
    let b_n2: f64 = b.iter().map(|&v| v * v).sum();
    let z_n2: f64 = z.iter().map(|&v| v * v).sum();
    let mut rel = (z_n2 / b_n2.max(cp2_n2).max(1.0e-30)).sqrt();
    if rel <= tol {
        return Ok((b, 0, rel));
    }
    let mut p = z.clone();
    for k in 1..=max_k {
        let ap = matmul_f64(rt, &p, a, n, m, m)?;
        for row in 0..n {
            let o = row * m;
            let denom: f64 = (0..m).map(|j| p[o + j] * ap[o + j]).sum();
            if denom <= 1.0e-30 {
                continue;
            }
            let alpha = rz[row] / denom;
            for j in 0..m {
                b[o + j] += alpha * p[o + j];
                r[o + j] -= alpha * ap[o + j];
            }
        }
        z = matmul_f64(rt, &r, p2, n, m, m)?;
        let bn2: f64 = b.iter().map(|&v| v * v).sum();
        let zn2: f64 = z.iter().map(|&v| v * v).sum();
        rel = (zn2 / bn2.max(cp2_n2).max(1.0e-30)).sqrt();
        if rel <= tol {
            return Ok((b, k, rel));
        }
        for row in 0..n {
            let o = row * m;
            let rz_new: f64 = (0..m).map(|j| r[o + j] * z[o + j]).sum();
            let beta = if rz[row] > 1.0e-30 {
                rz_new / rz[row]
            } else {
                0.0
            };
            for j in 0..m {
                p[o + j] = z[o + j] + beta * p[o + j];
            }
            rz[row] = rz_new;
        }
    }
    Ok((b, max_k, rel))
}

fn block_kaczmarz(
    x: &[f32],
    y: &[f32],
    b_init: &[f64],
    dims: (usize, usize, usize),
    blk: usize,
    use_rows: usize,
) -> Vec<f64> {
    let (rows, m, n) = dims;
    let lim = rows.min(use_rows);
    let mut b = b_init.to_vec();
    let mut q = vec![0.0f64; blk * m];
    let mut z = vec![0.0f64; blk * n];
    for start in (0..lim).step_by(blk) {
        let kb = (lim - start).min(blk);
        z[..kb * n]
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(i, zi)| {
                let xr = &x[(start + i) * m..(start + i + 1) * m];
                let yr = &y[(start + i) * n..(start + i + 1) * n];
                for col in 0..n {
                    let brow = &b[col * m..(col + 1) * m];
                    let mut dot = 0.0f64;
                    for j in 0..m {
                        dot += f64::from(xr[j]) * brow[j];
                    }
                    zi[col] = f64::from(yr[col]) - dot;
                }
            });
        for i in 0..kb {
            let xr = &x[(start + i) * m..(start + i + 1) * m];
            let mut xnorm2 = 0.0f64;
            for j in 0..m {
                let v = f64::from(xr[j]);
                q[i * m + j] = v;
                xnorm2 += v * v;
            }
            for prev in 0..i {
                let mut h = 0.0f64;
                for j in 0..m {
                    h += q[i * m + j] * q[prev * m + j];
                }
                if h == 0.0 {
                    continue;
                }
                for j in 0..m {
                    q[i * m + j] -= h * q[prev * m + j];
                }
                for col in 0..n {
                    z[i * n + col] -= h * z[prev * n + col];
                }
            }
            let mut n2 = 0.0f64;
            for j in 0..m {
                n2 += q[i * m + j] * q[i * m + j];
            }
            if n2 > 1.0e-12 * xnorm2.max(1.0e-24) {
                let inv = n2.sqrt().recip();
                for j in 0..m {
                    q[i * m + j] *= inv;
                }
                for col in 0..n {
                    z[i * n + col] *= inv;
                }
            } else {
                for j in 0..m {
                    q[i * m + j] = 0.0;
                }
                for col in 0..n {
                    z[i * n + col] = 0.0;
                }
            }
        }
        b.par_chunks_mut(m).enumerate().for_each(|(col, brow)| {
            for i in 0..kb {
                let scale = z[i * n + col];
                if scale == 0.0 {
                    continue;
                }
                let qi = &q[i * m..(i + 1) * m];
                for j in 0..m {
                    brow[j] += scale * qi[j];
                }
            }
        });
    }
    b
}

struct SiteState {
    g_ema: Vec<f64>,
    c_ema: Vec<f64>,
    p_upd: Vec<f64>,
    b_cur: Vec<f64>,
    inited: bool,
}

impl SiteState {
    fn new(m: usize, n: usize) -> Self {
        Self {
            g_ema: vec![0.0; m * m],
            c_ema: vec![0.0; n * m],
            p_upd: vec![0.0; m * m],
            b_cur: vec![0.0; n * m],
            inited: false,
        }
    }
}

#[derive(Clone, Copy)]
enum Mode {
    OracleChol,
    PcgSingle { tol: f64, warm: bool },
    PcgEma { tol: f64, beta: f64 },
    Kacz { blk: usize, use_rows: usize },
}

fn solve_site(
    rt: &Runtime,
    st: &mut SiteState,
    x: &[f32],
    y: &[f32],
    dy: &[f32],
    dims: (usize, usize, usize),
    mode: Mode,
) -> Result<(Vec<f32>, usize), String> {
    let (rows, m, n) = dims;
    let inv_t = 1.0f32 / rows.max(1) as f32;
    let (b_mat, iters): (Vec<f64>, usize) = match mode {
        Mode::OracleChol => {
            let g_t = cross_f32(rt, x, x, rows, m, m, inv_t)?;
            let c_xy = cross_f32(rt, x, y, rows, m, n, inv_t)?;
            let s_slr = add_ridge(&g_t, m, 1.0e-3);
            let a_mn = cholesky_solve(&s_slr, &c_xy, m, n).unwrap_or_else(|| vec![0.0; m * n]);
            let mut b_nm = vec![0.0f64; n * m];
            for i in 0..m {
                for j in 0..n {
                    b_nm[j * m + i] = a_mn[i * n + j];
                }
            }
            (b_nm, 0)
        }
        Mode::Kacz { blk, use_rows } => {
            let init = if st.inited {
                st.b_cur.clone()
            } else {
                vec![0.0; n * m]
            };
            let b_new = block_kaczmarz(x, y, &init, dims, blk, use_rows);
            st.b_cur = b_new.clone();
            st.inited = true;
            (b_new, rows.min(use_rows) / blk)
        }
        Mode::PcgSingle { tol, warm } => {
            let g_t = cross_f32(rt, x, x, rows, m, m, inv_t)?;
            let c_t = cross_f32(rt, y, x, rows, n, m, inv_t)?;
            if !st.inited {
                st.g_ema = g_t.clone();
                let s_u = add_ridge(&st.g_ema, m, 0.05);
                st.p_upd = li24_init(rt, &s_u, m, 0.02, 50, false, false)?.0;
                st.b_cur = vec![0.0; n * m];
                st.inited = true;
            } else {
                for (e, &g) in st.g_ema.iter_mut().zip(&g_t) {
                    *e = 0.85 * *e + 0.15 * g;
                }
                let s_u = add_ridge(&st.g_ema, m, 0.05);
                st.p_upd = li24_step(rt, &st.p_upd, &s_u, m, false)?.0;
            }
            let p2 = matmul_f64(rt, &st.p_upd, &st.p_upd, m, m, m)?;
            let s_slr = add_ridge(&g_t, m, 1.0e-3);
            let init = if warm {
                st.b_cur.clone()
            } else {
                vec![0.0; n * m]
            };
            let (b_new, k, _) = pcg_solnorm(rt, &s_slr, &c_t, &init, &p2, (n, m), tol, 40)?;
            st.b_cur = b_new.clone();
            (b_new, k)
        }
        Mode::PcgEma { tol, beta } => {
            let g_t = cross_f32(rt, x, x, rows, m, m, inv_t)?;
            let c_t = cross_f32(rt, y, x, rows, n, m, inv_t)?;
            if !st.inited {
                st.g_ema = g_t;
                st.c_ema = c_t;
                let s_u = add_ridge(&st.g_ema, m, 0.05);
                st.p_upd = li24_init(rt, &s_u, m, 0.02, 50, false, false)?.0;
                st.b_cur = vec![0.0; n * m];
                st.inited = true;
            } else {
                for (e, &g) in st.g_ema.iter_mut().zip(&g_t) {
                    *e = beta * *e + (1.0 - beta) * g;
                }
                for (e, &c) in st.c_ema.iter_mut().zip(&c_t) {
                    *e = beta * *e + (1.0 - beta) * c;
                }
                let s_u = add_ridge(&st.g_ema, m, 0.05);
                st.p_upd = li24_step(rt, &st.p_upd, &s_u, m, false)?.0;
            }
            let p2 = matmul_f64(rt, &st.p_upd, &st.p_upd, m, m, m)?;
            let s_slr = add_ridge(&st.g_ema, m, 1.0e-3);
            let (b_new, k, _) =
                pcg_solnorm(rt, &s_slr, &st.c_ema, &st.b_cur, &p2, (n, m), tol, 40)?;
            st.b_cur = b_new.clone();
            (b_new, k)
        }
    };
    let bf: Vec<f32> = b_mat.iter().map(|&v| v as f32).collect();
    let dx = gemm_f32(rt, dy, &bf, rows, n, m)?;
    Ok((dx, iters))
}

fn eval_chain(
    rt: &Runtime,
    caps: &[train::CapturedSites],
    ph: &[[f32; 2]],
    mode: Mode,
    label: &str,
) -> Result<(), String> {
    let visits = caps[0].traces.len();
    let d = WIDTH as usize;
    let mut s_sd: Vec<SiteState> = (0..visits).map(|_| SiteState::new(256, d)).collect();
    let mut s_sg: Vec<SiteState> = (0..visits).map(|_| SiteState::new(d, 512)).collect();
    let mut s_out: Vec<SiteState> = (0..visits).map(|_| SiteState::new(d, d)).collect();
    let mut s_qkv: Vec<SiteState> = (0..visits).map(|_| SiteState::new(d, 640)).collect();
    let mut last_out = None;
    let mut last_ks = Vec::new();
    let mut last_ms = 0.0;
    for cap in caps {
        let ts = Instant::now();
        let rows = cap.rows;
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
        let mut ks = Vec::new();
        for vi in (0..visits).rev() {
            let tr = &cap.traces[vi];
            let dbm = branch_msg(&streams, &tr.coef_moe, rows);
            let (dxs, k1) = solve_site(
                rt,
                &mut s_sd[vi],
                &cap.x_sdown[vi],
                &tr.y_sdown,
                &dbm,
                (rows, 256, d),
                mode,
            )?;
            let d_pre = gpu_cell(rt, &tr.pre_gu, &cap.x_sdown[vi], &dxs, rows)?;
            let (dxm, k2) = solve_site(
                rt,
                &mut s_sg[vi],
                &tr.x_moe,
                &tr.pre_gu,
                &d_pre,
                (rows, d, 512),
                mode,
            )?;
            let dmm = rms_pull(&dxm, &tr.x_moe, &tr.gamma_moe, &tr.inv_rms_moe, rows);
            streams = stream_step(&streams, &dmm, &tr.coef_moe, rows);
            bmoe[vi] = dbm;
            xsdown[vi] = dxs;

            let dba = branch_msg(&streams, &tr.coef_att, rows);
            let (dxo, k3) = solve_site(
                rt,
                &mut s_out[vi],
                &cap.x_out[vi],
                &tr.y_proj,
                &dba,
                (rows, d, d),
                mode,
            )?;
            let d_qkv = gpu_pisa(rt, &tr.y_qkv, &tr.pisa_blocks, &dxo, ph, rows)?;
            let y_qkv_pre = unrope_qkv(&tr.y_qkv, ph, rows);
            let (dxq, k4) = solve_site(
                rt,
                &mut s_qkv[vi],
                &tr.x_qkv,
                &y_qkv_pre,
                &d_qkv,
                (rows, d, 640),
                mode,
            )?;
            let dma = rms_pull(&dxq, &tr.x_qkv, &tr.gamma_att, &tr.inv_rms_att, rows);
            streams = stream_step(&streams, &dma, &tr.coef_att, rows);
            battn[vi] = dba;
            xout[vi] = dxo;
            ks.extend([k1, k2, k3, k4]);
        }
        let mut x0 = vec![0.0f32; rows * d];
        for r in 0..rows {
            for c in 0..d {
                x0[r * d + c] = (0..4).map(|s| streams[(r * 4 + s) * d + c]).sum();
            }
        }
        last_ms = ts.elapsed().as_secs_f64() * 1000.0;
        last_ks = ks;
        last_out = Some(ChainOut {
            battn,
            xout,
            bmoe,
            xsdown,
            x0,
        });
    }
    let mean_k = last_ks.iter().sum::<usize>() as f64 / last_ks.len().max(1) as f64;
    let max_k = last_ks.iter().copied().max().unwrap_or(0);
    let tag = format!("{label} (k={mean_k:.1}/{max_k})");
    report_row(
        &tag,
        caps.last().expect("caps"),
        last_out.as_ref().expect("out"),
        last_ms,
    );
    Ok(())
}

fn diag_li24(rt: &Runtime, cap: &train::CapturedSites) -> Result<(), String> {
    println!("\n--- Diagnose v6_xout [Li24] ||A||_inf vs min(||A||_inf, ||A||_F) ---");
    let rows = cap.rows;
    let g = cross_f32(
        rt,
        &cap.x_out[6],
        &cap.x_out[6],
        rows,
        WIDTH as usize,
        WIDTH as usize,
        1.0 / rows as f32,
    )?;
    let s = add_ridge(&g, WIDTH as usize, 0.05);
    let (inf_s, fr_s) = spd_bounds(&s, WIDTH as usize);
    println!("  v6_xout S: ||S||_inf={inf_s:.4} ||S||_F={fr_s:.4}");
    println!("  [||A||_inf]:");
    let (_, i1, e1) = li24_init(rt, &s, WIDTH as usize, 0.02, 60, false, true)?;
    println!("  -> finished it={i1} err={e1:.5}");
    println!("  [min(||A||_inf, ||A||_F)]:");
    let (_, i2, e2) = li24_init(rt, &s, WIDTH as usize, 0.02, 60, true, true)?;
    println!("  -> finished it={i2} err={e2:.5}");
    Ok(())
}

#[test]
#[ignore = "KPOP Round 2 falsification probe on Apple M4 Metal 4"]
fn kpop_solvers() -> Result<(), String> {
    autoreleasepool(|| {
        let rt = Runtime::shared()?;
        let corpus = crate::moe::bayes_op::corpus_dir("fineweb_slowrun_100m_v1")?;
        let train_set = crate::pretrain_data::CorpusSet::load(&corpus.join("train.bauxptn"))?;
        let ckpt = std::path::Path::new(".cache/baux/checkpoints/boep-10m-fineweb.safetensors");
        let arch = ResidualArchitecture::Mhc4;
        let weights =
            CandidateWeights::initialized(&rt, 0, crate::config::ModelInitialization::Mhc4, arch)?;
        load_checkpoint(&weights, ckpt)?;
        let trainer = train::Trainer::new(&rt, &weights, CONTEXT)?;
        let dec = decode::Decoder::with_visits(&rt, CONTEXT, false, arch.layer_steps().len())?;
        let sc = block_decode::BlockDecoder::with_architecture(&rt, CONTEXT, arch)?;

        let mut caps = Vec::with_capacity(3);
        for round in 0..3u32 {
            let batch = train_set.causal_batch(CONTEXT as usize, 0, round)?.batch;
            caps.push(trainer.capture_sites(&rt, &dec, &sc, &batch)?);
        }
        let ph = rope_phases(caps[0].rows);
        diag_li24(&rt, &caps[0])?;

        println!(
            "\n=== KPOP ROUND 2: APPLES-TO-APPLES ON BOEP_10M_FINEWEB (batch 2, nll={:.4}) ===",
            caps[2].nll
        );
        eval_chain(
            &rt,
            &caps[2..3],
            &ph,
            Mode::OracleChol,
            "ORACLE Chol64 r=1e-3",
        )?;
        eval_chain(
            &rt,
            &caps[2..3],
            &ph,
            Mode::PcgSingle {
                tol: 0.05,
                warm: false,
            },
            "H3a SolN-cold .05",
        )?;
        eval_chain(
            &rt,
            &caps[2..3],
            &ph,
            Mode::PcgSingle {
                tol: 0.02,
                warm: false,
            },
            "H3a SolN-cold .02",
        )?;
        eval_chain(
            &rt,
            &caps,
            &ph,
            Mode::PcgSingle {
                tol: 0.05,
                warm: true,
            },
            "H3a SolN-warm .05",
        )?;
        eval_chain(
            &rt,
            &caps,
            &ph,
            Mode::PcgSingle {
                tol: 0.02,
                warm: true,
            },
            "H3a SolN-warm .02",
        )?;
        eval_chain(
            &rt,
            &caps,
            &ph,
            Mode::PcgEma {
                tol: 0.05,
                beta: 0.50,
            },
            "H3b EMA50-SolN .05",
        )?;
        eval_chain(
            &rt,
            &caps,
            &ph,
            Mode::PcgEma {
                tol: 0.02,
                beta: 0.50,
            },
            "H3b EMA50-SolN .02",
        )?;
        eval_chain(
            &rt,
            &caps,
            &ph,
            Mode::Kacz {
                blk: 64,
                use_rows: 1024,
            },
            "H2 Kacz64 w3 r1024",
        )?;
        eval_chain(
            &rt,
            &caps,
            &ph,
            Mode::Kacz {
                blk: 64,
                use_rows: 2048,
            },
            "H2 Kacz64 w3 r2048",
        )?;
        Ok(())
    })
}
