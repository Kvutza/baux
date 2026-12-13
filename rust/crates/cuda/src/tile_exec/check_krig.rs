use std::sync::Arc;
use std::time::Instant;

use baux_ir::krig::{self, KrigCfg, KrigShape, KrigSlots};
use baux_ir::target::{Cpu, State, Target};
use baux_ir::uop::TileSchedule;
use baux_opt::semantics::optimizer::krig::{KrigKernel, LocalKrig};

use super::bits::max_diff;
use super::parity_ctx::ParityCtx;
use super::target::Cuda;
use crate::capture::CudaResult;

struct KrigCase {
    tag: &'static str,
    kernel: KrigKernel,
    k: u32,
    nugget: f32,
    lip: f32,
    all_dup: bool,
    tol_m: f64,
    tol_v: f64,
}

fn write_krig<T: Target<Err = String>>(
    st: &mut State<T>,
    slots: &KrigSlots,
    xs: &[f32],
    qs: &[f32],
    ys: &[f32],
    idx: (&[u32], &[u32], &[u32]),
) -> CudaResult<()> {
    st.write_f32(slots.xs, xs)?;
    st.write_f32(slots.qs, qs)?;
    st.write_f32(slots.ys, ys)?;
    st.write_u32(slots.qidx, idx.0)?;
    st.write_u32(slots.pi, idx.1)?;
    st.write_u32(slots.pj, idx.2)
}

fn krig_basic(p: &ParityCtx<'_>, cfg: KrigCfg) -> CudaResult<(f32, f32, f32)> {
    let shape = KrigShape {
        queries: 16,
        k: 16,
        dim: 32,
    };
    let kp = krig::lower_krig(shape, cfg, TileSchedule::default())?;
    let (qidx, pi, pj) = krig::krig_indices(shape.queries, shape.k);
    let (qn, kn, dn) = (shape.queries as usize, shape.k as usize, shape.dim as usize);
    let mut xs = vec![0.0f32; qn * kn * dn];
    let mut qs = vec![0.0f32; qn * dn];
    let mut ys = vec![0.0f32; qn * kn];
    for q in 0..qn {
        for c_i in 0..dn {
            qs[q * dn + c_i] = ((q * 11 + c_i * 3) as f32 * 0.23).sin();
        }
        for i in 0..kn {
            let si = if q == 1 && i == 1 { 0 } else { i };
            for c_i in 0..dn {
                xs[(q * kn + i) * dn + c_i] =
                    ((q * 17 + si * 7 + c_i * 5) as f32 * 0.37).cos() * 0.6;
            }
            ys[q * kn + i] = ((q * 13 + si * 5) as f32 * 0.41).sin() * 2.0;
        }
    }
    let mut cs = State::new(Cpu, kp.plan.clone(), &kp.specs, Vec::new())?;
    let target = Cuda::new(Arc::clone(p.ctx), Arc::clone(p.stream), p.ver);
    let mut gs = State::new(target, kp.plan, &kp.specs, Vec::new())?;
    write_krig(&mut cs, &kp.slots, &xs, &qs, &ys, (&qidx, &pi, &pj))?;
    write_krig(&mut gs, &kp.slots, &xs, &qs, &ys, (&qidx, &pi, &pj))?;
    cs = cs.run()?;
    gs = gs.run()?;
    let cm = cs.read_f32(kp.slots.mean, qn)?;
    let gm = gs.read_f32(kp.slots.mean, qn)?;
    let cv = cs.read_f32(kp.slots.var, qn)?;
    let gv = gs.read_f32(kp.slots.var, qn)?;
    let cc = cs.read_f32(kp.slots.cone, qn)?;
    let gc = gs.read_f32(kp.slots.cone, qn)?;
    let em = max_diff(&gm, &cm, "krig/mean")?;
    let ec = max_diff(&gc, &cc, "krig/cone")?;
    let mut rv = 0.0f32;
    for q in 0..qn {
        rv = rv.max((gv[q] - cv[q]).abs() / (1.0 + cv[q].abs()));
    }
    if em > 2.5e-2 || rv > 5.0e-2 || ec > 1.0e-3 {
        return Err(format!(
            "tile-parity state/krig failed: mean={em:.3e} var_rel={rv:.3e} cone={ec:.3e} cm={:?} gm={:?}",
            &cm[..4.min(qn)],
            &gm[..4.min(qn)],
        ));
    }
    Ok((em, rv, ec))
}

fn krig_bench(p: &ParityCtx<'_>, cfg: KrigCfg) -> CudaResult<(f64, f64)> {
    let bshape = KrigShape {
        queries: 256,
        k: 16,
        dim: 64,
    };
    let bkp = krig::lower_krig(bshape, cfg, TileSchedule::default())?;
    let (bq, bpi, bpj) = krig::krig_indices(256, 16);
    let btarget = Cuda::new(Arc::clone(p.ctx), Arc::clone(p.stream), p.ver);
    let mut bgs = State::new(btarget, bkp.plan, &bkp.specs, Vec::new())?;
    write_krig(
        &mut bgs,
        &bkp.slots,
        &vec![0.1f32; 256 * 16 * 64],
        &vec![0.2f32; 256 * 64],
        &vec![0.3f32; 256 * 16],
        (&bq, &bpi, &bpj),
    )?;
    bgs = bgs.run()?;
    let t0 = Instant::now();
    for _ in 0..20 {
        bgs = bgs.run()?;
    }
    let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
    let x64 = vec![0.1f64; 16 * 64];
    let q64 = vec![0.2f64; 64];
    let y64 = vec![0.3f64; 16];
    let t1 = Instant::now();
    for _ in 0..256 {
        let lk = LocalKrig::fit_flat(&x64, 64, 16, &y64, cfg.kernel, 2.0, 1.0e-3)
            .map_err(String::from)?;
        std::hint::black_box(lk.predict_point(&x64, 64, &q64));
    }
    Ok((gpu_ms, t1.elapsed().as_secs_f64() * 1000.0))
}

fn f64_row(
    c: &KrigCase,
    q: usize,
    dims: (usize, usize),
    raw: (&[f32], &[f32], &[f32]),
    gpu: (f32, f32, f32, f32),
) -> CudaResult<(f64, f64, f64, f64)> {
    let (ekn, edn) = dims;
    let (gm, gv, gs_v, gc) = gpu;
    if !gm.is_finite() || !gv.is_finite() || gv < 0.0 || !gs_v.is_finite() {
        return Err(format!(
            "{} q={q}: invalid gpu output m={gm} v={gv} s={gs_v}",
            c.tag
        ));
    }
    let std_err = (f64::from(gs_v) - f64::from(gv).sqrt()).abs();
    let x64: Vec<f64> = raw.0[q * ekn * edn..(q + 1) * ekn * edn]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let q64: Vec<f64> = raw.1[q * edn..(q + 1) * edn]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let y64: Vec<f64> = raw.2[q * ekn..(q + 1) * ekn]
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    let lk = LocalKrig::fit_flat(&x64, edn, ekn, &y64, c.kernel, 1.5, f64::from(c.nugget))
        .map_err(String::from)?;
    let pr = lk.predict_point(&x64, edn, &q64);
    let mut want_c = f64::NEG_INFINITY;
    for i in 0..ekn {
        let mut d2 = 0.0f64;
        for c_i in 0..edn {
            let df = x64[i * edn + c_i] - q64[c_i];
            d2 += df * df;
        }
        want_c = want_c.max(y64[i] - f64::from(c.lip) * d2.sqrt());
    }
    Ok((
        (f64::from(gm) - pr.mean).abs(),
        (f64::from(gv) - pr.variance).abs() / (1.0 + pr.variance.abs()),
        std_err,
        (f64::from(gc) - want_c).abs(),
    ))
}

fn krig_inputs(
    eqn: usize,
    ekn: usize,
    edn: usize,
    all_dup: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut exs = vec![0.0f32; eqn * ekn * edn];
    let mut eqs = vec![0.0f32; eqn * edn];
    let mut eys = vec![0.0f32; eqn * ekn];
    for q in 0..eqn {
        for c_i in 0..edn {
            eqs[q * edn + c_i] = ((q * 11 + c_i * 3) as f32 * 0.31).sin();
        }
        for i in 0..ekn {
            let si = if all_dup { 0 } else { i };
            for c_i in 0..edn {
                exs[(q * ekn + i) * edn + c_i] =
                    ((q * 17 + si * 7 + c_i * 5) as f32 * 0.43).cos() * 0.8;
            }
            eys[q * ekn + i] = ((q * 13 + i * 5) as f32 * 0.37).sin() * 1.5;
        }
    }
    (exs, eqs, eys)
}

fn check_case(p: &mut ParityCtx<'_>, c: &KrigCase) -> CudaResult<()> {
    let eshape = KrigShape {
        queries: 4,
        k: c.k,
        dim: 8,
    };
    let ecfg = KrigCfg {
        kernel: c.kernel,
        lengthscale: 1.5,
        nugget: c.nugget,
        lip: c.lip,
        spd_steps: 64,
        spd_tol: 1.0e-5,
    };
    let ekp = krig::lower_krig(eshape, ecfg, TileSchedule::default())?;
    let idx = krig::krig_indices(eshape.queries, eshape.k);
    let eqn = eshape.queries as usize;
    let data = krig_inputs(eqn, eshape.k as usize, eshape.dim as usize, c.all_dup);
    let target = Cuda::new(Arc::clone(p.ctx), Arc::clone(p.stream), p.ver);
    let mut egs = State::new(target, ekp.plan, &ekp.specs, Vec::new())?;
    write_krig(
        &mut egs,
        &ekp.slots,
        &data.0,
        &data.1,
        &data.2,
        (&idx.0, &idx.1, &idx.2),
    )?;
    egs = egs.run()?;
    let gm = egs.read_f32(ekp.slots.mean, eqn)?;
    let gv = egs.read_f32(ekp.slots.var, eqn)?;
    let gs_v = egs.read_f32(ekp.slots.std, eqn)?;
    let gc = egs.read_f32(ekp.slots.cone, eqn)?;
    let mut err = [0.0f64; 4];
    for q in 0..eqn {
        let r = f64_row(
            c,
            q,
            (eshape.k as usize, eshape.dim as usize),
            (&data.0, &data.1, &data.2),
            (gm[q], gv[q], gs_v[q], gc[q]),
        )?;
        err[0] = err[0].max(r.0);
        err[1] = err[1].max(r.1);
        err[2] = err[2].max(r.2);
        err[3] = err[3].max(r.3);
    }
    if err[0] > c.tol_m || err[1] > c.tol_v || err[2] > 1e-5 || err[3] > 1e-4 {
        return Err(format!(
            "tile-parity {} vs f64 failed: mean={:.3e} var_rel={:.3e} std={:.3e} cone={:.3e}",
            c.tag, err[0], err[1], err[2], err[3]
        ));
    }
    p.passed += 1;
    println!(
        "tile-parity {:22} vs_f64 mean={:.2e} var_rel={:.2e} std={:.2e} cone={:.2e} ok",
        c.tag, err[0], err[1], err[2], err[3]
    );
    Ok(())
}

pub(super) fn check_krig(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let cfg = KrigCfg {
        kernel: KrigKernel::Matern52,
        lengthscale: 2.0,
        nugget: 1.0e-3,
        lip: 1.5,
        spd_steps: 64,
        spd_tol: 1.0e-5,
    };
    let (em, rv, ec) = krig_basic(p, cfg)?;
    let (gpu_ms, cpu_ms) = krig_bench(p, cfg)?;
    p.passed += 1;
    println!(
        "tile-parity {:22} graph=true mean={em:.2e} var_rel={rv:.2e} cone={ec:.2e} q256_gpu={gpu_ms:.3}ms cpu={cpu_ms:.2}ms ok",
        "state/krig"
    );
    let cases = [
        KrigCase {
            tag: "krig/m52_k1",
            kernel: KrigKernel::Matern52,
            k: 1,
            nugget: 1.0e-3,
            lip: 0.0,
            all_dup: false,
            tol_m: 1e-4,
            tol_v: 1e-4,
        },
        KrigCase {
            tag: "krig/rbf_k16",
            kernel: KrigKernel::SquaredExp,
            k: 16,
            nugget: 1.0e-3,
            lip: 1.5,
            all_dup: false,
            tol_m: 5e-3,
            tol_v: 1e-2,
        },
        KrigCase {
            tag: "krig/m52_k32",
            kernel: KrigKernel::Matern52,
            k: 32,
            nugget: 1.0e-3,
            lip: 1.0,
            all_dup: false,
            tol_m: 5e-3,
            tol_v: 1e-2,
        },
        KrigCase {
            tag: "krig/rbf_k32",
            kernel: KrigKernel::SquaredExp,
            k: 32,
            nugget: 1.0e-3,
            lip: 0.0,
            all_dup: false,
            tol_m: 1e-2,
            tol_v: 2e-2,
        },
        KrigCase {
            tag: "krig/all_dup",
            kernel: KrigKernel::Matern52,
            k: 16,
            nugget: 1.0e-3,
            lip: 1.0,
            all_dup: true,
            tol_m: 1e-3,
            tol_v: 5e-3,
        },
        KrigCase {
            tag: "krig/nug0",
            kernel: KrigKernel::Matern52,
            k: 8,
            nugget: 0.0,
            lip: 0.0,
            all_dup: false,
            tol_m: 5e-3,
            tol_v: 1e-2,
        },
    ];
    for c in &cases {
        check_case(p, c)?;
    }
    Ok(())
}
