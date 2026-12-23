use std::time::Instant;

use ::cpu::cpu;
use ::ops::ops;
use ::tiles::tile::{self, TileGraph, TileTarget};
use ::uop::uop::{DType, TileSchedule};
use baux_opt::semantics::arena::{ARENA_ALIGN, ArenaPlan, LiveSpan};

use super::arena::CudaArena;
use super::audit::{f16_bgemm, swz_bgemm};
use super::bits::{fill_vec, max_diff};
use super::module::TileModule;
use super::parity_ctx::ParityCtx;
use crate::capture::{CudaResult, cuda_error, read_prefix, upload};

fn check_lowp(p: &mut ParityCtx<'_>, def: TileSchedule) -> CudaResult<()> {
    let (hb, hm, hn, hk) = (2u32, 64u32, 96u32, 64u32);
    let henv = [("batch", hb), ("m", hm), ("n", hn), ("k", hk)];
    let ha = fill_vec((hb * hm * hk) as usize, 811, 0.5);
    let h_rhs = fill_vec((hb * hk * hn) as usize, 812, 0.5);
    let hc = vec![0.0f32; (hb * hm * hn) as usize];
    p.check_spec(
        &f16_bgemm(def),
        &henv,
        &[1.0],
        &[ha.clone(), h_rhs.clone(), hc.clone()],
        5e-2,
    )?;
    for (ta, tb) in [(false, false), (false, true), (true, false)] {
        p.check_spec(
            &ops::bgemm_half(ta, tb, false, def),
            &henv,
            &[],
            &[ha.clone(), h_rhs.clone(), hc.clone()],
            5e-2,
        )?;
        p.check_spec(
            &ops::bgemm_bf16(ta, tb, false, def),
            &henv,
            &[],
            &[ha.clone(), h_rhs.clone(), hc.clone()],
            8e-2,
        )?;
        if !ta {
            let mut bfo = ops::bgemm_bf16(ta, tb, false, def);
            bfo.name = if tb { "bgemm_nt_bfo" } else { "bgemm_nn_bfo" };
            bfo.bufs[2].dtype = DType::Bf16;
            p.check_spec(
                &bfo,
                &henv,
                &[],
                &[ha.clone(), h_rhs.clone(), hc.clone()],
                1.2e-1,
            )?;
        }
    }
    p.check_spec(
        &ops::cast_f16(),
        &[("m", hm), ("n", hk)],
        &[],
        &[ha.clone(), vec![0.0; (hm * hk) as usize]],
        1e-3,
    )?;
    p.check_spec(
        &ops::cast_bf16(),
        &[("m", hm), ("n", hk)],
        &[],
        &[ha.clone(), vec![0.0; (hm * hk) as usize]],
        1e-2,
    )?;
    p.check_spec(
        &ops::ftu_tau(),
        &[("n", 32)],
        &[5.0],
        &[vec![2.5; 32], vec![0.0], vec![0.0]],
        1e-5,
    )?;
    let bias = fill_vec(hn as usize, 813, 0.25);
    p.check_spec(
        &ops::gemm_epilogue(def),
        &henv,
        &[0.5],
        &[ha, h_rhs, bias, hc],
        5e-2,
    )
}

pub(super) fn check_gemms(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let def = TileSchedule::default();
    let (batch, m, n, k) = (3u32, 72u32, 84u32, 100u32);
    let env = [("batch", batch), ("m", m), ("n", n), ("k", k)];
    let a = fill_vec((batch * m * k) as usize, 801, 0.5);
    let b = fill_vec((batch * k * n) as usize, 802, 0.5);
    let c_init = fill_vec((batch * m * n) as usize, 803, 0.25);
    let c_zero = vec![0.0f32; (batch * m * n) as usize];

    for (ta, tb, accum) in [
        (false, false, false),
        (false, true, false),
        (true, false, false),
        (true, true, false),
        (true, false, true),
    ] {
        let spec = ops::bgemm(ta, tb, accum, def);
        let c0 = if accum {
            c_init.clone()
        } else {
            c_zero.clone()
        };
        p.check_spec(&spec, &env, &[0.75], &[a.clone(), b.clone(), c0], 5e-2)?;
    }
    p.check_spec(&swz_bgemm(def), &env, &[0.75], &[a, b, c_zero], 5e-2)?;
    check_lowp(p, def)
}

fn check_spd(p: &mut ParityCtx<'_>, def: TileSchedule) -> CudaResult<()> {
    let (sb, sd, ssteps) = (4u32, 24u32, 20u32);
    let sdd = (sd * sd) as usize;
    let mut g_spd = vec![0.0f32; sb as usize * sdd];
    for b in 0..sb as usize {
        let v: Vec<f32> = (0..sd as usize)
            .map(|i| (((i + b * 3) as f32 * 0.41).sin()) / (sd as f32).sqrt())
            .collect();
        for i in 0..sd as usize {
            for j in 0..sd as usize {
                let diag = if i == j { 0.5 + 0.1 * (i as f32) } else { 0.0 };
                g_spd[b * sdd + i * sd as usize + j] = diag + 25.0 * v[i] * v[j];
            }
        }
    }
    p.check_spec(
        &ops::spd_tiny(def),
        &[("batch", sb), ("dim", sd), ("steps", ssteps)],
        &[1.0e-3, 1.0e-4],
        &[
            g_spd,
            vec![0.0; sb as usize * sdd],
            vec![0.0; sb as usize * sdd],
        ],
        5e-3,
    )?;
    let mut g_bad = vec![0.0f32; 16];
    for i in 0..4 {
        g_bad[i * 4 + i] = 2.0;
    }
    g_bad[0] = f32::NAN;
    g_bad[5] = f32::INFINITY;
    g_bad[2] = f32::NEG_INFINITY;
    p.check_spec(
        &ops::spd_tiny(def),
        &[("batch", 1), ("dim", 4), ("steps", 20)],
        &[1.0e-2, 1.0e-4],
        &[g_bad, vec![0.0; 16], vec![0.0; 16]],
        1e-4,
    )?;
    p.check_spec(
        &ops::spd_tiny(def),
        &[("batch", 2), ("dim", 1), ("steps", 16)],
        &[1.0e-3, 1.0e-5],
        &[vec![4.0, 0.25], vec![0.0; 2], vec![0.0; 2]],
        1e-5,
    )?;
    let mut g32 = vec![0.0f32; 32 * 32];
    for i in 0..32 {
        for j in 0..32 {
            let d2 = ((i as f32 - j as f32) * 0.25).powi(2);
            g32[i * 32 + j] = (-0.5 * d2).exp();
        }
    }
    p.check_spec(
        &ops::spd_tiny(def),
        &[("batch", 1), ("dim", 32), ("steps", 32)],
        &[1.0e-2, 0.0],
        &[g32.clone(), vec![0.0; 1024], vec![0.0; 1024]],
        5e-3,
    )?;
    p.check_spec(
        &ops::spd_tiny(def),
        &[("batch", 1), ("dim", 32), ("steps", 1)],
        &[1.0e-2, 1.0e-4],
        &[g32, vec![0.0; 1024], vec![0.0; 1024]],
        1e-4,
    )
}

fn spd_residual(g_b: &[f32], inv0: &[f32]) -> f64 {
    let tr0: f64 = (0..16).map(|i| f64::from(g_b[i * 16 + i])).sum();
    let tau0 = (1.0e-3 * tr0 / 16.0).max(1.0e-9);
    let mut res_sq = 0.0f64;
    for i in 0..16 {
        for j in 0..16 {
            let mut acc = 0.0f64;
            for k in 0..16 {
                let s_ik = f64::from(g_b[i * 16 + k]) + if i == k { tau0 } else { 0.0 };
                acc += s_ik * f64::from(inv0[k * 16 + j]);
            }
            let diff = acc - if i == j { 1.0 } else { 0.0 };
            res_sq += diff * diff;
        }
    }
    res_sq.sqrt()
}

fn bench_spd(p: &ParityCtx<'_>, def: TileSchedule) -> CudaResult<()> {
    let (b_n, d_n, st_n) = (256u32, 16u32, 20u32);
    let mut g_b = vec![0.0f32; (b_n * d_n * d_n) as usize];
    for bi in 0..b_n as usize {
        for i in 0..d_n as usize {
            let si = if i == 1 { 0 } else { i };
            for j in 0..d_n as usize {
                let sj = if j == 1 { 0 } else { j };
                let d2 = ((si as f32 - sj as f32) * 0.35).powi(2);
                g_b[bi * 256 + i * 16 + j] = (-0.5 * d2).exp();
            }
        }
    }
    let dg = upload(p.stream, &g_b)?;
    let dq = upload(p.stream, &vec![0.0f32; g_b.len()])?;
    let di = upload(p.stream, &vec![0.0f32; g_b.len()])?;
    let ptrs = [dg.cu_deviceptr(), dq.cu_deviceptr(), di.cu_deviceptr()];
    let env = [("batch", b_n), ("dim", d_n), ("steps", st_n)];
    let mut fast_sched = def;
    fast_sched.relax_fp = true;
    for (tag, sched) in [("ozaki6", def), ("markidis3", fast_sched)] {
        let spec = ops::spd_tiny(sched);
        let module = TileModule::from_spec(p.ctx.clone(), &spec, p.ver)?;
        let func = module.get_func(spec.name)?;
        let (regs, smem, local) = module.audit_func(spec.name)?;
        for _ in 0..5 {
            module.launch_func(func, p.stream, &spec, &env, &[1.0e-3, 1.0e-4], &ptrs)?;
        }
        p.stream.synchronize().map_err(cuda_error)?;
        let t0 = Instant::now();
        for _ in 0..100 {
            module.launch_func(func, p.stream, &spec, &env, &[1.0e-3, 1.0e-4], &ptrs)?;
        }
        p.stream.synchronize().map_err(cuda_error)?;
        let us = t0.elapsed().as_secs_f64() * 1.0e6 / 100.0;
        let mut inv0 = vec![0.0f32; 256];
        // SAFETY: `inv0` has 256 initialized f32 slots (`256 * 4` bytes) and
        // `synchronize()` completes before `inv0` is read.
        unsafe {
            cuda_core::simt::memory::memcpy_dtoh_async(
                inv0.as_mut_ptr(),
                di.cu_deviceptr(),
                256 * std::mem::size_of::<f32>(),
                p.stream.cu_stream(),
            )
            .map_err(cuda_error)?;
        }
        p.stream.synchronize().map_err(cuda_error)?;
        let res_f = spd_residual(&g_b, &inv0);
        println!(
            "tile-parity spd_tiny_bench         {tag:9} regs={regs:3} smem={smem:5}B local={local}B b=256 d=16 steps=20 avg={us:.1}us res_f={res_f:.3e} ok"
        );
    }
    Ok(())
}

pub(super) fn check_attns(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let def = TileSchedule::default();
    let (heads, seq_q, seq_kv, hd) = (2u32, 48u32, 64u32, 64u32);
    let env = [
        ("heads", heads),
        ("seq_q", seq_q),
        ("seq_kv", seq_kv),
        ("head_dim", hd),
    ];
    let q = fill_vec((heads * seq_q * hd) as usize, 901, 0.5);
    let k = fill_vec((heads * seq_kv * hd) as usize, 902, 0.5);
    let v = fill_vec((heads * seq_kv * hd) as usize, 903, 0.5);
    let out = vec![0.0f32; (heads * seq_q * hd) as usize];
    for causal in [false, true] {
        p.check_spec(
            &ops::flash_attn(causal, def),
            &env,
            &[1.0f32 / 8.0],
            &[q.clone(), k.clone(), v.clone(), out.clone()],
            5e-2,
        )?;
    }
    let cenv = [
        ("heads", heads),
        ("seq_q", seq_q),
        ("seq_kv", seq_kv),
        ("head_dim", hd),
        ("canvas0", 40u32),
    ];
    p.check_spec(
        &ops::flash_canvas(def),
        &cenv,
        &[1.0f32 / 8.0],
        &[q, k, v, out],
        5e-2,
    )?;
    let (sq2, sk2) = (64u32, 64u32);
    let env2 = [
        ("heads", heads),
        ("seq_q", sq2),
        ("seq_kv", sk2),
        ("head_dim", hd),
        ("canvas0", 48u32),
    ];
    let q2 = fill_vec((heads * sq2 * hd) as usize, 904, 0.5);
    let k2 = fill_vec((heads * sk2 * hd) as usize, 905, 0.5);
    let v2 = fill_vec((heads * sk2 * hd) as usize, 906, 0.5);
    p.check_spec(
        &ops::flash_canvas(def),
        &env2,
        &[1.0f32 / 8.0],
        &[q2, k2, v2, vec![0.0f32; (heads * sq2 * hd) as usize]],
        5e-2,
    )?;
    check_spd(p, def)?;
    bench_spd(p, def)
}

pub(super) fn check_arena(p: &ParityCtx<'_>) -> CudaResult<()> {
    let spec = ops::axpby();
    let (m, n) = (32u32, 64u32);
    let env = [("m", m), ("n", n)];
    let scalars = [1.5f32, -0.5f32, 0.25f32];
    let elems = (m * n) as usize;
    let byte_len = elems * std::mem::size_of::<f32>();
    let bytes = byte_len as u64;
    let x = fill_vec(elems, 951, 1.0);
    let y = fill_vec(elems, 952, 1.0);
    let mut cpu_bufs = vec![x.clone(), y.clone(), vec![0.0f32; elems]];
    let cpu_u32 = vec![Vec::<u32>::new(); 3];
    cpu::eval_kernel(&spec, &env, &scalars, &mut cpu_bufs, &cpu_u32)?;

    let spans = [
        LiveSpan::new(0, bytes, 0, 1),
        LiveSpan::new(1, bytes, 0, 1),
        LiveSpan::new(2, bytes, 0, 1),
    ];
    let plan = ArenaPlan::solve_tlsf(&spans, ARENA_ALIGN);
    if !plan.verify_disjoint(&spans) {
        return Err("CudaArena plan failed disjointness check".into());
    }
    let arena = CudaArena::allocate(p.stream, plan)?;
    let px = arena.slot_ptr(0).ok_or("missing arena slot 0")?;
    let py = arena.slot_ptr(1).ok_or("missing arena slot 1")?;
    let pd = arena.slot_ptr(2).ok_or("missing arena slot 2")?;

    p.ctx.bind_to_thread().map_err(cuda_error)?;
    // SAFETY: `px` and `py` point to disjoint `byte_len`-byte slots inside
    // `arena`; `x` and `y` remain live through `p.stream.synchronize()`.
    unsafe {
        cuda_core::simt::memory::memcpy_htod_async(px, x.as_ptr(), byte_len, p.stream.cu_stream())
            .map_err(cuda_error)?;
        cuda_core::simt::memory::memcpy_htod_async(py, y.as_ptr(), byte_len, p.stream.cu_stream())
            .map_err(cuda_error)?;
    }

    let module = TileModule::from_spec(p.ctx.clone(), &spec, p.ver)?;
    let (regs, smem, local) = module.audit_func(spec.name)?;
    module.launch(p.stream, &spec, &env, &scalars, &[px, py, pd])?;

    let mut got = vec![0.0f32; elems];
    // SAFETY: `pd` points to a disjoint `byte_len`-byte slot in `arena`,
    // `got` has `elems` initialized f32 slots, and `synchronize()` finishes
    // before `got` is read.
    unsafe {
        cuda_core::simt::memory::memcpy_dtoh_async(
            got.as_mut_ptr(),
            pd,
            byte_len,
            p.stream.cu_stream(),
        )
        .map_err(cuda_error)?;
    }
    p.stream.synchronize().map_err(cuda_error)?;

    let err = max_diff(&got, &cpu_bufs[2], "arena/axpby")?;
    if err > 1e-4 {
        return Err(format!(
            "tile-parity arena/axpby failed: max_err={err:.3e} > 1e-4"
        ));
    }
    println!(
        "tile-parity {:22} regs={regs:3} smem={smem:6}B local={local}B max_err={err:.3e} ok",
        "arena/axpby"
    );
    Ok(())
}

/// Build `g` for `target`, run it on the GPU over `ins` (plus a zeroed output
/// tile when `out == ins.len()`), and compare tile `out` against `eval_cpu`.
fn tgraph_case(
    p: &mut ParityCtx<'_>,
    (g, target, tag): (&TileGraph, TileTarget, &str),
    (ins, params, env): (&[Vec<f32>], &[f32], &[(&str, u32)]),
    out: usize,
) -> CudaResult<()> {
    let m = TileModule::from_tgraph(p.ctx.clone(), g, target, p.ver, env)?;
    let (regs, smem, local) = m.audit_func(g.name)?;
    if local > 0 {
        return Err(format!("tile-parity {tag} spilled {local} B"));
    }
    let mut bufs = Vec::new();
    for v in ins {
        bufs.push(upload(p.stream, v)?);
    }
    if out >= ins.len() {
        bufs.push(upload(p.stream, &vec![0.0f32; 1024])?);
    }
    let ptrs: Vec<u64> = bufs.iter().map(|b| b.cu_deviceptr()).collect();
    m.launch_tgraph(p.stream, g.name, &ptrs, params)?;
    p.stream.synchronize().map_err(cuda_error)?;
    let got = read_prefix(&bufs[out], p.stream, 1024)?;
    let cpu_out = tile::eval_cpu(g, ins, params, env)?;
    let err = max_diff(&got, &cpu_out[out], tag)?;
    let tol = if tag == "tile_flash" { 1e-2 } else { 5e-3 };
    if err > tol {
        return Err(format!("tile-parity {tag} err={err:.3e} > {tol:e}"));
    }
    println!(
        "tile-parity {:22} regs={regs:3} smem={smem:6}B local={local}B max_err={err:.3e} ok",
        format!("tilegraph/{}", tag.trim_start_matches("tile_"))
    );
    p.passed += 1;
    Ok(())
}

/// Live NVIDIA GPU parity for the unified [`TileGraph`] pipeline
/// (`gemm_graph`, `polar_graph`, and `flash_graph` vs `ir::tile::eval_cpu`,
/// `0 B` spills).
pub(super) fn check_tgraph(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let target = TileTarget::ada();
    let cfg = tile::OptConfig::default();
    let mut g = tile::gemm_graph(target, 32, 32, 32, DType::F32, false, false);
    tile::opt_graph(&mut g, target, cfg)?;
    let ab = [fill_vec(1024, 501, 0.5), fill_vec(1024, 502, 0.5)];
    let env = [("k", 32u32)];
    tgraph_case(p, (&g, target, "tile_gemm"), (&ab, &[], &env), 2)?;

    let mut g = tile::polar_graph(target, 32, 2, DType::F32);
    tile::opt_graph(&mut g, target, cfg)?;
    let x = [fill_vec(1024, 503, 0.1)];
    tgraph_case(
        p,
        (&g, target, "tile_polar"),
        (&x, &[2.0, -1.5, 0.5], &[]),
        0,
    )?;

    let mut g = tile::flash_graph(target, DType::F32, 32);
    tile::opt_graph(&mut g, target, cfg)?;
    let qkv = [
        fill_vec(1024, 504, 0.5),
        fill_vec(1024, 505, 0.5),
        fill_vec(1024, 506, 0.5),
    ];
    let env = [("seq_kv", 32u32)];
    tgraph_case(p, (&g, target, "tile_flash"), (&qkv, &[0.25], &env), 3)
}
