use std::sync::Arc;

use baux_bayesop::{OptMode, ProxCfg, ProxShape, PullMode, StepShape, lower_boep, lower_prox};
use baux_ir::target::{Cpu, State};
use baux_ir::uop::{Access, DType, Dim, KernelSpec, TileSchedule};
use baux_ir::{self as ir, belief};

use super::bits::{fill_vec, max_diff};
use super::parity_ctx::ParityCtx;
use super::target::Cuda;
use crate::capture::CudaResult;

fn belief_lift(p: &mut ParityCtx<'_>, m: u32, n: u32, g: Vec<f32>) -> CudaResult<()> {
    let mn = (m * n) as usize;
    let red_max = KernelSpec {
        name: "par_rmax",
        dims: vec!["m", "n"],
        bufs: vec![
            ir::buf(
                "x",
                DType::F32,
                ir::Shape::Mat(Dim::Sym("m"), Dim::Sym("n")),
                Access::Read,
            ),
            ir::buf(
                "out",
                DType::F32,
                ir::Shape::Vec(Dim::Sym("m")),
                Access::Write,
            ),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: ir::Pattern::RowReduce {
            rows: Dim::Sym("m"),
            cols: Dim::Sym("n"),
            op: ir::ReduceOp::Max,
            map_in: ir::Expr::mat(0),
            out_buf: 1,
            post: vec![],
        },
    };
    let rmb = belief::lift_reduce(
        &red_max,
        0,
        belief::Order::Gh3,
        ["par_rm_fm", "par_rm_fv", "par_rm_nz", "par_rm_bw"],
    )?;
    let vx = vec![0.25f32; mn];
    p.check_spec(
        &rmb.fwd_mean,
        &[("m", m), ("n", n)],
        &[],
        &[g.clone(), vec![0.0; m as usize], vx.clone()],
        1e-4,
    )?;
    p.check_spec(
        &rmb.fwd_var,
        &[("m", m), ("n", n)],
        &[],
        &[g, vec![0.0; m as usize], vx],
        1e-4,
    )
}

pub(super) fn check_belief(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let (m, n) = (32u32, 64u32);
    let mn = (m * n) as usize;
    let g = fill_vec(mn, 1001, 1.0);
    let ema_g = fill_vec(mn, 1002, 0.5);
    p.check_spec(
        &belief::mona_blend("par_mona"),
        &[("m", m), ("n", n)],
        &[0.9],
        &[g.clone(), ema_g.clone()],
        1e-5,
    )?;
    let bw_a: Vec<f32> = fill_vec(mn, 1003, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect();
    let bw_p: Vec<f32> = fill_vec(mn, 1004, 0.5)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect();
    let bw_g = fill_vec(mn, 1005, 0.2);
    p.check_spec(
        &belief::bw_prox("par_bw"),
        &[("m", m), ("n", n)],
        &[0.5, 0.05],
        &[bw_a, bw_p, bw_g],
        1e-4,
    )?;
    let mut r_ema = vec![1.0f32; m as usize];
    let mut c_ema = vec![1.0f32; n as usize];
    p.check_spec(
        &belief::mnd_rows("par_mnd_r"),
        &[("m", m), ("n", n)],
        &[0.9],
        &[
            g.clone(),
            ema_g.clone(),
            vec![0.0; m as usize],
            r_ema.clone(),
        ],
        1e-4,
    )?;
    p.check_spec(
        &belief::mnd_cols("par_mnd_c"),
        &[("n", n), ("m", m)],
        &[0.9],
        &[g.clone(), ema_g, vec![0.0; n as usize], c_ema.clone()],
        1e-4,
    )?;
    for (i, v) in r_ema.iter_mut().enumerate() {
        *v = 0.5 + (i as f32) * 0.1;
    }
    for (j, v) in c_ema.iter_mut().enumerate() {
        *v = 0.5 + (j as f32) * 0.05;
    }
    p.check_spec(
        &belief::mnd_scale("par_mnd_s"),
        &[("m", m), ("n", n)],
        &[1.0, 1.0, 1.0e-4],
        &[g.clone(), r_ema, c_ema],
        1e-4,
    )?;
    let y0 = fill_vec(mn, 1006, 2.0);
    let zs = fill_vec(mn, 1007, 1.5);
    for (kind, name) in [
        (belief::ProxKind::Sign, "par_prox_s"),
        (belief::ProxKind::Relu, "par_prox_r"),
        (belief::ProxKind::Clamp, "par_prox_c"),
    ] {
        p.check_spec(
            &belief::prox_step(kind, name),
            &[("m", m), ("n", n)],
            &[1.0, 2.0],
            &[y0.clone(), zs.clone(), vec![0.0; mn], vec![0.0; mn]],
            1e-5,
        )?;
    }
    p.check_spec(
        &belief::ctrl_guard("par_guard"),
        &[],
        &[0.5, 0.9, 1.5, 1.0],
        &[vec![20.0], vec![5.0], vec![0.0], vec![0.0], vec![1.0]],
        1e-6,
    )?;
    belief_lift(p, m, n, g)
}

pub(super) fn check_state(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let shape = StepShape {
        seq: 32,
        dim: 32,
        hidden: 32,
        vocab: 32,
    };
    let sp = lower_boep(shape, 0.05, 0.1, 0.5, 0.0, 0.05, TileSchedule::default())?;
    let mut cpu_s = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new())?;
    let target = Cuda::new(Arc::clone(p.ctx), Arc::clone(p.stream), p.ver);
    let mut cud_s = State::new(target, sp.plan, &sp.specs, Vec::new())?;
    let x = fill_vec((shape.seq * shape.dim) as usize, 1201, 0.5);
    let labels: Vec<u32> = (0..shape.seq).map(|i| (i * 7 + 3) % shape.vocab).collect();
    let nw = vec![1.0f32; shape.dim as usize];
    let w1 = fill_vec((shape.dim * shape.hidden) as usize, 1202, 0.2);
    let w2 = fill_vec((shape.hidden * shape.vocab) as usize, 1203, 0.2);
    let mut eye = vec![0.0f32; (shape.vocab * shape.vocab) as usize];
    for i in 0..shape.vocab as usize {
        eye[i * shape.vocab as usize + i] = 1.0;
    }
    cpu_s.write_f32(sp.slots.x, &x)?;
    cud_s.write_f32(sp.slots.x, &x)?;
    cpu_s.write_u32(sp.slots.labels, &labels)?;
    cud_s.write_u32(sp.slots.labels, &labels)?;
    cpu_s.write_f32(sp.slots.norm_w, &nw)?;
    cud_s.write_f32(sp.slots.norm_w, &nw)?;
    cpu_s.write_f32(sp.slots.w_in, &w1)?;
    cud_s.write_f32(sp.slots.w_in, &w1)?;
    cpu_s.write_f32(sp.slots.w_out, &w2)?;
    cud_s.write_f32(sp.slots.w_out, &w2)?;
    if let Some(wh) = sp.slots.whitener {
        cpu_s.write_f32(wh, &eye)?;
        cud_s.write_f32(wh, &eye)?;
    }
    for _ in 0..5 {
        cpu_s = cpu_s.run()?;
        cud_s = cud_s.run()?;
    }
    let cnll = cpu_s.read_f32(sp.slots.nll, shape.seq as usize)?;
    let gnll = cud_s.read_f32(sp.slots.nll, shape.seq as usize)?;
    let err = max_diff(&gnll, &cnll, "state/boep")?;
    if err > 1e-2 {
        return Err(format!("tile-parity state/boep failed: max_err={err:.3e}"));
    }
    p.passed += 1;
    println!(
        "tile-parity {:22} graph=true steps=5 max_err={err:.3e} ok",
        "state/boep"
    );
    Ok(())
}

pub(super) fn check_prox(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let shape = ProxShape {
        seq: 32,
        dim: 16,
        hidden: 32,
        layers: 2,
        vocab: 4,
    };
    let cfg = ProxCfg {
        kind: belief::ProxKind::Sign,
        mode: OptMode::MndPolar,
        pull: PullMode::Kacz,
        gamma: 1.0,
        gamma_p: 4.0,
        tgt_step: 2.5,
        kacz_rows: 16,
        kacz_iters: 2,
        ridge: 0.02,
        ..ProxCfg::default()
    };
    let pp = lower_prox(shape, cfg, TileSchedule::default())?;
    let target = Cuda::new(Arc::clone(p.ctx), Arc::clone(p.stream), p.ver);
    let mut gs = State::new(target, pp.plan.clone(), &pp.specs, Vec::new())?;
    pp.init_state(&mut gs, 7, 0.015)?;
    let mut x = vec![0.0f32; 32 * 16];
    let mut labels = vec![0u32; 32];
    for i in 0..32 {
        let cls = (i % 4) as u32;
        labels[i] = cls;
        for c_i in 0..16 {
            let sig = if c_i / 4 == cls as usize { 1.0 } else { -0.5 };
            x[i * 16 + c_i] = sig + 0.1 * ((i * 11 + c_i * 3) as f32).sin();
        }
    }
    gs.write_f32(pp.slots.x, &x)?;
    gs.write_u32(pp.slots.labels, &labels)?;
    let w0_pre = gs.read_f32(pp.slots.hidden[0].w, 16 * 32)?;
    gs = gs.run()?;
    let l0: f32 = gs.read_f32(pp.slots.nll, 32)?.iter().sum::<f32>() / 32.0;
    for _ in 0..20 {
        gs = gs.run()?;
    }
    let l1: f32 = gs.read_f32(pp.slots.nll, 32)?.iter().sum::<f32>() / 32.0;
    let w0_post = gs.read_f32(pp.slots.hidden[0].w, 16 * 32)?;
    let max_dw = w0_pre
        .iter()
        .zip(w0_post.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if max_dw <= 1.0e-2 || !l1.is_finite() || l1 >= l0 - 0.15 {
        return Err(format!(
            "tile-parity state/prox_sign failed: {l0:.4}->{l1:.4} max_dw={max_dw:.4}"
        ));
    }
    p.passed += 1;
    println!(
        "tile-parity {:22} graph=true {l0:.4}->{l1:.4} max_dw={max_dw:.4} ok",
        "state/prox_sign"
    );
    Ok(())
}
