use std::sync::Arc;

use ::executor::target::{Cpu, State};
use ::uop::uop::TileSchedule;
use bayesop::{GraphSpec, OptMode, PullMode, TrainCfg, TrainPlan, lower_eval, lower_train};

use super::parity_ctx::ParityCtx;
use super::target::Cuda;
use crate::capture::CudaResult;

struct ModeCase {
    label: &'static str,
    mode: OptMode,
    pull: PullMode,
    mona: Option<f32>,
    lr: f32,
}

#[derive(PartialEq)]
struct GuardSnap {
    w: Vec<f32>,
    mom: Vec<f32>,
    kz: Vec<f32>,
    rv: Vec<f32>,
    cv: Vec<f32>,
    mn: Vec<f32>,
    em: Vec<f32>,
    ep: Vec<f32>,
}

impl GuardSnap {
    fn read(tp: &TrainPlan, gs: &State<Cuda>) -> CudaResult<Self> {
        let wl = tp.slots.linears[0];
        let wlen = (wl.in_dim * wl.out_dim) as usize;
        let w_kz = wl.kacz.unwrap().op;
        let w_mnd = wl.cond.mnd().unwrap();
        Ok(Self {
            w: gs.read_f32(wl.w, wlen)?,
            mom: gs.read_f32(wl.mom, wlen)?,
            kz: gs.read_f32(w_kz, wlen)?,
            rv: gs.read_f32(w_mnd.row_v, wl.in_dim as usize)?,
            cv: gs.read_f32(w_mnd.col_v, wl.out_dim as usize)?,
            mn: gs.read_f32(wl.mona.unwrap(), wlen)?,
            em: gs.read_f32(tp.slots.emb_mom, (tp.vocab * tp.width) as usize)?,
            ep: gs.read_f32(tp.slots.emb_prec, tp.width as usize)?,
        })
    }
}

fn check_mode(
    p: &mut ParityCtx<'_>,
    g: &GraphSpec,
    seq: u32,
    tokens: &[u32],
    labels: &[u32],
    c: &ModeCase,
) -> CudaResult<()> {
    let mut cfg = TrainCfg::for_seq(seq, c.mode);
    cfg.pull = c.pull;
    cfg.mona_beta = c.mona;
    cfg.kacz_rows = 16;
    cfg.kacz_iters = 2;
    cfg.kron_rank = 16;
    let tp = lower_train(g, cfg, TileSchedule::default())?;
    let mut cs = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new())?;
    let target = Cuda::new(Arc::clone(p.ctx), Arc::clone(p.stream), p.ver);
    let mut gs = State::new(target, tp.plan.clone(), &tp.specs, Vec::new())?;
    tp.init_state(&mut cs, 42, 0.0, 0.0)?;
    tp.init_state(&mut gs, 42, 0.0, 0.0)?;
    tp.write_batch(&mut cs, tokens, labels)?;
    tp.write_batch(&mut gs, tokens, labels)?;
    for w in 0..2u64 {
        tp.rotate_kacz(&mut cs, w)?;
        tp.rotate_kacz(&mut gs, w)?;
        cs = cs.run()?;
        gs = gs.run()?;
    }
    let g0: f32 = gs.read_f32(tp.slots.nll, seq as usize)?.iter().sum::<f32>() / (seq as f32);
    tp.set_lr(&mut cs, c.lr, 0.12, 1.0)?;
    tp.set_lr(&mut gs, c.lr, 0.12, 1.0)?;
    let mut max_rel = 0.0f32;
    let mut g_end = g0;
    for s in 0..6u64 {
        tp.rotate_kacz(&mut cs, s + 2)?;
        tp.rotate_kacz(&mut gs, s + 2)?;
        cs = cs.run()?;
        gs = gs.run()?;
        let cl: f32 = cs.read_f32(tp.slots.nll, seq as usize)?.iter().sum::<f32>() / (seq as f32);
        let gl: f32 = gs.read_f32(tp.slots.nll, seq as usize)?.iter().sum::<f32>() / (seq as f32);
        if !gl.is_finite() {
            return Err(format!("{} step {s} non-finite loss {gl}", c.label));
        }
        max_rel = max_rel.max((cl - gl).abs() / (1.0 + cl.abs()));
        g_end = gl;
    }
    if max_rel > 8.0e-2 || g_end >= g0 - 0.1 {
        return Err(format!(
            "tile-parity {} failed: g0={g0:.4} g_end={g_end:.4} max_rel={max_rel:.3e}",
            c.label
        ));
    }
    p.passed += 1;
    println!(
        "tile-parity {:22} graph=true {g0:.4}->{g_end:.4} max_rel={max_rel:.2e} ok",
        c.label
    );
    Ok(())
}

fn check_guard(
    p: &mut ParityCtx<'_>,
    g: &GraphSpec,
    seq: u32,
    tokens: &[u32],
    labels: &[u32],
) -> CudaResult<()> {
    let mut gcfg = TrainCfg::for_seq(seq, OptMode::EquilDiag);
    gcfg.pull = PullMode::Kacz;
    gcfg.mona_beta = Some(0.8);
    gcfg.kacz_rows = 16;
    gcfg.kacz_iters = 1;
    gcfg.guard_spike = 1.05;
    let tp = lower_train(g, gcfg, TileSchedule::default())?;
    let target = Cuda::new(Arc::clone(p.ctx), Arc::clone(p.stream), p.ver);
    let mut gs = State::new(target, tp.plan.clone(), &tp.specs, Vec::new())?;
    tp.init_state(&mut gs, 99, 0.05, 0.1)?;
    tp.write_batch(&mut gs, tokens, labels)?;
    gs.write_f32(tp.slots.g_ema, &[0.5])?;
    gs.write_f32(tp.slots.g_acc, &[1.0])?;
    let before = GuardSnap::read(&tp, &gs)?;
    gs = gs.run()?;
    let after = GuardSnap::read(&tp, &gs)?;
    let sc = gs.read_f32(tp.slots.g_scale, 1)?[0];
    let bk = gs.read_f32(tp.slots.g_bk, 1)?[0];
    if sc != 0.0 || bk != 1.0 || before != after {
        return Err(format!(
            "tile-parity state/guard failed: scale={sc} bk={bk} w={} mom={} kz={} rv={} cv={} mona={} em={} ep={}",
            before.w == after.w,
            before.mom == after.mom,
            before.kz == after.kz,
            before.rv == after.rv,
            before.cv == after.cv,
            before.mn == after.mn,
            before.em == after.em,
            before.ep == after.ep
        ));
    }
    let ema_b = gs.read_f32(tp.slots.g_ema, 1)?;
    let bk_b = gs.read_f32(tp.slots.g_bk, 1)?;
    let acc_b = gs.read_f32(tp.slots.g_acc, 1)?;
    let val_tok: Vec<u32> = (0..seq).map(|i| (i * 11 + 7) % 48).collect();
    let val_lbl: Vec<u32> = (0..seq).map(|i| (i * 11 + 8) % 48).collect();
    let (gs_e, eval_l) = tp.eval_loss(gs, &val_tok, &val_lbl)?;
    gs = gs_e;
    let post = GuardSnap::read(&tp, &gs)?;
    if !eval_l.is_finite()
        || gs.read_f32(tp.slots.g_ema, 1)? != ema_b
        || gs.read_f32(tp.slots.g_bk, 1)? != bk_b
        || gs.read_f32(tp.slots.g_acc, 1)? != acc_b
        || post.w != after.w
        || post.mom != after.mom
        || post.kz != after.kz
        || post.rv != after.rv
        || post.ep != after.ep
    {
        return Err(format!(
            "tile-parity state/eval_loss mutated persistent state (loss={eval_l})"
        ));
    }
    p.passed += 1;
    println!(
        "tile-parity {:22} graph=true scale=0 bk=1 exact_skip=true eval_pure=true ok",
        "state/guard"
    );
    for dt in [None, gcfg.gemm_dtype] {
        let ep = lower_eval(g, seq, TileSchedule::default(), dt)?;
        let et = Cuda::new(Arc::clone(p.ctx), Arc::clone(p.stream), p.ver);
        let mut es = State::new(et, ep.plan.clone(), &ep.specs, Vec::new())?;
        ep.sync_train(&mut es, &tp, &gs)?;
        let (_, flash_l) = ep.eval_loss(es, &val_tok, &val_lbl)?;
        if (eval_l - flash_l).abs() >= 5.0e-3 {
            return Err(format!(
                "tile-parity state/flash_eval dt={dt:?} mismatch: train={eval_l:.6} flash={flash_l:.6}"
            ));
        }
    }
    p.passed += 1;
    println!("tile-parity {:22} graph=true flash_eval=ok", "state/flash");
    Ok(())
}

pub(super) fn check_train(p: &mut ParityCtx<'_>) -> CudaResult<()> {
    let g = GraphSpec::dense_transformer(32, 2, 4, 2, 64, 48);
    let seq = 32u32;
    let tokens: Vec<u32> = (0..seq).map(|i| (i * 5 + 1) % 48).collect();
    let labels: Vec<u32> = (0..seq).map(|i| (i * 5 + 2) % 48).collect();
    let cases = [
        ModeCase {
            label: "state/mnd_polar",
            mode: OptMode::EquilPolar,
            pull: PullMode::Backprop,
            mona: Some(0.8),
            lr: 0.04,
        },
        ModeCase {
            label: "state/mnd_diag",
            mode: OptMode::EquilDiag,
            pull: PullMode::Backprop,
            mona: None,
            lr: 0.025,
        },
        ModeCase {
            label: "state/polar_kacz",
            mode: OptMode::Polar,
            pull: PullMode::Kacz,
            mona: None,
            lr: 0.04,
        },
        ModeCase {
            label: "state/kron_polar",
            mode: OptMode::NystromPolar,
            pull: PullMode::Backprop,
            mona: None,
            lr: 0.04,
        },
        ModeCase {
            label: "state/kron_diag",
            mode: OptMode::NystromDiag,
            pull: PullMode::Backprop,
            mona: None,
            lr: 0.025,
        },
    ];
    for c in &cases {
        check_mode(p, &g, seq, &tokens, &labels, c)?;
    }
    check_guard(p, &g, seq, &tokens, &labels)
}
