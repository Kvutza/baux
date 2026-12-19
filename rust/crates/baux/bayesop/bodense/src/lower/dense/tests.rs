#![allow(unused_imports)]
use super::super::emit::{CastCache, SpecBag, f32_sched, kstep, make_view, mat_flip};
use super::super::kacz::{
    KaczSpec, col_mean, emit_kacz, gated_add, pick_iters, rotate_rows, row_gather, sub_mean,
};
use super::super::opt_ops::{
    OptMode, ada_bscale, ada_scale, anorm_dual, block_anorm, col_sqema, gated_copy, gated_mom,
    gated_norm, gated_polya, gated_step, gs_bproj, gs_edot, gs_mdot, gs_proj, mat_anorm, mat_rnorm,
    mat_snorm, mnd_apply, mnd_gcols, mnd_grows, mona_ssa, mv_col, mv_init, mv_row, norm_grad,
    norm_part, norm_sum, rel_fuse, rel_invb, rel_kdiff, rel_mom, rmt_fuse, rmt_kdiff, rmt_qgate,
    rmt_shift, row_ssq, tied_clip, tied_free, tied_step, tied_tau, vec_sum,
};
use super::super::opt_ops::{TIED_RIDGE, VAR_FLOOR};
use super::super::opt_sub::{RmtSlots, SpikeSlots, StripSlots};
use super::super::opt_sub::{emit_frob, emit_tied};
use super::super::update::{KaczSlot, MatSlot, OptSpec, alloc_mat, emit_matstep, init_cond};
use crate::exec::DUAL_RIDGE;
use ::belief::belief::{self, ProxKind};
use ::executor::target::{
    CTRL_ACC, CTRL_BETA, CTRL_DECAY, CTRL_ELR, CTRL_LEN, CTRL_LR, CTRL_PHASE, CTRL_RIDGE,
    CTRL_SCALE, State, Target,
};
use ::fuse::fuse::{fuse_plan, fuse_split};
use ::ops::ops;
use ::plan::plan::{CompiledPlan, PlanBuilder, Sharding, ValId};
use ::uop::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf,
    sp,
};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::{ArenaLane, BlockLayout};
use semantics::bayes_op::model::{BlockOp, GraphSpec};
use semantics::bayes_op::protocol::token_csr;
use semantics::muon::MEQ_FLOOR;
use semantics::real::Real;

use super::super::kacz::{kacz_pred, kacz_vupd};
use super::super::opt_ops::{MND_EPS, MND_FLOOR, MND_HI, REL_ALPHA, REL_SEC};
use super::super::opt_sub::{
    alloc_rmt, alloc_strip, emit_afrob, emit_mgs, emit_snorm, init_rmt, init_strip, rel_faml,
    rmt_polar, strip_polar, strip_split,
};
use super::*;
use ::executor::target::Cpu;
use ::hlo::hlo;
use ::msl::metal;
use ::plan::plan::PlanOp;
use ::tileir::tileir;

#[test]
fn train_emit() {
    let specs = canonical_train();
    let env = [
        ("r", 8),
        ("t", 16),
        ("n", 16),
        ("m", 16),
        ("d", 16),
        ("ht", 32),
        ("kvt", 16),
        ("qc", 32),
        ("qh", 2),
        ("kvh", 1),
        ("hd", 8),
        ("ff", 32),
        ("gu", 64),
    ];
    for spec in &specs {
        spec.validate().expect(spec.name);
        let _ = hlo::emit_hlo(spec, &env).expect(spec.name);
        for sm in [80u32, 90, 100] {
            let _ = tileir::emit_bytecode(spec, sm, tileir::TileIrVersion::V13_3).expect(spec.name);
        }
    }
    let prog = ::uop::uop::Program {
        name: "train_all",
        kernels: specs,
    };
    let msl = metal::emit_program(&prog).unwrap();
    assert!(msl.contains("qkv_rope"));
    assert!(msl.contains("swiglu_gh3"));
}

#[test]
fn train_gqa() {
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
    for (mode, pull, mona) in [
        (OptMode::EquilPolar, PullMode::Backprop, Some(0.8)),
        (OptMode::EquilDiag, PullMode::Backprop, None),
        (OptMode::Polar, PullMode::Kacz, None),
        (OptMode::ColScale, PullMode::Backprop, None),
        (OptMode::NystromPolar, PullMode::Kacz, None),
        (OptMode::NystromDiag, PullMode::Backprop, None),
    ] {
        let mut cfg = TrainCfg::for_seq(16, mode);
        cfg.pull = pull;
        cfg.mona_beta = mona;
        cfg.kacz_rows = 8;
        cfg.kacz_iters = 2;
        let tp = lower_train(&g, cfg, TileSchedule::default()).expect("lower_train");
        let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).expect("state");
        let lr = match mode {
            OptMode::EquilDiag | OptMode::NystromDiag => 0.03,
            OptMode::ColScale => 0.08,
            _ => 0.05,
        };
        tp.init_state(&mut st, 42, lr, 0.15).expect("init");
        tp.write_batch(&mut st, &tokens, &labels).expect("batch");
        // Verify FlashAttn lower_eval matches TrainPlan::eval_loss.
        if matches!(mode, OptMode::NystromPolar) {
            let ep =
                lower_eval(&g, 16, TileSchedule::default(), cfg.gemm_dtype).expect("lower_eval");
            let mut es = State::new(Cpu, ep.plan.clone(), &ep.specs, Vec::new()).expect("es");
            ep.sync_train(&mut es, &tp, &st).expect("sync");
            let (ns, t_eval) = tp.eval_loss(st, &tokens, &labels).expect("t_eval");
            st = ns;
            let (_es, f_eval) = ep.eval_loss(es, &tokens, &labels).expect("f_eval");
            assert!(
                (t_eval - f_eval).abs() < 1.0e-3,
                "lower_eval FlashAttn mismatch: train={t_eval} flash={f_eval}"
            );
        }
        // Cold-start Kaczmarz duals with lr = 0.
        tp.set_lr(&mut st, 0.0, 0.0, 0.0).expect("zero lr");
        for w in 0..2u64 {
            tp.rotate_kacz(&mut st, w).expect("rot");
            st = st.run().expect("warm");
        }
        let l0: f32 = st
            .read_f32(tp.slots.nll, 16)
            .expect("nll0")
            .iter()
            .sum::<f32>()
            / 16.0;
        tp.set_lr(&mut st, lr, 0.15, 1.0).expect("lr");
        for s in 0..8u64 {
            tp.rotate_kacz(&mut st, s + 2).expect("rot");
            st = st.run().expect("step");
        }
        let l1: f32 = st
            .read_f32(tp.slots.nll, 16)
            .expect("nll1")
            .iter()
            .sum::<f32>()
            / 16.0;
        assert!(
            l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
            "mode={mode:?} pull={pull:?} expected drop: l0={l0:.4} l1={l1:.4}"
        );
    }
}

#[test]
fn prox_sign() {
    let shape = ProxShape {
        seq: 32,
        dim: 8,
        hidden: 16,
        layers: 2,
        vocab: 4,
    };
    let cfg = ProxCfg {
        kind: ProxKind::Sign,
        mode: OptMode::EquilPolar,
        pull: PullMode::Kacz,
        gamma: 1.0,
        gamma_p: 4.0,
        tgt_step: 2.5,
        kacz_rows: 16,
        kacz_iters: 2,
        ..ProxCfg::default()
    };
    let pp = lower_prox(shape, cfg, TileSchedule::default()).expect("lower_prox");
    let mut st = State::new(Cpu, pp.plan.clone(), &pp.specs, Vec::new()).expect("state");
    pp.init_state(&mut st, 7, 0.05).expect("init");
    let mut x = vec![0.0f32; 32 * 8];
    let mut labels = vec![0u32; 32];
    for i in 0..32 {
        let cls = (i % 4) as u32;
        labels[i] = cls;
        for c_i in 0..8 {
            let sig = if c_i / 2 == cls as usize { 1.0 } else { -0.5 };
            x[i * 8 + c_i] = sig + 0.1 * ((i * 11 + c_i * 3) as f32).sin();
        }
    }
    st.write_f32(pp.slots.x, &x).expect("x");
    st.write_u32(pp.slots.labels, &labels).expect("lbl");
    let w0_before = st.read_f32(pp.slots.hidden[0].w, 8 * 16).expect("w0");
    st = st.run().expect("step 0");
    let l0: f32 = st
        .read_f32(pp.slots.nll, 32)
        .expect("nll0")
        .iter()
        .sum::<f32>()
        / 32.0;
    let mut best = l0;
    for _ in 0..15 {
        st = st.run().expect("step");
        let ls: f32 = st
            .read_f32(pp.slots.nll, 32)
            .expect("nll")
            .iter()
            .sum::<f32>()
            / 32.0;
        assert!(ls.is_finite(), "Sign step non-finite loss: {ls}");
        best = best.min(ls);
    }
    let l1 = best;
    let w0_after = st.read_f32(pp.slots.hidden[0].w, 8 * 16).expect("w0a");
    let moved = w0_before
        .iter()
        .zip(w0_after.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        moved > 1.0e-2,
        "Sign hidden layer failed to move across zero-derivative plateau: max_dw={moved}"
    );
    assert!(
        l0.is_finite() && l1.is_finite() && l1 < l0 - 0.2,
        "Sign network failed to descend: l0={l0:.4} l1={l1:.4}"
    );
}

#[test]
fn rope_adjoint() {
    use ::cpu::cpu::eval_kernel;

    for (seq, qh, kvh, hd) in [(1u32, 2u32, 2u32, 4u32), (7, 4, 4, 8), (17, 6, 2, 8)] {
        let ht = qh * seq;
        let kvt = kvh * seq;
        let qc = (qh + 2 * kvh) * hd;
        let mut ht_h = Vec::with_capacity(ht as usize);
        let mut ht_t = Vec::with_capacity(ht as usize);
        let mut ht_kvh = Vec::with_capacity(ht as usize);
        for h in 0..qh {
            let kv = (h * kvh) / qh;
            for ti in 0..seq {
                ht_h.push(h);
                ht_t.push(ti);
                ht_kvh.push(kv);
            }
        }
        let mut pair_c = Vec::with_capacity(hd as usize);
        let mut pair_s = Vec::with_capacity(hd as usize);
        for c_i in 0..hd {
            pair_c.push(if c_i % 2 == 0 { c_i + 1 } else { c_i - 1 });
            pair_s.push(if c_i % 2 == 0 { -1.0f32 } else { 1.0f32 });
        }
        let ln_base = Real::ln(ROPE_BASE);
        let mut rcos = Vec::with_capacity((seq * hd) as usize);
        let mut rsin = Vec::with_capacity((seq * hd) as usize);
        for ti in 0..seq {
            for c_i in 0..hd {
                let pair = (c_i / 2) * 2;
                let inv_f = Real::exp(-f64::from(pair) / f64::from(hd) * ln_base);
                let ang = f64::from(ti) * inv_f;
                rcos.push(Real::cos(ang) as f32);
                rsin.push(Real::sin(ang) as f32);
            }
        }
        let mut ckind = Vec::with_capacity(qc as usize);
        let mut chead = Vec::with_capacity(qc as usize);
        let mut cdim = Vec::with_capacity(qc as usize);
        let mut cpair = Vec::with_capacity(qc as usize);
        let mut cisgn = Vec::with_capacity(qc as usize);
        for h in 0..qh {
            for c_i in 0..hd {
                ckind.push(0);
                chead.push(h);
                cdim.push(c_i);
                cpair.push(pair_c[c_i as usize]);
                cisgn.push(-pair_s[c_i as usize]);
            }
        }
        for kind in 1..=2u32 {
            for kv in 0..kvh {
                for c_i in 0..hd {
                    ckind.push(kind);
                    chead.push(kv);
                    cdim.push(c_i);
                    cpair.push(pair_c[c_i as usize]);
                    cisgn.push(-pair_s[c_i as usize]);
                }
            }
        }
        let rng = SplitMix(12345 ^ u64::from(seq * 100 + qh * 10 + kvh));
        let (rng, x) = rng.vec_normal((seq * qc) as usize, 1.0);
        let (rng, dq) = rng.vec_normal((ht * hd) as usize, 1.0);
        let (rng, dk_q) = rng.vec_normal((ht * hd) as usize, 1.0);
        let (_, dv_q) = rng.vec_normal((ht * hd) as usize, 1.0);

        // Forward: qkv_rope(x) -> (q, k, v).
        let mut bf = vec![
            x.clone(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            pair_s,
            rcos.clone(),
            rsin.clone(),
            vec![0.0; (ht * hd) as usize],
            vec![0.0; (ht * hd) as usize],
            vec![0.0; (ht * hd) as usize],
        ];
        let uf = vec![
            Vec::new(),
            ht_h,
            ht_t,
            ht_kvh,
            pair_c,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];
        eval_kernel(
            &qkv_rope(),
            &[
                ("ht", ht),
                ("t", seq),
                ("qc", qc),
                ("qh", qh),
                ("kvh", kvh),
                ("hd", hd),
            ],
            &[],
            &mut bf,
            &uf,
        )
        .unwrap();
        let lhs: f64 = bf[8]
            .iter()
            .zip(&dq)
            .chain(bf[9].iter().zip(&dk_q))
            .chain(bf[10].iter().zip(&dv_q))
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();

        // GQA fold [kvh, qh] @ [qh, t*hd] -> [kvh*t, hd].
        let (dk_kv, dv_kv) = if kvh < qh {
            let mut fmat = vec![0.0f32; (kvh * qh) as usize];
            for h in 0..qh {
                let kv = (h * kvh) / qh;
                fmat[(kv * qh + h) as usize] = 1.0;
            }
            let gemm = ops::bgemm(false, false, false, TileSchedule::default());
            let z3 = vec![Vec::<u32>::new(); 3];
            let env_f = [("batch", 1), ("m", kvh), ("n", seq * hd), ("k", qh)];
            let mut bk = vec![fmat.clone(), dk_q.clone(), vec![0.0; (kvt * hd) as usize]];
            eval_kernel(&gemm, &env_f, &[1.0], &mut bk, &z3).unwrap();
            let mut bv = vec![fmat, dv_q.clone(), vec![0.0; (kvt * hd) as usize]];
            eval_kernel(&gemm, &env_f, &[1.0], &mut bv, &z3).unwrap();
            (bk[2].clone(), bv[2].clone())
        } else {
            (dk_q, dv_q)
        };

        let mut bb = vec![
            dq,
            dk_kv,
            dv_kv,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            cisgn,
            rcos,
            rsin,
            vec![0.0; (seq * qc) as usize],
        ];
        let ub = vec![
            Vec::new(),
            Vec::new(),
            Vec::new(),
            ckind,
            chead,
            cdim,
            cpair,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];
        eval_kernel(
            &dqkv_join(),
            &[("t", seq), ("qc", qc), ("ht", ht), ("kvt", kvt), ("hd", hd)],
            &[],
            &mut bb,
            &ub,
        )
        .unwrap();
        let rhs: f64 = x
            .iter()
            .zip(&bb[10])
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let rel = (lhs - rhs).abs() / (1.0 + lhs.abs());
        assert!(
            rel < 1.0e-5,
            "qkv_rope/dqkv_join adjoint mismatch (seq={seq} qh={qh} kvh={kvh}): lhs={lhs} rhs={rhs} rel={rel}"
        );
    }
}

#[test]
fn swiglu_gh() {
    use ::cpu::cpu::eval_kernel;

    let sigma = 0.05f32;
    let g_vals = [-2.0f32, -0.5, 0.0, 0.7, 2.5];
    let u_vals = [1.2f32, -0.8, 0.5, 1.7, -1.1];
    let da_vals = [0.6f32, -1.3, 0.9, -0.4, 1.5];
    let mut gu = Vec::with_capacity(10);
    gu.extend_from_slice(&g_vals);
    gu.extend_from_slice(&u_vals);
    let mut bs = vec![gu, da_vals.to_vec(), vec![0.0; 10]];
    eval_kernel(
        &swiglu_pull(),
        &[("t", 1), ("ff", 5), ("gu", 10)],
        &[sigma],
        &mut bs,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    // Compare against exact 5-point Gauss-Hermite expectation in f64.
    let gh5 = belief::Order::Gh5.nodes();
    for i in 0..5 {
        let g = f64::from(g_vals[i]);
        let u = f64::from(u_vals[i]);
        let da = f64::from(da_vals[i]);
        let s = f64::from(sigma);
        let mut m1 = 0.0f64;
        let mut cov = 0.0f64;
        for &(tk, wk, _) in gh5 {
            let z = g + s * f64::from(tk);
            let silu = z / (1.0 + Real::exp(-z));
            m1 += f64::from(wk) * silu;
            cov += f64::from(wk) * f64::from(tk) * silu;
        }
        let want_dg = da * u * (cov / s);
        let want_du = da * m1;
        assert!(
            (f64::from(bs[2][i]) - want_dg).abs() < 1e-4,
            "swiglu_pull d_gate[{i}]: got={} want={want_dg}",
            bs[2][i]
        );
        assert!(
            (f64::from(bs[2][5 + i]) - want_du).abs() < 1e-4,
            "swiglu_pull d_up[{i}]: got={} want={want_du}",
            bs[2][5 + i]
        );
    }
}

#[test]
fn guard_pure() {
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
    let mut cfg = TrainCfg::for_seq(16, OptMode::EquilDiag);
    cfg.pull = PullMode::Kacz;
    cfg.mona_beta = Some(0.8);
    cfg.kacz_rows = 8;
    cfg.kacz_iters = 2;
    cfg.kacz_vel = 0.25;
    cfg.guard_spike = 1.05;
    let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();

    // Strict weight-transport-free verification: NO step after `eval_steps` reads
    // `lin.w` for any linear layer (or `embed` for `PullMode::Kacz`) except the
    // parameter update (`gated_step` / `gated_polya`) itself.
    for (idx, step) in tp.plan.steps.iter().enumerate().skip(tp.eval_steps) {
        let PlanOp::Kernel { name, .. } = step.op else {
            continue;
        };
        let updates_val = |v: ValId| {
            step.writes
                .iter()
                .any(|&w| ::executor::target::root_val(&tp.plan, w).ok() == Some(v))
        };
        if name != "gated_step" && name != "gated_polya" {
            for lin in &tp.slots.linears {
                assert!(
                    !step.reads.contains(&lin.w) || updates_val(lin.w),
                    "weight-transport-free violated at step {idx} ({name}): reads weight {:?}",
                    lin.w
                );
            }
            assert!(
                !step.reads.contains(&tp.slots.embed) || updates_val(tp.slots.embed),
                "PullMode::Kacz weight-transport-free violated at step {idx} ({name}): reads embed"
            );
        }
    }

    let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    tp.init_state(&mut st, 77, 0.05, 0.1).unwrap();
    tp.write_batch(&mut st, &tokens, &labels).unwrap();
    // Force a spike (warmed EMA = 0.5, loss ~ 3.2 > 1.05 * 0.5).
    st.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
    st.write_f32(tp.slots.g_acc, &[1.0]).unwrap();

    let wl = tp.slots.linears[0];
    let wlen = (wl.in_dim * wl.out_dim) as usize;
    let elen = (tp.vocab * tp.width) as usize;
    let kz = wl.kacz.unwrap();
    let mnd = wl.cond.mnd().unwrap();
    let snap = |s: &State<Cpu>| {
        (
            s.read_f32(wl.w, wlen).unwrap(),
            s.read_f32(wl.mom, wlen).unwrap(),
            s.read_f32(kz.op, wlen).unwrap(),
            s.read_f32(kz.vel.unwrap(), wlen).unwrap(),
            s.read_f32(mnd.row_v, wl.in_dim as usize).unwrap(),
            s.read_f32(mnd.col_v, wl.out_dim as usize).unwrap(),
            s.read_f32(wl.mona.unwrap(), wlen).unwrap(),
            s.read_f32(tp.slots.embed, elen).unwrap(),
            s.read_f32(tp.slots.emb_mom, elen).unwrap(),
            s.read_f32(tp.slots.emb_prec, tp.width as usize).unwrap(),
            s.read_f32(tp.slots.ro_kacz.unwrap(), elen).unwrap(),
        )
    };
    let pre = snap(&st);
    st = st.run().unwrap();
    assert_eq!(st.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
    assert_eq!(st.read_f32(tp.slots.g_bk, 1).unwrap()[0], 1.0);
    assert_eq!(
        snap(&st),
        pre,
        "ctrl_guard spike skip must keep ALL persistent optimizer/dual state bit-identical"
    );

    // Verify `eval_loss` leaves ALL persistent state (including guard
    // slots) bit-identical.
    let ema_b = st.read_f32(tp.slots.g_ema, 1).unwrap();
    let bk_b = st.read_f32(tp.slots.g_bk, 1).unwrap();
    let acc_b = st.read_f32(tp.slots.g_acc, 1).unwrap();
    let vtok: Vec<u32> = (0..16).map(|i| (i * 7 + 5) % 24).collect();
    let vlbl: Vec<u32> = (0..16).map(|i| (i * 7 + 6) % 24).collect();
    let (st2, vl) = tp.eval_loss(st, &vtok, &vlbl).unwrap();
    assert!(vl.is_finite() && vl > 0.0);
    assert_eq!(snap(&st2), pre, "eval_loss mutated optimizer/dual state");
    assert_eq!(st2.read_f32(tp.slots.g_ema, 1).unwrap(), ema_b);
    assert_eq!(st2.read_f32(tp.slots.g_bk, 1).unwrap(), bk_b);
    assert_eq!(st2.read_f32(tp.slots.g_acc, 1).unwrap(), acc_b);
}

#[test]
fn mnd_center() {
    use ::cpu::cpu::eval_kernel;

    // Constant gradient g with steady-state mom = g / (1 - mu): centered
    // variance with mscale = 1 - mu must equal 0 (clamped to VAR_FLOOR).
    let mu = 0.9f32;
    let mscale = 1.0 - mu;
    let g = vec![2.0f32, -3.0, 4.0, -1.0, 5.0, -2.0];
    let mom: Vec<f32> = g.iter().map(|&v| v / mscale).collect();
    let mut br = vec![
        g.clone(),
        mom.clone(),
        vec![0.0; 2],
        vec![1.0; 2],
        vec![1.0],
    ];
    eval_kernel(
        &mnd_grows(),
        &[("m", 2), ("n", 3)],
        &[0.0, mscale],
        &mut br,
        &vec![Vec::new(); 5],
    )
    .unwrap();
    assert!(
        br[2].iter().all(|&v| v.abs() < 1e-6),
        "centered batch_v={:?}",
        br[2]
    );
    assert!(
        br[3].iter().all(|&v| (v - MND_FLOOR).abs() < 1e-20),
        "centered row_v={:?}",
        br[3]
    );
    // With gscale=0, row_v must stay bit-identical even if grad is NaN.
    let mut br_nan = vec![
        vec![f32::NAN; 6],
        mom,
        vec![0.0; 2],
        vec![2.5, 3.5],
        vec![0.0],
    ];
    eval_kernel(
        &mnd_grows(),
        &[("m", 2), ("n", 3)],
        &[0.9, mscale],
        &mut br_nan,
        &vec![Vec::new(); 5],
    )
    .unwrap();
    assert_eq!(br_nan[3], vec![2.5, 3.5]);
}

#[test]
fn mnd_warmup() {
    use ::cpu::cpu::eval_kernel;

    // Zero-initialized row_v/col_v must activate on step 1 even for tiny
    // (~1e-6) centered gradient variances with beta = 0.95 (no 1.0 init
    // swamp and no 1e-6 floor collapse).
    let g = vec![1.0e-3f32, 1.0e-3, 1.0e-4, 1.0e-4];
    let zero_m = vec![0.0f32; 4];
    let mut br = vec![
        g.clone(),
        zero_m.clone(),
        vec![0.0; 2],
        vec![0.0; 2],
        vec![1.0],
    ];
    eval_kernel(
        &mnd_grows(),
        &[("m", 2), ("n", 2)],
        &[0.95, 0.1],
        &mut br,
        &vec![Vec::new(); 5],
    )
    .unwrap();
    let rm = 0.5 * (br[3][0] + br[3][1]);
    let ratio = br[3][0] / br[3][1];
    assert!(
        (ratio - 100.0).abs() < 1e-3,
        "step-1 row variance ratio collapsed: rv={:?} ratio={ratio}",
        br[3]
    );
    let mut ba = vec![
        vec![1.0f32; 4],
        br[3].clone(),
        vec![rm, rm],
        vec![rm],
        vec![rm],
        vec![0.0; 4],
    ];
    eval_kernel(
        &mnd_apply(),
        &[("m", 2), ("n", 2)],
        &[MND_EPS],
        &mut ba,
        &vec![Vec::new(); 6],
    )
    .unwrap();
    // Row 0 has 100x larger variance than row 1 -> 100^{-1/4} = 1/sqrt(10).
    let f_ratio = ba[5][2] / ba[5][0];
    let want = (100.0f32).powf(0.25);
    assert!(
        (f_ratio - want).abs() < 1e-4,
        "mnd_apply ratio={f_ratio} want={want} dst={:?}",
        ba[5]
    );
    // Zero gradient -> both rows sit at MND_FLOOR -> exact identity 1.0.
    let mut bz = vec![
        zero_m.clone(),
        zero_m,
        vec![0.0; 2],
        vec![0.0; 2],
        vec![1.0],
    ];
    eval_kernel(
        &mnd_grows(),
        &[("m", 2), ("n", 2)],
        &[0.95, 0.1],
        &mut bz,
        &vec![Vec::new(); 5],
    )
    .unwrap();
    let mut bi = vec![
        vec![3.0f32; 4],
        bz[3].clone(),
        bz[3].clone(),
        vec![MND_FLOOR],
        vec![MND_FLOOR],
        vec![0.0; 4],
    ];
    eval_kernel(
        &mnd_apply(),
        &[("m", 2), ("n", 2)],
        &[MND_EPS],
        &mut bi,
        &vec![Vec::new(); 6],
    )
    .unwrap();
    assert!(
        bi[5].iter().all(|&v| (v - 3.0).abs() < 1e-6),
        "bi={:?}",
        bi[5]
    );
    // Extreme ratios clamp symmetrically into [0.1, 10.0].
    let mut bc = vec![
        vec![1.0f32; 4],
        vec![1.0e-12, 1.0e6],
        vec![1.0e-12, 1.0e6],
        vec![1.0],
        vec![1.0],
        vec![0.0; 4],
    ];
    eval_kernel(
        &mnd_apply(),
        &[("m", 2), ("n", 2)],
        &[MND_EPS],
        &mut bc,
        &vec![Vec::new(); 6],
    )
    .unwrap();
    assert!((bc[5][0] - 10.0).abs() < 1e-5, "lo clamp={}", bc[5][0]);
    assert!((bc[5][3] - 0.1).abs() < 1e-6, "hi clamp={}", bc[5][3]);
}

#[test]
fn rnorm_exact() {
    use ::cpu::cpu::eval_kernel;

    let (m, n) = (5u32, 7u32);
    let x: Vec<f32> = (0..(m * n))
        .map(|i| ((i as f32) * 0.37 - 3.1).sin() * 2.5)
        .collect();
    let mut ref_b = vec![x.clone(), vec![0.0], vec![0.0; x.len()]];
    eval_kernel(
        &ops::muon_norm(),
        &[("n", m * n)],
        &[MEQ_FLOOR],
        &mut ref_b,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    let mut r_b = vec![x.clone(), vec![0.0; m as usize]];
    eval_kernel(
        &row_ssq(),
        &[("m", m), ("n", n)],
        &[],
        &mut r_b,
        &vec![Vec::new(); 2],
    )
    .unwrap();
    let mut s_b = vec![r_b[1].clone(), vec![0.0]];
    eval_kernel(
        &vec_sum(),
        &[("n", m)],
        &[1.0],
        &mut s_b,
        &vec![Vec::new(); 2],
    )
    .unwrap();
    let mut o_b = vec![x, s_b[1].clone(), vec![0.0; (m * n) as usize]];
    eval_kernel(
        &mat_rnorm(),
        &[("m", m), ("n", n)],
        &[MEQ_FLOOR],
        &mut o_b,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    let err = o_b[2]
        .iter()
        .zip(&ref_b[2])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-6, "rnorm max err={err}");
    // All-zero input stays finite and zero.
    let mut z_b = vec![vec![0.0; 6], vec![0.0], vec![0.0; 6]];
    eval_kernel(
        &mat_rnorm(),
        &[("m", 2), ("n", 3)],
        &[MEQ_FLOOR],
        &mut z_b,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    assert!(z_b[2].iter().all(|&v| v == 0.0));
}

#[test]
fn prox_edges() {
    use ::cpu::cpu::eval_kernel;

    // Verify Relu and Clamp exact global minimizer against dense grid
    // search across ties and boundaries.
    for (kind, sigma_fn) in [
        (ProxKind::Relu, (|y: f32| y.max(0.0)) as fn(f32) -> f32),
        (
            ProxKind::Clamp,
            (|y: f32| y.clamp(-1.0, 1.0)) as fn(f32) -> f32,
        ),
    ] {
        let spec = belief::prox_step(kind, "px_chk");
        let ys = [-2.0f32, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0];
        let zs = [-1.5f32, -1.0, 0.0, 0.5, 1.0, 2.0];
        for &y0 in &ys {
            for &z_star in &zs {
                let mut b = vec![vec![y0], vec![z_star], vec![0.0], vec![0.0]];
                eval_kernel(
                    &spec,
                    &[("m", 1), ("n", 1)],
                    &[1.0, 3.0],
                    &mut b,
                    &vec![Vec::new(); 4],
                )
                .unwrap();
                let y_got = b[2][0];
                let cost = |y: f32| 0.5 * (y - y0).powi(2) + 1.5 * (sigma_fn(y) - z_star).powi(2);
                let mut best_c = cost(y_got);
                for k in -400..=400 {
                    let cand = k as f32 * 0.01;
                    best_c = best_c.min(cost(cand));
                }
                assert!(
                    cost(y_got) <= best_c + 1e-4,
                    "{kind:?} y0={y0} zs={z_star}: got y={y_got} cost={} > best={best_c}",
                    cost(y_got)
                );
            }
        }
    }
    // Reject invalid gamma <= 0 / gamma_p <= 0.
    let mut bad = ProxCfg::default();
    bad.gamma = 0.0;
    assert!(
        lower_prox(
            ProxShape {
                seq: 4,
                dim: 4,
                hidden: 4,
                layers: 1,
                vocab: 2
            },
            bad,
            TileSchedule::default()
        )
        .is_err()
    );
}

#[test]
fn idx_exact() {
    use ::cpu::cpu::eval_kernel;

    // Verify U32 index > 2^24 (16_777_219) does not lose precision via f32.
    let n = Dim::Sym("n");
    let spec = KernelSpec {
        name: "u32_idx",
        dims: vec!["n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Vec(n), Access::Read),
            buf("idx", DType::U32, Shape::Vec(Dim::Lit(1)), Access::Read),
            buf("dst", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Lit(1),
            stores: vec![(
                2,
                Expr::load(
                    0,
                    Expr::sub(Expr::load(1, Expr::ConstU32(0)), Expr::ConstU32(16_777_216)),
                ),
            )],
        },
    };
    let mut f = vec![vec![10.0, 20.0, 30.0, 40.0], Vec::new(), vec![0.0]];
    let u = vec![Vec::new(), vec![16_777_219u32], Vec::new()];
    eval_kernel(&spec, &[("n", 4)], &[], &mut f, &u).unwrap();
    assert_eq!(f[2][0], 40.0, "U32 index > 2^24 rounded via f32!");

    // Verify TileIR rejects ConstU32 > i32::MAX.
    let bad_spec = KernelSpec {
        name: "bad_const",
        dims: vec!["n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Vec(n), Access::Read),
            buf("dst", DType::F32, Shape::Vec(Dim::Lit(1)), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: Dim::Lit(1),
            stores: vec![(1, Expr::load(0, Expr::ConstU32(u32::MAX)))],
        },
    };
    assert!(tileir::emit_bytecode(&bad_spec, 90, tileir::TileIrVersion::V13_3).is_err());
}

#[test]
fn specnorm_exact() {
    let env = [("m", 12), ("n", 16)];
    for spec in [mv_init(), mv_row(), mv_col(), mat_snorm()] {
        spec.validate().expect(spec.name);
        let _ = hlo::emit_hlo(&spec, &env).expect(spec.name);
        for sm in [80u32, 90, 100] {
            let _ =
                tileir::emit_bytecode(&spec, sm, tileir::TileIrVersion::V13_3).expect(spec.name);
        }
        let _ = metal::emit_program(&::uop::uop::Program {
            name: spec.name,
            kernels: vec![spec],
        })
        .expect("metal program");
    }

    // Run full emit_snorm plan on (1) spiked rank-1 matrix and (2)
    // orthogonal matrix.
    let (rows, cols) = (8u32, 12u32);
    let vx = make_view(&[u64::from(rows), u64::from(cols)], "sx").unwrap();
    let (b, x_in) = PlanBuilder::new("sn").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
    let bag = SpecBag::new();
    let (b, bag, y_out) = emit_snorm(b, bag, rows, cols, MEQ_FLOOR, x_in).unwrap();
    let (b, y_slot) = b.persistent(BlockLayout::f32(), vx, Sharding::Replicated);
    let (bag, s_ax) = bag.def(ops::axpby());
    let b = b.step(kstep(
        "axpby",
        s_ax,
        vec![("m", rows), ("n", cols)],
        vec![1.0, 0.0, 0.0],
        vec![y_out, y_out],
        vec![y_slot],
        true,
    ));
    let plan = b.compile().unwrap();

    // Case 1: rank-1 matrix a * b^T -> spectral norm of output must be ~1.0
    // (NOT sqrt(8)).
    let mut mat1 = vec![0.0f32; (rows * cols) as usize];
    let a = [1.0f32, -2.0, 0.5, 1.5, -0.7, 2.2, -1.1, 0.3];
    let bvec = [
        0.4f32, -1.2, 0.8, 1.7, -0.3, 0.9, -1.5, 0.2, 1.1, -0.6, 0.7, -0.9,
    ];
    for r in 0..rows as usize {
        for c in 0..cols as usize {
            mat1[r * cols as usize + c] = 50.0 * a[r] * bvec[c];
        }
    }
    let mut st = State::new(Cpu, plan.clone(), &bag.items, Vec::new()).unwrap();
    st.write_f32(x_in, &mat1).unwrap();
    st = st.run().unwrap();
    let out1 = st.read_f32(y_slot, mat1.len()).unwrap();
    let frob1 = out1.iter().map(|&v| v * v).sum::<f32>().sqrt();
    assert!((frob1 - 1.0).abs() < 1e-3, "rank-1 ||out||_2={frob1}");

    // Case 2: zero matrix -> exact finite zero.
    let zeros = vec![0.0f32; mat1.len()];
    st.write_f32(x_in, &zeros).unwrap();
    st = st.run().unwrap();
    let out0 = st.read_f32(y_slot, mat1.len()).unwrap();
    assert!(out0.iter().all(|&v| v == 0.0), "zero out={out0:?}");

    // Case 3: rows with equal singular values (8x12 partial identity) ->
    // ||out||_F = sqrt(8).
    let mut eye = vec![0.0f32; mat1.len()];
    for i in 0..rows as usize {
        eye[i * cols as usize + i] = 3.0;
    }
    st.write_f32(x_in, &eye).unwrap();
    st = st.run().unwrap();
    let out2 = st.read_f32(y_slot, mat1.len()).unwrap();
    let frob2 = out2.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let want = (rows as f32).sqrt();
    assert!(
        (frob2 - want).abs() < 1e-2,
        "isotropic ||out||_F={frob2} want={want}"
    );
}

#[test]
fn mgs_pythag() {
    let env = [("m", 8), ("n", 12)];
    for spec in [gs_mdot(), gs_edot(), gs_proj(), kacz_pred(), kacz_vupd()] {
        spec.validate().expect(spec.name);
        let _ = hlo::emit_hlo(&spec, &env).expect(spec.name);
        for sm in [80u32, 90, 100] {
            let _ =
                tileir::emit_bytecode(&spec, sm, tileir::TileIrVersion::V13_3).expect(spec.name);
        }
        let _ = metal::emit_program(&::uop::uop::Program {
            name: spec.name,
            kernels: vec![spec],
        })
        .expect("metal program");
    }

    // Exact M-orthogonality and Pythagorean M-norm growth under strongly
    // ill-conditioned bi-diagonal MND metric (kappa_diag = 100x).
    let (rows, cols) = (6u32, 10u32);
    let vw = make_view(&[u64::from(rows), u64::from(cols)], "mw").unwrap();
    let vr = make_view(&[u64::from(rows)], "mr").unwrap();
    let vc = make_view(&[u64::from(cols)], "mc").unwrap();
    let v1 = make_view(&[1], "m1").unwrap();

    let (b, w_id) =
        PlanBuilder::new("mgs").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, o_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, rv_id) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
    let (b, cv_id) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
    let (b, rm_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, cm_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let bag = SpecBag::new();
    let (b, bag, proj_id) = emit_mgs(
        b,
        bag,
        1,
        rows,
        cols,
        w_id,
        o_id,
        Some((rv_id, cv_id, rm_id, cm_id)),
    )
    .unwrap();
    let (b, out_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (bag, s_ax) = bag.def(ops::axpby());
    let plan = b
        .step(kstep(
            "axpby",
            s_ax,
            vec![("m", rows), ("n", cols)],
            vec![1.0, 0.0, 0.0],
            vec![proj_id, proj_id],
            vec![out_id],
            true,
        ))
        .compile()
        .unwrap();

    let rng = SplitMix(0x4d47_5301);
    let (rng, w) = rng.vec_normal((rows * cols) as usize, 1.0);
    let (_, upd) = rng.vec_normal((rows * cols) as usize, 1.0);
    let rv = vec![0.05f32, 0.2, 1.0, 4.0, 20.0, 50.0];
    let cv = vec![0.02f32, 0.1, 0.3, 0.8, 1.5, 3.0, 7.0, 15.0, 30.0, 60.0];
    let rm = rv.iter().sum::<f32>() / (rows as f32);
    let cm = cv.iter().sum::<f32>() / (cols as f32);

    let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
    st.write_f32(w_id, &w).unwrap();
    st.write_f32(o_id, &upd).unwrap();
    st.write_f32(rv_id, &rv).unwrap();
    st.write_f32(cv_id, &cv).unwrap();
    st.write_f32(rm_id, &[rm]).unwrap();
    st.write_f32(cm_id, &[cm]).unwrap();
    st = st.run().unwrap();
    let proj = st.read_f32(out_id, (rows * cols) as usize).unwrap();

    let mut dot_m = 0.0f64;
    let mut nrm_w = 0.0f64;
    let mut nrm_p = 0.0f64;
    let mut nrm_nxt = 0.0f64;
    let eta = 0.15f64;
    for r in 0..rows as usize {
        let rn = (rv[r] / rm.max(MND_FLOOR)).clamp(MND_EPS, MND_HI);
        for col in 0..cols as usize {
            let cn = (cv[col] / cm.max(MND_FLOOR)).clamp(MND_EPS, MND_HI);
            let wt = f64::from((rn * cn).sqrt());
            let idx = r * (cols as usize) + col;
            let wi = f64::from(w[idx]);
            let pi = f64::from(proj[idx]);
            dot_m += wt * wi * pi;
            nrm_w += wt * wi * wi;
            nrm_p += wt * pi * pi;
            let wn = wi - eta * pi;
            nrm_nxt += wt * wn * wn;
        }
    }
    assert!(
        dot_m.abs() < 1e-4 * nrm_w.sqrt() * nrm_p.sqrt(),
        "MetricGS failed M-orthogonality: dot_m={dot_m:.3e}"
    );
    let pyth = (nrm_nxt - (nrm_w + eta * eta * nrm_p)).abs();
    assert!(
        pyth < 1e-4 * nrm_nxt,
        "MetricGS failed Pythagorean M-norm identity: diff={pyth:.3e}"
    );

    // Verify strict weight-transport-free invariance when metric_gs=true under
    // PullMode::Kacz: lin.w is ONLY read in parameter-update kernels, never
    // during pullback.
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let mut cfg = TrainCfg::for_seq(16, OptMode::EquilPolar);
    cfg.pull = PullMode::Kacz;
    cfg.metric_gs = true;
    cfg.kacz_rows = 8;
    cfg.kacz_iters = 2;
    let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();
    assert_eq!(tp.credit.wt_gemms, 0);
    assert_eq!(tp.credit.zero_wt_params, tp.credit.matrix_params);
    let allowed = [
        "gated_step",
        "gated_polya",
        "gs_mdot",
        "gs_edot",
        "gs_proj",
        "row_ssq",
    ];
    for (idx, step) in tp.plan.steps.iter().enumerate().skip(tp.eval_steps) {
        let PlanOp::Kernel { name, .. } = step.op else {
            continue;
        };
        if !allowed.contains(&name) {
            for lin in &tp.slots.linears {
                let updates = step
                    .writes
                    .iter()
                    .any(|&w| ::executor::target::root_val(&tp.plan, w).ok() == Some(lin.w));
                assert!(
                    !step.reads.contains(&lin.w) || updates,
                    "weight-transport-free violated with metric_gs at step {idx} ({name})"
                );
            }
        }
    }
}

#[test]
fn kvel_ramp() {
    // Verify 2nd-order velocity-extrapolated KaczVel achieves strictly
    // lower steady-state tracking error than 1st-order Kaczmarz on a moving
    // linear operator W_t = W_0 + t * V (strictly weight-transport-free, no W
    // reads).
    let (seq, in_d, out_d, r) = (16u32, 8u32, 6u32, 4u32);
    let vx = make_view(&[u64::from(seq), u64::from(in_d)], "kv_x").unwrap();
    let vy = make_view(&[u64::from(seq), u64::from(out_d)], "kv_y").unwrap();
    let vb = make_view(&[u64::from(out_d), u64::from(in_d)], "kv_b").unwrap();
    let vr = make_view(&[u64::from(r)], "kv_r").unwrap();
    let vc = make_view(&[CTRL_LEN as u64], "kv_c").unwrap();
    let v1 = make_view(&[1], "kv_1").unwrap();

    let run_track = |kappa: f32| -> f64 {
        let (b, x_id) =
            PlanBuilder::new("kv").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let (b, y_id) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
        let (b, dy_id) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
        let (b, b_id) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
        let (b, v_id) = b.persistent(BlockLayout::f32(), vb, Sharding::Replicated);
        let (b, r_id) = b.persistent(BlockLayout::f32(), vr, Sharding::Replicated);
        let (b, c_id) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
        let (b, g_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let mut casts = CastCache::new();
        let (b, bag, _, _) = emit_kacz(
            b,
            SpecBag::new(),
            &mut casts,
            TileSchedule::default(),
            None,
            super::super::kacz::KaczArgs {
                batch: 1,
                seq,
                in_dim: in_d,
                out_dim: out_d,
                spec: KaczSpec {
                    rows: r,
                    iters: 1,
                    spd_steps: 24,
                    ridge: 1.0e-4,
                    deflate: false,
                    vel: kappa,
                },
                x_act: x_id,
                y_act: y_id,
                dy: dy_id,
                x_dt: None,
                y_dt: None,
                out_dt: None,
                slot: KaczSlot {
                    op: b_id,
                    vel: (kappa > 0.0).then_some(v_id),
                },
                ctrl: c_id,
                gscale: g_id,
            },
            &[r_id],
        )
        .unwrap();
        let plan = b.compile().unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        let mut ctrl = [0.0f32; CTRL_LEN];
        ctrl[CTRL_LR] = 0.01;
        st.write_f32(c_id, &ctrl).unwrap();
        st.write_f32(g_id, &[1.0]).unwrap();
        st.write_f32(dy_id, &vec![0.0; (seq * out_d) as usize])
            .unwrap();

        let rng = SplitMix(0x7a71_0001);
        let (rng, mut w) = rng.vec_normal((in_d * out_d) as usize, 1.0);
        let (mut rng, vel) = rng.vec_normal((in_d * out_d) as usize, 0.08);
        // Initialize B = W_0^T to measure pure steady-state tracking lag.
        let mut b0 = vec![0.0f32; (out_d * in_d) as usize];
        for i in 0..in_d as usize {
            for j in 0..out_d as usize {
                b0[j * (in_d as usize) + i] = w[i * (out_d as usize) + j];
            }
        }
        st.write_f32(b_id, &b0).unwrap();

        let mut err_sum = 0.0f64;
        for step in 0..60u32 {
            for (wi, &vi) in w.iter_mut().zip(&vel) {
                *wi += vi;
            }
            let (nrng, x) = rng.vec_normal((seq * in_d) as usize, 1.0);
            rng = nrng;
            let mut y = vec![0.0f32; (seq * out_d) as usize];
            for t in 0..seq as usize {
                for j in 0..out_d as usize {
                    let mut s = 0.0f32;
                    for i in 0..in_d as usize {
                        s += x[t * (in_d as usize) + i] * w[i * (out_d as usize) + j];
                    }
                    y[t * (out_d as usize) + j] = s;
                }
            }
            let base = (step * r) % seq;
            let ridx: Vec<u32> = (0..r).map(|k| (base + k) % seq).collect();
            st.write_f32(x_id, &x).unwrap();
            st.write_f32(y_id, &y).unwrap();
            st.write_u32(r_id, &ridx).unwrap();
            st = st.run().unwrap();
            if step >= 30 {
                let b_cur = st.read_f32(b_id, (out_d * in_d) as usize).unwrap();
                let mut sq = 0.0f64;
                for i in 0..in_d as usize {
                    for j in 0..out_d as usize {
                        let d =
                            f64::from(b_cur[j * (in_d as usize) + i] - w[i * (out_d as usize) + j]);
                        sq += d * d;
                    }
                }
                err_sum += sq.sqrt();
            }
        }
        err_sum / 30.0
    };

    let e0 = run_track(0.0);
    let ev = run_track(0.25);
    assert!(
        ev < 0.25 * e0,
        "Exact alpha-beta KaczVel must crush 1st-order ramp lag: e0={e0:.4} ev={ev:.4}"
    );
}

#[test]
fn tied_kkt() {
    let (v, d) = (5u32, 24u32);
    let cap = 3.0f32;
    let vw = make_view(&[u64::from(v), u64::from(d)], "tk_w").unwrap();
    let vc = make_view(&[CTRL_LEN as u64], "tk_c").unwrap();
    let v1 = make_view(&[1], "tk_1").unwrap();

    let (b, w_id) = PlanBuilder::new("tk").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, b_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, c_id) = b.persistent(BlockLayout::f32(), vc, Sharding::Replicated);
    let (b, g_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, bag) = emit_tied(
        b,
        SpecBag::new(),
        v,
        d,
        w_id,
        b_id,
        cap,
        TIED_RIDGE,
        0.0,
        c_id,
        g_id,
    )
    .unwrap();
    let plan = b.compile().unwrap();
    let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();

    // Row 0: two-stage active-set outlier (j=0 clips on iter 1, j=1 clips
    // on iter 2 since 2 * 3^2 = 18 < 24 = d).
    // Row 1: exact zero row (tiedLmo_zero).
    // Row 2: mild row with no clipped coordinates.
    // Row 3: 100 * Row 0 (Zipf head scale invariance).
    // Row 4: 1e-4 * Row 0 (Zipf tail scale invariance).
    let row0: [f32; 24] = [
        120.0, -40.0, 2.0, -1.5, 1.0, 0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.25, -0.2, 0.15, -0.1,
        0.05, 0.45, -0.35, 0.3, -0.25, 0.2, -0.15, 0.1, -0.05,
    ];
    let mut b_in = vec![0.0f32; (v * d) as usize];
    for j in 0..d as usize {
        b_in[j] = row0[j];
        b_in[d as usize + j] = 0.0;
        b_in[2 * d as usize + j] = if j % 2 == 0 { 0.5 } else { -0.5 };
        b_in[3 * d as usize + j] = 100.0 * row0[j];
        b_in[4 * d as usize + j] = 1.0e-4 * row0[j];
    }
    let mut ctrl = [0.0f32; CTRL_LEN];
    ctrl[CTRL_ELR] = 1.0;
    st.write_f32(w_id, &vec![0.0; (v * d) as usize]).unwrap();
    st.write_f32(b_id, &b_in).unwrap();
    st.write_f32(c_id, &ctrl).unwrap();
    st.write_f32(g_id, &[1.0]).unwrap();
    st = st.run().unwrap();
    // With w_0 = 0, lr = 1, decay = 0: w_1 = -u, so u = -w_1.
    let w_out = st.read_f32(w_id, (v * d) as usize).unwrap();
    let u: Vec<f32> = w_out.iter().map(|&x| -x).collect();

    // Check norm and box constraints for every row.
    for r in 0..v as usize {
        let row = &u[r * d as usize..(r + 1) * d as usize];
        let ssq: f32 = row.iter().map(|&x| x * x).sum();
        let linf = row.iter().map(|&x| x.abs()).fold(0.0f32, f32::max);
        assert!(
            ssq <= (d as f32) + 1.0e-3,
            "row {r} violated ||u||_2^2 <= d: ssq={ssq} d={d}"
        );
        assert!(
            linf <= cap + 1.0e-5,
            "row {r} violated |u_j| <= cap: linf={linf} cap={cap}"
        );
        if r != 1 {
            assert!(
                (ssq - (d as f32)).abs() < 1.0e-2,
                "row {r} non-zero KKT norm mismatch: ssq={ssq} want={d}"
            );
        }
    }
    // Row 0 must have clipped entries at +-cap.
    assert!((u[0] - cap).abs() < 1.0e-5, "u[0]={} want={cap}", u[0]);
    assert!((u[1] + cap).abs() < 1.0e-5, "u[1]={} want=-{cap}", u[1]);
    // Exact tiedLmo_zero on zero row.
    assert!(
        u[d as usize..2 * d as usize].iter().all(|&x| x == 0.0),
        "zero row must remain exact 0.0"
    );
    // Exact Zipf scale invariance: tiedLmo(100 * b) == tiedLmo(b) and
    // tiedLmo(1e-4 * b) == tiedLmo(b).
    for j in 0..d as usize {
        let err_hi = (u[3 * d as usize + j] - u[j]).abs();
        let err_lo = (u[4 * d as usize + j] - u[j]).abs();
        assert!(
            err_hi < 1.0e-5,
            "Zipf 100x invariance failed at j={j}: u0={} u100={}",
            u[j],
            u[3 * d as usize + j]
        );
        assert!(
            err_lo < 1.0e-5,
            "Zipf 1e-4x invariance failed at j={j}: u0={} u_lo={}",
            u[j],
            u[4 * d as usize + j]
        );
    }

    // Verify gscale = 0 preserves w bit-identically.
    let w_pre = st.read_f32(w_id, (v * d) as usize).unwrap();
    st.write_f32(g_id, &[0.0]).unwrap();
    st = st.run().unwrap();
    assert_eq!(st.read_f32(w_id, (v * d) as usize).unwrap(), w_pre);

    // Full transformer lowering with tied_cap = 3.0 skips col_sqema /
    // gated_polya and descends cleanly.
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let mut cfg = TrainCfg::for_seq(16, OptMode::EquilPolar);
    cfg.tied_cap = 3.0;
    cfg.kacz_rows = 8;
    cfg.kacz_iters = 2;
    let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();
    assert!(
        tp.specs
            .iter()
            .all(|(s, _)| s.name != "col_sqema" && s.name != "gated_polya"),
        "TiedAlias must skip col_sqema and gated_polya"
    );
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
    let mut ts = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    tp.init_state(&mut ts, 42, 0.0, 0.0).unwrap();
    tp.write_batch(&mut ts, &tokens, &labels).unwrap();
    for w in 0..2u64 {
        tp.rotate_kacz(&mut ts, w).unwrap();
        ts = ts.run().unwrap();
    }
    let l0: f32 = ts.read_f32(tp.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
    tp.set_lr(&mut ts, 0.05, 0.02, 1.0).unwrap();
    for s in 0..8u64 {
        tp.rotate_kacz(&mut ts, s + 2).unwrap();
        ts = ts.run().unwrap();
    }
    let l1: f32 = ts.read_f32(tp.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
    assert!(
        l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
        "TiedAlias transformer failed to descend: l0={l0:.4} l1={l1:.4}"
    );
}

#[test]
fn newton_polar() {
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
    let mut cfg = TrainCfg::for_seq(16, OptMode::NystromLeft);
    cfg.pull = PullMode::Kacz;
    cfg.kacz_rows = 8;
    cfg.kacz_iters = 2;
    cfg.kron_rank = 8;
    cfg.guard_spike = 1.05;
    let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();

    // Input-only spike allocation: spike_l present, spike_r strictly None.
    for lin in &tp.slots.linears {
        let (sl, sr) = lin.cond.spikes();
        assert!(sl.is_some(), "NewtonPolar missing spike_l");
        assert!(sr.is_none(), "NewtonPolar must not alloc spike_r");
    }
    // Strict weight-transport-free verification.
    for (idx, step) in tp.plan.steps.iter().enumerate().skip(tp.eval_steps) {
        let PlanOp::Kernel { name, .. } = step.op else {
            continue;
        };
        if name != "gated_step" && name != "gated_polya" {
            for lin in &tp.slots.linears {
                let updates = step
                    .writes
                    .iter()
                    .any(|&w| ::executor::target::root_val(&tp.plan, w).ok() == Some(lin.w));
                assert!(
                    !step.reads.contains(&lin.w) || updates,
                    "NewtonPolar weight-transport-free violated at step {idx} ({name})"
                );
            }
        }
    }

    // Guard bit-exact reject on spike batch (including all spike_l slots).
    let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    tp.init_state(&mut st, 77, 0.05, 0.1).unwrap();
    tp.write_batch(&mut st, &tokens, &labels).unwrap();
    st.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
    st.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
    let wl = tp.slots.linears[0];
    let sp = wl.cond.spikes().0.unwrap();
    let kz = wl.kacz.unwrap();
    let wlen = (wl.in_dim * wl.out_dim) as usize;
    let ulen = (sp.dim * sp.rank) as usize;
    let rlen = (sp.rank * sp.rank) as usize;
    let snap = |s: &State<Cpu>| {
        (
            s.read_f32(wl.w, wlen).unwrap(),
            s.read_f32(wl.mom, wlen).unwrap(),
            s.read_f32(kz.op, wlen).unwrap(),
            s.read_f32(sp.u_mat, ulen).unwrap(),
            s.read_f32(sp.c_mat, rlen).unwrap(),
            s.read_f32(sp.m_mat, rlen).unwrap(),
            s.read_f32(sp.q_orth, rlen).unwrap(),
            s.read_f32(sp.q_core, rlen).unwrap(),
            s.read_f32(sp.p_core_inv, rlen).unwrap(),
            s.read_f32(sp.tau_stats, 1).unwrap(),
        )
    };
    let pre = snap(&st);
    st = st.run().unwrap();
    assert_eq!(st.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
    assert_eq!(snap(&st), pre, "NewtonPolar spike skip mutated state");

    // Descent check on tiny transformer.
    let mut cfg2 = TrainCfg::for_seq(16, OptMode::NystromLeft);
    cfg2.pull = PullMode::Backprop;
    cfg2.kacz_rows = 8;
    cfg2.kacz_iters = 2;
    cfg2.kron_rank = 8;
    let tp2 = lower_train(&g, cfg2, TileSchedule::default()).unwrap();
    let mut st2 = State::new(Cpu, tp2.plan.clone(), &tp2.specs, Vec::new()).unwrap();
    tp2.init_state(&mut st2, 42, 0.0, 0.0).unwrap();
    tp2.write_batch(&mut st2, &tokens, &labels).unwrap();
    for w in 0..2u64 {
        tp2.rotate_kacz(&mut st2, w).unwrap();
        st2 = st2.run().unwrap();
    }
    let l0: f32 = st2.read_f32(tp2.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
    tp2.set_lr(&mut st2, 0.05, 0.15, 1.0).unwrap();
    for s in 0..8u64 {
        tp2.rotate_kacz(&mut st2, s + 2).unwrap();
        st2 = st2.run().unwrap();
    }
    let l1: f32 = st2.read_f32(tp2.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
    assert!(
        l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
        "NewtonPolar failed to descend: l0={l0:.4} l1={l1:.4}"
    );
}

#[test]
fn rmt_zero() {
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
    let mut cfg = TrainCfg::for_seq(16, OptMode::SpikedPolar);
    cfg.pull = PullMode::Kacz;
    cfg.kacz_rows = 8;
    cfg.kacz_iters = 2;
    cfg.kron_rank = 8;
    cfg.guard_spike = 1.05;
    let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();

    // RMT slots present, zero SpikeSlots, zero dense Polar Express.
    for lin in &tp.slots.linears {
        assert!(lin.cond.rmt().is_some(), "RmtPolar missing rmt slots");
        let (sl, sr) = lin.cond.spikes();
        assert!(sl.is_none(), "RmtPolar must not alloc spike_l");
        assert!(sr.is_none(), "RmtPolar must not alloc spike_r");
    }
    // Strict weight-transport-free verification.
    for (idx, step) in tp.plan.steps.iter().enumerate().skip(tp.eval_steps) {
        let PlanOp::Kernel { name, .. } = step.op else {
            continue;
        };
        if name != "gated_step" && name != "gated_polya" {
            for lin in &tp.slots.linears {
                let updates = step
                    .writes
                    .iter()
                    .any(|&w| ::executor::target::root_val(&tp.plan, w).ok() == Some(lin.w));
                assert!(
                    !step.reads.contains(&lin.w) || updates,
                    "RmtPolar weight-transport-free violated at step {idx} ({name})"
                );
            }
        }
    }

    // Guard bit-exact reject on spike batch (including row_v and q_mat).
    let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    tp.init_state(&mut st, 77, 0.05, 0.1).unwrap();
    tp.write_batch(&mut st, &tokens, &labels).unwrap();
    st.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
    st.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
    let wl = tp.slots.linears[0];
    let wlen = (wl.in_dim as usize) * (wl.out_dim as usize);
    let rmt = wl.cond.rmt().unwrap();
    let kz = wl.kacz.unwrap();
    let rlen = (rmt.dim as usize) * (rmt.rank as usize);
    assert!(wl.cond.mnd().is_none());
    let snap = |s: &State<Cpu>| {
        (
            s.read_f32(wl.w, wlen).unwrap(),
            s.read_f32(wl.mom, wlen).unwrap(),
            s.read_f32(kz.op, wlen).unwrap(),
            s.read_f32(rmt.q_mat, rlen).unwrap(),
        )
    };
    let pre = snap(&st);
    st = st.run().unwrap();
    assert_eq!(st.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
    assert_eq!(snap(&st), pre, "RmtPolar spike skip mutated state");

    // Descent check on tiny transformer.
    let mut cfg2 = TrainCfg::for_seq(16, OptMode::SpikedPolar);
    cfg2.pull = PullMode::Backprop;
    cfg2.kacz_rows = 8;
    cfg2.kacz_iters = 2;
    cfg2.kron_rank = 8;
    let tp2 = lower_train(&g, cfg2, TileSchedule::default()).unwrap();
    let mut st2 = State::new(Cpu, tp2.plan.clone(), &tp2.specs, Vec::new()).unwrap();
    tp2.init_state(&mut st2, 42, 0.0, 0.0).unwrap();
    tp2.write_batch(&mut st2, &tokens, &labels).unwrap();
    for w in 0..2u64 {
        tp2.rotate_kacz(&mut st2, w).unwrap();
        st2 = st2.run().unwrap();
    }
    let l0: f32 = st2.read_f32(tp2.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
    tp2.set_lr(&mut st2, 0.05, 0.15, 1.0).unwrap();
    for s in 0..8u64 {
        tp2.rotate_kacz(&mut st2, s + 2).unwrap();
        st2 = st2.run().unwrap();
    }
    let l1: f32 = st2.read_f32(tp2.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
    assert!(
        l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
        "RmtPolar failed to descend: l0={l0:.4} l1={l1:.4}"
    );
}

#[test]
fn adans_scale() {
    use ::cpu::cpu::eval_kernel;

    // 1. Exact recurrence C_{t+1} = beta * C_t + (1 - beta) * ||G_t||_F, first-step
    //    seeding from 0, and bit-exact gscale=0 / NaN preserve.
    let beta = 0.9f32;
    let mut c_cur = 0.0f32;
    let norms = [10.0f32, 10.0, 20.0, 20.0];
    let mut want = 0.0f32;
    for &gn in &norms {
        let mut bs = vec![vec![gn * gn], vec![c_cur], vec![1.0]];
        eval_kernel(&ada_scale(), &[], &[beta], &mut bs, &vec![Vec::new(); 3]).unwrap();
        want = if want > 0.0 {
            beta * want + (1.0 - beta) * gn
        } else {
            gn
        };
        c_cur = bs[1][0];
        assert!(
            (c_cur - want).abs() < 1.0e-5,
            "ada_scale mismatch: got={c_cur} want={want}"
        );
    }
    // gscale = 0 preserves c_old bit-identically even on NaN ssq.
    let mut bs_zero = vec![vec![f32::NAN], vec![c_cur], vec![0.0]];
    eval_kernel(
        &ada_scale(),
        &[],
        &[beta],
        &mut bs_zero,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    assert_eq!(bs_zero[1][0].to_bits(), c_cur.to_bits());

    // 2. Alternating gradients (+G, -G): momentum M_t cancels (||M_t||_F <<
    //    ||G||_F), while AdaNs keeps C_t = ||G||_F so mat_anorm scales by 1 / C_t
    //    (||out||_F < 0.25) instead of collapsing to ||M_t||_F!
    let (rows, cols) = (4u32, 4u32);
    let vw = make_view(&[u64::from(rows), u64::from(cols)], "ad_w").unwrap();
    let v1 = make_view(&[1], "ad_1").unwrap();
    let (b, src_id) =
        PlanBuilder::new("ad").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, c_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, out_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, bag, norm_id) = emit_afrob(
        b,
        SpecBag::new(),
        1,
        rows,
        cols,
        MEQ_FLOOR,
        src_id,
        c_id,
        None,
    )
    .unwrap();
    let (bag, s_ax) = bag.def(ops::axpby());
    let plan = b
        .step(kstep(
            "axpby",
            s_ax,
            vec![("m", rows), ("n", cols)],
            vec![1.0, 0.0, 0.0],
            vec![norm_id, norm_id],
            vec![out_id],
            true,
        ))
        .compile()
        .unwrap();
    let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();

    // Alternating +g / -g with ||g||_F = 16.0 -> small momentum ||m||_F =
    // 1.6.
    let g_norm = 16.0f32;
    let m_small = vec![0.4f32; 16]; // ||m||_F = 1.6 = 0.1 * g_norm
    st.write_f32(src_id, &m_small).unwrap();
    st.write_f32(c_id, &[g_norm]).unwrap();
    st = st.run().unwrap();
    let out_small = st.read_f32(out_id, 16).unwrap();
    let nrm_small = out_small.iter().map(|&x| x * x).sum::<f32>().sqrt();
    assert!(
        (nrm_small - 0.1).abs() < 1.0e-4,
        "AdaNs collapsed to ||M_t||_F on oscillating momentum: got ||out||_F={nrm_small}"
    );
    // Persistent large momentum ||m||_F = 40.0 > C_t = 16.0 -> clamped to
    // ||out||_F == 1.0.
    let m_big = vec![10.0f32; 16]; // ||m||_F = 40.0
    st.write_f32(src_id, &m_big).unwrap();
    st = st.run().unwrap();
    let out_big = st.read_f32(out_id, 16).unwrap();
    let nrm_big = out_big.iter().map(|&x| x * x).sum::<f32>().sqrt();
    assert!(
        (nrm_big - 1.0).abs() < 1.0e-5,
        "AdaNs must guarantee ||src/scale||_F <= 1: got {nrm_big}"
    );

    // 3. End-to-end lower_train with ada_ns = true + guard_spike reject.
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
    let mut cfg = TrainCfg::for_seq(16, OptMode::EquilPolar);
    cfg.ada_ns = true;
    cfg.kacz_rows = 8;
    cfg.kacz_iters = 2;
    cfg.guard_spike = 1.05;
    let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();
    assert!(tp.slots.linears.iter().all(|l| l.cond.ada_c().is_some()));
    let mut ts = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    tp.init_state(&mut ts, 55, 0.05, 0.1).unwrap();
    tp.write_batch(&mut ts, &tokens, &labels).unwrap();
    let ac_slot = tp.slots.linears[0].cond.ada_c().unwrap();
    // Run 1 normal step: ada_c becomes > 0.
    ts = ts.run().unwrap();
    let c1 = ts.read_f32(ac_slot, 1).unwrap()[0];
    assert!(c1.is_finite() && c1 > 0.0, "ada_c did not update: c1={c1}");
    // Force spike skip: ada_c stays bit-identical.
    ts.write_f32(tp.slots.g_ema, &[0.5]).unwrap();
    ts.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
    ts = ts.run().unwrap();
    assert_eq!(ts.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
    assert_eq!(
        ts.read_f32(ac_slot, 1).unwrap()[0].to_bits(),
        c1.to_bits(),
        "ada_c mutated on gscale=0 spike skip"
    );
}

#[test]
fn test_harmcut() {
    // Numerical witness for `RelFaml.schatten_cutoff` (`tr(S_inv) /
    // ||S_inv||_F^2`):
    // 1. Spiked overflow (`6 > k=4` equal spikes): keeps every singular value
    //    inside `(0, 1]`.
    // 2. Sharply spiked (`3` spikes of `10.0`, `61` bulk modes of `1.0`): preserves
    //    bulk modes (`> 0.80`) instead of crushing them to `~0.44` as naive `k /
    //    tr(S_inv)` harmonic cutoff does.
    // 3. Flat spectrum: exact `1 / sqrt(1 + REL_ALPHA^2) ~= 0.97014`.
    let (m, n, k) = (64u32, 64u32, 4u32);
    let vw = make_view(&[u64::from(m), u64::from(n)], "hc_w").unwrap();
    let v1 = make_view(&[1], "hc_1").unwrap();
    let (b, pre_id) =
        PlanBuilder::new("hc").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, ac_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, gs_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, out_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, rmt) = alloc_rmt(b, 1, m, n, k).unwrap();
    let (b, bag, u_id) = rel_faml(
        b,
        SpecBag::new(),
        TileSchedule::default(),
        None,
        m,
        n,
        rmt,
        ac_id,
        pre_id,
        gs_id,
    )
    .unwrap();
    let (bag, s_ax) = bag.def(ops::axpby());
    let plan = b
        .step(kstep(
            "axpby",
            s_ax,
            vec![("m", m), ("n", n)],
            vec![1.0, 0.0, 0.0],
            vec![u_id, u_id],
            vec![out_id],
            true,
        ))
        .compile()
        .unwrap();
    let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
    init_rmt(&mut st, rmt).unwrap();
    st.write_f32(ac_id, &[0.0]).unwrap();
    st.write_f32(gs_id, &[1.0]).unwrap();

    // 1. Spiked-overflow case: 6 spikes of height 1.0, 58 bulk modes of 0.01.
    let mut spiked = vec![0.0f32; (m * n) as usize];
    for i in 0..(m as usize) {
        spiked[i * (n as usize) + i] = if i < 6 { 1.0 } else { 0.01 };
    }
    st.write_f32(pre_id, &spiked).unwrap();
    st = st.run().unwrap();
    let u_sp = st.read_f32(out_id, (m * n) as usize).unwrap();
    let mut max_diag = 0.0f32;
    for i in 0..(m as usize) {
        let v = u_sp[i * (n as usize) + i].abs();
        assert!(v.is_finite(), "non-finite spiked diag at {i}: {v}");
        max_diag = max_diag.max(v);
    }
    assert!(
        max_diag <= 1.001 && u_sp[4 * (n as usize) + 4] > 0.95,
        "schatten_cutoff failed on 6>4 spiked overflow: max_diag={max_diag}, u4={}",
        u_sp[4 * (n as usize) + 4]
    );

    // 2. Sharply-spiked spectrum: 3 spikes of 10.0, 61 bulk modes of 1.0.
    //    Rayleigh-Schatten `tr(S_inv) / ||S_inv||_F^2` matches the boundary mode
    //    (~0.843 vs exact 0.860) while keeping every singular value <= 1; naive
    //    harmonic `k / tr(S_inv)` crushes bulk modes down to ~0.438.
    init_rmt(&mut st, rmt).unwrap();
    let mut sharp = vec![0.0f32; (m * n) as usize];
    for i in 0..(m as usize) {
        sharp[i * (n as usize) + i] = if i < 3 { 10.0 } else { 1.0 };
    }
    st.write_f32(pre_id, &sharp).unwrap();
    st = st.run().unwrap();
    let u_sh = st.read_f32(out_id, (m * n) as usize).unwrap();
    let mut max_sh = 0.0f32;
    for i in 0..(m as usize) {
        let v = u_sh[i * (n as usize) + i].abs();
        assert!(v.is_finite(), "non-finite sharp diag at {i}: {v}");
        max_sh = max_sh.max(v);
    }
    let bulk_v = u_sh[4 * (n as usize) + 4];
    assert!(
        max_sh <= 1.001 && bulk_v > 0.80,
        "schatten_cutoff crushed bulk on sharp spikes: max={max_sh}, bulk_v={bulk_v}"
    );

    // 3. Flat spectrum: all singular values equal -> every diagonal entry equals `1
    //    / sqrt(1 + REL_ALPHA^2) ~= 0.97014`.
    init_rmt(&mut st, rmt).unwrap();
    let mut flat = vec![0.0f32; (m * n) as usize];
    for i in 0..(m as usize) {
        flat[i * (n as usize) + i] = 1.0;
    }
    st.write_f32(pre_id, &flat).unwrap();
    st = st.run().unwrap();
    let u_fl = st.read_f32(out_id, (m * n) as usize).unwrap();
    let want = 1.0 / (1.0 + REL_ALPHA * REL_ALPHA).sqrt();
    for i in [0usize, 3, 4, 63] {
        let v = u_fl[i * (n as usize) + i];
        assert!(
            (v - want).abs() < 1.0e-3,
            "flat spectrum mismatch at {i}: got={v} want={want}"
        );
    }
}

#[test]
fn test_reltall() {
    // 1. Exact transpose parity between tall (`m = 64, n = 32`) right-basis and
    //    wide (`m = 32, n = 64`) left-basis for both `rel_faml` and `rmt_polar`
    //    across 3 consecutive subspace-tracking steps.
    let (tm, tn, k) = (64u32, 32u32, 4u32);
    let build_rf = |m: u32, n: u32| {
        let vw = make_view(&[u64::from(m), u64::from(n)], "rt_w").unwrap();
        let v1 = make_view(&[1], "rt_1").unwrap();
        let (b, pre_id) =
            PlanBuilder::new("rt").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, ac_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, gs_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, out_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, rmt) = alloc_rmt(b, 1, m, n, k).unwrap();
        let (b, bag, u_id) = rel_faml(
            b,
            SpecBag::new(),
            TileSchedule::default(),
            None,
            m,
            n,
            rmt,
            ac_id,
            pre_id,
            gs_id,
        )
        .unwrap();
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", m), ("n", n)],
                vec![1.0, 0.0, 0.0],
                vec![u_id, u_id],
                vec![out_id],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        init_rmt(&mut st, rmt).unwrap();
        st.write_f32(ac_id, &[30.0]).unwrap();
        st.write_f32(gs_id, &[1.0]).unwrap();
        (st, pre_id, out_id, rmt)
    };
    let build_rp = |m: u32, n: u32| {
        let vw = make_view(&[u64::from(m), u64::from(n)], "rp_w").unwrap();
        let v1 = make_view(&[1], "rp_1").unwrap();
        let (b, pre_id) =
            PlanBuilder::new("rp").persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, gs_id) = b.persistent(BlockLayout::f32(), v1, Sharding::Replicated);
        let (b, out_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, rmt) = alloc_rmt(b, 1, m, n, k).unwrap();
        let (b, bag, u_id) = rmt_polar(
            b,
            SpecBag::new(),
            TileSchedule::default(),
            None,
            m,
            n,
            rmt,
            pre_id,
            gs_id,
        )
        .unwrap();
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", m), ("n", n)],
                vec![1.0, 0.0, 0.0],
                vec![u_id, u_id],
                vec![out_id],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        init_rmt(&mut st, rmt).unwrap();
        st.write_f32(gs_id, &[1.0]).unwrap();
        (st, pre_id, out_id, rmt)
    };

    let (mut st_rf_t, pre_rf_t, out_rf_t, rmt_rf_t) = build_rf(tm, tn);
    let (mut st_rf_w, pre_rf_w, out_rf_w, rmt_rf_w) = build_rf(tn, tm);
    let (mut st_rp_t, pre_rp_t, out_rp_t, rmt_rp_t) = build_rp(tm, tn);
    let (mut st_rp_w, pre_rp_w, out_rp_w, rmt_rp_w) = build_rp(tn, tm);
    assert_eq!(rmt_rf_t.dim, tn);
    assert_eq!(rmt_rf_w.dim, tn);
    assert_eq!(rmt_rp_t.dim, tn);
    assert_eq!(rmt_rp_w.dim, tn);

    let mut rng = SplitMix(0x9e37_79b9_7f4a_7c15);
    for step in 0..3usize {
        let (nrng, mat_t) = rng.vec_normal((tm * tn) as usize, 0.5);
        rng = nrng;
        let mut mat_w = vec![0.0f32; (tm * tn) as usize];
        for r in 0..(tm as usize) {
            for c in 0..(tn as usize) {
                mat_w[c * (tm as usize) + r] = mat_t[r * (tn as usize) + c];
            }
        }

        st_rf_t.write_f32(pre_rf_t, &mat_t).unwrap();
        st_rf_w.write_f32(pre_rf_w, &mat_w).unwrap();
        st_rf_t = st_rf_t.run().unwrap();
        st_rf_w = st_rf_w.run().unwrap();
        let ut = st_rf_t.read_f32(out_rf_t, (tm * tn) as usize).unwrap();
        let uw = st_rf_w.read_f32(out_rf_w, (tm * tn) as usize).unwrap();
        for r in 0..(tm as usize) {
            for c in 0..(tn as usize) {
                let diff = (ut[r * (tn as usize) + c] - uw[c * (tm as usize) + r]).abs();
                assert!(
                    diff < 1.0e-4,
                    "rel_faml tall/wide mismatch step={step} ({r},{c}): diff={diff}"
                );
            }
        }
        let qt = st_rf_t.read_f32(rmt_rf_t.q_mat, (tn * k) as usize).unwrap();
        let qw = st_rf_w.read_f32(rmt_rf_w.q_mat, (tn * k) as usize).unwrap();
        for j in 0..qt.len() {
            assert!(
                (qt[j] - qw[j]).abs() < 1.0e-4,
                "rel_faml tall/wide Q mismatch step={step} idx={j}"
            );
        }

        st_rp_t.write_f32(pre_rp_t, &mat_t).unwrap();
        st_rp_w.write_f32(pre_rp_w, &mat_w).unwrap();
        st_rp_t = st_rp_t.run().unwrap();
        st_rp_w = st_rp_w.run().unwrap();
        let ut = st_rp_t.read_f32(out_rp_t, (tm * tn) as usize).unwrap();
        let uw = st_rp_w.read_f32(out_rp_w, (tm * tn) as usize).unwrap();
        for r in 0..(tm as usize) {
            for c in 0..(tn as usize) {
                let diff = (ut[r * (tn as usize) + c] - uw[c * (tm as usize) + r]).abs();
                assert!(
                    diff < 1.0e-4,
                    "rmt_polar tall/wide mismatch step={step} ({r},{c}): diff={diff}"
                );
            }
        }
        let qt = st_rp_t.read_f32(rmt_rp_t.q_mat, (tn * k) as usize).unwrap();
        let qw = st_rp_w.read_f32(rmt_rp_w.q_mat, (tn * k) as usize).unwrap();
        for j in 0..qt.len() {
            assert!(
                (qt[j] - qw[j]).abs() < 1.0e-4,
                "rmt_polar tall/wide Q mismatch step={step} idx={j}"
            );
        }
    }

    // 2. End-to-end `lower_train` for `OptMode::SecantSpiked`: verifies MND
    //    `row_v`/`col_v` allocation, tall FFN down-proj `rmt.dim == 16`, `metric_gs
    //    = true`, configurable `secant` (`0.0` default and `0.25` ablation),
    //    descent, and bit-exact `gscale == 0` spike-skip guard.
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
    for (secant, check_skip) in [(0.0f32, true), (REL_SEC, false)] {
        let mut cfg = TrainCfg::for_seq(16, OptMode::SecantSpiked);
        assert_eq!(cfg.secant, 0.0, "TrainCfg::secant must default to 0.0");
        cfg.secant = secant;
        cfg.pull = PullMode::Backprop;
        cfg.metric_gs = true;
        cfg.kron_rank = 4;
        cfg.kacz_rows = 8;
        cfg.kacz_iters = 2;
        let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();
        let mut saw_tall = false;
        for lin in &tp.slots.linears {
            assert!(lin.cond.mnd().is_some(), "RelFaml missing mnd");
            assert!(
                lin.cond.prev_cross().is_some(),
                "RelFaml missing prev_cross"
            );
            assert!(lin.cond.ada_c().is_some(), "RelFaml missing ada_c");
            let rmt = lin.cond.rmt().expect("RelFaml missing rmt");
            assert_eq!(rmt.dim, lin.in_dim.min(lin.out_dim));
            if lin.in_dim > lin.out_dim {
                saw_tall = true;
            }
        }
        assert!(saw_tall, "expected tall FFN down-projection in test graph");
        let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
        tp.init_state(&mut st, 42, 0.0, 0.0).unwrap();
        tp.write_batch(&mut st, &tokens, &labels).unwrap();
        for w in 0..2u64 {
            tp.rotate_kacz(&mut st, w).unwrap();
            st = st.run().unwrap();
        }
        let l0: f32 = st.read_f32(tp.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
        tp.set_lr(&mut st, 0.04, 0.12, 1.0).unwrap();
        for s in 0..6u64 {
            tp.rotate_kacz(&mut st, s + 2).unwrap();
            st = st.run().unwrap();
        }
        let l1: f32 = st.read_f32(tp.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
        assert!(
            l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
            "RelFaml (secant={secant}) failed to descend: l0={l0:.4} l1={l1:.4}"
        );
        if check_skip {
            let tall_lin = tp
                .slots
                .linears
                .iter()
                .copied()
                .find(|l| l.in_dim > l.out_dim)
                .unwrap();
            let wlen = (tall_lin.in_dim * tall_lin.out_dim) as usize;
            let rmt = tall_lin.cond.rmt().unwrap();
            let mnd = tall_lin.cond.mnd().unwrap();
            let pg = tall_lin.cond.prev_cross().unwrap();
            let ac = tall_lin.cond.ada_c().unwrap();
            let rlen = (rmt.dim * rmt.rank) as usize;
            let ac0 = st.read_f32(ac, 1).unwrap()[0];
            assert!(ac0.is_finite() && ac0 > 0.0, "RelFaml ada_c did not update");
            let snap = |s: &State<Cpu>| {
                (
                    s.read_f32(tall_lin.w, wlen).unwrap(),
                    s.read_f32(tall_lin.mom, wlen).unwrap(),
                    s.read_f32(pg, wlen).unwrap(),
                    s.read_f32(mnd.row_v, tall_lin.in_dim as usize).unwrap(),
                    s.read_f32(mnd.col_v, tall_lin.out_dim as usize).unwrap(),
                    s.read_f32(rmt.q_mat, rlen).unwrap(),
                    s.read_f32(ac, 1).unwrap(),
                )
            };
            let before = snap(&st);
            st.write_f32(tp.slots.g_ema, &[0.05]).unwrap();
            st.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
            st = st.run().unwrap();
            assert_eq!(st.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
            assert_eq!(snap(&st), before, "RelFaml spike skip mutated state");
        }
    }
}

#[test]
fn test_strippolar() {
    // 1. Factorization table across small, single-stage, non-power-of-two, and
    //    two-stage trillion-scale widths (`StripPolar.strip_flops`).
    assert_eq!(strip_split(4, 16), Some((4, 1, 1)));
    assert_eq!(strip_split(32, 16), Some((32, 1, 1)));
    assert_eq!(strip_split(64, 16), Some((16, 4, 1)));
    assert_eq!(strip_split(512, 16), Some((16, 32, 1)));
    assert_eq!(strip_split(512, 32), Some((32, 16, 1)));
    assert_eq!(strip_split(768, 16), Some((24, 32, 1)));
    assert_eq!(strip_split(256, 4), Some((4, 8, 8)));
    assert_eq!(strip_split(16384, 16), Some((16, 32, 32)));
    assert_eq!(strip_split(32768, 32), Some((32, 32, 32)));
    assert_eq!(strip_split(37, 16), None);

    let run_sp = |batch: u32, m: u32, n: u32, target: u32, mat: &[f32]| -> (Vec<f32>, f32) {
        let vw = make_view(&[u64::from(batch * m), u64::from(n)], "sp_w").unwrap();
        let (b, pre_id) =
            PlanBuilder::new("sp").persistent(BlockLayout::f32(), vw.clone(), Sharding::Replicated);
        let (b, out_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
        let (b, sp_opt) = alloc_strip(b, batch, m, n, target).unwrap();
        let sp = sp_opt.expect("expected valid StripSlots");
        let (b, bag, u_id) = strip_polar(
            b,
            SpecBag::new(),
            TileSchedule::default(),
            None,
            m,
            n,
            sp,
            pre_id,
        )
        .unwrap();
        let (bag, s_ax) = bag.def(ops::axpby());
        let plan = b
            .step(kstep(
                "axpby",
                s_ax,
                vec![("m", batch * m), ("n", n)],
                vec![1.0, 0.0, 0.0],
                vec![u_id, u_id],
                vec![out_id],
                true,
            ))
            .compile()
            .unwrap();
        let mut st = State::new(Cpu, plan, &bag.items, Vec::new()).unwrap();
        init_strip(&mut st, sp).unwrap();
        st.write_f32(pre_id, mat).unwrap();
        st = st.run().unwrap();
        let inv_sp = 1.0 / ((sp.p_one * sp.p_two) as f32).sqrt();
        let out: Vec<f32> = st
            .read_f32(out_id, (batch * m * n) as usize)
            .unwrap()
            .into_iter()
            .map(|x| x * inv_sp)
            .collect();
        (out, inv_sp)
    };

    // 2. Exact transpose parity (wide 32x64 vs tall 64x32) and batched tall parity
    //    (batch=3 vs batch=1) with `p > 1` (`p1=2, strip=16`).
    let mut rng = SplitMix(0x517c_c1b7_2722_0a95);
    let (nrng, mat_b) = rng.vec_normal(3 * 64 * 32, 0.5);
    rng = nrng;
    let (bat_t, _) = run_sp(3, 64, 32, 16, &mat_b);
    for blk in 0..3usize {
        let slice = &mat_b[blk * 64 * 32..(blk + 1) * 64 * 32];
        let (one_t, _) = run_sp(1, 64, 32, 16, slice);
        let mut wide = vec![0.0f32; 64 * 32];
        for r in 0..64 {
            for c in 0..32 {
                wide[c * 64 + r] = slice[r * 32 + c];
            }
        }
        let (one_w, _) = run_sp(1, 32, 64, 16, &wide);
        for r in 0..64 {
            for c in 0..32 {
                let bval = bat_t[blk * 64 * 32 + r * 32 + c];
                let tval = one_t[r * 32 + c];
                let wval = one_w[c * 64 + r];
                assert!(
                    (bval - tval).abs() < 1.0e-5,
                    "batched tall mismatch blk={blk} ({r},{c}): {bval} vs {tval}"
                );
                assert!(
                    (tval - wval).abs() < 1.0e-5,
                    "tall/wide mismatch blk={blk} ({r},{c}): {tval} vs {wval}"
                );
            }
        }
    }

    // 3. Numerical witnesses for `StripPolar.strip_ball`, `strip_descent`,
    //    `strip_rankone`, and 2-stage Kronecker (`h_two.is_some()` at 256, b=4).
    let spec_norm = |mat: &[f32], m: usize, n: usize| -> f32 {
        let mut v: Vec<f32> = (0..n).map(|i| ((i * 7 + 3) % 13) as f32 - 6.0).collect();
        let mut s = 0.0f32;
        for _ in 0..40 {
            let vn = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1.0e-12);
            for x in &mut v {
                *x /= vn;
            }
            let mut u = vec![0.0f32; m];
            for r in 0..m {
                let mut acc = 0.0f32;
                for c in 0..n {
                    acc += mat[r * n + c] * v[c];
                }
                u[r] = acc;
            }
            s = u.iter().map(|x| x * x).sum::<f32>().sqrt();
            if s <= 1.0e-12 {
                return 0.0;
            }
            for x in &mut u {
                *x /= s;
            }
            for c in 0..n {
                let mut acc = 0.0f32;
                for r in 0..m {
                    acc += mat[r * n + c] * u[r];
                }
                v[c] = acc;
            }
        }
        s
    };
    let (m, n) = (64usize, 64usize);
    // Heavy-tailed diagonal `sigma_i = (i + 1)^(-1.3)` mixed by random norm.
    let mut heavy = vec![0.0f32; m * n];
    let mut nuc = 0.0f32;
    for i in 0..m {
        let sv = ((i + 1) as f32).powf(-1.3);
        heavy[i * n + i] = sv;
        nuc += sv;
    }
    let (u_hv, _) = run_sp(1, m as u32, n as u32, 16, &heavy);
    let sn_hv = spec_norm(&u_hv, m, n);
    let dot_hv: f32 = u_hv.iter().zip(&heavy).map(|(a, b)| a * b).sum();
    assert!(
        sn_hv <= 1.001,
        "strip_ball violated on heavy tail: ||U||_op={sn_hv}"
    );
    assert!(
        dot_hv > 0.65 * nuc,
        "strip_descent weak on heavy tail: <U,M>={dot_hv}, nuc={nuc}"
    );

    // Balanced rank-1 exact recovery (`StripPolar.strip_rankone`):
    // `u` supported on block 0 (`r < 16`) maps under `(H_p ⊗ I_16)` to exact
    // equal strip norms `1 / sqrt(p)` in every strip, so `StripPolar(5 u v^T) = u
    // v^T`.
    let (nrng, u_raw) = rng.vec_normal(16, 1.0);
    let (nrng, v_vec) = nrng.vec_normal(n, 1.0);
    let (nrng, u_rnd) = nrng.vec_normal(m, 1.0);
    let _ = nrng;
    let un = u_raw.iter().map(|x| x * x).sum::<f32>().sqrt();
    let vn = v_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut rk1 = vec![0.0f32; m * n];
    let mut rk1_unit = vec![0.0f32; m * n];
    for r in 0..16 {
        for c in 0..n {
            let val = (u_raw[r] / un) * (v_vec[c] / vn);
            rk1_unit[r * n + c] = val;
            rk1[r * n + c] = 5.0 * val;
        }
    }
    let (u_r1, _) = run_sp(1, m as u32, n as u32, 16, &rk1);
    let err_r1 = u_r1
        .iter()
        .zip(&rk1_unit)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    assert!(err_r1 < 1.0e-2, "strip_rankone mismatch: frob err={err_r1}");

    // Generic Gaussian rank-1: stays inside unit ball (`||U||_op <= 1`) with
    // high alignment `<U, u v^T> > 0.90`.
    let urn = u_rnd.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut rk1_g = vec![0.0f32; m * n];
    let mut rk1_gu = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let val = (u_rnd[r] / urn) * (v_vec[c] / vn);
            rk1_gu[r * n + c] = val;
            rk1_g[r * n + c] = 5.0 * val;
        }
    }
    let (u_rg, _) = run_sp(1, m as u32, n as u32, 16, &rk1_g);
    let sn_rg = spec_norm(&u_rg, m, n);
    let cos_rg: f32 = u_rg.iter().zip(&rk1_gu).map(|(a, b)| a * b).sum();
    assert!(
        sn_rg <= 1.001 && cos_rg > 0.90,
        "generic rank-1 ball/alignment violated: sn={sn_rg}, cos={cos_rg}"
    );

    // Two-stage Kronecker (`side=256, target=4 -> p1=8, p2=8, b=4`):
    // unconditional spectral ball `||U||_op <= 1` and strict descent.
    let mut d256 = vec![0.0f32; 256 * 256];
    for i in 0..256 {
        d256[i * 256 + i] = ((i + 1) as f32).powf(-1.3);
    }
    let (u_256, _) = run_sp(1, 256, 256, 4, &d256);
    let sn_256 = spec_norm(&u_256, 256, 256);
    let dot_256: f32 = u_256.iter().zip(&d256).map(|(a, b)| a * b).sum();
    assert!(
        sn_256 <= 1.002 && dot_256 > 0.0,
        "2-stage Kronecker strip_polar violated ball/descent: sn={sn_256}, dot={dot_256}"
    );

    // 4. End-to-end `lower_train` for `OptMode::HadamardPolar`: zero extra mutable
    //    optimizer state (`rmt/row_v/col_v/prev_g/ada_c == None`), strict loss
    //    descent, and bit-exact `gscale == 0` spike-skip guard.
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();
    let mut cfg = TrainCfg::for_seq(16, OptMode::HadamardPolar);
    cfg.pull = PullMode::Backprop;
    cfg.metric_gs = true;
    cfg.strip_width = 16;
    cfg.kacz_rows = 8;
    cfg.kacz_iters = 2;
    let tp = lower_train(&g, cfg, TileSchedule::default()).unwrap();
    for lin in &tp.slots.linears {
        assert!(lin.cond.strip().is_some(), "StripPolar missing StripSlots");
        assert!(
            lin.cond.rmt().is_none(),
            "StripPolar must allocate 0 RMT state"
        );
        assert!(
            lin.cond.mnd().is_none(),
            "StripPolar must allocate 0 MND state"
        );
        assert!(
            lin.cond.prev_cross().is_none(),
            "StripPolar must allocate 0 prev_cross"
        );
        assert!(
            lin.cond.ada_c().is_none(),
            "StripPolar must allocate 0 ada_c"
        );
    }
    let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
    tp.init_state(&mut st, 42, 0.0, 0.0).unwrap();
    tp.write_batch(&mut st, &tokens, &labels).unwrap();
    st = st.run().unwrap();
    let l0: f32 = st.read_f32(tp.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
    tp.set_lr(&mut st, 0.08, 0.12, 1.0).unwrap();
    for s in 0..6u64 {
        tp.rotate_kacz(&mut st, s).unwrap();
        st = st.run().unwrap();
    }
    let l1: f32 = st.read_f32(tp.slots.nll, 16).unwrap().iter().sum::<f32>() / 16.0;
    assert!(
        l0.is_finite() && l1.is_finite() && l1 < l0 - 0.1,
        "StripPolar failed to descend: l0={l0:.4} l1={l1:.4}"
    );
    let lin0 = tp.slots.linears[0];
    let wlen = (lin0.in_dim * lin0.out_dim) as usize;
    let before = (
        st.read_f32(lin0.w, wlen).unwrap(),
        st.read_f32(lin0.mom, wlen).unwrap(),
    );
    st.write_f32(tp.slots.g_ema, &[0.05]).unwrap();
    st.write_f32(tp.slots.g_acc, &[1.0]).unwrap();
    st = st.run().unwrap();
    assert_eq!(st.read_f32(tp.slots.g_scale, 1).unwrap()[0], 0.0);
    let after = (
        st.read_f32(lin0.w, wlen).unwrap(),
        st.read_f32(lin0.mom, wlen).unwrap(),
    );
    assert_eq!(after, before, "StripPolar spike skip mutated state");
}

#[test]
fn test_densenat() {
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let mut cfg = TrainCfg::for_seq(16, OptMode::Polar);
    cfg.pull = PullMode::Eki;
    let err = lower_train(&g, cfg, TileSchedule::default()).unwrap_err();
    assert!(
        err.contains("PullMode::Eki is unsupported for dense"),
        "{err}"
    );
}

#[test]
fn test_densegrp() {
    use super::super::update::{EmbedKind, EmbedOpt, NormKind, NormOpt};
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let mut cfg = TrainCfg::for_seq(16, OptMode::BlockPolar);
    cfg.embed_opt = EmbedOpt::ColScale;
    cfg.norm_opt = NormOpt::Gated;
    cfg.strip_width = 4;
    cfg.kron_rank = 4;
    let tp = lower_train(&g, cfg, TileSchedule::default()).expect("explicit polya+gated");
    assert_eq!(tp.groups.embed, EmbedKind::ColScale);
    assert_eq!(tp.groups.norm, NormKind::Gated);
    assert!(tp.slots.final_norm.mom.is_none());
    assert!(tp.slots.norms.iter().all(|n| n.mom.is_none()));
}

#[test]
fn test_densepull() {
    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 24).collect();

    for dt in [None, Some(DType::Bf16)] {
        let mut c_bp = TrainCfg::for_seq(16, OptMode::Polar);
        c_bp.pull = PullMode::Backprop;
        c_bp.gemm_dtype = dt;
        let tp_bp = lower_train(&g, c_bp, TileSchedule::default()).expect("dense backprop");
        assert!(tp_bp.slots.ro_kacz.is_none());
        assert!(tp_bp.slots.ridx.is_empty());
        assert!(tp_bp.slots.linears.iter().all(|l| l.kacz.is_none()));
        assert_eq!(tp_bp.credit.pull, PullMode::Backprop);
        assert_eq!(tp_bp.credit.qkv, "backprop");
        assert_eq!(tp_bp.credit.out, "backprop");
        assert_eq!(tp_bp.credit.shared, "backprop");
        assert_eq!(tp_bp.credit.readout, "backprop");
        assert_eq!(tp_bp.credit.router, "none");
        assert_eq!(tp_bp.credit.routed_moe, "none");
        assert_eq!(tp_bp.credit.mhc_site, "none");
        assert_eq!(tp_bp.credit.zero_wt_params, 0);
        assert!(tp_bp.credit.wt_gemms >= 5);

        let mut c_kz = c_bp;
        c_kz.pull = PullMode::Kacz;
        c_kz.kacz_rows = 8;
        c_kz.kacz_iters = 2;
        let tp_kz = lower_train(&g, c_kz, TileSchedule::default()).expect("dense kacz");
        assert!(tp_kz.slots.ro_kacz.is_some());
        assert!(!tp_kz.slots.ridx.is_empty());
        assert!(tp_kz.slots.linears.iter().all(|l| l.kacz.is_some()));
        assert_eq!(tp_kz.credit.pull, PullMode::Kacz);
        assert_eq!(tp_kz.credit.qkv, "kacz");
        assert_eq!(tp_kz.credit.out, "kacz");
        assert_eq!(tp_kz.credit.shared, "kacz");
        assert_eq!(tp_kz.credit.readout, "kacz");
        assert_eq!(tp_kz.credit.wt_gemms, 0);
        assert_eq!(tp_kz.credit.zero_wt_params, tp_kz.credit.matrix_params);
        assert!((tp_kz.credit.wt_ratio() - 1.0).abs() < 1e-12);
    }

    // Verify exact reverse-mode Backprop descends immediately on step 1
    // without Kaczmarz warmup and diverges from cold-start Kaczmarz weights.
    let mut c_bp = TrainCfg::for_seq(16, OptMode::Polar);
    c_bp.pull = PullMode::Backprop;
    c_bp.gemm_dtype = None;
    let tp_bp = lower_train(&g, c_bp, TileSchedule::default()).unwrap();
    let mut st_bp = State::new(Cpu, tp_bp.plan.clone(), &tp_bp.specs, Vec::new()).unwrap();
    tp_bp.init_state(&mut st_bp, 42, 0.05, 0.15).unwrap();
    tp_bp.write_batch(&mut st_bp, &tokens, &labels).unwrap();
    let (st_bp, l0) = tp_bp.eval_loss(st_bp, &tokens, &labels).unwrap();
    let st_bp = st_bp.run().unwrap();
    let (st_bp, l1) = tp_bp.eval_loss(st_bp, &tokens, &labels).unwrap();
    assert!(
        l1 < l0,
        "dense Backprop failed to descend on step 1: {l0} -> {l1}"
    );
    let qkv_bp = st_bp.read_f32(tp_bp.slots.linears[0].w, 16 * 32).unwrap();

    let mut c_kz = c_bp;
    c_kz.pull = PullMode::Kacz;
    c_kz.kacz_rows = 8;
    c_kz.kacz_iters = 2;
    let tp_kz = lower_train(&g, c_kz, TileSchedule::default()).unwrap();
    let mut st_kz = State::new(Cpu, tp_kz.plan.clone(), &tp_kz.specs, Vec::new()).unwrap();
    tp_kz.init_state(&mut st_kz, 42, 0.05, 0.15).unwrap();
    tp_kz.write_batch(&mut st_kz, &tokens, &labels).unwrap();
    let st_kz = st_kz.run().unwrap();
    let qkv_kz = st_kz.read_f32(tp_kz.slots.linears[0].w, 16 * 32).unwrap();
    assert_ne!(
        qkv_bp, qkv_kz,
        "Backprop and Kaczmarz must execute distinct pullbacks on dense trunk linears"
    );
}

#[test]
fn test_denseplan() {
    use super::super::tx::{CompileCfg, CreditTx, OptPlan};

    let g = GraphSpec::dense_transformer(16, 1, 4, 2, 32, 24);
    let tokens: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 24).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 5 + 3) % 24).collect();

    for (plan, expected) in [
        (
            OptPlan::muon_dense(),
            ["polar", "polar", "col_scale", "gated"],
        ),
        (
            OptPlan::polypolar_dense(),
            ["block_polar", "block_polar", "row_norm", "vec_norm"],
        ),
        (
            OptPlan::mndpolar_dense(),
            ["equil_polar", "equil_polar", "col_scale", "gated"],
        ),
    ] {
        let cfg = TrainCfg::from_plan(16, plan, CompileCfg::f32()).expect("dense from_plan");
        let tp = lower_train(&g, cfg, TileSchedule::default()).expect("lower_train");
        assert_eq!(tp.groups.tags(), expected);
        let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).unwrap();
        tp.init_state(&mut st, 42, 0.04, 0.04).unwrap();
        tp.write_batch(&mut st, &tokens, &labels).unwrap();
        let (st, l0) = tp.eval_loss(st, &tokens, &labels).unwrap();
        let st = st.run().unwrap();
        let (_, l1) = tp.eval_loss(st, &tokens, &labels).unwrap();
        assert!(l1.is_finite() && l1 < l0);
    }

    assert!(TrainCfg::from_plan(16, OptPlan::muon_mhc(), CompileCfg::f32()).is_err());
    assert!(
        TrainCfg::from_plan(
            16,
            OptPlan::muon_dense().with_credit(CreditTx::nat()),
            CompileCfg::f32(),
        )
        .is_err()
    );
}

#[test]
fn test_densefd() {
    // End-to-end centered finite-difference verification of the unified static
    // AD backward pass across Attn + SwiGLU MLP + residuals + RMSNorm + readout.
    let g = GraphSpec::dense_transformer(8, 1, 2, 1, 16, 12);
    let tokens: Vec<u32> = (0..8).map(|i| (i * 3 + 1) % 12).collect();
    let labels: Vec<u32> = (0..8).map(|i| (i * 5 + 2) % 12).collect();
    let mut cfg = TrainCfg::for_seq(8, OptMode::ColScale);
    cfg.pull = PullMode::Backprop;
    cfg.gemm_dtype = None;
    cfg.gh_sigma = 1.0e-5;
    cfg.decay = 0.0;
    cfg.norm_decay = 0.0;
    cfg.momentum = 0.0;
    cfg.norm_opt = super::super::update::NormOpt::Gated;

    let tp = lower_train(&g, cfg, TileSchedule::default()).expect("lower_train");
    let lr = 1.0e-3f32;
    let make_state = || {
        let mut st = State::new(Cpu, tp.plan.clone(), &tp.specs, Vec::new()).expect("state");
        tp.init_state(&mut st, 19, lr, lr).expect("init");
        tp.write_batch(&mut st, &tokens, &labels).expect("batch");
        st
    };

    let norm_slots = [
        tp.slots.final_norm.w,
        tp.slots.norms[0].w,
        tp.slots.norms[1].w,
    ];
    let st0 = make_state();
    let before: Vec<Vec<f32>> = norm_slots
        .iter()
        .map(|&s| st0.read_f32(s, 8).unwrap())
        .collect();

    // Compute analytical static-AD gradients via one gated_norm SGD step:
    // w_after = w_before - lr * grad -> grad = (w_before - w_after) / lr.
    let st_step = st0.run().expect("step");
    let after: Vec<Vec<f32>> = norm_slots
        .iter()
        .map(|&s| st_step.read_f32(s, 8).unwrap())
        .collect();

    let h = 1.0e-3f32;
    let mut st_fd = make_state();
    for (ni, &slot) in norm_slots.iter().enumerate() {
        let mut max_err = 0.0f64;
        for c in 0..8usize {
            let mut wp = before[ni].clone();
            wp[c] += h;
            st_fd.write_f32(slot, &wp).unwrap();
            let (ns, lp) = tp.eval_loss(st_fd, &tokens, &labels).unwrap();
            st_fd = ns;

            let mut wm = before[ni].clone();
            wm[c] -= h;
            st_fd.write_f32(slot, &wm).unwrap();
            let (ns, lm) = tp.eval_loss(st_fd, &tokens, &labels).unwrap();
            st_fd = ns;

            st_fd.write_f32(slot, &before[ni]).unwrap();

            let fd = (lp - lm) / (2.0 * f64::from(h));
            let ad = f64::from(before[ni][c] - after[ni][c]) / f64::from(lr);
            let err = (ad - fd).abs();
            max_err = max_err.max(err);
            assert!(
                err < 2.0e-3,
                "norm[{ni}][{c}] static-AD vs FD mismatch: ad={ad:.6} fd={fd:.6} err={err:.6}"
            );
        }
        assert!(max_err < 2.0e-3);
    }
}

#[test]
fn test_swbwd() {
    use ::cpu::cpu::eval_kernel;
    let g_vals = [-2.5f32, -0.7, 0.0, 0.8, 2.3];
    let u_vals = [1.2f32, -0.8, 0.5, 1.7, -1.1];
    let da_vals = [0.6f32, -1.3, 0.9, -0.4, 1.5];
    let mut gu = Vec::with_capacity(10);
    gu.extend_from_slice(&g_vals);
    gu.extend_from_slice(&u_vals);
    let mut bs = vec![gu.clone(), da_vals.to_vec(), vec![0.0; 10]];
    eval_kernel(
        &swiglu_bwd(),
        &[("t", 1), ("ff", 5), ("gu", 10)],
        &[],
        &mut bs,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    let h = 1.0e-6f64;
    for i in 0..5 {
        let g = f64::from(g_vals[i]);
        let u = f64::from(u_vals[i]);
        let da = f64::from(da_vals[i]);
        let silu = |x: f64| x / (1.0 + Real::exp(-x));
        let want_dg = da * u * (silu(g + h) - silu(g - h)) / (2.0 * h);
        let want_du = da * silu(g);
        assert!(
            (f64::from(bs[2][i]) - want_dg).abs() < 1e-5,
            "swiglu_bwd d_gate[{i}]: got={} want={want_dg}",
            bs[2][i]
        );
        assert!(
            (f64::from(bs[2][5 + i]) - want_du).abs() < 1e-5,
            "swiglu_bwd d_up[{i}]: got={} want={want_du}",
            bs[2][5 + i]
        );
    }
}

#[test]
fn test_proxback() {
    let shape = ProxShape {
        seq: 8,
        dim: 4,
        hidden: 6,
        layers: 2,
        vocab: 5,
    };
    let cfg = ProxCfg {
        kind: ProxKind::Relu,
        mode: OptMode::EquilDiag,
        pull: PullMode::Backprop,
        ..ProxCfg::default()
    };
    let pp = lower_prox(shape, cfg, TileSchedule::default()).unwrap();
    assert!(pp.slots.head.kacz.is_none());
    for lin in &pp.slots.hidden {
        assert!(lin.kacz.is_none());
    }
    let has_spd =
        pp.plan.steps.iter().any(
            |s| matches!(s.op, ::plan::plan::PlanOp::Kernel { name, .. } if name.contains("spd")),
        );
    assert!(
        !has_spd,
        "Backprop prox plan must not emit Kaczmarz spd kernels"
    );
}

#[test]
fn test_blocksfd() {
    use super::super::blocks;
    use ::cpu::cpu::eval_kernel;
    let h = 1.0e-5f64;

    // 1. route_fwd + route_bwd vs f64 central FD (including extreme magnitudes).
    let vals = vec![-2.5f32, 0.3, 1.8, -0.7, -95.0, 95.0, 0.0, 1.0];
    let dw = vec![0.4f32, -1.2, 0.9, 0.5, 0.7, -0.3, 1.1, -0.6];
    let mut bs_f = vec![vals.clone(), vec![0.0; 2], vec![0.0; 8]];
    eval_kernel(
        &blocks::route_fwd(),
        &[("t", 2), ("k", 4)],
        &[],
        &mut bs_f,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    let mut bs_b = vec![
        vals.clone(),
        dw.clone(),
        bs_f[1].clone(),
        vec![0.0; 2],
        vec![0.0; 8],
    ];
    eval_kernel(
        &blocks::route_bwd(),
        &[("t", 2), ("k", 4)],
        &[],
        &mut bs_b,
        &vec![Vec::new(); 5],
    )
    .unwrap();
    let obj = |xs: &[f64]| -> f64 {
        let mut tot = 0.0;
        for r in 0..2 {
            let s: Vec<f64> = (0..4)
                .map(|c| 0.5 * (1.0 + (0.5 * xs[r * 4 + c]).tanh()))
                .collect();
            let den = s.iter().sum::<f64>().max(1.0e-20);
            for c in 0..4 {
                tot += (s[c] / den) * f64::from(dw[r * 4 + c]);
            }
        }
        tot
    };
    let mut xs64: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
    for i in 0..8 {
        assert!(bs_f[2][i].is_finite());
        assert!(bs_b[4][i].is_finite(), "route_bwd[{i}] non-finite");
        let orig = xs64[i];
        xs64[i] = orig + h;
        let hi = obj(&xs64);
        xs64[i] = orig - h;
        let lo = obj(&xs64);
        xs64[i] = orig;
        let fd = (hi - lo) / (2.0 * h);
        assert!(
            (f64::from(bs_b[4][i]) - fd).abs() < 2.0e-5,
            "route_bwd[{i}]: got={} fd={fd}",
            bs_b[4][i]
        );
    }

    // 2. smean_spec + mpull_spec exactness on F32.
    let d = 5u32;
    let d4 = 4 * d;
    let st: Vec<f32> = (0..(2 * d4) as usize)
        .map(|i| (i as f32) * 0.13 - 1.2)
        .collect();
    let dm: Vec<f32> = (0..(2 * d) as usize)
        .map(|i| ((i * 7) % 13) as f32 * 0.17 - 0.8)
        .collect();
    let mut bs_sm = vec![st.clone(), vec![0.0; (2 * d) as usize]];
    eval_kernel(
        &blocks::smean_spec(DType::F32, "stream_mean"),
        &[("t", 2), ("d", d), ("d4", d4)],
        &[],
        &mut bs_sm,
        &vec![Vec::new(); 2],
    )
    .unwrap();
    let mut bs_mp = vec![dm.clone(), vec![0.0; (2 * d4) as usize]];
    eval_kernel(
        &blocks::mpull_spec(DType::F32, "mean_pull"),
        &[("t", 2), ("d", d), ("d4", d4)],
        &[],
        &mut bs_mp,
        &vec![Vec::new(); 2],
    )
    .unwrap();
    for r in 0..2usize {
        for c in 0..d as usize {
            let want = 0.25
                * (0..4)
                    .map(|k| st[r * d4 as usize + k * d as usize + c])
                    .sum::<f32>();
            assert!(
                (bs_sm[1][r * d as usize + c] - want).abs() < 1e-6,
                "smean[{r},{c}]: got={} want={want}",
                bs_sm[1][r * d as usize + c]
            );
            for k in 0..4 {
                let want_p = 0.25 * dm[r * d as usize + c];
                let got_p = bs_mp[1][r * d4 as usize + k * d as usize + c];
                assert!(
                    (got_p - want_p).abs() < 1e-6,
                    "mpull[{r},{k},{c}]: got={got_p} want={want_p}"
                );
            }
        }
    }

    // 3. site_pull (raw_pull) vs f64 central FD with zero c24 lookup tables.
    let raw: Vec<f32> = (0..48).map(|i| (i as f32) * 0.09 - 2.0).collect();
    let dhp = vec![0.3f32, -0.5, 0.8, -0.2, 0.6, -0.9, 0.1, 0.7];
    let drm: Vec<f32> = (0..32)
        .map(|i| ((i * 5) % 11) as f32 * 0.15 - 0.7)
        .collect();
    let dho = vec![-0.4f32, 0.9, -0.6, 0.2, 0.5, -0.8, 1.0, -0.3];
    let sig64 = |x: f64| 0.5 * (1.0 + (0.5 * x).tanh());
    let mut sum_in = vec![0.0f32; 2];
    for r in 0..2usize {
        let sp: Vec<f64> = (0..4).map(|c| sig64(f64::from(raw[r * 24 + c]))).collect();
        sum_in[r] = sp.iter().sum::<f64>() as f32;
    }
    let (dot_sp, raw_sp) = blocks::site_pull();
    for sp in [&dot_sp, &raw_sp] {
        sp.validate().unwrap();
        metal::emit_metal(sp).unwrap();
        let tb = tileir::emit_bytecode(sp, 100, tileir::TileIrVersion::V13_3).unwrap();
        tileir::decode_header(&tb).unwrap();
    }
    let mut bs_dot = vec![raw.clone(), dhp.clone(), sum_in.clone(), vec![0.0; 2]];
    eval_kernel(&dot_sp, &[("t", 2)], &[], &mut bs_dot, &vec![Vec::new(); 4]).unwrap();
    let mut bs_sp = vec![
        raw.clone(),
        dhp.clone(),
        drm.clone(),
        dho.clone(),
        sum_in,
        bs_dot[3].clone(),
        vec![0.0; 48],
    ];
    eval_kernel(&raw_sp, &[("t", 2)], &[], &mut bs_sp, &vec![Vec::new(); 7]).unwrap();
    let site_obj = |xs: &[f64]| -> f64 {
        let mut tot = 0.0;
        for r in 0..2usize {
            let sp: Vec<f64> = (0..4).map(|c| sig64(xs[r * 24 + c])).collect();
            let s: f64 = sp.iter().sum::<f64>().max(1.0e-20);
            for c in 0..4 {
                tot += (sp[c] / s) * f64::from(dhp[r * 4 + c]);
                tot += 2.0 * sig64(xs[r * 24 + 20 + c]) * f64::from(dho[r * 4 + c]);
            }
            for c in 0..16 {
                tot += xs[r * 24 + 4 + c] * f64::from(drm[r * 16 + c]);
            }
        }
        tot
    };
    let mut r64: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
    for i in 0..48 {
        let orig = r64[i];
        r64[i] = orig + h;
        let hi = site_obj(&r64);
        r64[i] = orig - h;
        let lo = site_obj(&r64);
        r64[i] = orig;
        let fd = (hi - lo) / (2.0 * h);
        assert!(
            (f64::from(bs_sp[6][i]) - fd).abs() < 2.0e-5,
            "site_pull[{i}]: got={} fd={fd}",
            bs_sp[6][i]
        );
    }

    // 4. Extreme-magnitude SwiGLU overflow/NaN check (g = -100, +100).
    let ext_gu = vec![-100.0f32, 100.0, 0.0, 1.5, 2.0, -3.0];
    let ext_da = vec![1.0f32, 1.0, 1.0];
    let mut bs_ex = vec![ext_gu, ext_da, vec![0.0; 6]];
    eval_kernel(
        &blocks::swbwd_spec(DType::F32, DType::F32, DType::F32, "swiglu_bwd"),
        &[("t", 1), ("ff", 3), ("gu", 6)],
        &[],
        &mut bs_ex,
        &vec![Vec::new(); 3],
    )
    .unwrap();
    for (i, &v) in bs_ex[2].iter().enumerate() {
        assert!(v.is_finite(), "extreme swiglu_bwd[{i}] = {v} not finite");
    }
    assert!(bs_ex[2][0].abs() < 1e-6); // g = -100 -> d_gate = 0
    assert!((bs_ex[2][1] - 2.0).abs() < 1e-5); // g = +100, u = 2 -> d_gate = 2
    assert!((bs_ex[2][2] - (-1.5)).abs() < 1e-5); // g = 0, u = -3, silu'(0) = 0.5 -> -1.5
}
