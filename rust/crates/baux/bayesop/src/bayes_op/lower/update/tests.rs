#![allow(unused_imports)]
use super::super::emit::{CastCache, SpecBag, kstep, low_gemm, make_view};
use super::super::opt_ops::{
    MND_EPS, OptMode, ada_bscale, ada_scale, axpby_bf, axpby_pol, block_sum, col_sqema, gated_mom,
    gated_polya, gated_step, mnd_apply, mnd_gcols, mnd_grows, mona_ssa, rel_mom, row_ssq, vec_sum,
};
use super::super::opt_sub::{
    RmtSlots, SpikeSlots, StripSlots, alloc_rmt, alloc_spike, alloc_strip, apply_half, emit_afrob,
    emit_frob, emit_halfcore, emit_mgs, emit_snorm, init_rmt, init_spike, init_strip, kron_pre,
    rel_faml, rmt_polar, strip_polar, warm_spike,
};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use baux_ir::ops;
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::target::{CTRL_LR, State, Target};
use baux_ir::uop::{DType, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout};
use baux_semantics::muon::{MEQ_FLOOR, MUON_NS, POLAR};
use baux_semantics::real::Real;

use super::*;
use crate::lower::mhc::{MhcCfg, lower_mhc};
use baux_ir::target::{CTRL_LEN, Cpu};
use baux_semantics::bayes_op::model::{HeadKind, ModelConfig, YarnConfig};

#[test]
fn test_condstate() {
    let base = OptSpec {
        mode: OptMode::Polar,
        polar_steps: 5,
        spike_rank: 8,
        strip_width: 16,
        momentum: 0.9,
        secant: 0.0,
        curv_beta: 0.9,
        mona_beta: None,
        decay: 0.0,
        ridge: 1.0e-3,
        ada_ns: true,
        metric_gs: false,
        gemm_dtype: None,
    };
    for mode in [
        OptMode::Polya,
        OptMode::Polar,
        OptMode::MndPolar,
        OptMode::MndDiag,
        OptMode::KronPolar,
        OptMode::KronDiag,
        OptMode::NewtonPolar,
        OptMode::RmtPolar,
        OptMode::RelFaml,
        OptMode::StripPolar,
    ] {
        let opt = base.with_mode(mode);
        let (_, slot) = alloc_mat(
            PlanBuilder::new("cs"),
            2,
            32,
            16,
            opt,
            MatFlags {
                residual: false,
                mnd: opt.default_mnd(),
                kacz: false,
                kacz_vel: false,
            },
        )
        .expect("alloc_mat");
        assert_eq!(slot.mode(), mode);
        assert_eq!(slot.mat_rows(), 16);
        assert!(slot.kacz.is_none());
        // Modes that never consume AdaNs must not allocate dead `ada_c`.
        let want_ada = matches!(
            mode,
            OptMode::Polar
                | OptMode::MndPolar
                | OptMode::KronPolar
                | OptMode::NewtonPolar
                | OptMode::RelFaml
        );
        assert_eq!(
            slot.cond.ada_c().is_some(),
            want_ada,
            "unexpected ada_c allocation for {mode:?}"
        );
    }
}

#[test]
fn test_optstep() {
    // Verify Bug 1 & Bug 3 fixes: KronPolar on mHC4 honors `polar_steps`
    // (no longer hardcoded to 5 inside deleted `spike_pull`), and batched
    // `MndDiag` computes independent per-matrix updates.
    let model = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 2,
        top_k: 1,
        context: 8,
        chunk_rows: 8,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
    };
    let tokens: Vec<u32> = (0..8).map(|i| (i * 3 + 1) % 32).collect();
    let labels: Vec<u32> = (0..8).map(|i| (i * 3 + 2) % 32).collect();
    let mut weights = Vec::new();
    for polar_steps in [1u32, 5u32] {
        let mut cfg = MhcCfg::default();
        cfg.mode = OptMode::KronPolar;
        cfg.polar_steps = polar_steps;
        let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc");
        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
        mp.init_mhc(&mut st, 17, 0.05, 0.05).expect("init_mhc");
        let (st, loss) = mp.step_mhc(st, &tokens, &labels, 1).expect("step");
        assert!(loss.is_finite());
        weights.push(st.read_f32(mp.slots.layers[0].qkv.w, 16 * 32).unwrap());
    }
    assert_ne!(
        weights[0], weights[1],
        "KronPolar on mHC4 must respect polar_steps=1 vs 5"
    );

    // Verify batched `MndDiag` (`matrices = 2`) matches independent single-matrix
    // scale when one expert has 0 gradient and the other is non-zero.
    let opt = OptSpec {
        mode: OptMode::MndDiag,
        polar_steps: 5,
        spike_rank: 4,
        strip_width: 8,
        momentum: 0.9,
        secant: 0.0,
        curv_beta: 0.9,
        mona_beta: None,
        decay: 0.0,
        ridge: 1.0e-3,
        ada_ns: false,
        metric_gs: false,
        gemm_dtype: None,
    };
    let (b, slot) = alloc_mat(
        PlanBuilder::new("bmnd"),
        2,
        8,
        4,
        opt,
        MatFlags {
            residual: false,
            mnd: true,
            kacz: false,
            kacz_vel: false,
        },
    )
    .unwrap();
    let (b, g) = b.persistent(
        BlockLayout::f32(),
        make_view(&[8, 4], "g").unwrap(),
        Sharding::Replicated,
    );
    let (b, ctrl) = b.persistent(
        BlockLayout::f32(),
        make_view(&[CTRL_LEN as u64], "c").unwrap(),
        Sharding::Replicated,
    );
    let (b, sc) = b.persistent(
        BlockLayout::f32(),
        make_view(&[1], "s").unwrap(),
        Sharding::Replicated,
    );
    let (b, bag) = emit_matstep(
        b,
        SpecBag::new(),
        &mut CastCache::new(),
        TileSchedule::default(),
        slot,
        opt,
        g,
        None,
        ctrl,
        sc,
    )
    .unwrap();
    let mut st = State::new(Cpu, b.compile().unwrap(), &bag.items, Vec::new()).unwrap();
    let mut cvec = vec![0.0f32; CTRL_LEN];
    cvec[CTRL_LR] = 0.1;
    st.write_f32(ctrl, &cvec).unwrap();
    st.write_f32(sc, &[1.0]).unwrap();
    init_cond(&mut st, slot).unwrap();
    let mut grad = vec![0.0f32; 32];
    for (i, v) in grad[16..].iter_mut().enumerate() {
        *v = ((i % 5) as f32 - 2.0) * 0.5;
    }
    st.write_f32(g, &grad).unwrap();
    let st = st.run().unwrap();
    let w = st.read_f32(slot.w, 32).unwrap();
    assert!(w[..16].iter().all(|&x| x == 0.0));
    assert!(w[16..].iter().any(|&x| x.abs() > 1.0e-3));
}
