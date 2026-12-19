#![allow(unused_imports)]
use crate::lower::dense::{attn_pack, attn_unpack, dqkv_join, prox_fwd, swiglu_fwd, swiglu_pull};
use crate::lower::emit::{CastCache, SpecBag, kstep, low_gemm, make_view, mat_flip};
use crate::lower::kacz::{KaczSpec, PullMode, emit_kacz, rotate_rows};
use crate::lower::mhc_site::{
    MhcTbl, SiteGrads, SiteSaved, SiteSlots, accum_opt, accum_site, alloc_mtbl, alloc_site,
    emit_mixbwd, emit_sitefwd, emit_siteupd, emit_updbwd, init_site, mean_pull, mhc_visits,
    res_depth, step_site, stream_init, stream_mean, stream_sum, write_mtbl,
};
use crate::lower::moe_ops::{
    blk_tote, dx_gather, moe_gather, route_dscr, route_dtop, route_dw, route_mw, route_norm,
    route_sig, route_wdot, slot_inv, slot_wt, tile_gather, tok_pos,
};
use crate::lower::moe_ops::{exp_tile, moe_bcast, moe_pack, moe_sum};
use crate::lower::opt_ops::{
    OptMode, TIED_RIDGE, gated_mom, norm_grad, norm_part, norm_parts, norm_sum, vec_sum,
};
use crate::lower::opt_sub::emit_tied;
use crate::lower::pisa::{
    PisaBatch, PisaCfg, PisaSlots, kv_split, local_window, pisa_native, q_split,
};
use crate::lower::pisa::{
    WinPisa, alloc_pisa, blk_kmean, blk_qmean, blk_tables, chunk_bs, col_gather, dkv_cur, dkv_past,
    grad_accum, phase_diff, pisa_rev, quest_route, win_pack, write_pisa,
};
use crate::lower::readout::{
    ADAM_BM, ADAM_BV, ADAM_EPS, RMS_EPS, SplitRng, alloc_shortlist, alloc_tokcsr, cut_rows,
    lse_maxp, lse_rowp, pad_rows, smax_del, sphere_rows, write_shortlist, write_tokcsr,
};
use crate::lower::readout::{
    MhcCfg, ReadoutPlan, ReadoutSlots, ShortSlots, ShortlistBatch, TokCsr, adam_tick, gated_adam,
    logit_offset, lower_readout, sample_shortlist, shortlist_dims, zero_mat,
};
use crate::lower::routed::{DenseSlots, MoeSlots, RouteBatch, RouteTbl, SharedSlots, build_route};
use crate::lower::routed::{
    KaczFlag, alloc_dense, alloc_moe, alloc_rtbl, alloc_shared, init_dense, init_moe, init_router,
    init_shared, write_rtbl,
};
use crate::lower::update::{KaczSlot, emit_matstep};
use ::belief::belief::{self, ProxKind};
use ::bo::bo::bo_topk;
use ::executor::target::{
    CTRL_ACC, CTRL_BETA, CTRL_DECAY, CTRL_ELR, CTRL_LEN, CTRL_LR, CTRL_PHASE, CTRL_RIDGE,
    CTRL_SCALE, State, Target,
};
use ::fuse::fuse::{fuse_split, fuse_splits};
use ::ops::ops;
use ::plan::plan::{CompiledPlan, PlanBuilder, Sharding, ValId};
use ::uop::uop::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf, sp,
};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::{ArenaLane, BlockLayout};
use semantics::bayes_op::model::{AttnKind, HeadKind, ModelArch, ModelConfig, YarnConfig};
use semantics::real::Real;

use super::*;
use crate::lower::opt_ops::REL_SEC;
use crate::lower::routed::init_slots;
use ::executor::target::Cpu;
use ::msl::metal;
use ::plan::plan::Ownership;
use ::tileir::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_aligned};

fn verify_emit(specs: &[(KernelSpec, TileSchedule)]) {
    for (base_spec, sched) in specs {
        let mut spec = base_spec.clone();
        spec.schedule = *sched;
        spec.validate().expect(spec.name);

        let msl = metal::emit_metal(&spec).unwrap();
        assert!(
            msl.contains(&format!("kernel void {}", spec.name)),
            "Metal MSL missing entry for {}",
            spec.name
        );

        let bc = emit_aligned(&spec, 90, TileIrVersion::V13_3, 16)
            .unwrap_or_else(|e| panic!("TileIR sm_90 V13_3 failed on {}: {e}", spec.name));
        assert_eq!(&bc[..8], &TILEIR_MAGIC);
        assert_eq!(bc.last().copied(), Some(0x00));
        let hdr = decode_header(&bc)
            .unwrap_or_else(|e| panic!("TileIR decode_header failed on {}: {e}", spec.name));
        assert_eq!((hdr.major, hdr.minor, hdr.tag), (13, 3, 0));
        assert!(hdr.sections >= 5);
    }
}

#[test]
fn gumbel_train() {
    let rows = 12u32;
    let dim = 16u32;
    let vocab = 256u32;
    let head = HeadKind::UniformNegs { vocab, negs: 8 };
    let rp = lower_readout(rows, dim, head, MhcCfg::default(), TileSchedule::default())
        .expect("lower_readout");

    // Verify strictly 0 `[T, V]` (`12 * 256`) allocations: active shortlist
    // is `S = 12 + 8 = 20 << 256`.
    let full_tv_bytes = u64::from(rows) * u64::from(vocab) * 4;
    for val in &rp.plan.values {
        let dims = &val.view.dims[..usize::from(val.view.rank)];
        assert_ne!(
            dims,
            &[u64::from(rows), u64::from(vocab)],
            "forbidden [T, V] tensor allocated: {val:?}"
        );
        assert_ne!(
            dims,
            &[u64::from(vocab), u64::from(rows)],
            "forbidden [V, T] tensor allocated: {val:?}"
        );
    }
    assert_eq!(rp.slots.short.shortlist, 20);
    assert!(u64::from(rows) * u64::from(rp.slots.short.shortlist) * 4 < full_tv_bytes / 10);
    assert!(matches!(rp.plan.values[0].ownership, Ownership::Persistent));

    verify_emit(&rp.specs);

    let mut st = State::new(Cpu, rp.plan.clone(), &rp.specs, Vec::new()).expect("state");
    rp.init_readout(&mut st, 17, 0.25).expect("init_readout");

    let mut x_in = vec![0.0f32; (rows * dim) as usize];
    let mut labels = vec![0u32; rows as usize];
    for r in 0..rows as usize {
        let cls = ((r * 13 + 5) % (vocab as usize)) as u32;
        labels[r] = cls;
        for c_i in 0..dim as usize {
            let phase = ((r + 1) * (c_i + 3)) as f64 * 0.37;
            x_in[r * (dim as usize) + c_i] = Real::sin(phase) as f32;
        }
    }

    let mut losses = Vec::with_capacity(6);
    for step in 0..6u64 {
        let (ns, loss) = rp
            .step_readout(st, &x_in, &labels, 100 + step)
            .expect("step_readout");
        st = ns;
        assert!(
            loss.is_finite(),
            "non-finite Gumbel readout loss at {step}: {loss}"
        );
        losses.push(loss);
    }
    assert!(
        losses[5] < losses[0] - 0.5,
        "expected UniformNegs (K=8) loss decrease over 6 steps: {losses:?}"
    );
    for w in losses.windows(2) {
        assert!(
            w[1] < w[0],
            "expected strictly decreasing UniformNegs loss across 6 steps: {losses:?}"
        );
    }
}

#[test]
fn expert_batched() {
    fn update(mode: OptMode, experts: u32, down: bool, grad: &[f32]) -> Vec<f32> {
        let cfg = MhcCfg {
            mode,
            ..MhcCfg::default()
        };
        let (b, moe) = alloc_moe(
            PlanBuilder::new("expert_muon"),
            8,
            5,
            2,
            experts,
            1,
            cfg.opt_spec(),
            KaczFlag::Off,
            false,
        )
        .unwrap();
        let slot = if down { moe.w_dn } else { moe.w_gu };
        assert!(slot.cond.prec().is_none());
        assert_eq!(slot.matrices, experts);
        let alloc = |b: PlanBuilder, size: usize| {
            b.persistent(
                BlockLayout::f32(),
                make_view(&[size as u64], "test").unwrap(),
                Sharding::Replicated,
            )
        };
        let (b, g) = alloc(b, grad.len());
        let (b, ctrl) = alloc(b, CTRL_LEN as usize);
        let (b, scale) = alloc(b, 1);
        let (b, specs) = emit_matstep(
            b,
            SpecBag::new(),
            &mut CastCache::new(),
            TileSchedule::default(),
            slot,
            cfg.opt_spec(),
            g,
            None,
            ctrl,
            scale,
        )
        .unwrap();
        verify_emit(&specs.items);
        let mut st = State::new(Cpu, b.compile().unwrap(), &specs.items, Vec::new()).unwrap();
        let mut control = vec![0.; CTRL_LEN as usize];
        control[CTRL_LR as usize] = 0.1;
        st.write_f32(ctrl, &control).unwrap();
        st.write_f32(scale, &[1.]).unwrap();
        assert_eq!(
            slot.cond.rmt().is_some(),
            matches!(
                mode,
                OptMode::SpikedPolar | OptMode::SecantSpiked | OptMode::BlockPolar
            )
        );
        assert_eq!(slot.cond.strip().is_some(), mode == OptMode::HadamardPolar);
        assert_eq!(slot.mode(), mode);
        init_slots(&mut st, slot).unwrap();
        st.write_f32(g, grad).unwrap();
        st = st.run().unwrap();
        st.run().unwrap().read_f32(slot.w, grad.len()).unwrap()
    }
    for mode in [
        OptMode::Polar,
        OptMode::SpikedPolar,
        OptMode::SecantSpiked,
        OptMode::HadamardPolar,
        OptMode::BlockPolar,
    ] {
        for (down, size) in [(false, 20), (true, 10)] {
            let grad: Vec<_> = (0..3 * size)
                .map(|i| {
                    let scale = [0.0, 0.01, 10.0][i / size];
                    scale * (((i * 13 + 5) % 17) as f32 - 8.)
                })
                .collect();
            let batched = update(mode, 3, down, &grad);
            for (g, actual) in grad.chunks(size).zip(batched.chunks(size)) {
                let expected = update(mode, 1, down, g);
                if g.iter().any(|x| *x != 0.) {
                    assert!(expected.iter().any(|x| x.abs() > 1e-4));
                }
                for (x, y) in actual.iter().zip(expected) {
                    assert!((x - y).abs() < 1e-5, "{x} vs {y}");
                }
            }
        }
    }
}

#[test]
fn expert_policy() {
    for (requested, effective) in [
        (OptMode::Polar, OptMode::Polar),
        (OptMode::SpikedPolar, OptMode::SpikedPolar),
        (OptMode::SecantSpiked, OptMode::SecantSpiked),
        (OptMode::HadamardPolar, OptMode::HadamardPolar),
        (OptMode::BlockPolar, OptMode::BlockPolar),
        (OptMode::EquilDiag, OptMode::EquilDiag),
        (OptMode::ColScale, OptMode::ColScale),
        (OptMode::EquilPolar, OptMode::EquilPolar),
        (OptMode::NystromLeft, OptMode::ColScale),
        (OptMode::NystromPolar, OptMode::ColScale),
    ] {
        let opt = MhcCfg {
            mode: requested,
            ..MhcCfg::default()
        }
        .opt_spec();
        let (_, moe) = alloc_moe(
            PlanBuilder::new("policy"),
            8,
            5,
            2,
            3,
            1,
            opt,
            KaczFlag::Off,
            false,
        )
        .unwrap();
        assert_eq!((moe.w_gu.mode(), moe.w_dn.mode()), (effective, effective));
    }
    let bad_opt = MhcCfg {
        mode: OptMode::NystromDiag,
        ..MhcCfg::default()
    }
    .opt_spec();
    assert!(
        alloc_moe(
            PlanBuilder::new("policy"),
            8,
            5,
            2,
            3,
            1,
            bad_opt,
            KaczFlag::Off,
            false,
        )
        .is_err()
    );
}

#[test]
fn mhc_train() {
    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 16,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::UniformNegs {
            vocab: 256,
            negs: 8,
        },
        arch: Default::default(),
    };
    let cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc");

    // Verify all required IR patterns are present in the compiled spec set
    // and compile cleanly through Metal 4 MSL and Hopper sm_90 TileIR
    // V13.3.
    assert!(
        mp.specs
            .iter()
            .any(|(s, _)| matches!(s.pattern, Pattern::BlockSparseAttn { .. }))
    );
    assert!(
        mp.specs
            .iter()
            .any(|(s, _)| matches!(s.pattern, Pattern::SparseAttnPull { .. }))
    );
    assert!(
        mp.specs
            .iter()
            .any(|(s, _)| matches!(s.pattern, Pattern::TopK { largest: true, .. }))
    );
    assert!(
        mp.specs
            .iter()
            .any(|(s, _)| matches!(s.pattern, Pattern::Scan { .. }))
    );
    assert!(
        mp.specs
            .iter()
            .any(|(s, _)| matches!(s.pattern, Pattern::CsrAccum { .. }))
    );
    assert!(mp.specs.iter().any(|(s, _)| s.name == "prox_step_c"));
    verify_emit(&mp.specs);

    let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
    mp.init_mhc(&mut st, 42, 0.08, 0.22).expect("init_mhc");

    let tokens: Vec<u32> = (0..16).map(|i| (i * 11 + 3) % 256).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 11 + 7) % 256).collect();

    let mut losses = Vec::with_capacity(6);
    for step in 0..6u64 {
        let (ns, loss) = mp
            .step_mhc(st, &tokens, &labels, 500 + step)
            .expect("step_mhc");
        assert!(
            loss.is_finite(),
            "non-finite mHC4 loss at step {step}: {loss}"
        );
        let (ns, eval_loss) = mp.eval_mhc(ns, &tokens, &labels, 500).expect("eval_mhc");
        st = ns;
        losses.push(eval_loss);
    }
    assert!(
        losses[5] < losses[0] - 0.5,
        "expected mHC4 loss drop over 6 steps: {losses:?}"
    );
    for w in losses.windows(2) {
        assert!(
            w[1] < w[0],
            "expected strictly decreasing mHC4 loss across 6 steps: {losses:?}"
        );
    }
}

#[test]
fn mhc_pullback() {
    let model = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 16,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::UniformNegs { vocab: 64, negs: 8 },
        arch: Default::default(),
    };
    let tokens: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 7 + 5) % 64).collect();
    let mut finals = Vec::new();
    for mode in [
        OptMode::NystromLeft,
        OptMode::NystromPolar,
        OptMode::SpikedPolar,
        OptMode::HadamardPolar,
    ] {
        let mut cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
        cfg.mode = mode;
        let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc");
        verify_emit(&mp.specs);
        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
        mp.init_mhc(&mut st, 42, 0.08, 0.22).expect("init_mhc");
        let mut l0 = 0.0;
        let mut l_end = 0.0;
        for step in 0..4u64 {
            let (ns, loss) = mp
                .step_mhc(st, &tokens, &labels, 700 + step)
                .expect("step_mhc");
            st = ns;
            assert!(
                loss.is_finite(),
                "non-finite {mode:?} loss at {step}: {loss}"
            );
            if step == 0 {
                l0 = loss;
            }
            l_end = loss;
        }
        assert!(
            l_end < l0 - 0.1,
            "{mode:?} failed to descend on mHC4: {l0:.4} -> {l_end:.4}"
        );
        finals.push(l_end);
    }
    assert!(
        (finals[0] - finals[1]).abs() > 1.0e-5,
        "KronPolar collapsed to NewtonPolar on mHC4: {finals:?}"
    );
}

#[test]
fn test_routegrad() {
    let model = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 12,
        chunk_rows: 12,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc");
    verify_emit(&mp.specs);
    let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
    mp.init_mhc(&mut st, 19, 0.05, 0.05).expect("init_mhc");
    let lyr = mp.slots.layers[0];
    let rt0 = st.read_f32(lyr.router.w, 16 * 4).expect("rt0");
    let sh0 = st.read_f32(lyr.shared.w_sdn.w, 8 * 16).expect("sh0");
    let ex0 = st.read_f32(lyr.moe.w_dn.w, 4 * 8 * 16).expect("ex0");
    let tokens: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 32).collect();
    let labels: Vec<u32> = (0..12).map(|i| (i * 5 + 3) % 32).collect();
    let (mut st, v0) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval0");
    assert!(
        v0.is_finite() && v0 > 2.5 && v0 < 5.5,
        "init exact loss={v0}"
    );
    let mut prev = v0;
    for step in 0..5u64 {
        let (ns, _) = mp.step_mhc(st, &tokens, &labels, 10 + step).expect("step");
        let (ns, vl) = mp.eval_mhc(ns, &tokens, &labels, 1).expect("eval");
        assert!(vl < prev, "expected descent at step {step}: {prev} -> {vl}");
        prev = vl;
        st = ns;
    }
    let rt1 = st.read_f32(lyr.router.w, 16 * 4).expect("rt1");
    let sh1 = st.read_f32(lyr.shared.w_sdn.w, 8 * 16).expect("sh1");
    let ex1 = st.read_f32(lyr.moe.w_dn.w, 4 * 8 * 16).expect("ex1");
    let diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    };
    assert!(diff(&rt0, &rt1) > 1e-3, "router did not learn");
    assert!(diff(&sh0, &sh1) > 1e-3, "shared expert did not learn");
    assert!(diff(&ex0, &ex1) > 1e-3, "routed experts did not learn");
}

#[test]
fn test_mhcgrad() {
    let model = ModelConfig {
        d_model: 16,
        layers: 5,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 12,
        chunk_rows: 12,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    cfg.pull = PullMode::Kacz;
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc");
    verify_emit(&mp.specs);
    let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
    mp.init_mhc(&mut st, 23, 0.04, 0.04).expect("init_mhc");
    let lyr = mp.slots.layers[1];
    let ap0 = st.read_f32(lyr.attn_site.pred.w, 64 * 24).expect("ap0");
    let ab0 = st.read_f32(lyr.attn_site.bias, 24).expect("ab0");
    let ac0 = st.read_f32(lyr.attn_site.ctrl, 4).expect("ac0");
    let an0 = st.read_f32(lyr.attn_site.norm, 16).expect("an0");
    let mp0 = st.read_f32(lyr.moe_site.pred.w, 64 * 24).expect("mp0");
    let mb0 = st.read_f32(lyr.moe_site.bias, 24).expect("mb0");
    let mc0 = st.read_f32(lyr.moe_site.ctrl, 4).expect("mc0");
    let tokens: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 32).collect();
    let labels: Vec<u32> = (0..12).map(|i| (i * 5 + 3) % 32).collect();
    let (mut st, v0) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval0");
    assert!(v0.is_finite() && v0 > 2.0 && v0 < 6.0, "init loss={v0}");
    let mut prev = v0;
    for step in 0..4u64 {
        let (ns, _) = mp.step_mhc(st, &tokens, &labels, 20 + step).expect("step");
        let (ns, vl) = mp.eval_mhc(ns, &tokens, &labels, 1).expect("eval");
        assert!(
            vl < prev,
            "expected 7-visit descent at {step}: {prev} -> {vl}"
        );
        prev = vl;
        st = ns;
    }
    let ap1 = st.read_f32(lyr.attn_site.pred.w, 64 * 24).expect("ap1");
    let ab1 = st.read_f32(lyr.attn_site.bias, 24).expect("ab1");
    let ac1 = st.read_f32(lyr.attn_site.ctrl, 4).expect("ac1");
    let an1 = st.read_f32(lyr.attn_site.norm, 16).expect("an1");
    let mp1 = st.read_f32(lyr.moe_site.pred.w, 64 * 24).expect("mp1");
    let mb1 = st.read_f32(lyr.moe_site.bias, 24).expect("mb1");
    let mc1 = st.read_f32(lyr.moe_site.ctrl, 4).expect("mc1");
    let diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    };
    assert!(diff(&ap0, &ap1) > 1e-4, "attn pred did not learn");
    assert!(diff(&ab0, &ab1) > 1e-4, "attn bias did not learn");
    assert!(diff(&ac0, &ac1) > 1e-5, "attn ctrl did not learn");
    assert!(diff(&an0, &an1) > 1e-4, "attn norm did not learn");
    assert!(diff(&mp0, &mp1) > 1e-4, "moe pred did not learn");
    assert!(diff(&mb0, &mb1) > 1e-4, "moe bias did not learn");
    assert!(diff(&mc0, &mc1) > 1e-5, "moe ctrl did not learn");
}

#[test]
fn test_relfaml() {
    assert_eq!(MhcCfg::default().secant, 0.0);
    assert_eq!(MhcCfg::default().with_secant().secant, REL_SEC);

    // Verify `AdaNs` tracks post-momentum `||upd0||_F` (not raw `||grad||_F`)
    // on step 1: from zero momentum (`mu = 0.9`), `upd0 = 1.9 * grad`.
    {
        let mut cfg = MhcCfg::default();
        cfg.mode = OptMode::Polar;
        cfg.ada_ns = true;
        cfg.momentum = 0.9;
        let (b, slot) = alloc_dense(
            PlanBuilder::new("ada_pre"),
            1,
            8,
            8,
            false,
            cfg.opt_spec(),
            KaczFlag::Off,
        )
        .unwrap();
        let (b, g) = b.persistent(
            BlockLayout::f32(),
            make_view(&[8, 8], "ag").unwrap(),
            Sharding::Replicated,
        );
        let (b, ctrl) = b.persistent(
            BlockLayout::f32(),
            make_view(&[CTRL_LEN as u64], "ac").unwrap(),
            Sharding::Replicated,
        );
        let (b, scale) = b.persistent(
            BlockLayout::f32(),
            make_view(&[1], "as").unwrap(),
            Sharding::Replicated,
        );
        let (b, specs) = emit_matstep(
            b,
            SpecBag::new(),
            &mut CastCache::new(),
            TileSchedule::default(),
            slot,
            cfg.opt_spec(),
            g,
            None,
            ctrl,
            scale,
        )
        .unwrap();
        let mut st = State::new(Cpu, b.compile().unwrap(), &specs.items, Vec::new()).unwrap();
        let mut cvec = vec![0.0f32; CTRL_LEN];
        cvec[CTRL_LR] = 0.05;
        st.write_f32(ctrl, &cvec).unwrap();
        st.write_f32(scale, &[1.0]).unwrap();
        init_slots(&mut st, slot).unwrap();
        let grad: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let g_norm = grad.iter().map(|&x| x * x).sum::<f32>().sqrt();
        st.write_f32(g, &grad).unwrap();
        st = st.run().unwrap();
        let c1 = st.read_f32(slot.cond.ada_c().unwrap(), 1).unwrap()[0];
        let want = (1.0 + cfg.momentum) * g_norm;
        assert!(
            (c1 - want).abs() < 1.0e-4,
            "AdaNs must track post-momentum ||upd0||_F={want}, got c1={c1} (raw ||grad||_F={g_norm})"
        );
    }

    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 12,
        chunk_rows: 12,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let tokens: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % 32).collect();
    let labels: Vec<u32> = (0..12).map(|i| (i * 5 + 3) % 32).collect();
    for pull in [PullMode::Backprop, PullMode::Kacz] {
        let mut end_weights = Vec::with_capacity(2);
        for (secant, check_skip) in [(0.0f32, true), (0.25f32, false)] {
            let mut cfg = MhcCfg::default();
            cfg.mode = OptMode::SecantSpiked;
            cfg.pull = pull;
            cfg.secant = secant;
            cfg.metric_gs = true;
            cfg.tied_cap = 3.0;
            cfg.kacz_vel = 0.25;
            let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc");
            assert_eq!(mp.route_steps, 0);
            verify_emit(&mp.specs);
            let lyr = mp.slots.layers[0];
            assert!(lyr.qkv.cond.mnd().is_some());
            assert!(lyr.out.cond.mnd().is_some());
            assert!(lyr.router.cond.mnd().is_some());
            assert!(lyr.shared.w_sgu.cond.mnd().is_some());
            assert!(lyr.attn_site.pred.cond.mnd().is_some());

            let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
            mp.init_mhc(&mut st, 29, 0.04, 0.04).expect("init_mhc");
            let (mut st, v0) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval0");
            assert!(v0.is_finite() && v0 > 2.0, "init loss={v0}");
            for step in 0..4u64 {
                let (ns, loss) = mp.step_mhc(st, &tokens, &labels, 10 + step).expect("step");
                assert!(loss.is_finite(), "non-finite loss at {step}: {loss}");
                st = ns;
            }
            let (mut st, v1) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval1");
            assert!(
                v1 < v0 - 0.1,
                "expected RelFaml ({pull:?}, secant={secant}) descent: {v0} -> {v1}"
            );

            let qkv_mnd = lyr.qkv.cond.mnd().unwrap();
            let qkv_ac = lyr.qkv.cond.ada_c().unwrap();
            let qkv_w0 = st.read_f32(lyr.qkv.w, 16 * 32).expect("qkv_w0");
            let rv0 = st.read_f32(qkv_mnd.row_v, 16).expect("rv0");
            let cv0 = st.read_f32(qkv_mnd.col_v, 32).expect("cv0");
            let ac0 = st.read_f32(qkv_ac, 1).expect("ac0");
            assert!(rv0.iter().all(|&x| x.is_finite() && x > 0.0), "rv0={rv0:?}");
            assert!(cv0.iter().all(|&x| x.is_finite() && x > 0.0), "cv0={cv0:?}");
            assert!(ac0[0].is_finite() && ac0[0] > 0.0, "ac0={ac0:?}");
            end_weights.push(qkv_w0.clone());

            if check_skip {
                // Bit-exact spike-skip guard (`gscale == 0`) on all RelFaml + MND state.
                let qkv_pg = lyr.qkv.cond.prev_cross().unwrap();
                let pg0 = st.read_f32(qkv_pg, 16 * 32).expect("pg0");
                let rmt = lyr.qkv.cond.rmt().unwrap();
                let rq0 = st
                    .read_f32(rmt.q_mat, (rmt.dim * rmt.rank) as usize)
                    .expect("rq0");
                let moe_ac = lyr.moe.w_gu.cond.ada_c().unwrap();
                let moe_ac0 = st.read_f32(moe_ac, 4).expect("mac0");
                let bad_labels: Vec<u32> = labels.iter().map(|&y| (y + 7) % 32).collect();
                st.write_f32(mp.slots.g_ema, &[0.5]).expect("ema");
                let (st, _) = mp.step_mhc(st, &tokens, &bad_labels, 99).expect("skip");
                assert_eq!(st.read_f32(mp.slots.g_scale, 1).unwrap()[0], 0.0);
                assert_eq!(st.read_f32(lyr.qkv.w, 16 * 32).unwrap(), qkv_w0);
                assert_eq!(st.read_f32(qkv_pg, 16 * 32).unwrap(), pg0);
                assert_eq!(st.read_f32(qkv_mnd.row_v, 16).unwrap(), rv0);
                assert_eq!(st.read_f32(qkv_mnd.col_v, 32).unwrap(), cv0);
                assert_eq!(st.read_f32(qkv_ac, 1).unwrap(), ac0);
                assert_eq!(
                    st.read_f32(rmt.q_mat, (rmt.dim * rmt.rank) as usize)
                        .unwrap(),
                    rq0
                );
                assert_eq!(st.read_f32(moe_ac, 4).unwrap(), moe_ac0);
            }
        }
        assert_ne!(
            end_weights[0], end_weights[1],
            "RelFaml ({pull:?}) secant=0.0 vs 0.25 collapsed to identical weights"
        );
    }
}

#[test]
fn test_mhcflags() {
    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 12,
        chunk_rows: 12,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let tokens: Vec<u32> = (0..12).map(|i| (i * 3 + 1) % 32).collect();
    let labels: Vec<u32> = (0..12).map(|i| (i * 3 + 2) % 32).collect();
    let run = |cfg: MhcCfg| -> (f64, Vec<f32>, Vec<f32>) {
        let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower");
        verify_emit(&mp.specs);
        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
        mp.init_mhc(&mut st, 31, 0.04, 0.04).expect("init");
        for step in 0..3u64 {
            let (ns, loss) = mp.step_mhc(st, &tokens, &labels, 5 + step).expect("step");
            assert!(loss.is_finite());
            st = ns;
        }
        let (st, vl) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval");
        let w_out = st.read_f32(mp.slots.layers[0].out.w, 16 * 16).expect("w");
        let emb = st.read_f32(mp.slots.embed, 32 * 16).expect("emb");
        (vl, w_out, emb)
    };
    let mut base = MhcCfg::default();
    base.mode = OptMode::Polar;
    base.pull = PullMode::Kacz;
    let (v_base, w_base, e_base) = run(base);

    let mut c_ada = base;
    c_ada.ada_ns = true;
    let (v_ada, w_ada, _) = run(c_ada);
    assert!(v_ada.is_finite() && w_ada != w_base);

    let mut c_mgs = base;
    c_mgs.metric_gs = true;
    let (v_mgs, w_mgs, _) = run(c_mgs);
    assert!(v_mgs.is_finite() && w_mgs != w_base);

    let mut c_kv = base;
    c_kv.kacz_vel = 0.25;
    let (v_kv, w_kv, _) = run(c_kv);
    assert!(v_kv.is_finite() && w_kv != w_base);

    let mut c_tc = base;
    c_tc.tied_cap = 3.0;
    let (v_tc, _, e_tc) = run(c_tc);
    assert!(v_tc.is_finite() && e_tc != e_base && v_base.is_finite());
}

#[test]
fn test_padvocab() {
    let model = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 2,
        top_k: 2,
        context: 8,
        chunk_rows: 8,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 70 },
        arch: Default::default(),
    };
    let tokens: Vec<u32> = vec![0, 1, 69, 3, 68, 5, 67, 69];
    let labels: Vec<u32> = vec![69, 2, 0, 68, 4, 67, 6, 1];
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    cfg.gemm_dtype = Some(DType::Bf16);
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower");
    verify_emit(&mp.specs);
    assert!(mp.specs.iter().any(|s| s.0.name == "pad_rows"));
    assert!(mp.specs.iter().any(|s| s.0.name == "lse_maxp"));
    assert!(mp.specs.iter().any(|s| s.0.name == "lse_rowp"));
    assert!(mp.specs.iter().any(|s| s.0.name == "cut_rows"));
    let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
    mp.init_mhc(&mut st, 19, 0.04, 0.04).expect("init");
    let (st, l0) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval0");
    assert!(l0.is_finite() && l0 > 3.0 && l0 < 6.0, "l0={l0}");
    let (st, l1) = mp.step_mhc(st, &tokens, &labels, 2).expect("step1");
    let (st, l2) = mp.eval_mhc(st, &tokens, &labels, 3).expect("eval2");
    assert!(
        l1.is_finite() && l2.is_finite() && l2 < l0,
        "l0={l0} l2={l2}"
    );
    let emb = st.read_f32(mp.slots.embed, 70 * 16).expect("emb");
    assert!(emb.iter().all(|v| v.is_finite()));
}

#[test]
fn test_revpisa() {
    let p = local_window(512, 64, 4);
    assert_eq!(p.q_blocks, 8);
    assert_eq!(p.rev_off.len(), 9);
    assert_eq!(p.rev_q.len(), 32);
    let mut forward: Vec<(u32, u32)> = Vec::new();
    for qb in 0..p.q_blocks {
        let c = p.cnt[qb as usize];
        let base = (qb * p.sel_k) as usize;
        for i in 0..c as usize {
            forward.push((p.sel[base + i], qb));
        }
    }
    forward.sort_unstable();
    let mut reverse: Vec<(u32, u32)> = Vec::new();
    for kv in 0..p.q_blocks {
        let lo = p.rev_off[kv as usize] as usize;
        let hi = p.rev_off[kv as usize + 1] as usize;
        for &qb in &p.rev_q[lo..hi] {
            reverse.push((kv, qb));
        }
    }
    assert_eq!(forward, reverse);
    let sched = TileSchedule {
        bm: 64,
        bn: 64,
        bk: 32,
        ..TileSchedule::default()
    };
    let mut spec = ops::sparse_sbwd(true, sched);
    for idx in [0usize, 1, 2, 3, 6, 7, 8] {
        spec.bufs[idx].dtype = DType::Bf16;
    }
    spec.validate().expect("validate");
    let bc = emit_aligned(&spec, 90, TileIrVersion::V13_3, 16).expect("tileir");
    assert_eq!(&bc[..8], &TILEIR_MAGIC);
    assert!(decode_header(&bc).is_ok());
}

#[test]
fn test_normpart() {
    use ::cpu::cpu::eval_kernel;
    let (t, d, parts) = (256usize, 16usize, 4usize);
    let chunk = t / parts;
    let x: Vec<f32> = (0..t * d).map(|i| ((i % 29) as f32 - 14.0) * 0.1).collect();
    let dx: Vec<f32> = (0..t * d).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let ss: Vec<f32> = (0..t)
        .map(|r| x[r * d..(r + 1) * d].iter().map(|v| v * v).sum())
        .collect();
    let inv_d = 1.0 / (d as f32);

    let ng = norm_grad();
    let mut b_ng = vec![x.clone(), dx.clone(), ss.clone(), vec![0.0; d]];
    eval_kernel(
        &ng,
        &[("d", d as u32), ("t", t as u32)],
        &[inv_d, RMS_EPS],
        &mut b_ng,
        &vec![Vec::new(); 4],
    )
    .expect("norm_grad");

    let np = norm_part();
    let ns = norm_sum();
    verify_emit(&[(np.clone(), np.schedule), (ns.clone(), ns.schedule)]);
    let mut b_np = vec![x, dx, ss, vec![0.0; parts * d]];
    eval_kernel(
        &np,
        &[
            ("parts", parts as u32),
            ("chunk", chunk as u32),
            ("d", d as u32),
        ],
        &[inv_d, RMS_EPS],
        &mut b_np,
        &vec![Vec::new(); 4],
    )
    .expect("norm_part");
    let mut b_ns = vec![b_np[3].clone(), vec![0.0; d]];
    eval_kernel(
        &ns,
        &[("parts", parts as u32), ("d", d as u32)],
        &[],
        &mut b_ns,
        &vec![Vec::new(); 2],
    )
    .expect("norm_sum");
    for (a, b) in b_ng[3].iter().zip(&b_ns[1]) {
        assert!((a - b).abs() < 1e-4, "a={a} b={b}");
    }
}

#[test]
fn test_gridflat() {
    use ::tileir::tileir::tile_grid;
    let ms = moe_sum();
    let tg = tile_gather();
    let cs = ops::lbl_accum();
    verify_emit(&[
        (ms.clone(), ms.schedule),
        (tg.clone(), tg.schedule),
        (cs.clone(), cs.schedule),
    ]);
    let (gx, gy, gz) = tile_grid(&ms, &[("outer", 65_536), ("reduce", 3), ("inner", 512)]).unwrap();
    assert_eq!((gx, gy, gz), (131_072, 1, 1));
    let (mgx, mgy, mgz) = tile_grid(
        &tg,
        &[("ec", 1_048_576), ("rows", 1_048_576), ("cols", 512)],
    )
    .unwrap();
    assert_eq!((mgy, mgz), (1, 1));
    assert!(mgx > 65_535);
    let (cgx, cgy, cgz) = tile_grid(
        &cs,
        &[
            ("width", 512),
            ("vocab", 50_304),
            ("slots", 65_536),
            ("tokens", 65_536),
            ("pairs", 65_536),
        ],
    )
    .unwrap();
    assert_eq!((cgx, cgy, cgz), (262_144, 1, 1));
}

#[test]
fn test_slotinv() {
    use ::cpu::cpu::eval_kernel;
    let (t, e, cap) = (500usize, 8usize, 120usize);
    let bc = 22usize;
    let bb = t.div_ceil(bc);
    let ecb = e * bc * bb;
    let mut mask = vec![0.0f32; ecb];
    let mut lpos = vec![0.0f32; ecb];
    let mut boff = vec![0.0f32; bb * e];
    let mut expected: Vec<Vec<usize>> = vec![Vec::new(); e];
    for tok in 0..t {
        let b = tok / bc;
        let c = tok % bc;
        let ex0 = (tok * 5 + 1) % e;
        let ex1 = (ex0 + 3) % e;
        for ex in [ex0, ex1] {
            mask[(ex * bc + c) * bb + b] = 1.0;
            expected[ex].push(tok);
        }
    }
    for ex in 0..e {
        let mut running = 0.0f32;
        for b in 0..bb {
            let mut acc = 0.0f32;
            for c in 0..bc {
                acc += mask[(ex * bc + c) * bb + b];
                lpos[(ex * bc + c) * bb + b] = acc;
            }
            running += acc;
            boff[b * e + ex] = running;
        }
    }
    let inv = slot_inv();
    let sw = slot_wt();
    verify_emit(&[(inv.clone(), inv.schedule), (sw.clone(), sw.schedule)]);
    let mut bufs = vec![boff, lpos, vec![0.0; e * cap]];
    eval_kernel(
        &inv,
        &[
            ("e", e as u32),
            ("cap", cap as u32),
            ("blk_b", bb as u32),
            ("blk_c", bc as u32),
            ("ecb", ecb as u32),
        ],
        &[],
        &mut bufs,
        &vec![Vec::new(); 3],
    )
    .expect("slot_inv");
    for (ex, toks) in expected.iter().enumerate() {
        for s in 0..cap {
            let got = bufs[2][ex * cap + s];
            let want = if s < toks.len() {
                (toks[s] + 1) as f32
            } else {
                0.0
            };
            assert_eq!(got, want, "ex={ex} s={s}");
        }
    }
}

#[test]
fn test_chunkro() {
    let model = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 2,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 70 },
        arch: Default::default(),
    };
    let tokens: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 70).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 11 + 5) % 70).collect();
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    let sched = TileSchedule::default();
    let mp_full = lower_mhcl(&model, cfg, sched, i32::MAX as u64).expect("full");
    let mp_ch = lower_mhcl(&model, cfg, sched, 1024).expect("chunked");
    verify_emit(&mp_ch.specs);
    assert!(mp_ch.specs.iter().any(|s| s.0.name == "slice_mat"));
    assert!(mp_ch.specs.iter().any(|s| s.0.name == "cat_mat"));

    let mut st_f = State::new(Cpu, mp_full.plan.clone(), &mp_full.specs, Vec::new()).unwrap();
    let mut st_c = State::new(Cpu, mp_ch.plan.clone(), &mp_ch.specs, Vec::new()).unwrap();
    mp_full.init_mhc(&mut st_f, 41, 0.04, 0.04).unwrap();
    mp_ch.init_mhc(&mut st_c, 41, 0.04, 0.04).unwrap();
    let (st_f, ef) = mp_full.eval_mhc(st_f, &tokens, &labels, 1).unwrap();
    let (st_c, ec) = mp_ch.eval_mhc(st_c, &tokens, &labels, 1).unwrap();
    assert!((ef - ec).abs() < 1e-5, "eval ef={ef} ec={ec}");
    let (st_f, lf) = mp_full.step_mhc(st_f, &tokens, &labels, 2).unwrap();
    let (st_c, lc) = mp_ch.step_mhc(st_c, &tokens, &labels, 2).unwrap();
    assert!((lf - lc).abs() < 1e-5, "step lf={lf} lc={lc}");
    let emb_f = st_f.read_f32(mp_full.slots.embed, 70 * 16).unwrap();
    let emb_c = st_c.read_f32(mp_ch.slots.embed, 70 * 16).unwrap();
    let max_d = emb_f
        .iter()
        .zip(&emb_c)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_d < 1e-4, "embed max_d={max_d}");
}

#[test]
fn test_cacheprefix() {
    use ::synth::synth::Recipe;
    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 64,
        chunk_rows: 16,
        yarn: YarnConfig::for_context(16, 64, 10_000.0),
        head: HeadKind::UniformNegs { vocab: 64, negs: 8 },
        arch: Default::default(),
    };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    cfg.gemm_dtype = Some(DType::Bf16);
    let tokens: Vec<u32> = (0..64).map(|i| (i * 7 + 3) % 64).collect();
    let labels: Vec<u32> = (0..64).map(|i| (i * 7 + 5) % 64).collect();
    for recipe in [Recipe::Separate, Recipe::Fuse, Recipe::Sink] {
        let mp = mhc_source(&model, cfg, TileSchedule::default(), i32::MAX as u64)
            .unwrap()
            .compile(recipe)
            .unwrap();
        assert!(mp.route_steps < mp.cache_steps && mp.cache_steps < mp.eval_steps);
        let mut full = mp.clone();
        full.cache_steps = full.eval_steps;
        let init = || {
            let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
            mp.init_mhc(&mut st, 31, 0.04, 0.04).unwrap();
            st
        };
        let (mut a, mut b) = (init(), init());
        for seed in [10, 11] {
            let (next_a, la) = mp.step_mhc(a, &tokens, &labels, seed).unwrap();
            let (next_b, lb) = full.step_mhc(b, &tokens, &labels, seed).unwrap();
            assert!(la.is_finite());
            assert_eq!(la.to_bits(), lb.to_bits());
            for value in &mp.plan.values {
                if value.ownership == Ownership::Persistent {
                    let mut x = vec![0u8; value.bytes as usize];
                    let mut y = vec![0u8; x.len()];
                    next_a.read_val(value.id, &mut x).unwrap();
                    next_b.read_val(value.id, &mut y).unwrap();
                    assert!(x == y, "{recipe:?} {:?} changed", value.id);
                }
            }
            (a, b) = (next_a, next_b);
        }
    }
}

#[test]
fn test_mhcstream() {
    let model = ModelConfig {
        d_model: 16,
        layers: 5,
        kv_anchors: 3,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 64,
        chunk_rows: 16,
        yarn: YarnConfig::for_context(16, 64, 10_000.0),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: ModelArch {
            attn: AttnKind::Quest {
                block_size: 64,
                sel_k: 8,
            },
            ..ModelArch::research()
        },
    };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    cfg.ada_ns = true;
    cfg.metric_gs = true;
    cfg.gemm_dtype = Some(DType::Bf16);
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower_mhc stream");
    assert!(mp.slots.stream.is_some());
    assert!(mp.route_steps > 0 && mp.route_steps < mp.eval_steps);
    assert!(mp.eval_steps < mp.bwd_steps);
    assert!(mp.bwd_steps < mp.plan.steps.len());
    assert!(mp.specs.iter().any(|(s, _)| s.name == "blk_qmean_bf"));
    assert!(mp.specs.iter().any(|(s, _)| s.name == "blk_kmean_bf"));
    verify_emit(&mp.specs);

    let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
    mp.init_mhc(&mut st, 31, 0.04, 0.04).expect("init_mhc");
    let tokens: Vec<u32> = (0..64).map(|i| (i * 7 + 3) % 32).collect();
    let labels: Vec<u32> = (0..64).map(|i| (i * 7 + 5) % 32).collect();

    let (mut st, v0) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval0");
    assert!(v0.is_finite() && v0 > 2.0 && v0 < 6.0, "init loss={v0}");
    let mut prev = v0;
    for step in 0..4u64 {
        let (ns, tr) = mp.step_mhc(st, &tokens, &labels, 10 + step).expect("step");
        assert!(tr.is_finite(), "non-finite train loss at {step}: {tr}");
        let (ns, vl) = mp.eval_mhc(ns, &tokens, &labels, 1).expect("eval");
        assert!(
            vl < prev,
            "expected 4-chunk 7-visit content-PISA descent at {step}: {prev} -> {vl}"
        );
        prev = vl;
        st = ns;
    }
    // Every visit's reverse cross-chunk dK/dV cache must be zeroed after c==0,
    // and visit-0 block summaries (`q_blk`, `k_blk`) must be finite and active.
    let sm = mp.slots.stream.as_ref().unwrap();
    let blk_len = (mp.slots.pisa.q_blocks * model.head_dim) as usize;
    let q_blk = st.read_f32(sm.q_blk, blk_len).unwrap();
    let k_blk = st.read_f32(sm.k_blk, blk_len).unwrap();
    assert!(q_blk.iter().all(|&x| x.is_finite()) && q_blk.iter().any(|&x| x.abs() > 1e-6));
    assert!(k_blk.iter().all(|&x| x.is_finite()) && k_blk.iter().any(|&x| x.abs() > 1e-6));
    assert_eq!(sm.visits.len(), 7);
    for vkv in &sm.visits {
        let dk = st.read_f32(vkv.dk_cache, 8 * 64).unwrap();
        let dv = st.read_f32(vkv.dv_cache, 8 * 64).unwrap();
        assert!(
            dk.iter().all(|&x| x == 0.0) && dv.iter().all(|&x| x == 0.0),
            "non-zero residual cross-chunk dK/dV cache"
        );
    }

    // Verify eval_mhc mutates zero weights or guard state.
    let emb_b = st.read_f32(mp.slots.embed, 32 * 16).unwrap();
    let ema_b = st.read_f32(mp.slots.g_ema, 1).unwrap();
    let (st, vl2) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval2");
    assert!((vl2 - prev).abs() < 1e-6);
    assert_eq!(st.read_f32(mp.slots.embed, 32 * 16).unwrap(), emb_b);
    assert_eq!(st.read_f32(mp.slots.g_ema, 1).unwrap(), ema_b);

    // Full 1M-context Hopper plan: O(chunk_rows) scratch invariance & < 35 GB VRAM.
    let sched = TileSchedule {
        bm: 128,
        bn: 128,
        bk: 64,
        swizzle_log: 2,
        load_latency: 4,
        ..TileSchedule::default()
    };
    let mut big = ModelConfig {
        d_model: 512,
        layers: 5,
        kv_anchors: 3,
        q_heads: 8,
        kv_heads: 1,
        head_dim: 64,
        ffn_width: 256,
        experts: 64,
        top_k: 3,
        context: 65_536,
        chunk_rows: 32_768,
        yarn: YarnConfig::for_context(4096, 65_536, 10_000.0),
        head: HeadKind::ExactSoftmax { vocab: 50_304 },
        arch: ModelArch {
            attn: AttnKind::Quest {
                block_size: 64,
                sel_k: 8,
            },
            ..Default::default()
        },
    };
    let p_64k = lower_mhc(&big, cfg, sched).expect("64k stream");
    big.context = 1_048_576;
    big.yarn = YarnConfig::for_context(4096, 1_048_576, 10_000.0);
    let p_1m = lower_mhc(&big, cfg, sched).expect("1m stream");
    assert!(p_1m.route_steps > 0 && p_1m.route_steps < p_1m.eval_steps);
    assert_eq!(p_64k.plan.scratch_bytes(), p_1m.plan.scratch_bytes());
    let total_gb = (p_1m.plan.persistent_bytes + p_1m.plan.scratch_bytes()) as f64
        / (1024.0 * 1024.0 * 1024.0);
    assert!(
        total_gb < 35.0,
        "1M-context mHC4 VRAM {total_gb:.2} GB exceeded 35 GB budget"
    );
}

#[test]
fn test_pisa() {
    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 32,
        chunk_rows: 32,
        yarn: YarnConfig::for_context(32, 32, 10_000.0),
        head: HeadKind::UniformNegs { vocab: 64, negs: 8 },
        arch: ModelArch {
            attn: AttnKind::Pisa {
                block_size: 8,
                sel_k: 4,
            },
            ..Default::default()
        },
    };
    let tokens: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % 64).collect();
    let labels: Vec<u32> = (0..32).map(|i| (i * 7 + 5) % 64).collect();
    for (pull, dtype) in [
        (PullMode::Backprop, None),
        (PullMode::Backprop, Some(DType::Bf16)),
        (PullMode::Kacz, None),
        (PullMode::Eki, None),
    ] {
        let mut cfg = MhcCfg::default();
        cfg.mode = OptMode::Polar;
        cfg.pull = pull;
        cfg.gemm_dtype = dtype;
        let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("PISA lowering");
        assert!(mp.route_steps > 0, "route_steps=0 for {pull:?} {dtype:?}");
        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("PISA state");
        mp.init_mhc(&mut st, 31, 0.04, 0.04).expect("PISA init");
        let (st, value) = mp.eval_mhc(st, &tokens, &labels, 1).expect("PISA eval");
        assert!(value.is_finite());
        if pull == PullMode::Backprop && dtype.is_none() {
            let ps = mp.slots.pisa;
            let query = st.read_f32(ps.q_route.unwrap(), 4 * 32 * 4).unwrap();
            let keys_hm = st.read_f32(ps.k_route.unwrap(), 2 * 32 * 4).unwrap();
            // The host oracle takes token-major keys; the routed buffer is
            // head-major (what the IR kernels consume), so transpose the
            // logical tensor before calling it.
            let mut keys = vec![0.0f32; keys_hm.len()];
            for kh in 0..2usize {
                for pos in 0..32usize {
                    let src = (kh * 32 + pos) * 4;
                    let dst = (pos * 2 + kh) * 4;
                    keys[dst..dst + 4].copy_from_slice(&keys_hm[src..src + 4]);
                }
            }
            let expected = pisa_native(
                PisaCfg {
                    block_size: 8,
                    sel_k: 4,
                    q_heads: 4,
                    kv_heads: 2,
                    head_dim: 4,
                },
                &query,
                &keys,
            )
            .expect("PISA oracle");
            // IR sel is rank-ordered with zero padding beyond cnt; compare
            // the selected block sets and counts against the oracle.
            let got_sel = st.read_u32(ps.sel, expected.sel.len()).unwrap();
            assert_eq!(
                st.read_u32(ps.cnt, expected.cnt.len()).unwrap(),
                expected.cnt
            );
            for (row, &c) in expected.cnt.iter().enumerate() {
                let lo = row * expected.sel_k as usize;
                let hi = lo + expected.sel_k as usize;
                let mut got: Vec<u32> = got_sel[lo..lo + c as usize].to_vec();
                let mut want: Vec<u32> = expected.sel[lo..hi]
                    .iter()
                    .copied()
                    .filter(|&v| v != u32::MAX)
                    .collect();
                got.sort_unstable();
                want.sort_unstable();
                assert_eq!(got, want, "sel set row {row}");
            }
        }
        let (_st, value) = mp.step_mhc(st, &tokens, &labels, 2).expect("PISA step");
        assert!(value.is_finite());
    }

    let mut streaming = model.clone();
    streaming.context = 128;
    streaming.chunk_rows = 32;
    streaming.yarn = YarnConfig::for_context(32, 128, 10_000.0);
    let mp =
        lower_mhc(&streaming, MhcCfg::default(), TileSchedule::default()).expect("PISA stream");
    let toks: Vec<u32> = (0..128).map(|i| (i * 7 + 3) % 64).collect();
    let lbls: Vec<u32> = (0..128).map(|i| (i * 7 + 5) % 64).collect();
    let mut st =
        State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("PISA stream state");
    mp.init_mhc(&mut st, 37, 0.04, 0.04)
        .expect("PISA stream init");
    let (st, value) = mp.eval_mhc(st, &toks, &lbls, 1).expect("PISA stream eval");
    assert!(value.is_finite());
    let (_st, value) = mp.step_mhc(st, &toks, &lbls, 2).expect("PISA stream step");
    assert!(value.is_finite());
}

#[test]
fn test_mhcnat() {
    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::BlockPolar;
    cfg.pull = PullMode::Eki;
    cfg.strip_width = 4;
    cfg.kron_rank = 4;
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower nat");
    verify_emit(&mp.specs);
    assert!(mp.slots.nat.is_some());
    assert!(mp.slots.emb_var.is_none());
    assert!(mp.slots.fn_var.is_none());
    for l in &mp.slots.layers {
        assert!(l.attn_site.bias_v.is_none());
        assert!(l.attn_site.ctrl_v.is_none());
        assert!(l.attn_site.norm_v.is_none());
        assert!(l.moe_site.bias_v.is_none());
        assert!(l.moe_site.ctrl_v.is_none());
        assert!(l.moe_site.norm_v.is_none());
    }
    // Structural weight-transport-free proof: ZERO backward GEMMs read ANY weight
    // matrix (embed, qkv, out, shared sgu/sdn, router, routed MoE gu/dn, or
    // site pred).
    let mut weights: Vec<ValId> = mp
        .slots
        .layers
        .iter()
        .flat_map(|l| {
            [
                l.qkv.w,
                l.out.w,
                l.shared.w_sgu.w,
                l.shared.w_sdn.w,
                l.router.w,
                l.moe.w_gu.w,
                l.moe.w_dn.w,
                l.attn_site.pred.w,
                l.moe_site.pred.w,
            ]
        })
        .collect();
    weights.push(mp.slots.embed);
    for step in &mp.plan.steps[mp.eval_steps..] {
        if let ::plan::plan::PlanOp::Kernel { name, .. } = &step.op
            && name.contains("gemm")
        {
            for r in &step.reads {
                assert!(
                    !weights.contains(r),
                    "weight-transport-free violated: step {name} reads weight {r:?}",
                );
            }
        }
    }
    let tokens: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 32).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 5 + 3) % 32).collect();
    let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect("state");
    mp.init_mhc(&mut st, 42, 0.04, 0.04).expect("init");
    let (mut st, v0) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval0");
    for step in 0..4u64 {
        let (ns, tr) = mp.step_mhc(st, &tokens, &labels, 10 + step).expect("step");
        assert!(tr.is_finite(), "non-finite NatPull loss at {step}: {tr}");
        st = ns;
    }
    let (_, v1) = mp.eval_mhc(st, &tokens, &labels, 1).expect("eval1");
    assert!(
        v1 < v0 - 0.1,
        "PolyPolar + NatPull failed to descend: {v0:.4} -> {v1:.4}"
    );
    // Streaming mHC4 + PolyPolar + NatPull lowers and descends cleanly.
    let mut smodel = model;
    smodel.context = 32;
    smodel.yarn = YarnConfig::for_context(16, 32, 10_000.0);
    let smp = lower_mhc(&smodel, cfg, TileSchedule::default()).expect("stream nat");
    verify_emit(&smp.specs);
    let mut sst = State::new(Cpu, smp.plan.clone(), &smp.specs, Vec::new()).expect("sstate");
    smp.init_mhc(&mut sst, 42, 0.04, 0.04).expect("sinit");
    let stoks: Vec<u32> = (0..32).map(|i| (i * 5 + 1) % 32).collect();
    let slbls: Vec<u32> = (0..32).map(|i| (i * 5 + 3) % 32).collect();
    let (mut sst, sv0) = smp.eval_mhc(sst, &stoks, &slbls, 1).expect("seval0");
    for step in 0..3u64 {
        let (ns, tr) = smp.step_mhc(sst, &stoks, &slbls, 20 + step).expect("sstep");
        assert!(tr.is_finite());
        sst = ns;
    }
    let (_, sv1) = smp.eval_mhc(sst, &stoks, &slbls, 1).expect("seval1");
    assert!(
        sv1 < sv0 - 0.05,
        "streaming PolyPolar + NatPull failed to descend: {sv0:.4} -> {sv1:.4}"
    );
}

#[test]
fn test_mhckron() {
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
        arch: Default::default(),
    };
    let tokens: Vec<u32> = (0..8).map(|i| (i * 3 + 1) % 32).collect();
    let labels: Vec<u32> = (0..8).map(|i| (i * 3 + 2) % 32).collect();
    let mut weights = Vec::new();
    for polar_steps in [1u32, 5u32] {
        let mut cfg = MhcCfg::default();
        cfg.mode = OptMode::NystromPolar;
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
}

#[test]
fn test_evalexact() {
    let base = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 2,
        top_k: 1,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 64 },
        arch: Default::default(),
    };
    let mut short_m = base.clone();
    short_m.head = HeadKind::UniformNegs { vocab: 64, negs: 8 };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    let mp_ex = lower_mhc(&base, cfg, TileSchedule::default()).unwrap();
    let mp_sh = lower_mhc(&short_m, cfg, TileSchedule::default()).unwrap();
    assert!(mp_ex.slots.eval_h.is_none());
    assert!(mp_sh.slots.eval_h.is_some());

    let mut st_ex = State::new(Cpu, mp_ex.plan.clone(), &mp_ex.specs, Vec::new()).unwrap();
    let mut st_sh = State::new(Cpu, mp_sh.plan.clone(), &mp_sh.specs, Vec::new()).unwrap();
    mp_ex.init_mhc(&mut st_ex, 91, 0.04, 0.04).unwrap();
    mp_sh.init_mhc(&mut st_sh, 91, 0.04, 0.04).unwrap();
    let tokens: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 64).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 64).collect();

    let (_st_ex, ex_nll) = mp_ex.eval_mhc(st_ex, &tokens, &labels, 1).unwrap();
    let (st_sh, sh_exact1) = mp_sh.eval_mhc(st_sh, &tokens, &labels, 1).unwrap();
    let (st_sh, sh_exact2) = mp_sh.eval_mhc(st_sh, &tokens, &labels, 999).unwrap();
    let (_st_sh, sh_bias) = mp_sh.eval_shortlist(st_sh, &tokens, &labels, 1).unwrap();
    assert!(
        (sh_exact1 - ex_nll).abs() < 1.0e-5,
        "eval_mhc shortlist head must match exact NLL: got={sh_exact1} exact={ex_nll}"
    );
    assert_eq!(sh_exact1.to_bits(), sh_exact2.to_bits());
    assert!(
        (sh_bias - ex_nll).abs() > 1.0e-3,
        "shortlist diagnostic NLL should differ from exact full-vocab NLL: {sh_bias} vs {ex_nll}"
    );

    // Streaming shortlist model must also evaluate exact full-vocab NLL.
    let mut s_ex = base;
    s_ex.context = 32;
    s_ex.yarn = YarnConfig::for_context(16, 32, 10_000.0);
    let mut s_sh = s_ex.clone();
    s_sh.head = HeadKind::UniformNegs { vocab: 64, negs: 8 };
    let smp_ex = lower_mhc(&s_ex, cfg, TileSchedule::default()).unwrap();
    let smp_sh = lower_mhc(&s_sh, cfg, TileSchedule::default()).unwrap();
    let mut sst_ex = State::new(Cpu, smp_ex.plan.clone(), &smp_ex.specs, Vec::new()).unwrap();
    let mut sst_sh = State::new(Cpu, smp_sh.plan.clone(), &smp_sh.specs, Vec::new()).unwrap();
    smp_ex.init_mhc(&mut sst_ex, 91, 0.04, 0.04).unwrap();
    smp_sh.init_mhc(&mut sst_sh, 91, 0.04, 0.04).unwrap();
    let stoks: Vec<u32> = (0..32).map(|i| (i * 5 + 1) % 64).collect();
    let slbls: Vec<u32> = (0..32).map(|i| (i * 7 + 3) % 64).collect();
    let (_, sex) = smp_ex.eval_mhc(sst_ex, &stoks, &slbls, 1).unwrap();
    let (_, ssh) = smp_sh.eval_mhc(sst_sh, &stoks, &slbls, 42).unwrap();
    assert!(
        (ssh - sex).abs() < 1.0e-5,
        "streaming eval_mhc must match exact NLL: got={ssh} exact={sex}"
    );
}

#[test]
fn test_rolim() {
    // 32,768-context ExactSoftmax (vocab=50,304) must automatically chunk
    // logits via DEFAULT_ROLIM instead of materializing a [32768, 50304] tensor.
    let model = ModelConfig {
        d_model: 64,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 1,
        head_dim: 16,
        ffn_width: 64,
        experts: 2,
        top_k: 1,
        context: 32_768,
        chunk_rows: 32_768,
        yarn: YarnConfig::for_context(4096, 32_768, 10_000.0),
        head: HeadKind::ExactSoftmax { vocab: 50_304 },
        arch: Default::default(),
    };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("lower 32k exact");
    assert!(mp.specs.iter().any(|s| s.0.name == "slice_mat"));
    assert!(mp.specs.iter().any(|s| s.0.name == "cat_mat"));
    for val in &mp.plan.values {
        if matches!(val.ownership, Ownership::Scratch) {
            let elems: u64 = val.view.dims[..usize::from(val.view.rank)]
                .iter()
                .copied()
                .product();
            assert!(
                elems <= DEFAULT_ROLIM,
                "unchunked logit scratch exceeded DEFAULT_ROLIM: {val:?}"
            );
        }
    }
}

#[test]
fn test_mndexpert() {
    let model = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::EquilPolar;
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("mnd_polar mhc");
    assert_eq!(mp.groups.expert, OptMode::EquilPolar);
    assert_eq!(mp.slots.layers[0].moe.w_gu.mode(), OptMode::EquilPolar);
    assert_eq!(mp.slots.layers[0].moe.w_dn.mode(), OptMode::EquilPolar);
    assert_eq!(mp.slots.layers[0].moe.w_gu.matrices, 4);
    let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
    mp.init_mhc(&mut st, 31, 0.04, 0.04).unwrap();
    let tokens: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 32).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 5 + 3) % 32).collect();
    let (mut st, v0) = mp.eval_mhc(st, &tokens, &labels, 1).unwrap();
    for s in 0..4u64 {
        let (ns, tr) = mp.step_mhc(st, &tokens, &labels, 10 + s).unwrap();
        assert!(tr.is_finite());
        st = ns;
    }
    let (_, v1) = mp.eval_mhc(st, &tokens, &labels, 1).unwrap();
    assert!(
        v1 < v0 - 0.1,
        "MndPolar native experts failed: {v0} -> {v1}"
    );
}

#[test]
fn test_polyadam() {
    use crate::lower::update::{EmbedKind, EmbedOpt, NormKind, NormOpt};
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
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::BlockPolar;
    cfg.strip_width = 4;
    cfg.kron_rank = 4;
    cfg.embed_opt = EmbedOpt::Adam;
    cfg.norm_opt = NormOpt::Adam;
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect("poly+adam");
    assert_eq!(mp.groups.embed, EmbedKind::Adam);
    assert_eq!(mp.groups.norm, NormKind::Adam);
    assert!(mp.slots.emb_var.is_some());
    assert!(mp.slots.fn_var.is_some());
    assert!(mp.slots.layers[0].attn_site.bias_v.is_some());
    assert!(mp.specs.iter().any(|s| s.0.name == "adam_tick"));
    let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
    mp.init_mhc(&mut st, 13, 0.04, 0.04).unwrap();
    let tokens: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 32).collect();
    let labels: Vec<u32> = (0..16).map(|i| (i * 5 + 3) % 32).collect();
    let (mut st, v0) = mp.eval_mhc(st, &tokens, &labels, 1).unwrap();
    for s in 0..3u64 {
        let (ns, tr) = mp.step_mhc(st, &tokens, &labels, 5 + s).unwrap();
        assert!(tr.is_finite());
        st = ns;
    }
    let (_, v1) = mp.eval_mhc(st, &tokens, &labels, 1).unwrap();
    assert!(v1 < v0 - 0.1, "PolyPolar+Adam failed: {v0} -> {v1}");
}

#[test]
fn test_mhckacz() {
    let base = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };

    // 1. Compare Backprop, Kacz, and Nat credit summaries on the same model.
    for (pull, expect_wt, expect_deriv) in [
        (PullMode::Backprop, 0.0, 0.0),
        (PullMode::Kacz, 1.0, -1.0),
        (PullMode::Eki, 1.0, 1.0),
    ] {
        let mut cfg = MhcCfg::default();
        cfg.mode = OptMode::Polar;
        cfg.pull = pull;
        cfg.gemm_dtype = Some(DType::Bf16);
        let mp = lower_mhc(&base, cfg, TileSchedule::default()).expect("lower");
        verify_emit(&mp.specs);
        assert_eq!(mp.credit.pull, pull);
        assert!(
            (mp.credit.wt_ratio() - expect_wt).abs() < 1e-12,
            "{pull:?} wt_ratio={} want={expect_wt} credit={:?}",
            mp.credit.wt_ratio(),
            mp.credit
        );
        if expect_deriv >= 0.0 {
            assert!(
                (mp.credit.deriv_ratio() - expect_deriv).abs() < 1e-12,
                "{pull:?} deriv_ratio={} want={expect_deriv} credit={:?}",
                mp.credit.deriv_ratio(),
                mp.credit
            );
        }
        if matches!(pull, PullMode::Kacz) {
            assert_eq!(mp.credit.wt_gemms, 0);
            assert_eq!(mp.credit.qkv, "kacz");
            assert_eq!(mp.credit.out, "kacz");
            assert_eq!(mp.credit.shared, "kacz");
            assert_eq!(mp.credit.router, "kacz");
            assert_eq!(mp.credit.routed_moe, "kacz");
            assert_eq!(mp.credit.readout, "kacz");
            assert_eq!(mp.credit.swiglu, "stein");
            assert_eq!(mp.credit.mhc_site, "kacz+deriv");
        } else if matches!(pull, PullMode::Eki) {
            assert_eq!(mp.credit.wt_gemms, 0);
            assert_eq!(mp.credit.deriv_kernels, 0);
            assert_eq!(mp.credit.qkv, "eki");
            assert_eq!(mp.credit.routed_moe, "eki");
            assert_eq!(mp.credit.readout, "eki");
            assert_eq!(mp.credit.mhc_site, "eki");
        } else {
            assert!(mp.credit.wt_gemms > 0);
            assert_eq!(mp.credit.qkv, "backprop");
            assert_eq!(mp.credit.routed_moe, "backprop");
            assert_eq!(mp.credit.readout, "backprop");
            assert_eq!(mp.credit.mhc_site, "backprop");
        }
    }

    // 2. Functional descent + 100% weight-transport-free under Kacz for unchunked
    //    exact, chunked exact, shortlist, and multi-chunk streaming mHC4.
    let mut cfg = MhcCfg::default();
    cfg.mode = OptMode::Polar;
    cfg.pull = PullMode::Kacz;
    cfg.kacz_rows = 8;
    cfg.kacz_iters = 2;

    // 2a. Chunked exact softmax (padded vocab=70, ro_lim=512).
    let mut pad_m = base.clone();
    pad_m.head = HeadKind::ExactSoftmax { vocab: 70 };
    let mp_ch = lower_mhcl(&pad_m, cfg, TileSchedule::default(), 512).expect("chunk kacz");
    verify_emit(&mp_ch.specs);
    assert!(mp_ch.ro_chunk.is_some());
    assert_eq!(mp_ch.credit.wt_gemms, 0);
    assert_eq!(mp_ch.credit.readout, "kacz");
    assert_eq!(mp_ch.credit.zero_wt_params, mp_ch.credit.matrix_params);
    let toks_p: Vec<u32> = (0..16).map(|i| (i * 7 + 1) % 70).collect();
    let lbls_p: Vec<u32> = (0..16).map(|i| (i * 11 + 3) % 70).collect();
    let mut st_ch = State::new(Cpu, mp_ch.plan.clone(), &mp_ch.specs, Vec::new()).unwrap();
    mp_ch.init_mhc(&mut st_ch, 17, 0.04, 0.04).unwrap();
    let (mut st_ch, l0) = mp_ch.eval_mhc(st_ch, &toks_p, &lbls_p, 1).unwrap();
    for s in 0..4u64 {
        let (ns, tr) = mp_ch.step_mhc(st_ch, &toks_p, &lbls_p, 10 + s).unwrap();
        assert!(tr.is_finite());
        st_ch = ns;
    }
    let (_, l1) = mp_ch.eval_mhc(st_ch, &toks_p, &lbls_p, 1).unwrap();
    assert!(
        l1 < l0 - 0.05,
        "chunked Kacz failed to descend: {l0} -> {l1}"
    );

    // 2b. Shortlist UniformNegs readout under Kacz.
    let mut sh_m = base.clone();
    sh_m.head = HeadKind::UniformNegs { vocab: 64, negs: 8 };
    let mp_sh = lower_mhc(&sh_m, cfg, TileSchedule::default()).expect("shortlist kacz");
    verify_emit(&mp_sh.specs);
    assert_eq!(mp_sh.credit.wt_gemms, 0);
    assert_eq!(mp_sh.credit.readout, "kacz");
    assert_eq!(mp_sh.credit.zero_wt_params, mp_sh.credit.matrix_params);
    let toks_s: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 64).collect();
    let lbls_s: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
    let mut st_sh = State::new(Cpu, mp_sh.plan.clone(), &mp_sh.specs, Vec::new()).unwrap();
    mp_sh.init_mhc(&mut st_sh, 19, 0.04, 0.04).unwrap();
    let (mut st_sh, sl0) = mp_sh.eval_mhc(st_sh, &toks_s, &lbls_s, 1).unwrap();
    for s in 0..5u64 {
        let (ns, tr) = mp_sh.step_mhc(st_sh, &toks_s, &lbls_s, 20 + s).unwrap();
        assert!(tr.is_finite());
        st_sh = ns;
    }
    let (_, sl1) = mp_sh.eval_mhc(st_sh, &toks_s, &lbls_s, 1).unwrap();
    assert!(
        sl1 < sl0 - 0.05,
        "shortlist Kacz failed to descend: {sl0} -> {sl1}"
    );

    // 2c. Streaming mHC4 (context > chunk_rows) under Kacz.
    let mut st_m = base;
    st_m.layers = 5;
    st_m.context = 32;
    st_m.yarn = YarnConfig::for_context(16, 32, 10_000.0);
    let mp_st = lower_mhc(&st_m, cfg, TileSchedule::default()).expect("stream kacz");
    verify_emit(&mp_st.specs);
    assert!(mp_st.slots.stream.is_some());
    assert_eq!(mp_st.credit.wt_gemms, 0);
    assert_eq!(mp_st.credit.zero_wt_params, mp_st.credit.matrix_params);
    let toks_st: Vec<u32> = (0..32).map(|i| (i * 5 + 1) % 32).collect();
    let lbls_st: Vec<u32> = (0..32).map(|i| (i * 5 + 3) % 32).collect();
    let mut sst = State::new(Cpu, mp_st.plan.clone(), &mp_st.specs, Vec::new()).unwrap();
    mp_st.init_mhc(&mut sst, 23, 0.04, 0.04).unwrap();
    let (mut sst, stl0) = mp_st.eval_mhc(sst, &toks_st, &lbls_st, 1).unwrap();
    for s in 0..4u64 {
        let (ns, tr) = mp_st.step_mhc(sst, &toks_st, &lbls_st, 30 + s).unwrap();
        assert!(tr.is_finite());
        sst = ns;
    }
    let (_, stl1) = mp_st.eval_mhc(sst, &toks_st, &lbls_st, 1).unwrap();
    assert!(
        stl1 < stl0 - 0.05,
        "streaming Kacz failed to descend: {stl0} -> {stl1}"
    );

    // 3. Structural 32k+ streaming mHC4 verification (context = 65,536, chunk =
    //    32,768) under both Kacz and Nat: 100% weight-transport-free across all
    //    weights including embed & routed MoE.
    let big = ModelConfig {
        d_model: 64,
        layers: 2,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 1,
        head_dim: 16,
        ffn_width: 64,
        experts: 4,
        top_k: 2,
        context: 65_536,
        chunk_rows: 32_768,
        yarn: YarnConfig::for_context(4096, 65_536, 10_000.0),
        head: HeadKind::ExactSoftmax { vocab: 50_304 },
        arch: Default::default(),
    };
    for pull in [PullMode::Kacz, PullMode::Eki] {
        let mut bcfg = MhcCfg::default();
        bcfg.mode = OptMode::Polar;
        bcfg.pull = pull;
        bcfg.gemm_dtype = Some(DType::Bf16);
        let bmp = lower_mhc(&big, bcfg, TileSchedule::default()).expect("64k stream");
        assert!(bmp.slots.stream.is_some());
        assert_eq!(
            bmp.credit.wt_gemms, 0,
            "64k streaming {pull:?} had W^T GEMMs: {:?}",
            bmp.credit
        );
        assert_eq!(bmp.credit.zero_wt_params, bmp.credit.matrix_params);
        if matches!(pull, PullMode::Eki) {
            assert_eq!(bmp.credit.deriv_kernels, 0);
            assert_eq!(bmp.credit.zero_deriv_params, bmp.credit.total_params);
        }
    }
}

#[test]
fn test_optplan() {
    use crate::lower::tx::{
        CompileCfg, CreditTx, EmbedTx, GroupTx, MatrixTx, Metric, NormTx, OptPlan, Spectral,
    };

    let m = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 8,
        ffn_width: 16,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::for_context(16, 16, 10_000.0),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let toks: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 32).collect();
    let lbls: Vec<u32> = (0..16).map(|i| (i * 5 + 3) % 32).collect();

    // 1. Explicit named presets produce exact group policies with zero auto
    //    fallbacks.
    for (plan, expected) in [
        (OptPlan::muon_mhc(), ["polar", "polar", "adam", "adam"]),
        (
            OptPlan::polypolar_mhc(),
            ["block_polar", "block_polar", "row_norm", "vec_norm"],
        ),
        (
            OptPlan::mndpolar_mhc(),
            ["equil_polar", "equil_polar", "adam", "adam"],
        ),
        (
            OptPlan::newton_mhc(),
            ["nystrom_left", "col_scale", "adam", "adam"],
        ),
    ] {
        let cfg = MhcCfg::from_plan(plan, CompileCfg::f32()).expect("from_plan");
        let mp = lower_mhc(&m, cfg, TileSchedule::default()).expect("lower_mhc");
        assert_eq!(mp.groups.tags(), expected);
        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
        mp.init_mhc(&mut st, 19, 0.04, 0.04).unwrap();
        let (st, l0) = mp.eval_mhc(st, &toks, &lbls, 1).unwrap();
        let (st, tr) = mp.step_mhc(st, &toks, &lbls, 2).unwrap();
        let (_, l1) = mp.eval_mhc(st, &toks, &lbls, 1).unwrap();
        assert!(tr.is_finite() && l1.is_finite() && l1 < l0);
    }

    // 2. Heterogeneous partition: independent trunk and expert MatrixTx
    //    hyperparameters.
    let run_exp = |exp_steps: u32| -> Vec<f32> {
        let plan = OptPlan::new(
            CreditTx::backprop(),
            GroupTx::new(
                MatrixTx::from_spectral(Spectral::Polar { steps: 5 }).with_metric(Metric::Left {
                    rank: 4,
                    beta: 0.9,
                    ridge: 0.05,
                }),
                Some(MatrixTx::from_spectral(Spectral::Polar {
                    steps: exp_steps,
                })),
                EmbedTx::Adam,
                NormTx::Adam,
            ),
            0.04,
            0.04,
        );
        let cfg = MhcCfg::from_plan(plan, CompileCfg::f32()).expect("het plan");
        let mp = lower_mhc(&m, cfg, TileSchedule::default()).expect("het lower");
        assert_eq!(mp.groups.tags(), ["nystrom_left", "polar", "adam", "adam"]);
        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
        mp.init_mhc(&mut st, 29, 0.04, 0.04).unwrap();
        let (st, _) = mp.step_mhc(st, &toks, &lbls, 2).unwrap();
        let w = mp.slots.layers[0].moe.w_gu;
        st.read_f32(w.w, (w.in_dim * w.out_dim) as usize).unwrap()
    };
    assert_ne!(
        run_exp(1),
        run_exp(5),
        "independent expert polar_steps must affect expert updates"
    );

    // 3. CreditTx::Kacz and CreditTx::Nat reach 100% weight-transport-free /
    //    derivative-free coverage.
    let c_kz = MhcCfg::from_plan(
        OptPlan::polypolar_mhc().with_credit(CreditTx::kacz()),
        CompileCfg::f32(),
    )
    .unwrap();
    let mp_kz = lower_mhc(&m, c_kz, TileSchedule::default()).unwrap();
    assert_eq!(mp_kz.credit.wt_gemms, 0);
    assert_eq!(mp_kz.credit.zero_wt_params, mp_kz.credit.matrix_params);

    let c_nat = MhcCfg::from_plan(
        OptPlan::polypolar_mhc().with_credit(CreditTx::nat()),
        CompileCfg::f32(),
    )
    .unwrap();
    let mp_nat = lower_mhc(&m, c_nat, TileSchedule::default()).unwrap();
    assert_eq!(mp_nat.credit.wt_gemms, 0);
    assert_eq!(mp_nat.credit.deriv_kernels, 0);
    assert_eq!(mp_nat.credit.zero_deriv_params, mp_nat.credit.total_params);

    // 4. Credit ridge stays isolated from trunk NewtonPolar ridge in from_plan.
    let iso_plan = OptPlan::new(
        CreditTx::Kacz {
            rows: 16,
            iters: 1,
            vel: 0.0,
            spd_steps: 12,
            ridge: 0.08,
            deflate: true,
        },
        GroupTx::new(
            MatrixTx::from_spectral(Spectral::Polar { steps: 5 }).with_metric(Metric::Left {
                rank: 4,
                beta: 0.9,
                ridge: 0.02,
            }),
            Some(MatrixTx::col_gamma(0.03)),
            EmbedTx::Adam,
            NormTx::Adam,
        ),
        0.02,
        0.05,
    );
    let iso_cfg = MhcCfg::from_plan(iso_plan, CompileCfg::f32()).unwrap();
    assert!((iso_cfg.ridge - 0.08).abs() < 1e-6);
    assert!((iso_cfg.opt_spec().ridge - 0.02).abs() < 1e-6);
    assert!((iso_cfg.expert_optspec().unwrap().ridge - 0.03).abs() < 1e-6);
}

#[test]
fn test_creditbf16() {
    // Severe 32k + bf16 + fuse + Tensor-Core (`use_tensorops = true`) credit
    // audit matching production Apple M4 Metal 4 lowering, for both aligned
    // (`50_304`) and padded (`50_257`) exact-softmax vocabularies.
    let sched = TileSchedule::metal4_tops(32, 32, 4, false);
    for vocab in [50_304u32, 50_257u32] {
        let model = ModelConfig {
            d_model: 256,
            layers: 2,
            kv_anchors: 2,
            q_heads: 4,
            kv_heads: 1,
            head_dim: 64,
            ffn_width: 128,
            experts: 16,
            top_k: 2,
            context: 32_768,
            chunk_rows: 32_768,
            yarn: YarnConfig::for_context(4096, 32_768, 10_000.0),
            head: HeadKind::ExactSoftmax { vocab },
            arch: Default::default(),
        };
        for pull in [PullMode::Backprop, PullMode::Kacz, PullMode::Eki] {
            let mut cfg = MhcCfg::default();
            cfg.mode = OptMode::Polar;
            cfg.pull = pull;
            cfg.gemm_dtype = Some(DType::Bf16);
            let mp = lower_mhc(&model, cfg, sched).expect("32k bf16 mhc");
            assert!(mp.ro_chunk.is_some(), "expected chunked exact readout");
            let c = mp.credit;
            for (lbl, val) in [
                ("qkv", c.qkv),
                ("out", c.out),
                ("shared", c.shared),
                ("router", c.router),
                ("routed_moe", c.routed_moe),
                ("readout", c.readout),
                ("attention", c.attention),
                ("swiglu", c.swiglu),
                ("norms", c.norms),
                ("mhc_site", c.mhc_site),
            ] {
                assert_ne!(
                    val, "unknown",
                    "vocab={vocab} pull={pull:?} reported unknown for {lbl}: {c:?}"
                );
            }
            match pull {
                PullMode::Backprop => {
                    assert_eq!(c.readout, "backprop", "vocab={vocab}: {c:?}");
                    assert_eq!(c.zero_wt_params, 0, "vocab={vocab}: {c:?}");
                    assert!(c.wt_gemms > 0);
                }
                PullMode::Kacz => {
                    assert_eq!(c.qkv, "kacz", "vocab={vocab}: {c:?}");
                    assert_eq!(c.out, "kacz", "vocab={vocab}: {c:?}");
                    assert_eq!(c.shared, "kacz", "vocab={vocab}: {c:?}");
                    assert_eq!(c.router, "kacz", "vocab={vocab}: {c:?}");
                    assert_eq!(c.routed_moe, "kacz", "vocab={vocab}: {c:?}");
                    assert_eq!(c.readout, "kacz", "vocab={vocab}: {c:?}");
                    assert_eq!(c.wt_gemms, 0);
                    assert_eq!(c.zero_wt_params, c.matrix_params);
                }
                PullMode::Eki => {
                    assert_eq!(c.readout, "eki", "vocab={vocab}: {c:?}");
                    assert_eq!(c.wt_gemms, 0);
                    assert_eq!(c.deriv_kernels, 0);
                    assert_eq!(c.zero_deriv_params, c.total_params);
                }
            }
        }
    }
}

#[test]
fn test_stagelower() {
    use crate::lower::tx::{
        CompileCfg, CreditTx, EmbedTx, GroupTx, MatrixTx, Metric, Mom, NormTx, OptPlan, Spectral,
    };

    let model = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 16,
        experts: 2,
        top_k: 1,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let toks: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 32).collect();
    let lbls: Vec<u32> = (0..16).map(|i| ((i + 1) * 5 + 1) % 32).collect();

    let block = Spectral::Block { rank: 4, width: 4 };
    let polar = Spectral::Polar { steps: 3 };
    let cases = [
        (
            "bidiag+block",
            MatrixTx::from_spectral(block).with_metric(Metric::Bidiag { beta: 0.9 }),
            MatrixTx::from_spectral(block).with_metric(Metric::Bidiag { beta: 0.9 }),
        ),
        (
            "left+block",
            MatrixTx::from_spectral(block).with_metric(Metric::Left {
                rank: 4,
                beta: 0.9,
                ridge: 1.0e-2,
            }),
            MatrixTx::from_spectral(block).with_metric(Metric::Gauge),
        ),
        (
            "secant+block",
            MatrixTx::from_spectral(block)
                .with_metric(Metric::Gauge)
                .with_mom(Mom::Secant {
                    beta: 0.9,
                    alpha: 0.25,
                }),
            MatrixTx::from_spectral(block).with_metric(Metric::Gauge),
        ),
        (
            "gauge+polar",
            MatrixTx::from_spectral(polar).with_metric(Metric::Gauge),
            MatrixTx::from_spectral(polar).with_metric(Metric::Gauge),
        ),
        (
            "mona+polar",
            MatrixTx::from_spectral(polar).with_mom(Mom::Mona {
                beta: 0.9,
                smooth: 0.5,
            }),
            MatrixTx::from_spectral(polar).with_mom(Mom::Mona {
                beta: 0.9,
                smooth: 0.5,
            }),
        ),
    ];

    for (name, trunk, experts) in cases {
        let plan = OptPlan::new(
            CreditTx::Backprop,
            GroupTx::new(
                trunk.with_decay(0.0),
                Some(experts.with_decay(0.0)),
                EmbedTx::Adam,
                NormTx::Adam,
            ),
            0.03,
            0.04,
        );
        let cfg = MhcCfg::from_plan(plan, CompileCfg::f32()).expect(name);
        let mp = lower_mhc(&model, cfg, TileSchedule::default()).expect(name);
        // Verify CPU + Metal 4 MSL + CUDA TileIR sm_90 V13_3 codegen for every kernel!
        verify_emit(&mp.specs);

        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).expect(name);
        mp.init_mhc(&mut st, 19, 0.03, 0.04).expect(name);
        let (st, l0) = mp.step_mhc(st, &toks, &lbls, 1).expect(name);
        let (_, l1) = mp.step_mhc(st, &toks, &lbls, 2).expect(name);
        assert!(l0.is_finite() && l1.is_finite(), "{name}: non-finite loss");
        assert!(l1 < l0, "{name}: expected loss decrease ({l0} -> {l1})");
    }
}

#[test]
fn test_grouplriso() {
    use crate::lower::tx::{
        CompileCfg, CreditTx, EmbedTx, GroupCtrl, GroupTx, MatrixTx, Metric, NormTx, OptPlan,
        Spectral,
    };

    let model = ModelConfig {
        d_model: 16,
        layers: 1,
        kv_anchors: 1,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 16,
        experts: 2,
        top_k: 1,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::ExactSoftmax { vocab: 32 },
        arch: Default::default(),
    };
    let toks: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 32).collect();
    let lbls: Vec<u32> = (0..16).map(|i| ((i + 1) * 3 + 2) % 32).collect();

    let probe = |embed: EmbedTx, norms: NormTx, lrs: [f32; 4]| {
        let block = Spectral::Block { rank: 4, width: 4 };
        let trunk = MatrixTx::from_spectral(block)
            .with_metric(Metric::Gauge)
            .with_decay(0.0)
            .with_lr(lrs[0]);
        let experts = MatrixTx::from_spectral(block)
            .with_metric(Metric::Gauge)
            .with_decay(0.0)
            .with_lr(lrs[1]);
        let groups = GroupTx {
            trunk,
            experts: Some(experts),
            embed,
            norms,
            embed_ctrl: GroupCtrl::new(lrs[2], 0.0, 0.9),
            norm_ctrl: GroupCtrl::new(lrs[3], 0.0, 0.9),
        };
        let plan = OptPlan::from_groups(CreditTx::Backprop, groups);
        let cfg = MhcCfg::from_plan(plan, CompileCfg::f32()).unwrap();
        let mp = lower_mhc(&model, cfg, TileSchedule::default()).unwrap();
        let mut st = State::new(Cpu, mp.plan.clone(), &mp.specs, Vec::new()).unwrap();
        mp.init_mhc(&mut st, 23, lrs[0], lrs[2]).unwrap();
        let gl = plan.group_lrs();
        mp.set_lrs(&mut st, gl).unwrap();
        let read_all = |s: &State<Cpu>| {
            let l = mp.slots.layers[0];
            let q = s
                .read_f32(l.qkv.w, (l.qkv.in_dim * l.qkv.out_dim) as usize)
                .unwrap();
            let e = s
                .read_f32(
                    l.moe.w_gu.w,
                    (l.moe.w_gu.in_dim * l.moe.w_gu.out_dim) as usize,
                )
                .unwrap();
            let em = s.read_f32(mp.slots.embed, (32 * 16) as usize).unwrap();
            let nm = s.read_f32(mp.slots.final_norm, 16).unwrap();
            let sn = s.read_f32(l.attn_site.norm, 16).unwrap();
            (q, e, em, nm, sn)
        };
        let before = read_all(&st);
        let (st, loss) = mp.step_mhc(st, &toks, &lbls, 1).unwrap();
        assert!(loss.is_finite());
        let after = read_all(&st);
        (before, after)
    };

    for (label, emb, nrm) in [
        ("adam", EmbedTx::Adam, NormTx::Adam),
        ("poly-heads", EmbedTx::RowPoly, NormTx::Pvec),
    ] {
        // 1. All active -> all 4 groups move.
        let (b, a) = probe(emb, nrm, [0.03, 0.03, 0.03, 0.03]);
        assert_ne!(b.0, a.0, "{label}: trunk should move");
        assert_ne!(b.1, a.1, "{label}: experts should move");
        assert_ne!(b.2, a.2, "{label}: embed should move");
        assert_ne!(b.3, a.3, "{label}: final_norm should move");
        assert_ne!(b.4, a.4, "{label}: site.norm should move");

        // 2. Freeze experts -> experts bit-identical, others move.
        let (b, a) = probe(emb, nrm, [0.03, 0.0, 0.03, 0.03]);
        assert_ne!(b.0, a.0, "{label}: trunk should move when experts frozen");
        assert_eq!(b.1, a.1, "{label}: experts must stay bit-identical at lr=0");
        assert_ne!(b.2, a.2, "{label}: embed should move when experts frozen");
        assert_ne!(b.3, a.3, "{label}: norms should move when experts frozen");

        // 3. Freeze norms -> final_norm & site.norm bit-identical, embed & trunk move.
        let (b, a) = probe(emb, nrm, [0.03, 0.03, 0.03, 0.0]);
        assert_ne!(b.0, a.0, "{label}: trunk should move when norms frozen");
        assert_ne!(b.1, a.1, "{label}: experts should move when norms frozen");
        assert_ne!(b.2, a.2, "{label}: embed should move when norms frozen");
        assert_eq!(
            b.3, a.3,
            "{label}: final_norm must stay bit-identical at lr=0"
        );
        assert_eq!(
            b.4, a.4,
            "{label}: site.norm must stay bit-identical at lr=0"
        );

        // 4. Freeze embed -> embed bit-identical, norms & trunk move.
        let (b, a) = probe(emb, nrm, [0.03, 0.03, 0.0, 0.03]);
        assert_ne!(b.0, a.0, "{label}: trunk should move when embed frozen");
        assert_eq!(b.2, a.2, "{label}: embed must stay bit-identical at lr=0");
        assert_ne!(
            b.3, a.3,
            "{label}: final_norm should move when embed frozen"
        );
        assert_ne!(b.4, a.4, "{label}: site.norm should move when embed frozen");

        // 5. Freeze trunk -> trunk bit-identical, experts/embed/norms move.
        let (b, a) = probe(emb, nrm, [0.0, 0.03, 0.03, 0.03]);
        assert_eq!(b.0, a.0, "{label}: trunk must stay bit-identical at lr=0");
        assert_ne!(b.1, a.1, "{label}: experts should move when trunk frozen");
        assert_ne!(b.2, a.2, "{label}: embed should move when trunk frozen");
        assert_ne!(b.3, a.3, "{label}: norms should move when trunk frozen");
    }
}

#[test]
fn test_nobuf() {
    let model = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 8,
        experts: 4,
        top_k: 2,
        context: 16,
        chunk_rows: 16,
        yarn: YarnConfig::default(),
        head: HeadKind::UniformNegs { vocab: 32, negs: 8 },
        arch: Default::default(),
    };
    let cfg = MhcCfg {
        mode: OptMode::EquilDiag,
        ..MhcCfg::default()
    };
    let mp = lower_mhc(&model, cfg, TileSchedule::default()).unwrap();
    for lyr in &mp.slots.layers {
        assert!(
            lyr.moe.bufs.is_none(),
            "bomhc must not allocate unused MoeBufs"
        );
    }
    let cr = &mp.credit;
    assert_eq!(cr.swiglu, "backprop");
}
