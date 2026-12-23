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
use ::executor::target::{CTRL_LR, State, Target};
use ::ops::ops;
use ::plan::plan::{PlanBuilder, Sharding, ValId};
use ::uop::uop::{DType, TileSchedule};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::{ArenaLane, BlockLayout};
use semantics::muon::{MEQ_FLOOR, MUON_NS, POLAR};
use semantics::real::Real;

use super::*;
use ::executor::target::{CTRL_LEN, Cpu};

#[test]
fn test_condstate() {
    let base = OptSpec {
        mode: OptMode::Polar,
        expert_opt: ExpertOpt::Auto,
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
        lr_slot: CTRL_LR as u32,
        stages: None,
    };
    for mode in [
        OptMode::ColScale,
        OptMode::Polar,
        OptMode::EquilPolar,
        OptMode::EquilDiag,
        OptMode::NystromPolar,
        OptMode::NystromDiag,
        OptMode::NystromLeft,
        OptMode::SpikedPolar,
        OptMode::SecantSpiked,
        OptMode::HadamardPolar,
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
                | OptMode::EquilPolar
                | OptMode::NystromPolar
                | OptMode::NystromLeft
                | OptMode::SecantSpiked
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
    // Verify batched `MndDiag` (`matrices = 2`) matches independent single-matrix
    // scale when one expert has 0 gradient and the other is non-zero.
    let opt = OptSpec {
        mode: OptMode::EquilDiag,
        expert_opt: ExpertOpt::Auto,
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
        lr_slot: CTRL_LR as u32,
        stages: None,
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

#[test]
fn test_grouppolicy() {
    // MndPolar runs natively on batched MoE experts under Auto and Match.
    let mnd = GroupSpec::resolve_mhc(
        OptMode::EquilPolar,
        ExpertOpt::Auto,
        EmbedOpt::Auto,
        NormOpt::Auto,
        0.0,
    )
    .unwrap();
    assert_eq!(mnd.expert, OptMode::EquilPolar);
    assert_eq!(mnd.embed, EmbedKind::Adam);
    assert_eq!(mnd.norm, NormKind::Adam);
    assert!(mnd.needs_adam());

    // Strict Match rejects activation-coupled trunk modes on batched experts.
    for bad in [
        OptMode::NystromLeft,
        OptMode::NystromPolar,
        OptMode::NystromDiag,
    ] {
        assert!(GroupSpec::resolve_expert(bad, ExpertOpt::Match).is_err());
    }
    assert_eq!(
        GroupSpec::resolve_expert(OptMode::NystromLeft, ExpertOpt::Polar).unwrap(),
        OptMode::Polar
    );

    // Explicit Adam/Norm override works even under OptMode::BlockPolar.
    let poly_adam = GroupSpec::resolve_mhc(
        OptMode::BlockPolar,
        ExpertOpt::Match,
        EmbedOpt::Adam,
        NormOpt::Adam,
        0.0,
    )
    .unwrap();
    assert_eq!(poly_adam.embed, EmbedKind::Adam);
    assert_eq!(poly_adam.norm, NormKind::Adam);
    assert!(poly_adam.needs_adam());

    // Explicit RowPoly/Pvec works even under OptMode::Polar.
    let pol_rp = GroupSpec::resolve_mhc(
        OptMode::Polar,
        ExpertOpt::Match,
        EmbedOpt::RowNorm,
        NormOpt::VecNorm,
        0.0,
    )
    .unwrap();
    assert_eq!(pol_rp.embed, EmbedKind::RowNorm);
    assert_eq!(pol_rp.norm, NormKind::VecNorm);
    assert!(!pol_rp.needs_adam());

    // Conflicting tied_cap combinations fail fast.
    assert!(
        GroupSpec::resolve_mhc(
            OptMode::Polar,
            ExpertOpt::Auto,
            EmbedOpt::Adam,
            NormOpt::Auto,
            2.0,
        )
        .is_err()
    );
    assert!(
        GroupSpec::resolve_mhc(
            OptMode::Polar,
            ExpertOpt::Auto,
            EmbedOpt::TiedLmo,
            NormOpt::Auto,
            0.0,
        )
        .is_err()
    );
}

#[test]
fn test_uniformnegs() {
    use crate::lower::readout::{sample_shortlist, shortlist_dims};
    use semantics::bayes_op::model::HeadKind;

    let u = HeadKind::UniformNegs { vocab: 64, negs: 8 };
    assert_eq!(shortlist_dims(u, 12).unwrap(), (64, 20));

    let labels: Vec<u32> = (0..12).map(|i| (i * 3) % 64).collect();
    let bu = sample_shortlist(u, &labels, 20, 123).unwrap();
    let bu2 = sample_shortlist(u, &labels, 20, 123).unwrap();
    assert_eq!(bu, bu2);
    // Targets get log_q = 0.0; uniform negatives get constant ln(8 / (64 - 12)).
    let want_lq = Real::ln(8.0 / 52.0) as f32;
    assert!(bu.log_q[..12].iter().all(|&v| v == 0.0));
    assert!(bu.log_q[12..20].iter().all(|&v| (v - want_lq).abs() < 1e-6));
}

fn run_step(opt: OptSpec, batch: u32, with_acts: bool) -> Vec<f32> {
    let (m, n, t) = (16u32, 16u32, 8u32);
    let rows = batch * m;
    let (b, slot) = alloc_mat(
        PlanBuilder::new("stage"),
        batch,
        rows,
        n,
        opt,
        MatFlags {
            residual: false,
            mnd: opt.default_mnd(),
            kacz: false,
            kacz_vel: false,
        },
    )
    .expect("alloc_mat");
    let (b, g) = b.persistent(
        BlockLayout::f32(),
        make_view(&[u64::from(rows), u64::from(n)], "g").unwrap(),
        Sharding::Replicated,
    );
    let (b, x_act) = b.persistent(
        BlockLayout::f32(),
        make_view(&[u64::from(t), u64::from(n)], "x").unwrap(),
        Sharding::Replicated,
    );
    let (b, dy_act) = b.persistent(
        BlockLayout::f32(),
        make_view(&[u64::from(t), u64::from(m)], "dy").unwrap(),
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
    let acts = with_acts.then_some((x_act, dy_act, t));
    let (b, bag) = emit_matstep(
        b,
        SpecBag::new(),
        &mut CastCache::new(),
        TileSchedule::default(),
        slot,
        opt,
        g,
        acts,
        ctrl,
        sc,
    )
    .expect("emit_matstep");
    let mut st = State::new(Cpu, b.compile().unwrap(), &bag.items, Vec::new()).unwrap();
    let mut cvec = vec![0.0f32; CTRL_LEN];
    cvec[CTRL_LR] = 0.05;
    st.write_f32(ctrl, &cvec).unwrap();
    st.write_f32(sc, &[1.0]).unwrap();
    init_cond(&mut st, slot).unwrap();
    let w0: Vec<f32> = (0..(rows * n) as usize)
        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.05)
        .collect();
    let g0: Vec<f32> = (0..(rows * n) as usize)
        .map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.1)
        .collect();
    let x0: Vec<f32> = (0..(t * n) as usize)
        .map(|i| (((i * 13 + 1) % 17) as f32 - 8.0) * 0.1)
        .collect();
    let dy0: Vec<f32> = (0..(t * m) as usize)
        .map(|i| (((i * 5 + 7) % 13) as f32 - 6.0) * 0.1)
        .collect();
    st.write_f32(slot.w, &w0).unwrap();
    st.write_f32(g, &g0).unwrap();
    st.write_f32(x_act, &x0).unwrap();
    st.write_f32(dy_act, &dy0).unwrap();
    let st = st.run().unwrap();
    let st = st.run().unwrap();
    st.read_f32(slot.w, (rows * n) as usize).unwrap()
}

#[test]
fn test_stagecomp() {
    use crate::lower::tx::{BulkKind, MatrixTx, Metric, Mom, Spectral};

    // Novel orthogonal stage compositions that did not exist as pre-baked OptMode
    // variants.
    let bidiag_block = MatrixTx::from_spectral(Spectral::Block { rank: 4, width: 8 })
        .with_metric(Metric::Bidiag { beta: 0.9 });
    let gauge_block =
        MatrixTx::from_spectral(Spectral::Block { rank: 4, width: 8 }).with_metric(Metric::Gauge);
    let left_block =
        MatrixTx::from_spectral(Spectral::Block { rank: 4, width: 8 }).with_metric(Metric::Left {
            rank: 4,
            beta: 0.9,
            ridge: 1.0e-2,
        });
    let secant_block = MatrixTx::from_spectral(Spectral::Block { rank: 4, width: 8 })
        .with_metric(Metric::Gauge)
        .with_mom(Mom::Secant {
            beta: 0.9,
            alpha: 0.25,
        });
    let gauge_polar =
        MatrixTx::from_spectral(Spectral::Polar { steps: 5 }).with_metric(Metric::Gauge);
    let mona_polar = MatrixTx::from_spectral(Spectral::Polar { steps: 5 }).with_mom(Mom::Mona {
        beta: 0.9,
        smooth: 0.5,
    });
    let bidiag_spiked = MatrixTx::from_spectral(Spectral::Spiked {
        rank: 4,
        bulk: BulkKind::Floor,
    })
    .with_metric(Metric::Bidiag { beta: 0.9 });

    let to_spec = |tx: MatrixTx| tx.to_optspec(ExpertOpt::Auto, CTRL_LR as u32, None);
    let w_bb = run_step(to_spec(bidiag_block), 1, true);
    let w_gb = run_step(to_spec(gauge_block), 1, true);
    let w_lb = run_step(to_spec(left_block), 1, true);
    let w_sb = run_step(to_spec(secant_block), 1, true);
    let w_gp = run_step(to_spec(gauge_polar), 1, false);
    let w_mp = run_step(to_spec(mona_polar), 1, false);
    let w_bs = run_step(to_spec(bidiag_spiked), 2, false);

    for (name, w) in [
        ("bidiag+block", &w_bb),
        ("gauge+block", &w_gb),
        ("left+block", &w_lb),
        ("secant+block", &w_sb),
        ("gauge+polar", &w_gp),
        ("mona+polar", &w_mp),
        ("bidiag+spiked", &w_bs),
    ] {
        assert!(
            w.iter().all(|x| x.is_finite()),
            "non-finite output in {name}"
        );
        assert!(w.iter().any(|x| x.abs() > 1e-4), "zero output in {name}");
    }
    // Distinct metrics / momenta must yield distinct updates.
    assert_ne!(w_bb, w_gb, "bidiag+block must differ from gauge+block");
    assert_ne!(w_lb, w_gb, "left_whiten+block must differ from gauge+block");
    assert_ne!(w_sb, w_gb, "secant+block must differ from ema+block");
    assert_ne!(w_gp, w_mp, "gauge+polar must differ from mona+polar");
}

#[test]
fn test_stageequiv() {
    use crate::lower::tx::{BulkKind, MatrixTx, Metric, Mom, Spectral};

    let leg_base = OptSpec {
        mode: OptMode::Polar,
        expert_opt: ExpertOpt::Auto,
        polar_steps: 5,
        spike_rank: 4,
        strip_width: 8,
        momentum: 0.9,
        secant: 0.0,
        curv_beta: 0.9,
        mona_beta: None,
        decay: 0.0,
        ridge: 1.0e-2,
        ada_ns: false,
        metric_gs: false,
        gemm_dtype: None,
        lr_slot: CTRL_LR as u32,
        stages: None,
    };

    let cases: &[(&str, OptSpec, MatrixTx, u32, bool)] = &[
        (
            "equil_polar",
            leg_base.with_mode(OptMode::EquilPolar),
            MatrixTx::from_spectral(Spectral::Polar { steps: 5 })
                .with_metric(Metric::Bidiag { beta: 0.9 })
                .with_decay(0.0),
            1,
            false,
        ),
        (
            "poly-polar-gauge",
            leg_base.with_mode(OptMode::BlockPolar),
            MatrixTx::from_spectral(Spectral::Block { rank: 4, width: 8 })
                .with_metric(Metric::Gauge)
                .with_decay(0.0),
            1,
            false,
        ),
        (
            "nystrom_left",
            leg_base.with_mode(OptMode::NystromLeft),
            MatrixTx::from_spectral(Spectral::Polar { steps: 5 })
                .with_metric(Metric::Left {
                    rank: 4,
                    beta: 0.9,
                    ridge: 1.0e-2,
                })
                .with_decay(0.0),
            1,
            true,
        ),
        (
            "secant_spiked",
            OptSpec {
                secant: 0.25,
                ada_ns: true,
                ..leg_base.with_mode(OptMode::SecantSpiked)
            },
            MatrixTx::from_spectral(Spectral::Spiked {
                rank: 4,
                bulk: BulkKind::Cut,
            })
            .with_mom(Mom::Secant {
                beta: 0.9,
                alpha: 0.25,
            })
            .with_metric(Metric::Bidiag { beta: 0.9 })
            .with_ada(Some(0.9))
            .with_decay(0.0),
            1,
            false,
        ),
        (
            "col-gamma",
            leg_base.with_mode(OptMode::ColScale),
            MatrixTx::col_gamma(1.0e-2).with_decay(0.0),
            2,
            false,
        ),
        (
            "hadamard_polar",
            leg_base.with_mode(OptMode::HadamardPolar),
            MatrixTx::from_spectral(Spectral::Strip { width: 8 }).with_decay(0.0),
            2,
            false,
        ),
        (
            "spiked_polar",
            leg_base.with_mode(OptMode::SpikedPolar),
            MatrixTx::from_spectral(Spectral::Spiked {
                rank: 4,
                bulk: BulkKind::Floor,
            })
            .with_decay(0.0),
            2,
            false,
        ),
    ];

    for &(name, legacy, staged, batch, with_acts) in cases {
        let w_leg = run_step(legacy, batch, with_acts);
        let w_stg = run_step(
            staged.to_optspec(ExpertOpt::Auto, CTRL_LR as u32, None),
            batch,
            with_acts,
        );
        assert_eq!(w_leg.len(), w_stg.len(), "{name}: length mismatch");
        for (i, (a, b)) in w_leg.iter().zip(&w_stg).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "{name} mismatch at {i}: legacy={a} vs staged={b}"
            );
        }
    }
}
