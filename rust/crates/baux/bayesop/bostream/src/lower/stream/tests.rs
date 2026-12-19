#![allow(unused_imports)]
use crate::lower::dense::{attn_pack, attn_unpack, dqkv_join, prox_fwd, swiglu_fwd, swiglu_pull};
use crate::lower::emit::{CastCache, SpecBag, kstep, make_view, mat_flip};
use crate::lower::kacz::{KaczSpec, PullMode, emit_kacz, rotate_rows, row_gather};
use crate::lower::moe_ops::{exp_tile, moe_bcast, moe_pack, moe_sum};
use crate::lower::opt_ops::{col_sqema, gated_norm, gated_polya, norm_grad, vec_sum};
use crate::lower::pisa::{
    PisaSlots, alloc_pisa, chunk_bs, kv_split, q_split, write_pisa, write_yarn,
};
use crate::lower::pisa::{
    WinPisa, blk_kmean, blk_qmean, blk_tables, col_gather, dkv_cur, dkv_past, grad_accum,
    phase_diff, quest_route, scale_mat, stream_guard, stream_pisa, win_pack,
};
use crate::lower::readout::{
    MhcCfg, RMS_EPS, ShortSlots, SplitRng, alloc_shortlist, logit_offset, sample_shortlist,
    shortlist_dims, write_shortlist,
};
use crate::lower::routed::{
    DenseSlots, KaczFlag, MoeSlots, alloc_dense, alloc_moe, build_route, init_dense, init_moe,
    write_route,
};
use crate::lower::update::emit_matstep;
use ::belief::belief::{self, ProxKind};
use ::executor::target::{
    CTRL_ACC, CTRL_BETA, CTRL_DECAY, CTRL_ELR, CTRL_LEN, CTRL_LR, CTRL_PHASE, CTRL_RIDGE,
    CTRL_SCALE, State, Target,
};
use ::ops::ops;
use ::plan::plan::{CompiledPlan, PlanBuilder, Sharding, ValId};
use ::uop::uop::{KernelSpec, TileSchedule};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::arena::{ArenaLane, BlockLayout};
use semantics::bayes_op::model::ModelConfig;

use super::*;
use ::executor::target::Cpu;
use ::msl::metal;
use ::plan::plan::Ownership;
use ::tileir::tileir::{TILEIR_MAGIC, TileIrVersion, decode_header, emit_aligned};
use ::uop::uop::DType;
use semantics::bayes_op::model::{HeadKind, YarnConfig};

fn check_emit(specs: &[(KernelSpec, TileSchedule)]) {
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
fn stream_train() {
    let chunk_rows = 8u32;
    let model_4 = ModelConfig {
        d_model: 16,
        layers: 2,
        kv_anchors: 2,
        q_heads: 4,
        kv_heads: 2,
        head_dim: 4,
        ffn_width: 16,
        experts: 4,
        top_k: 2,
        context: 4 * chunk_rows,
        chunk_rows,
        yarn: YarnConfig::for_context(8, 32, 10_000.0),
        head: HeadKind::UniformNegs {
            vocab: 128,
            negs: 8,
        },
        arch: Default::default(),
    };
    let cfg = MhcCfg::default().with_prox(ProxKind::Clamp);
    let sp = lower_stream(&model_4, cfg, TileSchedule::default()).expect("lower_stream 4");
    assert_eq!(sp.plan.name, "stream_moe");

    // Verify `O(chunk_rows)` bounded scratch arena invariance: scaling from
    // 4 chunks (`context = 32`) to 256 chunks (`context = 2048`) and full
    // `1M` context (`256 x 4096 = 1_048_576`) keeps `scratch_bytes()`
    // strictly invariant with respect to `num_chunks` / `context`.
    let mut model_256 = model_4.clone();
    model_256.context = 256 * chunk_rows;
    let sp_256 = lower_stream(&model_256, cfg, TileSchedule::default()).expect("lower_stream 256");
    assert_eq!(
        sp.plan.scratch_bytes(),
        sp_256.plan.scratch_bytes(),
        "scratch arena must be strictly O(chunk_rows), invariant to num_chunks"
    );

    let model_1m = ModelConfig::context_1m(
        64,
        HeadKind::UniformNegs {
            vocab: 4096,
            negs: 8,
        },
    );
    let mut model_8k = model_1m.clone();
    model_8k.context = 2 * model_1m.chunk_rows;
    let sp_1m = lower_stream(&model_1m, cfg, TileSchedule::default()).expect("lower_stream 1M");
    let sp_8k = lower_stream(&model_8k, cfg, TileSchedule::default()).expect("lower_stream 8K");
    assert_eq!(
        sp_1m.plan.scratch_bytes(),
        sp_8k.plan.scratch_bytes(),
        "1M-context (256x4096) scratch bytes must equal 2-chunk (2x4096) scratch bytes"
    );

    for val in &sp_256.plan.values {
        if matches!(val.ownership, Ownership::Scratch) {
            let dims = &val.view.dims[..usize::from(val.view.rank)];
            assert!(
                !dims.contains(&u64::from(model_256.context)),
                "O(context) scratch tensor forbidden in StreamPlan: {val:?}"
            );
        }
    }

    // Verify Metal 4 MSL + Hopper sm_90 CUDA TileIR V13.3 bytecode emission
    // on every kernel in the streaming plan.
    check_emit(&sp.specs);

    // Execute 6 full 4-chunk forward + reverse cross-chunk `dkv` pullback
    // training steps on `State<Cpu>` and verify strictly finite decreasing
    // loss and exact `0.0` `dkv` cache cleanup after every step.
    let mut st = State::new(Cpu, sp.plan.clone(), &sp.specs, Vec::new()).expect("state");
    sp.init_stream(&mut st, 77, 0.08, 0.22)
        .expect("init_stream");

    let ctx = model_4.context as usize;
    let tokens: Vec<u32> = (0..ctx as u32).map(|i| (i * 7 + 3) % 128).collect();
    let labels: Vec<u32> = (0..ctx as u32).map(|i| (i * 7 + 11) % 128).collect();

    let mut losses = Vec::with_capacity(6);
    for step in 0..6u64 {
        let (ns, loss) = sp
            .step_stream(st, &tokens, &labels, 900 + step * 17)
            .expect("step_stream");
        st = ns;
        assert!(
            loss.is_finite(),
            "non-finite streaming sparse-MoE loss at step {step}: {loss}"
        );
        losses.push(loss);
    }

    let kw = (model_4.kv_heads * model_4.head_dim) as usize;
    for lyr in &sp.slots.layers {
        let dk = st.read_f32(lyr.dk_cache, kw * ctx).expect("read dk_cache");
        let dv = st.read_f32(lyr.dv_cache, kw * ctx).expect("read dv_cache");
        assert!(
            dk.iter().all(|&v| v == 0.0) && dv.iter().all(|&v| v == 0.0),
            "reverse dkv cache must return cleanly to 0.0 after chunk 0"
        );
    }

    assert!(
        losses[5] < losses[0] - 0.20,
        "expected 4-chunk streaming sparse-MoE loss decrease over 6 steps: {losses:?}"
    );
    for w in losses.windows(2) {
        assert!(
            w[1] < w[0],
            "expected strictly decreasing 4-chunk streaming loss across 6 steps: {losses:?}"
        );
    }
}

fn run_mean(spec: KernelSpec, heads: u32, t: u32, bs: u32, hd: u32, seed: u64) {
    let q_blocks = (t / bs).max(1);
    let ht = heads * t;
    let hbs = heads * bs;
    let (blk_off, red_off) = blk_tables(heads, t, bs);
    let inv_cnt = 1.0f32 / (hbs as f32);

    let v_x = make_view(&[u64::from(ht), u64::from(hd)], "bm_x").unwrap();
    let v_bo = make_view(&[u64::from(q_blocks)], "bm_bo").unwrap();
    let v_ro = make_view(&[u64::from(hbs)], "bm_ro").unwrap();
    let v_out = make_view(&[u64::from(q_blocks), u64::from(hd)], "bm_out").unwrap();

    let (b, s_x) =
        PlanBuilder::new("blk_mean_test").persistent(BlockLayout::f32(), v_x, Sharding::Replicated);
    let (b, s_bo) = b.persistent(BlockLayout::f32(), v_bo, Sharding::Replicated);
    let (b, s_ro) = b.persistent(BlockLayout::f32(), v_ro, Sharding::Replicated);
    let (b, s_out) = b.persistent(BlockLayout::f32(), v_out, Sharding::Replicated);
    let (b, s_out1) = b.linear(s_out).unwrap();
    let b = b.step(kstep(
        spec.name,
        0,
        vec![("qb", q_blocks), ("hbs", hbs), ("hd", hd), ("ht", ht)],
        vec![inv_cnt],
        vec![s_x, s_bo, s_ro],
        vec![s_out1],
        false,
    ));
    let plan = b.compile().unwrap();
    let specs = vec![(spec, TileSchedule::default())];
    let mut st = State::new(Cpu, plan, &specs, Vec::new()).unwrap();

    let (_, x_data) = SplitRng(seed).normals((ht * hd) as usize, 1.0);
    st.write_f32(s_x, &x_data).unwrap();
    st.write_u32(s_bo, &blk_off).unwrap();
    st.write_u32(s_ro, &red_off).unwrap();
    st = st.run().unwrap();

    let got = st.read_f32(s_out, (q_blocks * hd) as usize).unwrap();
    for qb in 0..q_blocks {
        for d in 0..hd {
            let mut acc = 0.0f64;
            for h in 0..heads {
                for off in 0..bs {
                    let row = (h * t + qb * bs + off) as usize;
                    acc += f64::from(x_data[row * (hd as usize) + (d as usize)]);
                }
            }
            let expected = (acc / f64::from(hbs)) as f32;
            let actual = got[(qb * hd + d) as usize];
            assert!(
                (actual - expected).abs() < 1.0e-5,
                "blk_mean mismatch at qb={qb} d={d}: got={actual} expected={expected}"
            );
        }
    }
}

#[test]
fn test_blkmean() {
    let km = blk_kmean();
    let qm = blk_qmean();
    let mut km_bf = km.clone();
    km_bf.name = "blk_kmean_bf";
    km_bf.bufs[0].dtype = DType::Bf16;
    let mut qm_bf = qm.clone();
    qm_bf.name = "blk_qmean_bf";
    qm_bf.bufs[0].dtype = DType::Bf16;
    let mut km_h16 = km.clone();
    km_h16.name = "blk_kmean_h16";
    km_h16.bufs[0].dtype = DType::F16;

    check_emit(&[
        (km.clone(), TileSchedule::default()),
        (qm.clone(), TileSchedule::default()),
        (km_bf, TileSchedule::default()),
        (qm_bf, TileSchedule::default()),
        (km_h16, TileSchedule::default()),
    ]);

    // Standard GQA dimensions (`kvh = 2`, `qh = 8`, `t = 32`, `bs = 4`, `hd = 16`).
    run_mean(km.clone(), 2, 32, 4, 16, 0x1111_2222);
    run_mean(qm.clone(), 8, 32, 4, 16, 0x3333_4444);
    // Equal runtime dims (`q_blocks == hd == 4`) and `bs == 1` edge case.
    run_mean(km, 3, 16, 4, 4, 0x5555_6666);
    run_mean(qm, 2, 4, 1, 4, 0x7777_8888);
}

fn synth_vecs(rows: usize, hd: usize, seed: u64) -> Vec<f32> {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = vec![0.0f32; rows * hd];
    for v in &mut out {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let u = ((x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32) / 16_777_216.0;
        *v = (u * 2.0 - 1.0) * 0.2;
    }
    out
}

fn find_win(wp: &WinPisa, pblk: u32, bs: u32) -> Option<u32> {
    let q_blocks = (wp.win_ids.len() as u32) / bs.max(1);
    for wi in 0..q_blocks {
        let at = (wi * bs) as usize;
        if wp.win_cnt[at] == 1 && wp.win_ids[at] == pblk * bs {
            for off in 0..bs {
                let i = (wi * bs + off) as usize;
                assert_eq!(wp.win_cnt[i], 1);
                assert_eq!(wp.win_ids[i], pblk * bs + off);
            }
            return Some(wi);
        }
    }
    None
}

fn check_pisa(wp: &WinPisa, chunk_idx: u32, chunk_rows: u32, bs: u32, sel_k: u32) {
    let q_blocks = (chunk_rows / bs.max(1)).max(1);
    let past_tokens = chunk_idx.saturating_mul(chunk_rows);
    assert_eq!(wp.win_ids.len(), chunk_rows as usize);
    assert_eq!(wp.win_cnt.len(), chunk_rows as usize);
    assert_eq!(wp.sel.len(), (q_blocks * sel_k) as usize);
    assert_eq!(wp.cnt.len(), q_blocks as usize);

    if chunk_idx == 0 {
        assert!(wp.win_cnt.iter().all(|&c| c == 0));
    } else {
        let mut active = Vec::new();
        for i in 0..chunk_rows as usize {
            assert!(
                wp.win_ids[i] < past_tokens,
                "win_ids[{i}]={} >= past_tokens={past_tokens}",
                wp.win_ids[i]
            );
            if wp.win_cnt[i] == 1 {
                active.push(wp.win_ids[i]);
            }
        }
        active.sort_unstable();
        for w in active.windows(2) {
            assert!(w[0] < w[1], "duplicate active win_ids entry {}", w[0]);
        }
        assert!(
            find_win(wp, 0, bs).is_some(),
            "sink block 0 missing from win_ids"
        );
        let past_total = chunk_idx * q_blocks;
        if past_total > 1 && q_blocks >= 2 {
            assert!(
                find_win(wp, past_total - 1, bs).is_some(),
                "immediate boundary block {} missing from win_ids",
                past_total - 1
            );
        }
    }

    for qb in 0..q_blocks {
        let c = wp.cnt[qb as usize];
        assert!(c <= sel_k, "cnt[{qb}]={c} > sel_k={sel_k}");
        let row = &wp.sel[(qb * sel_k) as usize..(qb * sel_k + c) as usize];
        let self_blk = q_blocks + qb;
        assert!(
            row.contains(&self_blk),
            "query block {qb} missing self block {self_blk}: {row:?}"
        );
        for &blk in row {
            assert!(
                blk < 2 * q_blocks,
                "query block {qb} selected OOB block {blk} >= {}",
                2 * q_blocks
            );
            if blk >= q_blocks {
                assert!(
                    blk <= self_blk,
                    "non-causal local block {blk} > {self_blk} for qb={qb}"
                );
            } else {
                let at = (blk * bs) as usize;
                assert_eq!(
                    wp.win_cnt[at], 1,
                    "query block {qb} selected inactive past window block {blk}"
                );
            }
        }
        for w in row.windows(2) {
            assert!(
                w[0] < w[1],
                "unsorted or duplicate sel entries for qb={qb}: {row:?}"
            );
        }
    }
}

#[test]
fn test_pisaneedle() {
    let bs = 64u32;
    let hd = 64u32;
    let sel_k = 8u32;

    // 1. Chunk 0 must match static causal local selection bit-for-bit.
    let q0 = synth_vecs(64, hd as usize, 101);
    let wp0 = quest_route(&q0, &[], 0, 4096, bs, sel_k, hd);
    assert_eq!(wp0, stream_pisa(0, 4096, bs, sel_k));
    check_pisa(&wp0, 0, 4096, bs, sel_k);

    // 2. Exact path (`past_total = 1024 <= 2048`, 16 chunks x 64 blocks).
    let (chunk_idx, chunk_rows) = (16u32, 4096u32);
    let q_blocks = chunk_rows / bs;
    let past_total = (chunk_idx * q_blocks) as usize;
    let mut q_blk = synth_vecs(q_blocks as usize, hd as usize, 202);
    let mut k_blk = synth_vecs(past_total, hd as usize, 303);
    let needle_p = 37usize;
    let needle_qb = 5usize;
    for d in 0..hd as usize {
        let v = if d % 4 == 0 { 1.0f32 } else { -0.25f32 };
        k_blk[needle_p * (hd as usize) + d] = v;
        q_blk[needle_qb * (hd as usize) + d] = v;
    }

    let stat = stream_pisa(chunk_idx, chunk_rows, bs, sel_k);
    assert!(
        find_win(&stat, needle_p as u32, bs).is_none(),
        "static stream_pisa unexpectedly included needle block {needle_p}"
    );

    let wp = quest_route(&q_blk, &k_blk, chunk_idx, chunk_rows, bs, sel_k, hd);
    check_pisa(&wp, chunk_idx, chunk_rows, bs, sel_k);
    let wi = find_win(&wp, needle_p as u32, bs)
        .expect("quest_route (exact) must pack needle block 37 into win_ids");
    let row5 = &wp.sel
        [needle_qb * (sel_k as usize)..needle_qb * (sel_k as usize) + (wp.cnt[needle_qb] as usize)];
    assert!(
        row5.contains(&wi),
        "quest_route (exact) must route qb=5 to needle window slot {wi}: {row5:?}"
    );
    // Local context preservation: at `sel_k = 8`, `qb = 5` keeps all 6 local
    // blocks (`q_blocks + 0..=5`), and `qb = 20` keeps 6 local blocks (`15..=20`).
    for lb in 0..=5u32 {
        assert!(row5.contains(&(q_blocks + lb)));
    }
    let row20 = &wp.sel[20 * (sel_k as usize)..20 * (sel_k as usize) + (wp.cnt[20] as usize)];
    for lb in 15..=20u32 {
        assert!(row20.contains(&(q_blocks + lb)));
    }

    // 3. Hierarchical Quest-box path (`past_total = 4096 > 2048`, 16 chunks x 256
    //    blocks).
    let (h_chunk, h_rows) = (16u32, 16_384u32);
    let h_qb = (h_rows / bs) as usize;
    let h_past = (h_chunk as usize) * h_qb;
    let mut h_q = synth_vecs(h_qb, hd as usize, 404);
    let mut h_k = synth_vecs(h_past, hd as usize, 505);
    for d in 0..hd as usize {
        let v = if d % 4 == 1 { 1.0f32 } else { -0.25f32 };
        h_k[needle_p * (hd as usize) + d] = v;
        h_q[needle_qb * (hd as usize) + d] = v;
    }
    let stat_h = stream_pisa(h_chunk, h_rows, bs, sel_k);
    assert!(find_win(&stat_h, needle_p as u32, bs).is_none());
    let wp_h = quest_route(&h_q, &h_k, h_chunk, h_rows, bs, sel_k, hd);
    check_pisa(&wp_h, h_chunk, h_rows, bs, sel_k);
    let wi_h = find_win(&wp_h, needle_p as u32, bs)
        .expect("quest_route (hierarchical 4096) must pack needle block 37 into win_ids");
    let h_row5 = &wp_h.sel[needle_qb * (sel_k as usize)
        ..needle_qb * (sel_k as usize) + (wp_h.cnt[needle_qb] as usize)];
    assert!(
        h_row5.contains(&wi_h),
        "quest_route (hierarchical 4096) must route qb=5 to needle slot {wi_h}: {h_row5:?}"
    );

    // 4. 1M-context scale benchmark (`q_blocks = 1024, past_total = 15360, hd =
    //    64`).
    let (m_chunk, m_rows) = (15u32, 65_536u32);
    let m_qb = (m_rows / bs) as usize;
    let m_past = (m_chunk as usize) * m_qb;
    assert_eq!((m_qb, m_past), (1024, 15_360));
    let mut m_q = synth_vecs(m_qb, hd as usize, 606);
    let mut m_k = synth_vecs(m_past, hd as usize, 707);
    let far_p = 12_345usize;
    let far_qb = 500usize;
    for d in 0..hd as usize {
        let v1 = if d % 4 == 2 { 1.0f32 } else { -0.2f32 };
        let v2 = if d % 4 == 3 { 1.0f32 } else { -0.2f32 };
        m_k[needle_p * (hd as usize) + d] = v1;
        m_q[needle_qb * (hd as usize) + d] = v1;
        m_k[far_p * (hd as usize) + d] = v2;
        m_q[far_qb * (hd as usize) + d] = v2;
    }
    // Warmup + timed steady-state measurement.
    let wp_m = quest_route(&m_q, &m_k, m_chunk, m_rows, bs, sel_k, hd);
    let t0 = std::time::Instant::now();
    let runs = 5u32;
    let mut last = wp_m;
    for _ in 0..runs {
        last = quest_route(&m_q, &m_k, m_chunk, m_rows, bs, sel_k, hd);
    }
    let ms = t0.elapsed().as_secs_f64() * 1_000.0 / f64::from(runs);
    std::eprintln!("quest_route 1M (q_blocks=1024, past_total=15360, hd=64): {ms:.3} ms/call");
    check_pisa(&last, m_chunk, m_rows, bs, sel_k);

    let wi_m1 = find_win(&last, needle_p as u32, bs)
        .expect("quest_route (1M) must pack needle block 37 into win_ids");
    let wi_m2 = find_win(&last, far_p as u32, bs)
        .expect("quest_route (1M) must pack far needle block 12345 into win_ids");
    let m_row5 = &last.sel[needle_qb * (sel_k as usize)
        ..needle_qb * (sel_k as usize) + (last.cnt[needle_qb] as usize)];
    let m_row500 = &last.sel
        [far_qb * (sel_k as usize)..far_qb * (sel_k as usize) + (last.cnt[far_qb] as usize)];
    assert!(m_row5.contains(&wi_m1), "qb=5 missed needle 37 at 1M scale");
    assert!(
        m_row500.contains(&wi_m2),
        "qb=500 missed needle 12345 at 1M scale"
    );
}

#[test]
fn test_streamnat() {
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
        chunk_rows: 8,
        yarn: YarnConfig::for_context(8, 16, 10_000.0),
        head: HeadKind::UniformNegs { vocab: 64, negs: 8 },
        arch: Default::default(),
    };
    let mut cfg = MhcCfg::default();
    cfg.pull = PullMode::Eki;
    let err = lower_stream(&model, cfg, TileSchedule::default()).unwrap_err();
    assert!(
        err.contains("PullMode::Eki is unsupported in bostream"),
        "unexpected error: {err}"
    );
}
