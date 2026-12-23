use super::*;
use crate::ops;
use crate::plan::{PlanBuilder, Sharding};
use semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

#[test]
fn cpu_chain() {
    let (m, n, k) = (4u32, 4u32, 4u32);
    let vx = ViewSpec::contiguous(&[u64::from(m), u64::from(k)], 4).unwrap();
    let vw = ViewSpec::contiguous(&[u64::from(k), u64::from(n)], 4).unwrap();
    let vg = ViewSpec::contiguous(&[u64::from(k)], 4).unwrap();
    let vy = ViewSpec::contiguous(&[u64::from(m), u64::from(n)], 4).unwrap();
    let vs = ViewSpec::contiguous(&[u64::from(m)], 4).unwrap();

    let (b, x_id) =
        PlanBuilder::new("cpu_chain").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
    let (b, g_id) = b.persistent(BlockLayout::f32(), vg, Sharding::Replicated);
    let (b, w_id) = b.persistent(BlockLayout::f32(), vw, Sharding::Replicated);
    let (b, t_id) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
    let (b, out0) = b.persistent(BlockLayout::f32(), vy, Sharding::Replicated);
    let (b, out1) = b.linear(out0).unwrap();
    let (b, ss_id) = b.scratch(BlockLayout::f32(), vs, ArenaLane::Compute);
    let (b, xn_id) = b.scratch(BlockLayout::f32(), vx, ArenaLane::Compute);
    let (b, pred_id) = b.scratch(BlockLayout::f32(), vy, ArenaLane::Compute);

    let plan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "rms_norm",
                spec_idx: 0,
                dims: vec![("m", m), ("n", k)],
                scalars: vec![1.0 / (k as f32), 1.0e-5],
            },
            reads: vec![x_id, g_id],
            writes: vec![ss_id, xn_id],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "bgemm_nn",
                spec_idx: 1,
                dims: vec![("batch", 1), ("m", m), ("n", n), ("k", k)],
                scalars: vec![1.0],
            },
            reads: vec![xn_id, w_id],
            writes: vec![pred_id],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "huber_loss",
                spec_idx: 2,
                dims: vec![("m", m), ("n", n)],
                scalars: vec![1.0],
            },
            reads: vec![pred_id, t_id],
            writes: vec![out1],
            lane: ArenaLane::Compute,
            barrier: true,
        })
        .compile()
        .unwrap();

    let sched = TileSchedule::default();
    let specs = vec![
        (ops::rms_norm(), sched),
        (ops::bgemm(false, false, false, sched), sched),
        (ops::huber_loss(), sched),
    ];
    let mut state = State::new(Cpu, plan, &specs, Vec::new()).unwrap();

    let x_data = [1.0f32; 16];
    let g_data = [1.0f32; 4];
    let w_data = [
        1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let t_data = [0.0f32; 16];
    let pack = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    state.write_val(x_id, &pack(&x_data)).unwrap();
    state.write_val(g_id, &pack(&g_data)).unwrap();
    state.write_val(w_id, &pack(&w_data)).unwrap();
    state.write_val(t_id, &pack(&t_data)).unwrap();

    let state = state.run().unwrap();
    assert_eq!(state.step(), 1);
    let mut raw = vec![0u8; 64];
    state.read_val(out0, &mut raw).unwrap();
    let loss: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    for v in loss {
        assert!(
            (v - 0.5).abs() < 1.0e-4,
            "expected Huber(1.0, 0.0) ~= 0.5, got {v}"
        );
    }
}

#[test]
fn val_bounds() {
    let v1 = ViewSpec::contiguous(&[1], 4).unwrap();
    let v4 = ViewSpec::contiguous(&[4], 4).unwrap();
    let (b, a) =
        PlanBuilder::new("bounds").persistent(BlockLayout::f32(), v1, Sharding::Replicated);
    let (b, c_id) = b.persistent(BlockLayout::f32(), v4, Sharding::Replicated);
    let (b, c1) = b.linear(c_id).unwrap();
    let plan = b
        .step(PlanStep {
            op: PlanOp::Kernel {
                name: "axpby",
                spec_idx: 0,
                dims: vec![("m", 1), ("n", 4)],
                scalars: vec![2.0, 0.0, 1.0],
            },
            reads: vec![c_id, c_id],
            writes: vec![c1],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .compile()
        .unwrap();
    let specs = vec![(ops::axpby(), TileSchedule::default())];
    let mut st = State::new(Cpu, plan, &specs, Vec::new()).unwrap();
    st.write_f32(a, &[7.0]).unwrap();
    st.write_f32(c_id, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    // Oversized write/read on `a` (4 B) must fail without corrupting
    // `c_id`.
    assert!(st.write_f32(a, &[9.0, 9.0]).is_err());
    assert!(st.read_f32(a, 2).is_err());
    assert_eq!(st.read_f32(c_id, 4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    // `run_prefix(0)` runs zero steps and leaves `step() == 0` and `c_id`
    // unchanged.
    st = st.run_prefix(0).unwrap();
    assert_eq!(st.step(), 0);
    assert_eq!(st.read_f32(c_id, 4).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert!(st.run_prefix(2).is_err());
}
