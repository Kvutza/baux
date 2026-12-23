use crate::plan::*;
use semantics::arena::{ArenaLane, BlockLayout, ViewSpec};
#[test]
fn plan_repeat() {
    use crate::target::{Cpu, State};
    use crate::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf, sp};

    let n = 16u32;
    let view = ViewSpec::contiguous(&[u64::from(n)], 4).unwrap();
    let d_n = Dim::Sym("n");
    let spec_a = KernelSpec {
        name: "step_a",
        dims: vec!["n"],
        bufs: vec![
            buf("x", DType::F32, Shape::Vec(d_n), Access::Read),
            buf("tmp", DType::F32, Shape::Vec(d_n), Access::Write),
        ],
        scalars: vec![sp("a"), sp("b")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: d_n,
            stores: vec![(1, Expr::fma(Expr::mat(0), Expr::param(0), Expr::param(1)))],
        },
    };
    let spec_b = KernelSpec {
        name: "step_b",
        dims: vec!["n"],
        bufs: vec![
            buf("tmp", DType::F32, Shape::Vec(d_n), Access::Read),
            buf("x", DType::F32, Shape::Vec(d_n), Access::Write),
        ],
        scalars: vec![sp("c")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: d_n,
            stores: vec![(1, Expr::mul(Expr::mat(0), Expr::param(0)))],
        },
    };

    let mk_a = |x: ValId, tmp: ValId, barrier: bool| PlanStep {
        op: PlanOp::Kernel {
            name: "step_a",
            spec_idx: 0,
            dims: vec![("n", n)],
            scalars: vec![0.99, 0.05],
        },
        reads: vec![x],
        writes: vec![tmp],
        lane: ArenaLane::Compute,
        barrier,
    };
    let mk_b = |tmp: ValId, x: ValId, barrier: bool| PlanStep {
        op: PlanOp::Kernel {
            name: "step_b",
            spec_idx: 1,
            dims: vec![("n", n)],
            scalars: vec![1.005],
        },
        reads: vec![tmp],
        writes: vec![x],
        lane: ArenaLane::Compute,
        barrier,
    };

    // 1. Missing wrap-around barrier rejected.
    let (b, x) =
        PlanBuilder::new("bad_wrap").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, tmp) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let bad_wrap = b.step(PlanStep {
        op: PlanOp::Repeat {
            name: "iter",
            trips: 64,
            body: vec![mk_a(x, tmp, false), mk_b(tmp, x, true)],
        },
        reads: vec![],
        writes: vec![],
        lane: ArenaLane::Compute,
        barrier: false,
    });
    assert!(bad_wrap.compile().is_err());

    // 2. Missing intra-trip barrier rejected.
    let (b, x) =
        PlanBuilder::new("bad_intra").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, tmp) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let bad_intra = b.step(PlanStep {
        op: PlanOp::Repeat {
            name: "iter",
            trips: 64,
            body: vec![mk_a(x, tmp, true), mk_b(tmp, x, false)],
        },
        reads: vec![],
        writes: vec![],
        lane: ArenaLane::Compute,
        barrier: false,
    });
    assert!(bad_intra.compile().is_err());

    // 3. Valid O(1)-step Repeat { trips: 64 } vs 64x unrolled plan (bit-exact!).
    let (b, x_rep) =
        PlanBuilder::new("rep64").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (b, tmp_rep) = b.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    let plan_rep = b
        .step(PlanStep {
            op: PlanOp::Repeat {
                name: "iter64",
                trips: 64,
                body: vec![mk_a(x_rep, tmp_rep, true), mk_b(tmp_rep, x_rep, true)],
            },
            reads: vec![],
            writes: vec![],
            lane: ArenaLane::Compute,
            barrier: false,
        })
        .compile()
        .unwrap();
    assert_eq!(plan_rep.steps.len(), 1);
    assert!(plan_rep.slot_of(tmp_rep).is_some());

    let (bu, x_unr) =
        PlanBuilder::new("unr64").persistent(BlockLayout::f32(), view, Sharding::Replicated);
    let (mut bu, tmp_unr) = bu.scratch(BlockLayout::f32(), view, ArenaLane::Compute);
    for _ in 0..64 {
        bu = bu
            .step(mk_a(x_unr, tmp_unr, true))
            .step(mk_b(tmp_unr, x_unr, true));
    }
    let plan_unr = bu.compile().unwrap();
    assert_eq!(plan_unr.steps.len(), 128);

    let specs = [
        (spec_a, TileSchedule::default()),
        (spec_b, TileSchedule::default()),
    ];
    let init: Vec<f32> = (0..n).map(|i| (i as f32) * 0.1 - 0.5).collect();

    let mut st_rep = State::new(Cpu, plan_rep, &specs, Vec::new()).unwrap();
    st_rep.write_f32(x_rep, &init).unwrap();
    let st_rep = st_rep.run().unwrap();
    let got_rep = st_rep.read_f32(x_rep, n as usize).unwrap();

    let mut st_unr = State::new(Cpu, plan_unr, &specs, Vec::new()).unwrap();
    st_unr.write_f32(x_unr, &init).unwrap();
    let st_unr = st_unr.run().unwrap();
    let got_unr = st_unr.read_f32(x_unr, n as usize).unwrap();

    for (a, b) in got_rep.iter().zip(&got_unr) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
