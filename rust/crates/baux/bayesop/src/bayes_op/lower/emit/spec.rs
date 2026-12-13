//! Shared SSA lowering primitives: `SpecBag`, `CastCache`, views, step builder,
//! and matrix transpose specs.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use baux_ir::ops;
use baux_ir::plan::{PlanStep, ValId};
use baux_ir::uop::{Access, DType, Dim, Expr, KernelSpec, Pattern, Shape, TileSchedule, buf};
use baux_semantics::arena::ViewSpec;

/// Boolean flag alias preserving 3-flag call-site compatibility on
/// `SpecBag::gemm`.
pub(crate) type Flag = bool;

/// Maps `(source_val, target_dtype, transposed)` to its cached low-precision
/// scratch buffer so a shared tensor is cast/transposed at most once per plan.
pub(crate) type CastCache = BTreeMap<(ValId, DType, bool), ValId>;

pub(crate) fn make_view(dims: &[u64], label: &str) -> Result<ViewSpec, String> {
    ViewSpec::contiguous(dims, 4)
        .ok_or_else(|| format!("invalid f32/u32 view for {label}: dims={dims:?}"))
}

pub(crate) fn kstep(
    name: &'static str,
    spec_idx: usize,
    dims: Vec<(&'static str, u32)>,
    scalars: Vec<f32>,
    reads: Vec<ValId>,
    writes: Vec<ValId>,
    barrier: bool,
) -> PlanStep {
    PlanStep::kernel(name, spec_idx, dims, scalars, reads, writes, barrier)
}

/// Pure interning registry mapping `(KernelSpec, TileSchedule)` pairs to dense
/// kernel spec indices (`SpecBag`). Shared across all lowering modules.
#[derive(Clone, Debug, Default)]
pub(crate) struct SpecBag {
    pub(crate) items: Vec<(KernelSpec, TileSchedule)>,
}

impl SpecBag {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self { items: Vec::new() }
    }

    #[must_use]
    pub(crate) fn intern(mut self, mut spec: KernelSpec, sched: TileSchedule) -> (Self, usize) {
        spec.schedule = sched.keep_hint(spec.schedule.hint);
        if let Some(pos) = self
            .items
            .iter()
            .position(|(s, sc)| s.name == spec.name && *sc == sched)
        {
            return (self, pos);
        }
        let idx = self.items.len();
        self.items.push((spec, sched));
        (self, idx)
    }

    #[must_use]
    pub(crate) fn sched(self, spec: KernelSpec, sched: TileSchedule) -> (Self, usize) {
        self.intern(spec, sched)
    }

    #[must_use]
    pub(crate) fn def(self, spec: KernelSpec) -> (Self, usize) {
        let sched = spec.schedule;
        self.intern(spec, sched)
    }

    #[must_use]
    pub(crate) fn gemm(self, ta: bool, tb: bool, acc: Flag, sched: TileSchedule) -> (Self, usize) {
        self.intern(ops::bgemm(ta, tb, acc, sched), sched)
    }
}

/// Transposes `src: [m, n]` into `dst: [n, m]`.
#[must_use]
pub fn mat_flip() -> KernelSpec {
    let (n, m) = (Dim::Sym("n"), Dim::Sym("m"));
    let idx = Expr::fma(Expr::Col, Expr::dim(n), Expr::Row);
    KernelSpec {
        name: "mat_flip",
        dims: vec!["n", "m"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(m, n), Access::Read),
            buf("dst", DType::F32, Shape::Mat(n, m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: n,
            cols: m,
            stores: vec![(1, Expr::load(0, idx))],
        },
    }
}

/// Batched transpose `[batch * m, n]` -> `[batch * n, m]` using precomputed
/// row batch indices `b_idx[row] = row / n`.
#[must_use]
pub fn mat_bflip() -> KernelSpec {
    let (bn, bm, m, n) = (Dim::Sym("bn"), Dim::Sym("bm"), Dim::Sym("m"), Dim::Sym("n"));
    let b = Expr::load(1, Expr::Row);
    let r = Expr::sub(Expr::Row, Expr::mul(b.clone(), Expr::dim(n)));
    let idx = Expr::fma(Expr::fma(b, Expr::dim(m), Expr::Col), Expr::dim(n), r);
    KernelSpec {
        name: "mat_bflip",
        dims: vec!["bn", "bm", "m", "n"],
        bufs: vec![
            buf("src", DType::F32, Shape::Mat(bm, n), Access::Read),
            buf("b_idx", DType::U32, Shape::Vec(bn), Access::Read),
            buf("dst", DType::F32, Shape::Mat(bn, m), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: bn,
            cols: m,
            stores: vec![(2, Expr::load(0, idx))],
        },
    }
}
