//! Linear FBIP lowering context (`LowerCtx`).

use alloc::string::String;
use alloc::vec::Vec;

use super::gemm::{GemmCall, gemm_bf, gemm_step};
use super::spec::{CastCache, SpecBag, kstep, make_view};
use baux_ir::plan::{PlanBuilder, Sharding, ValId};
use baux_ir::uop::{DType, KernelSpec, TileSchedule};
use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

/// Allocates `N` replicated FP32 persistent slots in one linear pass.
#[must_use]
pub(crate) fn pers_many<const N: usize>(
    b: PlanBuilder,
    views: [ViewSpec; N],
) -> (PlanBuilder, [ValId; N]) {
    let mut cur = Some(b);
    let ids = views.map(|v| {
        let (nb, id) = cur.take().expect("pers_many builder").persistent(
            BlockLayout::f32(),
            v,
            Sharding::Replicated,
        );
        cur = Some(nb);
        id
    });
    (cur.expect("pers_many builder"), ids)
}

/// Linear FBIP lowering context bundling `PlanBuilder`, `SpecBag`, `CastCache`,
/// and hardware GEMM dispatch settings.
pub(crate) struct LowerCtx {
    pub(crate) b: PlanBuilder,
    pub(crate) bag: SpecBag,
    pub(crate) casts: CastCache,
    pub(crate) sched: TileSchedule,
    pub(crate) gemm_dt: Option<DType>,
}

impl LowerCtx {
    #[must_use]
    pub(crate) fn new(
        b: PlanBuilder,
        bag: SpecBag,
        casts: CastCache,
        sched: TileSchedule,
        gemm_dt: Option<DType>,
    ) -> Self {
        Self {
            b,
            bag,
            casts,
            sched,
            gemm_dt,
        }
    }

    #[must_use]
    pub(crate) fn scratch(mut self, layout: BlockLayout, view: ViewSpec) -> (Self, ValId) {
        let (nb, id) = self.b.scratch(layout, view, ArenaLane::Compute);
        self.b = nb;
        (self, id)
    }

    #[must_use]
    pub(crate) fn scratch_n<const N: usize>(
        mut self,
        layout: BlockLayout,
        views: [ViewSpec; N],
    ) -> (Self, [ValId; N]) {
        let mut cur = Some(self.b);
        let ids = views.map(|v| {
            let (nb, id) =
                cur.take()
                    .expect("scratch_n builder")
                    .scratch(layout, v, ArenaLane::Compute);
            cur = Some(nb);
            id
        });
        self.b = cur.expect("scratch_n builder");
        (self, ids)
    }

    pub(crate) fn linear_n<const N: usize>(
        mut self,
        srcs: [ValId; N],
    ) -> Result<(Self, [ValId; N]), String> {
        let mut out = alloc::vec::Vec::with_capacity(N);
        for src in srcs {
            let (nb, dst) = self.b.linear(src)?;
            self.b = nb;
            out.push(dst);
        }
        let arr: [ValId; N] = out
            .try_into()
            .map_err(|_| String::from("linear_n length mismatch"))?;
        Ok((self, arr))
    }

    #[must_use]
    pub(crate) fn scratch_bf(mut self, bf: Option<DType>, view: ViewSpec) -> (Self, ValId) {
        let (nb, id) = if let Some(dt) = bf {
            self.b.scratch_dt(dt, view, ArenaLane::Compute)
        } else {
            self.b.scratch(BlockLayout::f32(), view, ArenaLane::Compute)
        };
        self.b = nb;
        if let Some(dt) = bf {
            self.casts.insert((id, dt, false), id);
        }
        (self, id)
    }

    pub(crate) fn scratch_mat(
        self,
        rows: u32,
        cols: u32,
        label: &str,
    ) -> Result<(Self, ValId), String> {
        let view = make_view(&[u64::from(rows), u64::from(cols)], label)?;
        Ok(self.scratch(BlockLayout::f32(), view))
    }

    pub(crate) fn scratch_vec(self, len: u32, label: &str) -> Result<(Self, ValId), String> {
        let view = make_view(&[u64::from(len)], label)?;
        Ok(self.scratch(BlockLayout::f32(), view))
    }

    pub(crate) fn linear(mut self, src: ValId) -> Result<(Self, ValId), String> {
        let (nb, dst) = self.b.linear(src)?;
        self.b = nb;
        Ok((self, dst))
    }

    /// Interns `spec` at its default schedule and emits one step whose name is
    /// derived directly from `spec.name` (making name/index drift impossible).
    #[must_use]
    pub(crate) fn run(
        mut self,
        spec: KernelSpec,
        dims: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
        reads: Vec<ValId>,
        writes: Vec<ValId>,
    ) -> Self {
        let name = spec.name;
        let (nbag, idx) = self.bag.def(spec);
        self.bag = nbag;
        self.b = self
            .b
            .step(kstep(name, idx, dims, scalars, reads, writes, true));
        self
    }

    #[must_use]
    pub(crate) fn run_nb(
        mut self,
        spec: KernelSpec,
        dims: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
        reads: Vec<ValId>,
        writes: Vec<ValId>,
    ) -> Self {
        let name = spec.name;
        let (nbag, idx) = self.bag.def(spec);
        self.bag = nbag;
        self.b = self
            .b
            .step(kstep(name, idx, dims, scalars, reads, writes, false));
        self
    }

    #[must_use]
    pub(crate) fn run_sched(
        mut self,
        spec: KernelSpec,
        sched: TileSchedule,
        dims: Vec<(&'static str, u32)>,
        scalars: Vec<f32>,
        reads: Vec<ValId>,
        writes: Vec<ValId>,
    ) -> Self {
        let name = spec.name;
        let (nbag, idx) = self.bag.sched(spec, sched);
        self.bag = nbag;
        self.b = self
            .b
            .step(kstep(name, idx, dims, scalars, reads, writes, true));
        self
    }

    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub(crate) fn gemm_raw(
        mut self,
        ta: bool,
        tb: bool,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        a_id: ValId,
        b_id: ValId,
        c_id: ValId,
    ) -> Self {
        let (nbag, idx) = self.bag.gemm(ta, tb, false, self.sched);
        let name = nbag.items[idx].0.name;
        self.bag = nbag;
        self.b = self.b.step(kstep(
            name,
            idx,
            alloc::vec![("batch", batch), ("m", m), ("n", n), ("k", k)],
            alloc::vec![1.0],
            alloc::vec![a_id, b_id],
            alloc::vec![c_id],
            true,
        ));
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bf(
        self,
        ta: bool,
        tb: bool,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        a_id: ValId,
        b_id: ValId,
        view: ViewSpec,
    ) -> Result<(Self, ValId), String> {
        let dt = self.gemm_dt;
        self.gemm_bfdt(dt, ta, tb, batch, m, n, k, a_id, b_id, view)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_bfdt(
        mut self,
        dt: Option<DType>,
        ta: bool,
        tb: bool,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        a_id: ValId,
        b_id: ValId,
        view: ViewSpec,
    ) -> Result<(Self, ValId), String> {
        let (nb, nbag, c_id) = gemm_bf(
            self.b,
            self.bag,
            &mut self.casts,
            GemmCall {
                sched: self.sched,
                gemm_dt: dt,
                ta,
                tb,
                alpha: 1.0,
                batch,
                m,
                n,
                k,
                a_id,
                b_id,
            },
            view,
        )?;
        self.b = nb;
        self.bag = nbag;
        Ok((self, c_id))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm(
        mut self,
        ta: bool,
        tb: bool,
        alpha: f32,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        a_id: ValId,
        b_id: ValId,
        c_id: ValId,
    ) -> Result<Self, String> {
        let (nb, nbag) = gemm_step(
            self.b,
            self.bag,
            &mut self.casts,
            GemmCall {
                sched: self.sched,
                gemm_dt: self.gemm_dt,
                ta,
                tb,
                alpha,
                batch,
                m,
                n,
                k,
                a_id,
                b_id,
            },
            c_id,
        )?;
        self.b = nb;
        self.bag = nbag;
        Ok(self)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemm_f32(
        mut self,
        ta: bool,
        tb: bool,
        alpha: f32,
        batch: u32,
        m: u32,
        n: u32,
        k: u32,
        a_id: ValId,
        b_id: ValId,
        c_id: ValId,
    ) -> Result<Self, String> {
        let (nb, nbag) = gemm_step(
            self.b,
            self.bag,
            &mut self.casts,
            GemmCall {
                sched: self.sched,
                gemm_dt: None,
                ta,
                tb,
                alpha,
                batch,
                m,
                n,
                k,
                a_id,
                b_id,
            },
            c_id,
        )?;
        self.b = nb;
        self.bag = nbag;
        Ok(self)
    }

    #[must_use]
    pub(crate) fn into_parts(self) -> (PlanBuilder, SpecBag, CastCache) {
        (self.b, self.bag, self.casts)
    }
}
