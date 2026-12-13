use baux_ir::plan::{PlanOp, PlanStep};
use baux_ir::uop::{Access, BufParam, KernelSpec};
use cuda_core::sys;

use super::module::TileModule;

/// Compiled CUDA TileIR kernel paired with its canonical [`KernelSpec`] and
/// pre-resolved `CUfunction` handle (required for zero-overhead `CudaGraph`
/// capture). Unused specs in a plan leave `module` and `func` as `None`.
pub struct CudaKernel {
    pub spec: KernelSpec,
    pub module: Option<TileModule>,
    pub(super) func: Option<sys::CUfunction>,
    pub regs: u32,
    pub smem: u32,
    pub spills: u32,
}

pub(super) enum CudaStep {
    Kernel {
        spec_idx: usize,
        ptrs: Vec<u64>,
        spans: Vec<(u64, u64)>,
    },
    Repeat {
        body: Vec<CudaStep>,
    },
}

const DAG_STREAMS: usize = 16;

struct MemRec {
    lo: u64,
    hi: u64,
    writer: Option<usize>,
    readers: Vec<usize>,
}

pub(super) struct DagPlan {
    pub(super) streams: Vec<usize>,
    pub(super) waits: Vec<Vec<usize>>,
    pub(super) ev_slot: Vec<Option<usize>>,
    pub(super) ev_count: usize,
    pub(super) used: usize,
    pub(super) depth: u32,
}

struct DagState {
    mem: Vec<MemRec>,
    streams: Vec<usize>,
    waits: Vec<Vec<usize>>,
    need_ev: Vec<bool>,
    step_clk: Vec<u32>,
    step_lvl: Vec<u32>,
    step_vc: Vec<[u32; DAG_STREAMS]>,
    tail: [Option<usize>; DAG_STREAMS],
    depth: [u32; DAG_STREAMS],
    clk: [u32; DAG_STREAMS],
    vc: [[u32; DAG_STREAMS]; DAG_STREAMS],
    max_lvl: u32,
}

impl DagState {
    fn new(n: usize) -> Self {
        Self {
            mem: Vec::with_capacity(n.min(4096)),
            streams: vec![0usize; n],
            waits: vec![Vec::new(); n],
            need_ev: vec![false; n],
            step_clk: vec![0u32; n],
            step_lvl: vec![0u32; n],
            step_vc: vec![[0u32; DAG_STREAMS]; n],
            tail: [None; DAG_STREAMS],
            depth: [0u32; DAG_STREAMS],
            clk: [0u32; DAG_STREAMS],
            vc: [[0u32; DAG_STREAMS]; DAG_STREAMS],
            max_lvl: 0,
        }
    }

    fn collect_deps(
        &self,
        step_idx: usize,
        bufs: &[BufParam],
        spans: &[(u64, u64)],
        deps: &mut Vec<usize>,
    ) {
        deps.clear();
        for (b, &(lo, hi)) in bufs.iter().zip(spans.iter()) {
            let is_write = !matches!(b.access, Access::Read);
            let is_read = !matches!(b.access, Access::Write);
            for rec in &self.mem {
                if rec.lo >= hi || lo >= rec.hi {
                    continue;
                }
                if (is_read || is_write)
                    && let Some(w) = rec.writer
                {
                    deps.push(w);
                }
                if is_write {
                    deps.extend(rec.readers.iter().copied());
                }
            }
        }
        deps.sort_unstable_by(|a, b| b.cmp(a));
        deps.dedup();
        deps.retain(|&p| p != step_idx);
    }

    fn pick_stream(&self, deps: &[usize]) -> usize {
        let mut chosen: Option<(usize, u32)> = None;
        for &p in deps {
            let wp = self.streams[p];
            if self.tail[wp] == Some(p) {
                let pl = self.step_lvl[p];
                if chosen.is_none_or(|(_, bl)| pl > bl) {
                    chosen = Some((wp, pl));
                }
            }
        }
        match chosen {
            Some((wp, _)) => wp,
            None => (0..DAG_STREAMS)
                .min_by_key(|&s| (self.depth[s], self.clk[s]))
                .unwrap_or(0),
        }
    }

    fn schedule_step(&mut self, i: usize, deps: &[usize]) {
        let my_lvl = deps
            .iter()
            .map(|&p| self.step_lvl[p].saturating_add(1))
            .max()
            .unwrap_or(0);
        self.max_lvl = self.max_lvl.max(my_lvl);
        let w = self.pick_stream(deps);
        for &p in deps {
            let wp = self.streams[p];
            if wp != w && self.vc[w][wp] < self.step_clk[p] {
                self.waits[i].push(p);
                self.need_ev[p] = true;
                for u in 0..DAG_STREAMS {
                    self.vc[w][u] = self.vc[w][u].max(self.step_vc[p][u]);
                }
            }
        }
        self.clk[w] = self.clk[w].saturating_add(1);
        self.vc[w][w] = self.clk[w];
        self.streams[i] = w;
        self.step_clk[i] = self.clk[w];
        self.step_lvl[i] = my_lvl;
        self.step_vc[i] = self.vc[w];
        self.tail[w] = Some(i);
        self.depth[w] = my_lvl.saturating_add(1);
    }

    fn update_mem(&mut self, i: usize, bufs: &[BufParam], spans: &[(u64, u64)]) {
        for (b, &(lo, hi)) in bufs.iter().zip(spans.iter()) {
            if !matches!(b.access, Access::Read) {
                self.mem.retain(|rec| !(lo <= rec.lo && rec.hi <= hi));
                self.mem.push(MemRec {
                    lo,
                    hi,
                    writer: Some(i),
                    readers: Vec::new(),
                });
            }
        }
        for (b, &(lo, hi)) in bufs.iter().zip(spans.iter()) {
            if !matches!(b.access, Access::Read) {
                continue;
            }
            if let Some(rec) = self.mem.iter_mut().find(|r| r.lo == lo && r.hi == hi) {
                if rec.writer != Some(i) && rec.readers.last().copied() != Some(i) {
                    rec.readers.push(i);
                }
            } else {
                self.mem.push(MemRec {
                    lo,
                    hi,
                    writer: None,
                    readers: vec![i],
                });
            }
        }
    }

    fn finish(self) -> Option<DagPlan> {
        let used = self.streams.iter().copied().max().unwrap_or(0) + 1;
        if used <= 1 {
            return None;
        }
        let n = self.need_ev.len();
        let mut ev_slot = vec![None; n];
        let mut ev_count = 0usize;
        for (slot, &need) in ev_slot.iter_mut().zip(&self.need_ev) {
            if need {
                *slot = Some(ev_count);
                ev_count += 1;
            }
        }
        Some(DagPlan {
            streams: self.streams,
            waits: self.waits,
            ev_slot,
            ev_count,
            used,
            depth: self.max_lvl + 1,
        })
    }
}

fn flatten_steps<'a>(
    steps: &[PlanStep],
    exec: &'a [CudaStep],
) -> Option<Vec<(usize, &'a [(u64, u64)])>> {
    let mut flat = Vec::with_capacity(steps.len());
    for (step, cs) in steps.iter().zip(exec.iter()) {
        match (&step.op, cs) {
            (
                PlanOp::Kernel { .. },
                CudaStep::Kernel {
                    spec_idx, spans, ..
                },
            ) => flat.push((*spec_idx, spans.as_slice())),
            _ => return None,
        }
    }
    Some(flat)
}

pub(super) fn build_dag(
    steps: &[PlanStep],
    kernels: &[CudaKernel],
    exec: &[CudaStep],
) -> Option<DagPlan> {
    let n = steps.len();
    if n <= 1 || exec.len() != n {
        return None;
    }
    let flat = flatten_steps(steps, exec)?;
    let mut state = DagState::new(n);
    let mut deps: Vec<usize> = Vec::new();
    for (i, &(si, spans)) in flat.iter().enumerate() {
        let spec = &kernels[si].spec;
        if spec.bufs.len() != spans.len() {
            return None;
        }
        state.collect_deps(i, &spec.bufs, spans, &mut deps);
        state.schedule_step(i, &deps);
        state.update_mem(i, &spec.bufs, spans);
    }
    state.finish()
}
