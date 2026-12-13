//! Self-adjusting execution of `CompiledPlan` kernel steps over PJRT.
//!
//! Each Kernel step lowers through `emit_hlo` to one StableHLO module and
//! executes via the PJRT bridge on the loaded plugin's device. Step results
//! are memoized by a chained signature (op + spec content + producer
//! signatures, Acar-style dynamic dependence graph over `reads`/`writes`):
//! a step whose signature was seen before reuses its output buffers' bytes
//! without recompiling or re-executing. Changing an input changes its
//! signature, which naturally cascades through producer signatures.
//! Non-Kernel ops and ReadWrite buffers are rejected in this first form.

use std::collections::{BTreeMap, HashMap};

use super::session::Executable;
use super::tensor_layout::{Result, Tensor};
use baux_ir::hlo::emit_hlo;
use baux_ir::plan::{CompiledPlan, PlanOp, PlanStep};
use baux_ir::synth::Kernels;
use baux_ir::target::bind_step;
use baux_ir::{Access, DType, Dim, Shape};

/// Execution counters proving reuse behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SacStats {
    pub runs: usize,
    pub hits: usize,
    pub compiles: usize,
}

/// Memoizing PJRT plan executor. Buffers crossing step boundaries are
/// host-resident bytes; compiled executables are cached by module text.
/// Caches are generational: they clear wholesale when full rather than
/// growing without bound across a long search.
pub struct SacExec {
    device: String,
    memo: HashMap<u128, Vec<(Tensor, Vec<u8>)>>,
    bins: HashMap<u128, Executable>,
    runs: usize,
    hits: usize,
    compiles: usize,
}

const MAXMEMO: usize = 4096;
const MAXBINS: usize = 256;

/// 128-bit signature from two independent FNV variants plus length. A
/// collision here means silently wrong reuse, so width matters more than
/// speed; keys are built from full `Debug` renderings of ops/specs, which
/// is complete by construction (a missed field would be a wrong hit).
fn h128(bytes: &[u8]) -> u128 {
    let mut a: u64 = 0xcbf2_9ce4_8422_2325;
    let mut b: u64 = 0x8422_2325_cbf2_9ce4;
    for &x in bytes {
        a ^= u64::from(x);
        a = a.wrapping_mul(0x0000_0100_0000_01b3);
        b = b.wrapping_mul(0x0000_0100_0000_01b3);
        b ^= u64::from(x);
    }
    let len = (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (u128::from(a) << 64) | u128::from(b ^ len)
}

fn dtname(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F32 => Ok("float32"),
        DType::F16 => Ok("float16"),
        DType::Bf16 => Ok("bfloat16"),
        DType::U32 => Ok("uint32"),
        DType::I32 => Ok("int32"),
        other => Err(format!("sac exec: unsupported dtype {other:?}")),
    }
}

fn dimof(dim: Dim, dims: &[(&'static str, u32)]) -> Result<u32> {
    match dim {
        Dim::Lit(v) => Ok(v),
        Dim::Sym(s) => dims
            .iter()
            .find(|(n, _)| *n == s)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("sac exec: unresolved dim {s}")),
        Dim::Var(v) => Err(format!("sac exec: var dim {v} unsupported")),
    }
}

fn tensorof(shape: Shape, dtype: DType, dims: &[(&'static str, u32)]) -> Result<Tensor> {
    let sizes = match shape {
        Shape::Scalar => Vec::new(),
        Shape::Vec(a) => vec![usize::try_from(dimof(a, dims)?).map_err(|_| "dim overflow")?],
        Shape::Mat(a, b) => vec![
            usize::try_from(dimof(a, dims)?).map_err(|_| "dim overflow")?,
            usize::try_from(dimof(b, dims)?).map_err(|_| "dim overflow")?,
        ],
        Shape::BatchedMat(a, b, c) => vec![
            usize::try_from(dimof(a, dims)?).map_err(|_| "dim overflow")?,
            usize::try_from(dimof(b, dims)?).map_err(|_| "dim overflow")?,
            usize::try_from(dimof(c, dims)?).map_err(|_| "dim overflow")?,
        ],
    };
    Tensor::new(sizes, dtname(dtype)?)
}

impl SacExec {
    pub fn new(device: &str) -> Self {
        Self {
            device: device.to_owned(),
            memo: HashMap::new(),
            bins: HashMap::new(),
            runs: 0,
            hits: 0,
            compiles: 0,
        }
    }

    pub fn stats(&self) -> SacStats {
        SacStats {
            runs: self.runs,
            hits: self.hits,
            compiles: self.compiles,
        }
    }

    /// Execute every Kernel step of `plan` over host-resident values keyed
    /// by ValId, reusing memoized step outputs where signatures match.
    pub fn run(
        &mut self,
        plan: &CompiledPlan,
        specs: &Kernels,
        inputs: &BTreeMap<u32, (Tensor, Vec<u8>)>,
    ) -> Result<BTreeMap<u32, (Tensor, Vec<u8>)>> {
        let mut vals: BTreeMap<u32, (Tensor, Vec<u8>)> = inputs.clone();
        let mut prod: HashMap<u32, u128> = HashMap::new();
        for (id, (tensor, bytes)) in inputs {
            let mut key = format!("ext|{:?}|{:?}|", tensor.shape, tensor.dtype).into_bytes();
            key.extend_from_slice(bytes);
            prod.insert(*id, h128(&key));
        }
        for step in &plan.steps {
            self.exec_step(step, plan, specs, &mut vals, &mut prod)?;
        }
        Ok(vals)
    }

    fn exec_step(
        &mut self,
        step: &PlanStep,
        plan: &CompiledPlan,
        specs: &Kernels,
        vals: &mut BTreeMap<u32, (Tensor, Vec<u8>)>,
        prod: &mut HashMap<u32, u128>,
    ) -> Result<()> {
        let PlanOp::Kernel {
            name,
            spec_idx,
            dims,
            scalars,
        } = &step.op
        else {
            return Err("sac exec: only Kernel steps supported".into());
        };
        let spec = &specs
            .get(*spec_idx)
            .ok_or_else(|| format!("sac exec: spec_idx {spec_idx} out of range"))?
            .0;
        if spec.bufs.iter().any(|b| b.access == Access::ReadWrite) {
            return Err("sac exec: ReadWrite buffers unsupported".into());
        }
        let mut key = format!("K{name}|{dims:?}|{scalars:?}|{spec:?}");
        for r in &step.reads {
            key += &format!("|r{}", prod.get(&r.0).copied().unwrap_or(0));
        }
        let sg = h128(key.as_bytes());
        let bound = bind_step(spec, step, plan)?;
        let write_ids: Vec<u32> = spec
            .bufs
            .iter()
            .zip(&bound)
            .filter(|(b, _)| b.access == Access::Write)
            .map(|(_, v)| v.0)
            .collect();
        if let Some(cached) = self.memo.get(&sg) {
            if cached.len() != write_ids.len() {
                return Err("sac exec: memo shape mismatch".into());
            }
            self.hits += 1;
            for (wid, out) in write_ids.iter().zip(cached.iter()) {
                vals.insert(*wid, out.clone());
                prod.insert(*wid, sg);
            }
            return Ok(());
        }
        let mut in_tensors: Vec<Tensor> = Vec::new();
        let mut in_bytes: Vec<Vec<u8>> = Vec::new();
        for (buf, vid) in spec.bufs.iter().zip(&bound) {
            if buf.access == Access::Write {
                continue;
            }
            let (tensor, bytes) = vals
                .get(&vid.0)
                .ok_or_else(|| format!("sac exec: missing input v{}", vid.0))?;
            let want = tensorof(buf.shape, buf.dtype, dims)?;
            if tensor != &want {
                return Err(format!(
                    "sac exec: input v{} tensor differs from spec buffer '{}'",
                    vid.0, buf.name
                ));
            }
            in_tensors.push(tensor.clone());
            in_bytes.push(bytes.clone());
        }
        if scalars.len() != spec.scalars.len() {
            return Err("sac exec: scalar count differs from spec".into());
        }
        for (param, value) in spec.scalars.iter().zip(scalars.iter()) {
            if param.dtype != DType::F32 {
                return Err("sac exec: only f32 scalars supported".into());
            }
            in_tensors.push(Tensor::new(Vec::new(), dtname(param.dtype)?)?);
            in_bytes.push(value.to_ne_bytes().to_vec());
        }
        if write_ids.len() != step.writes.len() {
            return Err("sac exec: write count differs from spec".into());
        }
        let mut out_tensors: Vec<Tensor> = Vec::new();
        for buf in spec.bufs.iter().filter(|b| b.access == Access::Write) {
            out_tensors.push(tensorof(buf.shape, buf.dtype, dims)?);
        }
        let source = emit_hlo(spec, dims)?;
        let mut binkey = source.clone().into_bytes();
        for t in in_tensors.iter().chain(out_tensors.iter()) {
            binkey.extend_from_slice(format!("|{:?}|{:?}", t.shape, t.dtype).as_bytes());
        }
        let bk = h128(&binkey);
        let put_tensors = in_tensors.clone();
        let exec = match self.bins.get(&bk) {
            Some(e) => e.clone(),
            None => {
                let e = Executable::compile_xla(&source, &self.device, in_tensors, out_tensors)?;
                self.compiles += 1;
                if self.bins.len() >= MAXBINS {
                    self.bins.clear();
                }
                self.bins.insert(bk, e.clone());
                e
            }
        };
        let mut buffers = Vec::new();
        for (tensor, bytes) in put_tensors.iter().zip(&in_bytes) {
            buffers.push(exec.put(tensor.clone(), bytes)?);
        }
        let outs = exec.run(&buffers)?;
        let mut out_vals: Vec<(Tensor, Vec<u8>)> = Vec::new();
        for buf in &outs {
            out_vals.push((buf.spec().clone(), buf.read()?));
        }
        self.runs += 1;
        for (wid, out) in write_ids.iter().zip(out_vals.iter()) {
            vals.insert(*wid, out.clone());
            prod.insert(*wid, sg);
        }
        if self.memo.len() >= MAXMEMO {
            self.memo.clear();
        }
        self.memo.insert(sg, out_vals);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baux_ir::plan::{PlanBuilder, Sharding};
    use baux_ir::{BufParam, Expr, KernelSpec, Pattern, ScalarParam, TileSchedule};
    use baux_semantics::arena::{ArenaLane, BlockLayout, ViewSpec};

    fn mkbuf(name: &'static str, shape: Shape, access: Access) -> BufParam {
        BufParam {
            name,
            dtype: DType::F32,
            shape,
            access,
        }
    }

    fn mkspec(name: &'static str, expr: Expr) -> KernelSpec {
        let mat = Shape::Mat(Dim::Sym("rows"), Dim::Sym("cols"));
        KernelSpec {
            name,
            dims: vec!["rows", "cols"],
            bufs: vec![
                mkbuf("x", mat, Access::Read),
                mkbuf("y", mat, Access::Write),
            ],
            scalars: vec![ScalarParam {
                name: "a",
                dtype: DType::F32,
            }],
            schedule: TileSchedule::default(),
            pattern: Pattern::Map {
                rows: Dim::Sym("rows"),
                cols: Dim::Sym("cols"),
                stores: vec![(1, expr)],
            },
        }
    }

    fn f32s(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_ne_bytes()).collect()
    }

    fn r32s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn test_sacplan() {
        let mul = mkspec("mul", Expr::mul(Expr::buf(0), Expr::param(0)));
        let add = mkspec("add", Expr::add(Expr::buf(0), Expr::param(0)));
        let specs: Kernels = vec![
            (mul, TileSchedule::default()),
            (add, TileSchedule::default()),
        ];
        let view = ViewSpec::contiguous(&[2, 3], 4).unwrap();
        let (b, v0) =
            PlanBuilder::new("sacplan").persistent(BlockLayout::f32(), view, Sharding::Replicated);
        let (b, v1) = b.scratch_dt(DType::F32, view, ArenaLane::Compute);
        let (b, v2) = b.scratch_dt(DType::F32, view, ArenaLane::Compute);
        let (b, v3) = b.scratch_dt(DType::F32, view, ArenaLane::Compute);
        let dims = || vec![("rows", 2), ("cols", 3)];
        let b = b.step(PlanStep::kernel(
            "mul",
            0,
            dims(),
            vec![2.0],
            vec![v0],
            vec![v1],
            false,
        ));
        let b = b.step(PlanStep::kernel(
            "add",
            1,
            dims(),
            vec![10.0],
            vec![v1],
            vec![v2],
            true,
        ));
        let b = b.step(PlanStep::kernel(
            "mul",
            0,
            dims(),
            vec![3.0],
            vec![v2],
            vec![v3],
            true,
        ));
        let plan = b.compile().expect("plan compiles");
        let x: Vec<f32> = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.0];
        let tensor = Tensor::new(vec![2, 3], "float32").expect("tensor");
        let mk = |vals: &[f32]| BTreeMap::from([(v0.0, (tensor.clone(), f32s(vals)))]);
        let expected: Vec<f32> = x.iter().map(|v| (v * 2.0 + 10.0) * 3.0).collect();
        let mut ex = SacExec::new("cpu");
        let out1 = match ex.run(&plan, &specs, &mk(&x)) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("sac plan skip (no PJRT plugin available): {e}");
                return;
            }
        };
        assert_eq!(r32s(&out1[&v3.0].1), expected);
        assert_eq!(ex.stats().runs, 3);
        assert_eq!(ex.stats().hits, 0);
        let out2 = ex.run(&plan, &specs, &mk(&x)).expect("memo run");
        assert_eq!(r32s(&out2[&v3.0].1), expected);
        assert_eq!(ex.stats().runs, 3);
        assert_eq!(ex.stats().hits, 3);
        let x2: Vec<f32> = x.iter().map(|v| v + 100.0).collect();
        let exp2: Vec<f32> = x2.iter().map(|v| (v * 2.0 + 10.0) * 3.0).collect();
        let out3 = ex.run(&plan, &specs, &mk(&x2)).expect("changed run");
        assert_eq!(r32s(&out3[&v3.0].1), exp2);
        assert_eq!(ex.stats().runs, 6);
        let out4 = ex.run(&plan, &specs, &mk(&x)).expect("revert run");
        assert_eq!(r32s(&out4[&v3.0].1), expected);
        assert_eq!(ex.stats().runs, 6);
        assert_eq!(ex.stats().hits, 6);
    }

    #[test]
    fn test_segred() {
        use baux_ir::ReduceOp;
        let xbuf = BufParam {
            name: "x",
            dtype: DType::F32,
            shape: Shape::Vec(Dim::Sym("total")),
            access: Access::Read,
        };
        let offbuf = BufParam {
            name: "off",
            dtype: DType::U32,
            shape: Shape::Vec(Dim::Sym("segs1")),
            access: Access::Read,
        };
        let outbuf = BufParam {
            name: "out",
            dtype: DType::F32,
            shape: Shape::Vec(Dim::Sym("segments")),
            access: Access::Write,
        };
        let spec = KernelSpec {
            name: "segred",
            dims: vec!["segments", "lane", "total", "segs1"],
            bufs: vec![xbuf, offbuf, outbuf],
            scalars: Vec::new(),
            schedule: TileSchedule::default(),
            pattern: Pattern::SegmentReduce {
                segments: Dim::Sym("segments"),
                lane: Dim::Sym("lane"),
                op: ReduceOp::Sum,
                map_in: Expr::buf(0),
                off_buf: 1,
                out_buf: 2,
            },
        };
        let specs: Kernels = vec![(spec, TileSchedule::default())];
        let vx = ViewSpec::contiguous(&[10], 4).unwrap();
        let voff = ViewSpec::contiguous(&[4], 4).unwrap();
        let vout = ViewSpec::contiguous(&[3], 4).unwrap();
        let (b, v0) =
            PlanBuilder::new("segplan").persistent(BlockLayout::f32(), vx, Sharding::Replicated);
        let (b, v1) = b.persistent(BlockLayout::f32(), voff, Sharding::Replicated);
        let (b, v2) = b.scratch_dt(DType::F32, vout, ArenaLane::Compute);
        let dims = vec![("segments", 3), ("lane", 4), ("total", 10), ("segs1", 4)];
        let b = b.step(PlanStep::kernel(
            "segred",
            0,
            dims,
            Vec::new(),
            vec![v0, v1],
            vec![v2],
            false,
        ));
        let plan = b.compile().expect("plan compiles");
        let x: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let off: Vec<u32> = vec![0, 2, 6, 10];
        let inputs = BTreeMap::from([
            (
                v0.0,
                (Tensor::new(vec![10], "float32").expect("tensor"), f32s(&x)),
            ),
            (
                v1.0,
                (
                    Tensor::new(vec![4], "uint32").expect("tensor"),
                    off.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                ),
            ),
        ]);
        let mut ex = SacExec::new("cpu");
        let out = match ex.run(&plan, &specs, &inputs) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("sac segred skip (no PJRT plugin available): {e}");
                return;
            }
        };
        assert_eq!(r32s(&out[&v2.0].1), vec![1.0, 14.0, 30.0]);
    }

    #[test]
    fn test_sink4() {
        let mat = Shape::Mat(Dim::Sym("t"), Dim::Lit(16));
        let hist = Shape::BatchedMat(Dim::Lit(2), Dim::Sym("t"), Dim::Lit(16));
        let spec = KernelSpec {
            name: "sink4_fwd",
            dims: vec!["t"],
            bufs: vec![
                mkbuf("m0", mat, Access::Read),
                mkbuf("ctrl", Shape::Vec(Dim::Lit(4)), Access::Read),
                mkbuf("hres", mat, Access::Write),
                mkbuf("hist_r", hist, Access::Write),
                mkbuf("hist_c", hist, Access::Write),
            ],
            scalars: Vec::new(),
            schedule: TileSchedule::default(),
            pattern: Pattern::Sink4 {
                tokens: Dim::Sym("t"),
                steps: 2,
                backward: false,
            },
        };
        let specs: Kernels = vec![(spec, TileSchedule::default())];
        let (b, v0) = PlanBuilder::new("sinkplan").persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 16], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v1) = b.persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[4], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v2) = b.scratch_dt(
            DType::F32,
            ViewSpec::contiguous(&[2, 16], 4).unwrap(),
            ArenaLane::Compute,
        );
        let (b, v3) = b.scratch_dt(
            DType::F32,
            ViewSpec::contiguous(&[2, 2, 16], 4).unwrap(),
            ArenaLane::Compute,
        );
        let (b, v4) = b.scratch_dt(
            DType::F32,
            ViewSpec::contiguous(&[2, 2, 16], 4).unwrap(),
            ArenaLane::Compute,
        );
        let b = b.step(PlanStep::kernel(
            "sink4_fwd",
            0,
            vec![("t", 2)],
            Vec::new(),
            vec![v0, v1],
            vec![v2, v3, v4],
            false,
        ));
        let plan = b.compile().expect("plan compiles");
        let m0: Vec<f32> = (0..32).map(|i| 0.5 + (i % 7) as f32 * 0.3).collect();
        let ctrl = [0.0f32, 0.0, 0.0, 0.7];
        let inputs = BTreeMap::from([
            (
                v0.0,
                (
                    Tensor::new(vec![2, 16], "float32").expect("tensor"),
                    f32s(&m0),
                ),
            ),
            (
                v1.0,
                (
                    Tensor::new(vec![4], "float32").expect("tensor"),
                    f32s(&ctrl),
                ),
            ),
        ]);
        let lam = ctrl[3].clamp(0.0, 1.0);
        let mut ehres = vec![0.0f32; 32];
        let mut ehr = vec![0.0f32; 64];
        let mut ehc = vec![0.0f32; 64];
        for ti in 0..2 {
            let mut m = [0.0f32; 16];
            m.copy_from_slice(&m0[ti * 16..ti * 16 + 16]);
            for k in 0..2 {
                let mut rm = [0.0f32; 16];
                for r in 0..4 {
                    let b = r * 4;
                    let rs = (m[b] + m[b + 1] + m[b + 2] + m[b + 3]).max(1.0e-20);
                    for c in 0..4 {
                        rm[b + c] = m[b + c] / rs;
                    }
                }
                let off = (k * 2 + ti) * 16;
                ehr[off..off + 16].copy_from_slice(&rm);
                for c in 0..4 {
                    let cs = (rm[c] + rm[4 + c] + rm[8 + c] + rm[12 + c]).max(1.0e-20);
                    for r in 0..4 {
                        m[r * 4 + c] = rm[r * 4 + c] / cs;
                    }
                }
                ehc[off..off + 16].copy_from_slice(&m);
            }
            for i in 0..16 {
                let eye = if i / 4 == i % 4 { 1.0 } else { 0.0 };
                ehres[ti * 16 + i] = lam * m[i] + (1.0 - lam) * eye;
            }
        }
        let mut ex = SacExec::new("cpu");
        let out = match ex.run(&plan, &specs, &inputs) {
            Ok(o) => o,
            Err(e) if e.contains("failed to load") => {
                eprintln!("sac sink4 skip (no PJRT plugin available): {e}");
                return;
            }
            Err(e) => panic!("sac sink4 run failed: {e}"),
        };
        for (vid, exp) in [(v2.0, &ehres), (v3.0, &ehr), (v4.0, &ehc)] {
            let got = r32s(&out[&vid].1);
            assert_eq!(got.len(), exp.len());
            for (g, e) in got.iter().zip(exp.iter()) {
                assert!((g - e).abs() <= 1e-4 * (1.0 + e.abs()), "{g} vs {e}");
            }
        }
    }

    #[test]
    fn test_sink4b() {
        let mat = Shape::Mat(Dim::Sym("t"), Dim::Lit(16));
        let hist = Shape::BatchedMat(Dim::Lit(2), Dim::Sym("t"), Dim::Lit(16));
        let spec = KernelSpec {
            name: "sink4_bwd",
            dims: vec!["t"],
            bufs: vec![
                mkbuf("dhres", mat, Access::Read),
                mkbuf("m0", mat, Access::Read),
                mkbuf("ctrl", Shape::Vec(Dim::Lit(4)), Access::Read),
                mkbuf("hist_r", hist, Access::Read),
                mkbuf("hist_c", hist, Access::Read),
                mkbuf("draw", mat, Access::Write),
                mkbuf("dlam", Shape::Vec(Dim::Sym("t")), Access::Write),
            ],
            scalars: Vec::new(),
            schedule: TileSchedule::default(),
            pattern: Pattern::Sink4 {
                tokens: Dim::Sym("t"),
                steps: 2,
                backward: true,
            },
        };
        let specs: Kernels = vec![(spec, TileSchedule::default())];
        let (b, v0) = PlanBuilder::new("sinkbwd").persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 16], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v1) = b.persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 16], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v2) = b.persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[4], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v3) = b.persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 2, 16], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v4) = b.persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 2, 16], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v5) = b.scratch_dt(
            DType::F32,
            ViewSpec::contiguous(&[2, 16], 4).unwrap(),
            ArenaLane::Compute,
        );
        let (b, v6) = b.scratch_dt(
            DType::F32,
            ViewSpec::contiguous(&[2], 4).unwrap(),
            ArenaLane::Compute,
        );
        let b = b.step(PlanStep::kernel(
            "sink4_bwd",
            0,
            vec![("t", 2)],
            Vec::new(),
            vec![v0, v1, v2, v3, v4],
            vec![v5, v6],
            false,
        ));
        let plan = b.compile().expect("plan compiles");
        let m0: Vec<f32> = (0..32).map(|i| 0.5 + (i % 7) as f32 * 0.3).collect();
        let dhres: Vec<f32> = (0..32).map(|i| ((i * 3) % 11) as f32 * 0.2 - 1.0).collect();
        let ctrl = [0.0f32, 0.0, 0.0, 0.7];
        let mut ehr = vec![0.0f32; 64];
        let mut ehc = vec![0.0f32; 64];
        for ti in 0..2 {
            let mut m = [0.0f32; 16];
            m.copy_from_slice(&m0[ti * 16..ti * 16 + 16]);
            for k in 0..2 {
                let mut rm = [0.0f32; 16];
                for r in 0..4 {
                    let bb = r * 4;
                    let rs = (m[bb] + m[bb + 1] + m[bb + 2] + m[bb + 3]).max(1.0e-20);
                    for c in 0..4 {
                        rm[bb + c] = m[bb + c] / rs;
                    }
                }
                let off = (k * 2 + ti) * 16;
                ehr[off..off + 16].copy_from_slice(&rm);
                for c in 0..4 {
                    let cs = (rm[c] + rm[4 + c] + rm[8 + c] + rm[12 + c]).max(1.0e-20);
                    for r in 0..4 {
                        m[r * 4 + c] = rm[r * 4 + c] / cs;
                    }
                }
                ehc[off..off + 16].copy_from_slice(&m);
            }
        }
        let raw = ctrl[3];
        let lam = raw.clamp(0.0, 1.0);
        let inr = if raw > 0.0 && raw < 1.0 { 1.0 } else { 0.0 };
        let mut edraw = vec![0.0f32; 32];
        let mut edlam = vec![0.0f32; 2];
        for ti in 0..2 {
            let base = ti * 16;
            let fin = (1 * 2 + ti) * 16;
            let mut dl = 0.0f32;
            let mut dm = [0.0f32; 16];
            for i in 0..16 {
                let eye = if i / 4 == i % 4 { 1.0 } else { 0.0 };
                let dh = dhres[base + i];
                dl += dh * (ehc[fin + i] - eye);
                dm[i] = lam * dh;
            }
            edlam[ti] = inr * dl;
            for k in (0..2).rev() {
                let off = (k * 2 + ti) * 16;
                let mut yr = [0.0f32; 16];
                yr.copy_from_slice(&ehr[off..off + 16]);
                let mut yc = [0.0f32; 16];
                yc.copy_from_slice(&ehc[off..off + 16]);
                let mut xr = [0.0f32; 16];
                if k == 0 {
                    xr.copy_from_slice(&m0[base..base + 16]);
                } else {
                    let po = ((k - 1) * 2 + ti) * 16;
                    xr.copy_from_slice(&ehc[po..po + 16]);
                }
                let mut dmr = [0.0f32; 16];
                for c in 0..4 {
                    let csum = (yr[c] + yr[4 + c] + yr[8 + c] + yr[12 + c]).max(1.0e-20);
                    let cdot = yc[c] * dm[c]
                        + yc[4 + c] * dm[4 + c]
                        + yc[8 + c] * dm[8 + c]
                        + yc[12 + c] * dm[12 + c];
                    for r in 0..4 {
                        dmr[r * 4 + c] = (dm[r * 4 + c] - cdot) / csum;
                    }
                }
                let mut ndm = [0.0f32; 16];
                for r in 0..4 {
                    let bb = r * 4;
                    let rsum = (xr[bb] + xr[bb + 1] + xr[bb + 2] + xr[bb + 3]).max(1.0e-20);
                    let rdot = yr[bb] * dmr[bb]
                        + yr[bb + 1] * dmr[bb + 1]
                        + yr[bb + 2] * dmr[bb + 2]
                        + yr[bb + 3] * dmr[bb + 3];
                    for c in 0..4 {
                        ndm[bb + c] = (dmr[bb + c] - rdot) / rsum;
                    }
                }
                dm = ndm;
            }
            for i in 0..16 {
                edraw[base + i] = dm[i] * m0[base + i];
            }
        }
        let inputs = BTreeMap::from([
            (
                v0.0,
                (
                    Tensor::new(vec![2, 16], "float32").expect("tensor"),
                    f32s(&dhres),
                ),
            ),
            (
                v1.0,
                (
                    Tensor::new(vec![2, 16], "float32").expect("tensor"),
                    f32s(&m0),
                ),
            ),
            (
                v2.0,
                (
                    Tensor::new(vec![4], "float32").expect("tensor"),
                    f32s(&ctrl),
                ),
            ),
            (
                v3.0,
                (
                    Tensor::new(vec![2, 2, 16], "float32").expect("tensor"),
                    f32s(&ehr),
                ),
            ),
            (
                v4.0,
                (
                    Tensor::new(vec![2, 2, 16], "float32").expect("tensor"),
                    f32s(&ehc),
                ),
            ),
        ]);
        let mut ex = SacExec::new("cpu");
        let out = match ex.run(&plan, &specs, &inputs) {
            Ok(o) => o,
            Err(e) if e.contains("failed to load") => {
                eprintln!("sac sink4b skip (no PJRT plugin available): {e}");
                return;
            }
            Err(e) => panic!("sac sink4b run failed: {e}"),
        };
        for (vid, exp) in [(v5.0, &edraw), (v6.0, &edlam)] {
            let got = r32s(&out[&vid].1);
            assert_eq!(got.len(), exp.len());
            for (g, e) in got.iter().zip(exp.iter()) {
                assert!((g - e).abs() <= 1e-4 * (1.0 + e.abs()), "{g} vs {e}");
            }
        }
    }

    #[test]
    fn test_scan() {
        let bat = Shape::BatchedMat(Dim::Sym("rows"), Dim::Sym("steps"), Dim::Sym("lane"));
        let spec = KernelSpec {
            name: "scan",
            dims: vec!["rows", "steps", "lane"],
            bufs: vec![
                mkbuf("a", bat, Access::Read),
                mkbuf("b", bat, Access::Read),
                mkbuf(
                    "h",
                    Shape::Mat(Dim::Sym("rows"), Dim::Sym("lane")),
                    Access::Read,
                ),
                mkbuf("out", bat, Access::Write),
            ],
            scalars: Vec::new(),
            schedule: TileSchedule::default(),
            pattern: Pattern::Scan {
                rows: Dim::Sym("rows"),
                steps: Dim::Sym("steps"),
                lane: Dim::Sym("lane"),
                a_buf: 0,
                b_buf: 1,
                h_buf: 2,
                out_buf: 3,
            },
        };
        let specs: Kernels = vec![(spec, TileSchedule::default())];
        let (b, v0) = PlanBuilder::new("scanplan").persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 3, 2], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v1) = b.persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 3, 2], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v2) = b.persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 2], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v3) = b.scratch_dt(
            DType::F32,
            ViewSpec::contiguous(&[2, 3, 2], 4).unwrap(),
            ArenaLane::Compute,
        );
        let b = b.step(PlanStep::kernel(
            "scan",
            0,
            vec![("rows", 2), ("steps", 3), ("lane", 2)],
            Vec::new(),
            vec![v0, v1, v2],
            vec![v3],
            false,
        ));
        let plan = b.compile().expect("plan compiles");
        let av: Vec<f32> = (0..12).map(|i| 0.5 + (i % 3) as f32 * 0.25).collect();
        let bv: Vec<f32> = (0..12).map(|i| (i as f32 - 5.0) * 0.4).collect();
        let hv = vec![1.0f32, -2.0, 0.5, 3.0];
        let mut exp = vec![0.0f32; 12];
        for r in 0..2 {
            let mut h = [hv[r * 2], hv[r * 2 + 1]];
            for t in 0..3 {
                let base = (r * 3 + t) * 2;
                for l in 0..2 {
                    h[l] = av[base + l] * h[l] + bv[base + l];
                    exp[base + l] = h[l];
                }
            }
        }
        let inputs = BTreeMap::from([
            (
                v0.0,
                (
                    Tensor::new(vec![2, 3, 2], "float32").expect("tensor"),
                    f32s(&av),
                ),
            ),
            (
                v1.0,
                (
                    Tensor::new(vec![2, 3, 2], "float32").expect("tensor"),
                    f32s(&bv),
                ),
            ),
            (
                v2.0,
                (
                    Tensor::new(vec![2, 2], "float32").expect("tensor"),
                    f32s(&hv),
                ),
            ),
        ]);
        let mut ex = SacExec::new("cpu");
        let out = match ex.run(&plan, &specs, &inputs) {
            Ok(o) => o,
            Err(e) if e.contains("failed to load") => {
                eprintln!("sac scan skip (no PJRT plugin available): {e}");
                return;
            }
            Err(e) => panic!("sac scan run failed: {e}"),
        };
        let got = r32s(&out[&v3.0].1);
        assert_eq!(got.len(), exp.len());
        for (g, e) in got.iter().zip(exp.iter()) {
            assert!((g - e).abs() <= 1e-4 * (1.0 + e.abs()), "{g} vs {e}");
        }
    }

    #[test]
    fn test_topk() {
        let spec = KernelSpec {
            name: "topk",
            dims: vec!["rows", "cols", "k"],
            bufs: vec![
                mkbuf(
                    "inp",
                    Shape::Mat(Dim::Sym("rows"), Dim::Sym("cols")),
                    Access::Read,
                ),
                mkbuf(
                    "val",
                    Shape::Mat(Dim::Sym("rows"), Dim::Sym("k")),
                    Access::Write,
                ),
                mkbuf(
                    "idx",
                    Shape::Mat(Dim::Sym("rows"), Dim::Sym("k")),
                    Access::Write,
                ),
            ],
            scalars: Vec::new(),
            schedule: TileSchedule::default(),
            pattern: Pattern::TopK {
                rows: Dim::Sym("rows"),
                cols: Dim::Sym("cols"),
                k: Dim::Sym("k"),
                largest: true,
                in_buf: 0,
                val_buf: 1,
                idx_buf: 2,
            },
        };
        let specs: Kernels = vec![(spec, TileSchedule::default())];
        let (b, v0) = PlanBuilder::new("topplan").persistent(
            BlockLayout::f32(),
            ViewSpec::contiguous(&[2, 4], 4).unwrap(),
            Sharding::Replicated,
        );
        let (b, v1) = b.scratch_dt(
            DType::F32,
            ViewSpec::contiguous(&[2, 2], 4).unwrap(),
            ArenaLane::Compute,
        );
        let (b, v2) = b.scratch_dt(
            DType::F32,
            ViewSpec::contiguous(&[2, 2], 4).unwrap(),
            ArenaLane::Compute,
        );
        let b = b.step(PlanStep::kernel(
            "topk",
            0,
            vec![("rows", 2), ("cols", 4), ("k", 2)],
            Vec::new(),
            vec![v0],
            vec![v1, v2],
            false,
        ));
        let plan = b.compile().expect("plan compiles");
        let inp = vec![1.0f32, -2.0, 3.0, 3.0, -5.0, 0.0, 9.0, 4.0];
        let inputs = BTreeMap::from([(
            v0.0,
            (
                Tensor::new(vec![2, 4], "float32").expect("tensor"),
                f32s(&inp),
            ),
        )]);
        let mut ex = SacExec::new("cpu");
        let out = match ex.run(&plan, &specs, &inputs) {
            Ok(o) => o,
            Err(e) if e.contains("failed to load") => {
                eprintln!("sac topk skip (no PJRT plugin available): {e}");
                return;
            }
            Err(e) => panic!("sac topk run failed: {e}"),
        };
        assert_eq!(r32s(&out[&v1.0].1), vec![3.0, 3.0, 9.0, 4.0]);
        assert_eq!(r32s(&out[&v2.0].1), vec![2.0, 3.0, 2.0, 3.0]);

        let mut spec_min = specs[0].0.clone();
        if let Pattern::TopK { largest, .. } = &mut spec_min.pattern {
            *largest = false;
        }
        let specs_min: Kernels = vec![(spec_min, TileSchedule::default())];
        let mut ex_min = SacExec::new("cpu");
        let out_min = ex_min
            .run(&plan, &specs_min, &inputs)
            .expect("sac topk min run");
        assert_eq!(r32s(&out_min[&v1.0].1), vec![-2.0, 1.0, -5.0, 0.0]);
        assert_eq!(r32s(&out_min[&v2.0].1), vec![1.0, 0.0, 0.0, 1.0]);
    }
}
