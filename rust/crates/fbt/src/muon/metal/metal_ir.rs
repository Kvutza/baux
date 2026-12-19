//! `baux::semantics::ir` kernel specifications and audited Metal 4 compilation
//! for Muon, Muon-VS, MeqMuon, and AdamW.

mod updates;

use super::metal_crate::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState};
use super::size3;
use baux::apple_gpu::{PipeSpec, Runtime, compile_audited};
use msl::metal::{arg_words, emit_program, launch};
use uop::uop::{
    Access, DType, Dim, Expr, KernelSpec, Pattern, Program, ReduceOp, Shape, TileSchedule, UnOp,
    buf, sp,
};

fn sym(name: &'static str) -> Dim {
    Dim::Sym(name)
}

fn sched(bm: u32, bn: u32, bk: u32, threads: u32) -> TileSchedule {
    TileSchedule {
        bm,
        bn,
        bk,
        threads,
        sg: threads / 32,
        ..TileSchedule::default()
    }
}

fn immutable_mask(spec: &KernelSpec) -> u32 {
    let mut mask = 1u32 << spec.bufs.len();
    for (i, b) in spec.bufs.iter().enumerate() {
        if b.access == Access::Read {
            mask |= 1u32 << i;
        }
    }
    mask
}

/// One `baux::ir`-emitted, spill- and atomic-audited Metal 4 compute pipeline.
pub(super) struct IrKernel {
    spec: KernelSpec,
    pipe: ComputePipelineState,
}

impl IrKernel {
    pub(super) fn dispatch(
        &self,
        enc: &ComputeCommandEncoderRef,
        env: &[(&str, u32)],
        scalars: &[f32],
        bufs: &[(&BufferRef, u64)],
    ) -> Result<(), String> {
        debug_assert_eq!(bufs.len(), self.spec.bufs.len());
        let l = launch(&self.spec, env)?;
        let words = arg_words(&self.spec, env, scalars)?;
        enc.set_compute_pipeline_state(&self.pipe);
        for (i, (b, off)) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), *off);
        }
        enc.set_bytes(
            bufs.len() as u64,
            (words.len() * 4) as u64,
            words.as_ptr().cast(),
        );
        enc.dispatch_thread_groups(
            size3(
                u64::from(l.groups[0]),
                u64::from(l.groups[1]),
                u64::from(l.groups[2]),
            ),
            size3(u64::from(l.threads), 1, 1),
        );
        Ok(())
    }

    pub(super) fn pipe(&self) -> &ComputePipelineState {
        &self.pipe
    }
}

pub(in crate::muon) struct IrKernels {
    pub(super) init: IrKernel,
    pub(super) adam_init: IrKernel,
    pub(super) momentum: IrKernel,
    pub(super) vs_momentum: IrKernel,
    pub(super) norm_wide: IrKernel,
    pub(super) norm_sum: IrKernel,
    pub(super) norm_scale: IrKernel,
    pub(super) polar_scale: IrKernel,
    pub(super) gram32: IrKernel,
    pub(super) gram64: IrKernel,
    pub(super) poly32: IrKernel,
    pub(super) poly64: IrKernel,
    pub(super) step32: IrKernel,
    pub(super) step64: IrKernel,
    pub(super) meq_row_sum: IrKernel,
    pub(super) meq_rms_sqrt: IrKernel,
    pub(super) meq_gate: IrKernel,
    pub(super) meq_active_sum: IrKernel,
    pub(super) meq_active_cnt: IrKernel,
    pub(super) meq_cv_scale: IrKernel,
    pub(super) meq_axis: IrKernel,
    pub(super) upd_wide: IrKernel,
    pub(super) vs_upd_wide: IrKernel,
    pub(super) meq_aux_row_rms: IrKernel,
    pub(super) meq_aux_apply: IrKernel,
    pub(super) meq_vec_step: IrKernel,
    pub(super) adam: IrKernel,
    pub(super) f16_trans: IrKernel,
    pub(super) scale_f16: IrKernel,
    pub(super) col_sum: IrKernel,
    pub(super) vs_tall: IrKernel,
    pub(super) aux_mom: IrKernel,
    pub(super) aux_sum: IrKernel,
    pub(super) aux_inv: IrKernel,
}

fn muon_init() -> KernelSpec {
    let n = Shape::Vec(sym("count"));
    KernelSpec {
        name: "muon_init",
        dims: vec!["count"],
        bufs: vec![
            buf("weights", DType::F16, n, Access::Read),
            buf("master", DType::F32, n, Access::Write),
            buf("momentum", DType::F32, n, Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("count"),
            stores: vec![(1, Expr::buf(0)), (2, Expr::c(0.0))],
        },
    }
}

fn adam_init() -> KernelSpec {
    let n = Shape::Vec(sym("count"));
    KernelSpec {
        name: "adam_init",
        dims: vec!["count"],
        bufs: vec![
            buf("weights", DType::F16, n, Access::Read),
            buf("master", DType::F32, n, Access::Write),
            buf("first", DType::F32, n, Access::Write),
            buf("second", DType::F32, n, Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("count"),
            stores: vec![(1, Expr::buf(0)), (2, Expr::c(0.0)), (3, Expr::c(0.0))],
        },
    }
}

fn muon_momentum() -> KernelSpec {
    let n = Shape::Vec(sym("count"));
    let gs = Expr::mul(Expr::param(1), Expr::buf(0));
    let m_new = Expr::fma(Expr::param(0), Expr::buf(1), gs.clone());
    let g_out = Expr::fma(Expr::param(0), m_new.clone(), gs);
    KernelSpec {
        name: "muon_momentum",
        dims: vec!["count"],
        bufs: vec![
            buf("gradient", DType::F32, n, Access::ReadWrite),
            buf("momentum", DType::F32, n, Access::ReadWrite),
        ],
        scalars: vec![sp("beta"), sp("one_m")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("count"),
            stores: vec![(1, m_new), (0, g_out)],
        },
    }
}

fn vs_momentum() -> KernelSpec {
    let n = Shape::Vec(sym("count"));
    let delta = Expr::sub(Expr::buf(1), Expr::buf(0));
    let var_store = Expr::fma(
        Expr::param(0),
        Expr::buf(2),
        Expr::mul(Expr::param(2), Expr::mul(delta.clone(), delta)),
    );
    let mom_store = Expr::fma(
        Expr::param(0),
        Expr::buf(1),
        Expr::mul(Expr::param(1), Expr::buf(0)),
    );
    let m_hat = Expr::mul(mom_store.clone(), Expr::param(3));
    let v_hat = Expr::max(Expr::mul(var_store.clone(), Expr::param(3)), Expr::c(0.0));
    let m_tilde = Expr::fma(Expr::param(4), m_hat, Expr::buf(0));
    let out_v = Expr::div(
        m_tilde,
        Expr::add(Expr::un(UnOp::Sqrt, v_hat), Expr::param(5)),
    );
    KernelSpec {
        name: "muon_vs_momentum",
        dims: vec!["count"],
        bufs: vec![
            buf("gradient", DType::F32, n, Access::ReadWrite),
            buf("momentum", DType::F32, n, Access::ReadWrite),
            buf("variance", DType::F32, n, Access::ReadWrite),
        ],
        scalars: vec![
            sp("beta"),
            sp("one_m"),
            sp("beta_one_m"),
            sp("inv_bias"),
            sp("nesterov"),
            sp("eps"),
        ],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("count"),
            stores: vec![(2, var_store), (1, mom_store), (0, out_v)],
        },
    }
}

fn norm_wide() -> KernelSpec {
    let mat = Shape::Mat(sym("batch"), sym("size"));
    let scale = Expr::div(
        Expr::c(1.0),
        Expr::max(
            Expr::mul(Expr::c(1.01), Expr::un(UnOp::Sqrt, Expr::RedVal)),
            Expr::param(0),
        ),
    );
    KernelSpec {
        name: "muon_norm_wide",
        dims: vec!["batch", "size"],
        bufs: vec![
            buf("gradient", DType::F32, mat, Access::Read),
            buf("norms", DType::F32, Shape::Vec(sym("batch")), Access::Write),
            buf("x", DType::F16, mat, Access::Write),
        ],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: sym("batch"),
            cols: sym("size"),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::buf(0), Expr::buf(0)),
            out_buf: 1,
            post: vec![(2, Expr::mul(Expr::buf(0), scale))],
        },
    }
}

fn norm_sum() -> KernelSpec {
    let mat = Shape::Mat(sym("batch"), sym("size"));
    KernelSpec {
        name: "muon_norm_sum",
        dims: vec!["batch", "size"],
        bufs: vec![
            buf("gradient", DType::F32, mat, Access::Read),
            buf("norms", DType::F32, Shape::Vec(sym("batch")), Access::Write),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: sym("batch"),
            cols: sym("size"),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::buf(0), Expr::buf(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

fn norm_scale() -> KernelSpec {
    let v = Shape::Vec(sym("batch"));
    let scale = Expr::div(
        Expr::c(1.0),
        Expr::max(
            Expr::mul(Expr::c(1.01), Expr::un(UnOp::Sqrt, Expr::buf(0))),
            Expr::param(0),
        ),
    );
    KernelSpec {
        name: "muon_norm_scale",
        dims: vec!["batch"],
        bufs: vec![buf("norms", DType::F32, v, Access::ReadWrite)],
        scalars: vec![sp("eps")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("batch"),
            stores: vec![(0, scale)],
        },
    }
}

fn polar_scale() -> KernelSpec {
    let n = Shape::Vec(sym("count"));
    KernelSpec {
        name: "polar_scale",
        dims: vec!["count"],
        bufs: vec![
            buf("src", DType::F16, n, Access::Read),
            buf("dst", DType::F16, n, Access::Write),
        ],
        scalars: vec![sp("scale")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("count"),
            stores: vec![(1, Expr::mul(Expr::param(0), Expr::buf(0)))],
        },
    }
}

fn polar_gram(name: &'static str, schedule: TileSchedule) -> KernelSpec {
    let (b, m, n) = (sym("batch"), sym("m"), sym("n"));
    KernelSpec {
        name,
        dims: vec!["batch", "m", "n"],
        bufs: vec![
            buf("x", DType::F16, Shape::BatchedMat(b, m, n), Access::Read),
            buf(
                "gram",
                DType::F16,
                Shape::BatchedMat(b, m, m),
                Access::Write,
            ),
        ],
        scalars: vec![],
        schedule,
        pattern: Pattern::Gemm {
            m,
            n: m,
            k: n,
            batch: b,
            trans_a: false,
            trans_b: true,
            accum: false,
            a_buf: 0,
            b_buf: 0,
            c_buf: 1,
            alpha_param: None,
            epilogue: None,
        },
    }
}

fn polar_poly(name: &'static str, schedule: TileSchedule) -> KernelSpec {
    let (b, m) = (sym("batch"), sym("m"));
    let mm = Shape::BatchedMat(b, m, m);
    KernelSpec {
        name,
        dims: vec!["batch", "m"],
        bufs: vec![
            buf("gram", DType::F16, mm, Access::Read),
            buf("poly", DType::F16, mm, Access::ReadWrite),
        ],
        scalars: vec![sp("c")],
        schedule,
        pattern: Pattern::Gemm {
            m,
            n: m,
            k: m,
            batch: b,
            trans_a: false,
            trans_b: true,
            accum: true,
            a_buf: 0,
            b_buf: 0,
            c_buf: 1,
            alpha_param: Some(0),
            epilogue: None,
        },
    }
}

fn polar_step(name: &'static str, schedule: TileSchedule) -> KernelSpec {
    let (b, m, n) = (sym("batch"), sym("m"), sym("n"));
    KernelSpec {
        name,
        dims: vec!["batch", "m", "n"],
        bufs: vec![
            buf("poly", DType::F16, Shape::BatchedMat(b, m, m), Access::Read),
            buf("x", DType::F16, Shape::BatchedMat(b, m, n), Access::Read),
            buf(
                "next",
                DType::F16,
                Shape::BatchedMat(b, m, n),
                Access::ReadWrite,
            ),
        ],
        scalars: vec![],
        schedule,
        pattern: Pattern::Gemm {
            m,
            n,
            k: m,
            batch: b,
            trans_a: false,
            trans_b: false,
            accum: true,
            a_buf: 0,
            b_buf: 1,
            c_buf: 2,
            alpha_param: None,
            epilogue: None,
        },
    }
}

fn core_specs() -> Vec<KernelSpec> {
    let mut specs = vec![
        muon_init(),
        adam_init(),
        muon_momentum(),
        vs_momentum(),
        norm_wide(),
        norm_sum(),
        norm_scale(),
        polar_scale(),
        polar_gram("polar_gram32", sched(32, 32, 16, 128)),
        polar_gram("polar_gram64", sched(64, 64, 16, 256)),
        polar_poly("polar_poly32", sched(32, 32, 16, 128)),
        polar_poly("polar_poly64", sched(64, 64, 16, 256)),
        polar_step("polar_step32", sched(32, 64, 16, 256)),
        polar_step("polar_step64", sched(64, 64, 16, 256)),
    ];
    specs.extend(updates::specs());
    specs
}

fn compile_one(runtime: &Runtime, source: &str, spec: KernelSpec) -> Result<IrKernel, String> {
    let pipe_spec = PipeSpec {
        simd_multiple: true,
        max_threads: u64::from(spec.schedule.threads),
        immutable_mask: immutable_mask(&spec),
    };
    let (pipe, stats) = compile_audited(runtime, source, &[], "Muon/IR", spec.name, pipe_spec)
        .map_err(|e| format!("IR kernel {} compile failed: {e:?}", spec.name))?;
    if stats.spill_bytes != 0 || stats.fp_atomics != 0 {
        return Err(format!(
            "IR kernel {} failed audit: spill_bytes={}, fp_atomics={}",
            spec.name, stats.spill_bytes, stats.fp_atomics
        ));
    }
    Ok(IrKernel { spec, pipe })
}

impl IrKernels {
    fn from_compiled(compiled: Vec<IrKernel>) -> Self {
        let mut it = compiled.into_iter();
        let mut next = || it.next().unwrap();
        Self {
            init: next(),
            adam_init: next(),
            momentum: next(),
            vs_momentum: next(),
            norm_wide: next(),
            norm_sum: next(),
            norm_scale: next(),
            polar_scale: next(),
            gram32: next(),
            gram64: next(),
            poly32: next(),
            poly64: next(),
            step32: next(),
            step64: next(),
            meq_row_sum: next(),
            meq_rms_sqrt: next(),
            meq_gate: next(),
            meq_active_sum: next(),
            meq_active_cnt: next(),
            meq_cv_scale: next(),
            meq_axis: next(),
            upd_wide: next(),
            vs_upd_wide: next(),
            meq_aux_row_rms: next(),
            meq_aux_apply: next(),
            meq_vec_step: next(),
            adam: next(),
            f16_trans: next(),
            scale_f16: next(),
            col_sum: next(),
            vs_tall: next(),
            aux_mom: next(),
            aux_sum: next(),
            aux_inv: next(),
        }
    }

    pub(super) fn build(runtime: &Runtime) -> Result<Self, String> {
        let specs = core_specs();
        let mut prog = Program::new("muon_ir");
        for spec in &specs {
            prog = prog.with_kernel(spec.clone());
        }
        prog.validate()?;
        let source = emit_program(&prog)?;
        let compiled = specs
            .into_iter()
            .map(|spec| compile_one(runtime, &source, spec))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::from_compiled(compiled))
    }
}
