//! `baux::semantics::ir` kernel specifications and audited Metal 4 compilation
//! for Muon, Muon-VS, MeqMuon, and AdamW.

use super::metal_crate::{BufferRef, ComputeCommandEncoderRef, ComputePipelineState};
use super::size3;
use baux::apple_gpu::{PipeSpec, Runtime};
use baux::autotune::metal::compile_audited;
use baux::semantics::ir::metal::{arg_words, emit_program, launch};
use baux::semantics::ir::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, Program, ReduceOp, Shape, TileSchedule,
    UnOp, buf, sp,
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

fn row_sum() -> KernelSpec {
    let mat = Shape::Mat(sym("rows"), sym("cols"));
    KernelSpec {
        name: "meq_row_sum",
        dims: vec!["rows", "cols"],
        bufs: vec![
            buf("x", DType::F16, mat, Access::Read),
            buf(
                "row_rms",
                DType::F32,
                Shape::Vec(sym("rows")),
                Access::Write,
            ),
        ],
        scalars: vec![],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: sym("rows"),
            cols: sym("cols"),
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::buf(0), Expr::buf(0)),
            out_buf: 1,
            post: vec![],
        },
    }
}

fn rms_sqrt() -> KernelSpec {
    let v = Shape::Vec(sym("count"));
    KernelSpec {
        name: "meq_rms_sqrt",
        dims: vec!["count"],
        bufs: vec![buf("rms", DType::F32, v, Access::ReadWrite)],
        scalars: vec![sp("inv_cols")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("count"),
            stores: vec![(
                0,
                Expr::un(UnOp::Sqrt, Expr::mul(Expr::buf(0), Expr::param(0))),
            )],
        },
    }
}

fn upd_wide() -> KernelSpec {
    let n = Shape::Vec(sym("count"));
    let val = Expr::fma(
        Expr::param(0),
        Expr::buf(0),
        Expr::mul(Expr::param(1), Expr::buf(1)),
    );
    KernelSpec {
        name: "muon_upd_wide",
        dims: vec!["count"],
        bufs: vec![
            buf("direction", DType::F16, n, Access::Read),
            buf("master", DType::F32, n, Access::ReadWrite),
            buf("weights", DType::F16, n, Access::Write),
        ],
        scalars: vec![sp("step_scale"), sp("decay")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("count"),
            stores: vec![(1, val.clone()), (2, val)],
        },
    }
}

fn meq_gate() -> KernelSpec {
    let (batch, cols) = (sym("batch"), sym("cols"));
    let gate = Expr::bin(
        BinOp::Min,
        Expr::c(1.0),
        Expr::mul(
            Expr::c(2.0),
            Expr::un(UnOp::Sqrt, Expr::mul(Expr::param(0), Expr::RedVal)),
        ),
    );
    KernelSpec {
        name: "meq_gate",
        dims: vec!["batch", "cols"],
        bufs: vec![
            buf("row_rms", DType::F32, Shape::Mat(batch, cols), Access::Read),
            buf("gate", DType::F32, Shape::Vec(batch), Access::Write),
        ],
        scalars: vec![sp("wn")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: batch,
            cols,
            op: ReduceOp::Sum,
            map_in: Expr::mul(Expr::buf(0), Expr::buf(0)),
            out_buf: 1,
            post: vec![(1, gate)],
        },
    }
}

fn active_sum() -> KernelSpec {
    let (batch, cols) = (sym("batch"), sym("cols"));
    let v = Expr::buf(0);
    let active = Expr::sel(Expr::sub(v.clone(), Expr::param(0)), v, Expr::c(0.0));
    KernelSpec {
        name: "meq_active_sum",
        dims: vec!["batch", "cols"],
        bufs: vec![
            buf("rms", DType::F32, Shape::Mat(batch, cols), Access::Read),
            buf("sum", DType::F32, Shape::Vec(batch), Access::Write),
        ],
        scalars: vec![sp("floor_rms")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: batch,
            cols,
            op: ReduceOp::Sum,
            map_in: active,
            out_buf: 1,
            post: vec![],
        },
    }
}

fn active_cnt() -> KernelSpec {
    let (batch, cols) = (sym("batch"), sym("cols"));
    let active = Expr::sel(
        Expr::sub(Expr::buf(0), Expr::param(0)),
        Expr::c(1.0),
        Expr::c(0.0),
    );
    let mean = Expr::sel(
        Expr::RedVal,
        Expr::div(Expr::mat(1), Expr::max(Expr::RedVal, Expr::c(1.0))),
        Expr::c(0.0),
    );
    KernelSpec {
        name: "meq_active_cnt",
        dims: vec!["batch", "cols"],
        bufs: vec![
            buf("rms", DType::F32, Shape::Mat(batch, cols), Access::Read),
            buf("sum", DType::F32, Shape::Vec(batch), Access::Read),
            buf("cnt", DType::F32, Shape::Vec(batch), Access::Write),
            buf("mean", DType::F32, Shape::Vec(batch), Access::Write),
        ],
        scalars: vec![sp("floor_rms")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: batch,
            cols,
            op: ReduceOp::Sum,
            map_in: active,
            out_buf: 2,
            post: vec![(3, mean)],
        },
    }
}

fn cv_scale() -> KernelSpec {
    let (batch, cols) = (sym("batch"), sym("cols"));
    let v = Expr::buf(0);
    let diff = Expr::sub(v.clone(), Expr::mat(1));
    let sq = Expr::sel(
        Expr::sub(v.clone(), Expr::param(0)),
        Expr::mul(diff.clone(), diff),
        Expr::c(0.0),
    );
    let cnt = Expr::mat(2);
    let mean = Expr::mat(1);
    let var = Expr::max(
        Expr::div(Expr::RedVal, Expr::max(cnt.clone(), Expr::c(1.0))),
        Expr::c(0.0),
    );
    let cv = Expr::sel(
        cnt,
        Expr::div(Expr::un(UnOp::Sqrt, var), Expr::max(mean, Expr::param(0))),
        Expr::c(0.0),
    );
    let inv = Expr::sel(
        Expr::sub(v.clone(), Expr::param(0)),
        Expr::div(Expr::mat(3), Expr::max(v, Expr::param(0))),
        Expr::c(0.0),
    );
    KernelSpec {
        name: "meq_cv_scale",
        dims: vec!["batch", "cols"],
        bufs: vec![
            buf(
                "rms",
                DType::F32,
                Shape::Mat(batch, cols),
                Access::ReadWrite,
            ),
            buf("mean", DType::F32, Shape::Vec(batch), Access::Read),
            buf("cnt", DType::F32, Shape::Vec(batch), Access::Read),
            buf("gate", DType::F32, Shape::Vec(batch), Access::Read),
            buf("cv", DType::F32, Shape::Vec(batch), Access::Write),
        ],
        scalars: vec![sp("floor_rms")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: batch,
            cols,
            op: ReduceOp::Sum,
            map_in: sq,
            out_buf: 4,
            post: vec![(4, cv), (0, inv)],
        },
    }
}

fn meq_axis() -> KernelSpec {
    let batch = sym("batch");
    let v = Shape::Vec(batch);
    let gt = Expr::sel(
        Expr::sub(Expr::buf(0), Expr::buf(1)),
        Expr::c(1.0),
        Expr::c(0.0),
    );
    let ge = Expr::sel(
        Expr::sub(Expr::buf(1), Expr::buf(0)),
        Expr::c(0.0),
        Expr::c(1.0),
    );
    KernelSpec {
        name: "meq_axis",
        dims: vec!["batch"],
        bufs: vec![
            buf("cv_row", DType::F32, v, Access::Read),
            buf("cv_col", DType::F32, v, Access::Read),
            buf("axis_flags", DType::U32, v, Access::Write),
        ],
        scalars: vec![sp("tall")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: batch,
            stores: vec![(2, Expr::sel(Expr::param(0), gt, ge))],
        },
    }
}

fn vs_wide() -> KernelSpec {
    let (rows, cols) = (sym("rows"), sym("cols"));
    let mat = Shape::Mat(rows, cols);
    let inv = Expr::sel(Expr::mat(3), Expr::mat(1), Expr::mat(2));
    let val = Expr::fma(
        Expr::param(0),
        Expr::mul(Expr::buf(0), inv),
        Expr::mul(Expr::param(1), Expr::buf(4)),
    );
    KernelSpec {
        name: "muon_vs_upd_wide",
        dims: vec!["rows", "cols"],
        bufs: vec![
            buf("direction", DType::F16, mat, Access::Read),
            buf("row_inv", DType::F32, Shape::Vec(rows), Access::Read),
            buf("col_inv", DType::F32, Shape::Vec(cols), Access::Read),
            buf("axis_flag", DType::U32, Shape::Scalar, Access::Read),
            buf("master", DType::F32, mat, Access::ReadWrite),
            buf("weights", DType::F16, mat, Access::Write),
        ],
        scalars: vec![sp("step_scale"), sp("decay")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols,
            stores: vec![(4, val.clone()), (5, val)],
        },
    }
}

fn aux_row() -> KernelSpec {
    let (rows, cols) = (sym("rows"), sym("cols"));
    let u = Expr::mul(Expr::buf(0), Expr::mat(1));
    let rms = Expr::un(UnOp::Sqrt, Expr::mul(Expr::RedVal, Expr::param(0)));
    let inv = Expr::sel(
        Expr::sub(rms.clone(), Expr::param(1)),
        Expr::div(Expr::c(1.0), Expr::max(rms, Expr::param(1))),
        Expr::c(0.0),
    );
    KernelSpec {
        name: "meq_aux_row_rms",
        dims: vec!["rows", "cols"],
        bufs: vec![
            buf("momentum", DType::F32, Shape::Mat(rows, cols), Access::Read),
            buf("col_inv", DType::F32, Shape::Vec(cols), Access::Read),
            buf("row_inv", DType::F32, Shape::Vec(rows), Access::Write),
        ],
        scalars: vec![sp("inv_cols"), sp("floor_rms")],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows,
            cols,
            op: ReduceOp::Sum,
            map_in: Expr::mul(u.clone(), u),
            out_buf: 2,
            post: vec![(2, inv)],
        },
    }
}

fn aux_apply() -> KernelSpec {
    let (rows, cols) = (sym("rows"), sym("cols"));
    let mat = Shape::Mat(rows, cols);
    let u = Expr::mul(Expr::mul(Expr::buf(0), Expr::mat(1)), Expr::mat(2));
    let val = Expr::fma(Expr::param(0), u, Expr::mul(Expr::param(1), Expr::buf(3)));
    KernelSpec {
        name: "meq_aux_apply",
        dims: vec!["rows", "cols"],
        bufs: vec![
            buf("momentum", DType::F32, mat, Access::Read),
            buf("col_inv", DType::F32, Shape::Vec(cols), Access::Read),
            buf("row_inv", DType::F32, Shape::Vec(rows), Access::Read),
            buf("master", DType::F32, mat, Access::ReadWrite),
            buf("weights", DType::F16, mat, Access::Write),
        ],
        scalars: vec![sp("step_scale"), sp("decay")],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows,
            cols,
            stores: vec![(3, val.clone()), (4, val)],
        },
    }
}

fn vec_step() -> KernelSpec {
    let n = Shape::Vec(sym("count"));
    let b = Expr::fma(Expr::param(0), Expr::buf(1), Expr::buf(0));
    let rms = Expr::un(UnOp::Sqrt, Expr::mul(Expr::RedVal, Expr::param(1)));
    let inv_rms = Expr::sel(
        Expr::sub(rms.clone(), Expr::param(4)),
        Expr::div(Expr::c(1.0), Expr::max(rms, Expr::param(4))),
        Expr::c(0.0),
    );
    let step_scale = Expr::mul(Expr::param(2), inv_rms);
    let master_val = Expr::fma(
        step_scale,
        b.clone(),
        Expr::mul(Expr::param(3), Expr::buf(3)),
    );
    KernelSpec {
        name: "meq_vec_step",
        dims: vec!["count"],
        bufs: vec![
            buf("gradient", DType::F32, n, Access::Read),
            buf("momentum", DType::F32, n, Access::ReadWrite),
            buf("norm", DType::F32, Shape::Scalar, Access::Write),
            buf("master", DType::F32, n, Access::ReadWrite),
            buf("weights", DType::F16, n, Access::Write),
        ],
        scalars: vec![
            sp("beta"),
            sp("inv_count"),
            sp("neg_rate_scale"),
            sp("decay"),
            sp("floor_rms"),
        ],
        schedule: TileSchedule::default(),
        pattern: Pattern::RowReduce {
            rows: Dim::Lit(1),
            cols: sym("count"),
            op: ReduceOp::Sum,
            map_in: Expr::mul(b.clone(), b.clone()),
            out_buf: 2,
            post: vec![(1, b), (3, master_val.clone()), (4, master_val)],
        },
    }
}

fn adam_update() -> KernelSpec {
    let n = Shape::Vec(sym("count"));
    let g = Expr::mul(Expr::param(0), Expr::buf(0));
    let m = Expr::fma(
        Expr::param(1),
        Expr::buf(1),
        Expr::mul(Expr::param(2), g.clone()),
    );
    let v = Expr::fma(
        Expr::param(3),
        Expr::buf(2),
        Expr::mul(Expr::param(4), Expr::mul(g.clone(), g)),
    );
    let denom = Expr::fma(
        Expr::un(UnOp::Sqrt, v.clone()),
        Expr::param(5),
        Expr::param(6),
    );
    let val = Expr::fma(
        Expr::param(7),
        Expr::div(m.clone(), denom),
        Expr::mul(Expr::param(8), Expr::buf(3)),
    );
    KernelSpec {
        name: "adam_update",
        dims: vec!["count"],
        bufs: vec![
            buf("gradient", DType::F32, n, Access::Read),
            buf("first", DType::F32, n, Access::ReadWrite),
            buf("second", DType::F32, n, Access::ReadWrite),
            buf("master", DType::F32, n, Access::ReadWrite),
            buf("weights", DType::F16, n, Access::Write),
        ],
        scalars: vec![
            sp("scale"),
            sp("beta1"),
            sp("one_m1"),
            sp("beta2"),
            sp("one_m2"),
            sp("inv_sqrt_b2"),
            sp("eps"),
            sp("neg_step"),
            sp("decay"),
        ],
        schedule: TileSchedule::default(),
        pattern: Pattern::Map {
            rows: Dim::Lit(1),
            cols: sym("count"),
            stores: vec![(1, m), (2, v), (3, val.clone()), (4, val)],
        },
    }
}

impl IrKernels {
    pub(super) fn build(runtime: &Runtime) -> Result<Self, String> {
        let specs = [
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
            row_sum(),
            rms_sqrt(),
            meq_gate(),
            active_sum(),
            active_cnt(),
            cv_scale(),
            meq_axis(),
            upd_wide(),
            vs_wide(),
            aux_row(),
            aux_apply(),
            vec_step(),
            adam_update(),
        ];
        let mut prog = Program::new("muon_ir");
        for spec in &specs {
            prog = prog.with_kernel(spec.clone());
        }
        prog.validate()?;
        let source = emit_program(&prog)?;

        let compile = |spec: KernelSpec| -> Result<IrKernel, String> {
            let pipe_spec = PipeSpec {
                simd_multiple: true,
                max_threads: u64::from(spec.schedule.threads),
                immutable_mask: immutable_mask(&spec),
            };
            let (pipe, stats) =
                compile_audited(runtime, &source, &[], "Muon/IR", spec.name, pipe_spec)
                    .map_err(|e| format!("IR kernel {} compile failed: {e:?}", spec.name))?;
            if stats.spill_bytes != 0 || stats.fp_atomics != 0 {
                return Err(format!(
                    "IR kernel {} failed audit: spill_bytes={}, fp_atomics={}",
                    spec.name, stats.spill_bytes, stats.fp_atomics
                ));
            }
            Ok(IrKernel { spec, pipe })
        };

        let mut it = specs.into_iter();
        let mut next = || compile(it.next().unwrap());
        Ok(Self {
            init: next()?,
            adam_init: next()?,
            momentum: next()?,
            vs_momentum: next()?,
            norm_wide: next()?,
            norm_sum: next()?,
            norm_scale: next()?,
            polar_scale: next()?,
            gram32: next()?,
            gram64: next()?,
            poly32: next()?,
            poly64: next()?,
            step32: next()?,
            step64: next()?,
            meq_row_sum: next()?,
            meq_rms_sqrt: next()?,
            meq_gate: next()?,
            meq_active_sum: next()?,
            meq_active_cnt: next()?,
            meq_cv_scale: next()?,
            meq_axis: next()?,
            upd_wide: next()?,
            vs_upd_wide: next()?,
            meq_aux_row_rms: next()?,
            meq_aux_apply: next()?,
            meq_vec_step: next()?,
            adam: next()?,
        })
    }
}
