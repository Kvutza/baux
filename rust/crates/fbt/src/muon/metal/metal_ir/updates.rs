//! MeqMuon, Muon-VS update, and AdamW `baux::semantics::ir` kernel
//! specifications.

use baux_ir::{
    Access, BinOp, DType, Dim, Expr, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule, UnOp, buf,
    sp,
};

fn sym(name: &'static str) -> Dim {
    Dim::Sym(name)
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

pub(super) fn specs() -> Vec<KernelSpec> {
    vec![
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
    ]
}
