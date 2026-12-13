//! Multi-target kernel IR, fusion, scheduling, synthesis, plans, and backend
//! lowering.

extern crate alloc;

pub mod implpool;
#[path = "ir"]
pub mod ir {
    pub mod belief;
    pub mod bo;
    pub mod cpu;
    pub mod decode;
    pub mod egraph;
    pub mod fuse;
    pub mod hardcaml;
    pub mod hlo;
    pub mod krig;
    pub mod layout;
    pub mod metal;
    pub mod ops;
    pub mod schedule;
    pub mod synth;
    pub mod tile;
    pub mod tileir;
    pub mod uop;

    pub use uop::{
        Access, AttnMask, BinOp, BufParam, DType, Dim, Expr, FpMode, GemmOp, KernelSpec, MhcOp,
        OpHint, Pattern, PrecisionContract, Program, ReduceOp, ScalarParam, Shape, TileSchedule,
        UnOp, buf, sp,
    };
}
pub mod plan;
pub mod target;

pub use implpool::{ImplEntry, ImplPool};
pub use ir::*;
