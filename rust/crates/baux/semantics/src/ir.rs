//! Unified, shape-polymorphic, multi-target FBIP kernel compiler (`baux::ir`).
//!
//! One typed UOp + 5-pattern scheduled IR lowers simultaneously to:
//! - Metal 4 MSL (`metal`)
//! - NVIDIA CUDA Tile IR binary bytecode (`tileir` -> `tileiras`)
//! - StableHLO MLIR (`hlo` -> TVM, IREE, PJRT/XLA)
//! - `#![no_std]` CPU reference evaluator, Rust & Lean 4 `TensorIr` (`cpu`)
//! - Hardcaml OCaml Verilog RTL (`hardcaml` -> `ocaml/hardware/`)
//! - Canonical shape-polymorphic kernel library (`ops`)

#[path = "ir/belief.rs"]
pub mod belief;
#[path = "ir/bo.rs"]
pub mod bo;
#[path = "ir/cpu.rs"]
pub mod cpu;
#[path = "ir/egraph.rs"]
pub mod egraph;
#[path = "ir/fuse.rs"]
pub mod fuse;
#[path = "ir/hardcaml.rs"]
pub mod hardcaml;
#[path = "ir/hlo.rs"]
pub mod hlo;
#[path = "ir/krig.rs"]
pub mod krig;
#[path = "ir/layout.rs"]
pub mod layout;
#[path = "ir/metal.rs"]
pub mod metal;
#[path = "ir/ops.rs"]
pub mod ops;
#[path = "ir/schedule.rs"]
pub mod schedule;
#[path = "ir/tile.rs"]
pub mod tile;
#[path = "ir/tileir.rs"]
pub mod tileir;
#[path = "ir/uop.rs"]
pub mod uop;

pub use uop::{
    Access, BinOp, BufParam, DType, Dim, Expr, KernelSpec, Pattern, PrecisionContract, Program,
    ReduceOp, ScalarParam, Shape, TileSchedule, UnOp, buf, sp,
};
