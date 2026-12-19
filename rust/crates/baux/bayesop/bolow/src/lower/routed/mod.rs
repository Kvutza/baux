//! Pure-functional (`#![no_std]`) Top-K MoE routing tables (`RouteBatch`,
//! `build_route`), persistent slot handles (`MoeSlots`, `SharedSlots`,
//! `RouteTbl`), and spherical dense/MoE initializers (`moe`).

mod init;
mod route;
mod slots;

pub use init::{init_dense, init_moe, init_router, init_shared, write_route, write_rtbl};
pub use route::{RouteBatch, build_route, expert_capf};
pub use slots::{DenseSlots, MoeBufs, MoeSlots, RouteTbl, SharedSlots};
pub use slots::{
    KaczFlag, alloc_dense, alloc_moe, alloc_moef, alloc_rtbl, alloc_rtblf, alloc_shared,
};

pub use init::init_slots;
