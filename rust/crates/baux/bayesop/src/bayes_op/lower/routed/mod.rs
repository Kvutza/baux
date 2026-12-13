//! Pure-functional (`#![no_std]`) Top-K MoE routing tables (`RouteBatch`,
//! `build_route`), persistent slot handles (`MoeSlots`, `SharedSlots`,
//! `RouteTbl`), and spherical dense/MoE initializers (`moe`).

mod init;
mod route;
mod slots;

pub(super) use init::{init_dense, init_moe, init_router, init_shared, write_route, write_rtbl};
pub use route::{RouteBatch, build_route};
pub use slots::{DenseSlots, MoeSlots, RouteTbl, SharedSlots};
pub(super) use slots::{KaczFlag, alloc_dense, alloc_moe, alloc_rtbl, alloc_shared};

#[cfg(test)]
pub(crate) use init::init_slots;
