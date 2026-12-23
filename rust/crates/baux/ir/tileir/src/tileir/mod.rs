//! Pure `#![no_std]` NVIDIA CUDA Tile IR emitter, binary bytecode writer,
//! and version-capability gate (aligned with `NVlabs/cutile-rs` v0.4.0).

pub(crate) use ::tilebc::{
    arith, decode, expr, grid, mem, mhc_bwd, pool, section, spd_step, text, version, wire, writer,
};

mod attn;
mod attn_op;
mod axisred;
mod csr;
mod emit;
mod gemm;
mod lower;
mod map;
mod mhcupd;
mod pull;
mod pull_ctx;
mod pull_dkv;
mod pull_dq;
mod pull_dqslow;
mod pull_io;
mod pull_lse;
mod pull_mask;
mod pull_rev;
mod pull_slow;
mod ragged;
mod rowred;
mod rowview;
mod scan;
mod segment;
mod sink4;
mod sparse;
mod spd;
mod tgraph;
mod topk;
mod viewload;

#[cfg(test)]
mod bin_tests;
#[cfg(test)]
mod tests;

pub use decode::decode_header;
pub use emit::{emit_aligned, emit_binprog, emit_bytecode};
pub use grid::tile_grid;
pub use text::{emit_program, emit_tileir};
pub use tgraph::emit_tilegraph;
pub use version::{TileIrVersion, supports_tileir};
pub use wire::{TILEIR_MAGIC, TileHeader};
