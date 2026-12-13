//! Pure `#![no_std]` NVIDIA CUDA Tile IR emitter, binary bytecode writer,
//! and version-capability gate (aligned with `NVlabs/cutile-rs` v0.4.0).

mod arith;
mod attn;
mod attn_op;
mod axisred;
mod coords;
mod csr;
mod ctrl;
mod decode;
mod emit;
mod expr;
mod gemm;
mod grid;
mod lower;
mod map;
mod mem;
mod mhc_bwd;
mod mhcupd;
mod pool;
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
mod section;
mod segment;
mod sink4;
mod sparse;
mod spd;
mod spd_step;
mod text;
mod tgraph;
mod topk;
mod version;
mod viewload;
mod wire;
mod writer;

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
