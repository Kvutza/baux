//! Pure `#![no_std]` TileIR bytecode wire format, section writer, and
//! disassembler.
extern crate alloc;
#[cfg(test)]
use ::ops::ops;
pub(crate) use ::tiles::tile;
pub(crate) use ::uop::uop;

pub mod arith;
pub mod coords;
pub mod ctrl;
pub mod decode;
pub mod expr;
pub mod grid;
pub mod mem;
pub mod mhc_bwd;
pub mod pool;
pub mod section;
pub mod spd_step;
pub mod text;
pub mod version;
pub mod wire;
pub mod writer;
