//! NVIDIA Tile IR bytecode.
extern crate alloc;
use ::layout::layout;
#[cfg(test)]
use ::ops::ops;
use ::tiles::tile;
use ::uop::uop;
#[cfg(test)]
mod pipeline;
pub mod tileir;
