//! Metal Shading Language rendering for tile graphs.
extern crate alloc;
use ::layout::layout;
#[cfg(test)]
use ::ops::ops;
use ::uop::uop;
pub mod metal;
pub(crate) mod shaders;
pub mod tile;
