//! Host-side geometry for the optimizer's tiled Metal kernels.
//!
//! The extracted length calculation supplies the bounds used by the Lean lane
//! coverage proofs. It does not verify shader compilation or device execution.

use alloc::vec::Vec;

pub const TILE_ELEMENTS: u32 = 65_536;

/// Start of the indexed tile, rejecting multiplication overflow and tiles
/// outside the leaf. The final possible tile starts at 65535 * 65536.
pub fn tile_start(leaf: u32, ordinal: u32) -> Option<u32> {
    if ordinal >= TILE_ELEMENTS {
        return None;
    }
    let start = ordinal * TILE_ELEMENTS;
    if start < leaf { Some(start) } else { None }
}

/// Length of the nonempty tile beginning at `start` inside one parameter leaf.
/// Invalid starting offsets have no tile. Subtraction happens only after the
/// range check, including when `leaf` is the largest representable `u32`.
pub fn tile_len(leaf: u32, start: u32) -> Option<u32> {
    if start >= leaf {
        None
    } else {
        let remaining = leaf - start;
        Some(if remaining > TILE_ELEMENTS {
            TILE_ELEMENTS
        } else {
            remaining
        })
    }
}

/// Enumerate the complete finite tile geometry of one leaf for whole-loop
/// extraction; callers attach their leaf identity to each returned pair.
#[allow(clippy::question_mark)]
pub fn tiles(leaf: u32) -> Option<Vec<(u32, u32)>> {
    let mut tiles = Vec::new();
    let mut ordinal = 0;
    while let Some(start) = tile_start(leaf, ordinal) {
        let length = match tile_len(leaf, start) {
            Some(length) => length,
            None => return None,
        };
        tiles.push((start, length));
        ordinal += 1;
    }
    Some(tiles)
}

// The former finite `partition`/`machine_edges` tests are instances of the
// forall characterizations of the extracted functions in Lean
// `Semantics.Enumeration`/`Geometry`/`Tile`, so they are not duplicated here.
