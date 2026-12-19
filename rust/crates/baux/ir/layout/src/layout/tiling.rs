//! Multi-level suffix-unfolding tiling algebra (`Tiling`).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Multi-level suffix-unfolding tiling expression.
///
/// Applying one tile `(t_0, ..., t_{r-1})` unfolds the last `r` dimensions
/// `(d_0, ..., d_{r-1})` into `(d_0 / t_0, ..., d_{r-1} / t_{r-1}, t_0, ...,
/// t_{r-1})`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Tiling {
    pub tiles: Vec<Vec<u32>>,
}

impl Tiling {
    pub fn new(tiles: Vec<Vec<u32>>) -> Result<Self, String> {
        if let Some(first) = tiles.first() {
            let mut last_rank = first.len();
            for tile in &tiles {
                if tile.is_empty() {
                    return Err(String::from("tiling level must be non-empty"));
                }
                if tile.len() > last_rank {
                    return Err(format!(
                        "tiling ranks must be non-increasing, got {tiles:?}"
                    ));
                }
                if tile.contains(&0) {
                    return Err(format!("tiling sizes must be positive, got {tiles:?}"));
                }
                last_rank = tile.len();
            }
        }
        Ok(Self { tiles })
    }

    pub fn base_tile(&self) -> Option<&[u32]> {
        self.tiles.first().map(Vec::as_slice)
    }

    /// Shape of `shape` after applying every tiling level in order.
    pub fn tile_shape(&self, shape: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = shape.to_vec();
        for tile in &self.tiles {
            if tile.len() > cur.len() {
                return Err(format!(
                    "tiling {:?} rank exceeds shape {shape:?}",
                    self.tiles
                ));
            }
            let split = cur.len() - tile.len();
            let mut next = Vec::with_capacity(cur.len() + tile.len());
            next.extend_from_slice(&cur[..split]);
            for (&d, &t) in cur[split..].iter().zip(tile.iter()) {
                if d % t != 0 {
                    return Err(format!(
                        "shape {shape:?} not divisible by tiling {:?}",
                        self.tiles
                    ));
                }
                next.push(d / t);
            }
            next.extend_from_slice(tile);
            cur = next;
        }
        Ok(cur)
    }

    /// Inverse of [`Self::tile_shape`].
    pub fn untile_shape(&self, shape: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = shape.to_vec();
        for tile in self.tiles.iter().rev() {
            let r = tile.len();
            if 2 * r > cur.len() {
                return Err(format!(
                    "tiled shape {shape:?} too short for tiling {:?}",
                    self.tiles
                ));
            }
            let tail = cur.len() - r;
            let mid = tail - r;
            if &cur[tail..] != tile.as_slice() {
                return Err(format!(
                    "tiled shape {shape:?} trailing dims {:?} != {tile:?}",
                    &cur[tail..]
                ));
            }
            let mut next = Vec::with_capacity(cur.len() - r);
            next.extend_from_slice(&cur[..mid]);
            for (&q, &t) in cur[mid..tail].iter().zip(tile.iter()) {
                next.push(q * t);
            }
            cur = next;
        }
        Ok(cur)
    }

    /// Canonicalize redundant levels and leading unit dimensions.
    pub fn canonicalize(&self) -> Self {
        if self.tiles.len() <= 1 {
            return self.clone();
        }
        let mut cur_shape = self.tiles[0].clone();
        let mut out = vec![self.tiles[0].clone()];
        for tile in &self.tiles[1..] {
            let trimmed: Vec<u32> = match tile.iter().position(|&d| d != 1) {
                Some(i) => tile[i..].to_vec(),
                None => vec![1],
            };
            let split = cur_shape.len().saturating_sub(trimmed.len());
            if cur_shape[split..] == trimmed[..] {
                continue;
            }
            cur_shape = trimmed.clone();
            out.push(trimmed);
        }
        Self { tiles: out }
    }

    /// Element strides after applying every tiling level.
    pub fn tile_strides(&self, strides: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = strides.to_vec();
        for tile in &self.tiles {
            if tile.len() > cur.len() {
                return Err(format!("tiling {:?} exceeds stride rank", self.tiles));
            }
            let split = cur.len() - tile.len();
            let mut next = Vec::with_capacity(cur.len() + tile.len());
            next.extend_from_slice(&cur[..split]);
            for (&s, &t) in cur[split..].iter().zip(tile.iter()) {
                next.push(s * t);
            }
            next.extend_from_slice(&cur[split..]);
            cur = next;
        }
        Ok(cur)
    }

    /// Transform logical coordinates into tiled coordinates.
    pub fn tile_indices(&self, indices: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = indices.to_vec();
        for tile in &self.tiles {
            if tile.len() > cur.len() {
                return Err(format!("tiling {:?} exceeds index rank", self.tiles));
            }
            let split = cur.len() - tile.len();
            let mut next = Vec::with_capacity(cur.len() + tile.len());
            next.extend_from_slice(&cur[..split]);
            for (&idx, &t) in cur[split..].iter().zip(tile.iter()) {
                next.push(idx / t);
            }
            for (&idx, &t) in cur[split..].iter().zip(tile.iter()) {
                next.push(idx % t);
            }
            cur = next;
        }
        Ok(cur)
    }

    /// Inverse of [`Self::tile_indices`].
    pub fn untile_indices(&self, indices: &[u32]) -> Result<Vec<u32>, String> {
        let mut cur = indices.to_vec();
        for tile in self.tiles.iter().rev() {
            let r = tile.len();
            if 2 * r > cur.len() {
                return Err(format!("tiled index rank too short for {:?}", self.tiles));
            }
            let tail = cur.len() - r;
            let mid = tail - r;
            let mut next = Vec::with_capacity(cur.len() - r);
            next.extend_from_slice(&cur[..mid]);
            for ((&o, &i), &t) in cur[mid..tail]
                .iter()
                .zip(cur[tail..].iter())
                .zip(tile.iter())
            {
                next.push(o * t + i);
            }
            cur = next;
        }
        Ok(cur)
    }

    /// Remove logical dimension `dim` (0-indexed within the base tile) from
    /// every level.
    pub fn remove_dimension(&self, dim: usize) -> Result<Self, String> {
        let first = self
            .tiles
            .first()
            .ok_or_else(|| String::from("cannot remove dimension from empty tiling"))?;
        let base_rank = first.len();
        if dim >= base_rank {
            return Err(format!(
                "dimension {dim} out of range for base rank {base_rank}"
            ));
        }
        let mut dim_in_tile = dim as isize;
        let mut last_rank = base_rank as isize;
        let mut out = Vec::new();
        for t in &self.tiles {
            dim_in_tile -= last_rank - t.len() as isize;
            last_rank = t.len() as isize;
            let mut next = t.clone();
            if dim_in_tile >= 0 {
                next.remove(dim_in_tile as usize);
            }
            if next.is_empty() {
                break;
            }
            out.push(next);
        }
        Ok(Self { tiles: out })
    }
}
