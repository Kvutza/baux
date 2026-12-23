//! Cache-aligned persistent observation logs (`ImLog`) and SIMD buffers.

use core::ops::{Deref, DerefMut};
use std::sync::Arc;

mod geometry;
mod log;
mod view;

/// 64-byte cache line holding 8 contiguous `f64` lanes (NEON 4x2 / AVX-512
/// 8x1).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct CacheLine(pub [f64; 8]);

impl Default for CacheLine {
    fn default() -> Self {
        Self([0.0; 8])
    }
}

/// 64-byte cache-line-aligned `f64` buffer for vectorized SIMD reductions.
#[derive(Clone, Debug, Default)]
pub struct AlignedBuffer {
    lines: Vec<CacheLine>,
    len: usize,
}

impl AlignedBuffer {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            lines: Vec::with_capacity(cap.div_ceil(8)),
            len: 0,
        }
    }

    pub fn resize(&mut self, new_len: usize, value: f64) {
        let num_lines = new_len.div_ceil(8);
        if self.lines.len() < num_lines {
            self.lines.resize(num_lines, CacheLine([value; 8]));
        }
        self.len = new_len;
        self.slice_mut().fill(value);
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn capacity_floats(&self) -> usize {
        self.lines.capacity() * 8
    }

    #[inline(always)]
    pub fn allocation_ptr(&self) -> *const f64 {
        self.lines.as_ptr().cast::<f64>()
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn reserve_floats(&mut self, total_floats: usize) {
        let target_lines = total_floats.div_ceil(8);
        if self.lines.capacity() < target_lines {
            self.lines.reserve(target_lines - self.lines.len());
        }
    }

    pub fn extend_slice(&mut self, src: &[f64]) {
        if src.is_empty() {
            return;
        }
        let old_len = self.len;
        let new_len = old_len + src.len();
        let num_lines = new_len.div_ceil(8);
        if self.lines.len() < num_lines {
            self.lines.resize(num_lines, CacheLine([0.0; 8]));
        }
        self.len = new_len;
        self.slice_mut()[old_len..new_len].copy_from_slice(src);
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[f64] {
        // SAFETY: CacheLine is #[repr(C, align(64))] wrapping [f64; 8] with no
        // padding.
        let flat = unsafe {
            core::slice::from_raw_parts(self.lines.as_ptr().cast::<f64>(), self.lines.len() * 8)
        };
        &flat[..self.len]
    }

    #[inline(always)]
    pub fn slice_mut(&mut self) -> &mut [f64] {
        let len = self.len;
        // SAFETY: CacheLine is #[repr(C, align(64))] wrapping [f64; 8] with no
        // padding.
        let flat = unsafe {
            core::slice::from_raw_parts_mut(
                self.lines.as_mut_ptr().cast::<f64>(),
                self.lines.len() * 8,
            )
        };
        &mut flat[..len]
    }
}

impl Deref for AlignedBuffer {
    type Target = [f64];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuffer {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slice_mut()
    }
}

/// Fixed row capacity per sealed persistent chunk in [`ImLog`].
pub const CHUNK_ROWS: usize = 256;

/// Lanes per 64-byte single-precision cache line.
pub const COMPACT_LANES: usize = 16;

/// Cache lines per 256-row column (`256 / 16 = 16`).
pub const COL_LINES: usize = CHUNK_ROWS / COMPACT_LANES;

/// 64-byte cache line holding 16 contiguous single-precision lanes.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct CompactLine(pub [f32; COMPACT_LANES]);

impl Default for CompactLine {
    fn default() -> Self {
        Self([0.0; COMPACT_LANES])
    }
}

/// Write-once spatial bounds and centered column-major single-precision layout
/// cached on each sealed 256-row [`SealedSlab`].
///
/// Storing `c_{r, j} = (x_{r, j} - mean_j) as f32` column-major (`(ncols, 256)`
/// C-contiguous) makes `SlabGeometry` independent of `x_scale` updates while
/// feeding both 256-lane contiguous SIMD sparse perturbations and tiled
/// `sgemm`.
#[derive(Debug)]
pub struct SlabGeometry {
    pub(super) ncols: usize,
    pub(super) mean: Vec<f64>,
    pub(super) lo: Vec<f64>,
    pub(super) hi: Vec<f64>,
    pub(super) cols: Vec<CompactLine>,
    pub(super) row_sq: [f32; CHUNK_ROWS],
}

impl SlabGeometry {
    fn build(raw: &[f64], ncols: usize) -> Self {
        debug_assert_eq!(raw.len(), CHUNK_ROWS * ncols);
        if ncols == 0 {
            return Self {
                ncols: 0,
                mean: Vec::new(),
                lo: Vec::new(),
                hi: Vec::new(),
                cols: Vec::new(),
                row_sq: [0.0; CHUNK_ROWS],
            };
        }
        let mut mean = vec![0.0_f64; ncols];
        let mut lo = vec![f64::INFINITY; ncols];
        let mut hi = vec![f64::NEG_INFINITY; ncols];
        let inv_rows = 1.0 / (CHUNK_ROWS as f64);

        for r in 0..CHUNK_ROWS {
            let row = &raw[r * ncols..(r + 1) * ncols];
            for j in 0..ncols {
                let v = row[j];
                mean[j] += v;
                if v < lo[j] {
                    lo[j] = v;
                }
                if v > hi[j] {
                    hi[j] = v;
                }
            }
        }
        for m in &mut mean {
            *m *= inv_rows;
        }

        let mut cols = vec![CompactLine::default(); ncols * COL_LINES];
        let mut row_sq = [0.0_f32; CHUNK_ROWS];
        // SAFETY: CompactLine is #[repr(C, align(64))] wrapping [f32; 16] with
        // zero padding.
        let col_flat = unsafe {
            core::slice::from_raw_parts_mut(cols.as_mut_ptr().cast::<f32>(), ncols * CHUNK_ROWS)
        };
        for r in 0..CHUNK_ROWS {
            let row = &raw[r * ncols..(r + 1) * ncols];
            let mut sq = 0.0_f32;
            for j in 0..ncols {
                let c = (row[j] - mean[j]) as f32;
                col_flat[j * CHUNK_ROWS + r] = c;
                sq = c.mul_add(c, sq);
            }
            row_sq[r] = sq;
        }

        Self {
            ncols,
            mean,
            lo,
            hi,
            cols,
            row_sq,
        }
    }

    /// Flat `(ncols * 256)` C-contiguous slice backing `(ncols, 256)`.
    #[inline(always)]
    pub fn cols_slice(&self) -> &[f32] {
        // SAFETY: CompactLine is #[repr(C, align(64))] wrapping [f32; 16].
        unsafe {
            core::slice::from_raw_parts(self.cols.as_ptr().cast::<f32>(), self.ncols * CHUNK_ROWS)
        }
    }
}

/// Write-once sealed 256-row persistent slab with lazy `Arc`-shared
/// [`SlabGeometry`].
#[derive(Debug)]
pub struct SealedSlab {
    raw: AlignedBuffer,
    ncols: usize,
    geom: std::sync::OnceLock<SlabGeometry>,
}

impl SealedSlab {
    pub(super) fn new(raw: AlignedBuffer, ncols: usize) -> Self {
        Self {
            raw,
            ncols,
            geom: std::sync::OnceLock::new(),
        }
    }

    #[inline(always)]
    pub fn raw_slice(&self) -> &[f64] {
        &self.raw.as_slice()[..CHUNK_ROWS * self.ncols]
    }

    #[inline]
    pub fn geometry(&self) -> &SlabGeometry {
        self.geom
            .get_or_init(|| SlabGeometry::build(self.raw_slice(), self.ncols))
    }
}

/// Functional-But-In-Place (FBIP) persistent chunked observation log backed by
/// 64-byte-aligned [`AlignedBuffer`] slabs.
///
/// - `Clone` is $O(1)$ (`Arc::clone` on the slab directory and active tail).
/// - Linear `push_rows(self, ...)` mutates the active tail chunk **in place**
///   via `Arc::make_mut` whenever `strong_count == 1`, avoiding heap
///   reallocation until a 256-row chunk fills, and seals completed tail chunks
///   into `slabs` without copying floats.
/// - Committed rows and [`SlabGeometry`] summaries are write-once immutable
///   across branches.
#[derive(Clone, Debug)]
pub struct ImLog {
    pub(super) slabs: Option<Arc<Vec<Arc<SealedSlab>>>>,
    pub(super) tail: Option<Arc<AlignedBuffer>>,
    pub(super) nrows: usize,
    pub(super) ncols: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn imlog_fbip() {
        let mut log = ImLog::with_cols(4);
        assert_eq!((log.tail_ptr() as usize) % 64, 0);
        let initial_ptr = log.tail_ptr();

        // Linear append (strong_count == 1) mutates active 64-byte-aligned tail
        // in place!
        for i in 0..10 {
            let v = i as f64;
            log = log
                .push_rows(&array![[v, v + 1.0, v + 2.0, v + 3.0]].view())
                .unwrap();
            assert_eq!(log.tail_ptr(), initial_ptr);
        }
        assert_eq!(log.nrows(), 10);

        // O(1) structural fork shares slabs and tail pointers.
        let fork_a = log.clone();
        assert!(log.shares_storage(&fork_a));

        // Appending on `log` while `fork_a` is alive CoW-clones only the tail.
        let branch_b = log
            .push_rows(&array![[99.0, 98.0, 97.0, 96.0]].view())
            .unwrap();
        assert_eq!(fork_a.nrows(), 10);
        assert_eq!(branch_b.nrows(), 11);
        assert_eq!(fork_a.row_slice(9), &[9.0, 10.0, 11.0, 12.0]);
        assert_eq!(branch_b.row_slice(10), &[99.0, 98.0, 97.0, 96.0]);
        assert!(fork_a.shares_slabs(&branch_b));

        // Fill across multiple 256-row chunk boundaries and verify zero-copy
        // slab sharing.
        let mut big = branch_b;
        for i in 11..600 {
            let v = i as f64;
            big = big
                .push_rows(&array![[v, v + 1.0, v + 2.0, v + 3.0]].view())
                .unwrap();
        }
        assert_eq!(big.nrows(), 600);
        assert_eq!(big.num_slabs(), 2);
        let big_fork = big.clone();
        assert!(big.shares_storage(&big_fork));

        let big_next = big
            .push_rows(&array![[600.0, 601.0, 602.0, 603.0]].view())
            .unwrap();
        // Sealed slabs 0 and 1 remain pointer-identical across divergent forks!
        assert!(big_fork.shares_slabs(&big_next));
        assert_eq!(big_fork.nrows(), 600);
        assert_eq!(big_next.nrows(), 601);
        assert_eq!(big_next.row_slice(0), &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(big_next.row_slice(256), &[256.0, 257.0, 258.0, 259.0]);
        assert_eq!(big_next.row_slice(600), &[600.0, 601.0, 602.0, 603.0]);
    }

    #[test]
    fn slab_geometry() {
        let data = ndarray::Array2::from_shape_fn((300, 6), |(r, c)| {
            if r < 256 {
                0.1 + 0.001 * (r as f64) + 0.05 * (c as f64)
            } else {
                0.8 + 0.001 * (r as f64)
            }
        });
        let log = ImLog::from_array(data);
        assert_eq!(log.num_slabs(), 1);
        let geom = log.sealed_slabs()[0].geometry();
        assert_eq!((geom.col_slice(0).as_ptr() as usize) % 64, 0);
        assert_eq!(geom.cols_view().dim(), (6, 256));
        // Slab 0 rows lie strictly inside [0.1, 0.655]; a query box [0.85,
        // 0.95]^6 has positive lower bound!
        let q_lo = [0.85; 6];
        let q_hi = [0.95; 6];
        let lb = geom.box_dist2(&q_lo, &q_hi, None);
        assert!(lb > 0.15, "expected positive AABB lower bound, got {lb}");
        let inside = [0.2, 0.25, 0.30, 0.35, 0.40, 0.45];
        assert_eq!(geom.point_dist2(&inside, None, 1.0), 0.0);
    }
}
