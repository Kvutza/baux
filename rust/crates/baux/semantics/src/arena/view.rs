use baux::semantics::memory::{overlaps, span_end, view_bytes};

/// Maximum tensor rank supported by zero-copy strided views.
pub const MAX_RANK: usize = 4;

/// Default device arena alignment in bytes (matches Apple Metal & NVIDIA TMA).
pub const ARENA_ALIGN: u64 = 256;

/// Extent-free specialization signature for kernel cache deduplication.
///
/// Captures only unit-stride flags and power-of-2 divisibility clamped to `16`
/// so `[1024, 1024]` and `[4096, 4096]` share one compiled binary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SpecBits {
    pub stride_one_mask: u8,
    pub dim_div_log2: [u8; MAX_RANK],
    pub offset_div_log2: u8,
}

impl SpecBits {
    /// Compute extent-free specialization bits from `view` (`max_div_log2 <=
    /// 4`, i.e. alignment up to 16 elements).
    pub fn from_view(view: &ViewSpec, max_div_log2: u8) -> Self {
        let cap = max_div_log2.min(4);
        let mut stride_one_mask = 0u8;
        let mut dim_div_log2 = [0u8; MAX_RANK];
        for i in 0..usize::from(view.rank).min(MAX_RANK) {
            if view.strides[i] == 1 {
                stride_one_mask |= 1u8 << i;
            }
            let tz = if view.dims[i] == 0 {
                cap
            } else {
                (view.dims[i].trailing_zeros() as u8).min(cap)
            };
            dim_div_log2[i] = tz;
        }
        let offset_div_log2 = if view.offset == 0 {
            cap
        } else {
            (view.offset.trailing_zeros() as u8).min(cap)
        };
        Self {
            stride_one_mask,
            dim_div_log2,
            offset_div_log2,
        }
    }
}

/// Zero-copy strided tensor view with `i128` overflow-free stride checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewSpec {
    pub rank: u8,
    pub dims: [u64; MAX_RANK],
    pub strides: [u64; MAX_RANK],
    pub offset: u64,
    pub elem_bytes: u64,
}

impl ViewSpec {
    /// Construct a contiguous row-major view from `dims` and element byte
    /// width.
    pub fn contiguous(dims: &[u64], elem_bytes: u64) -> Option<Self> {
        if dims.is_empty() || dims.len() > MAX_RANK || elem_bytes == 0 {
            return None;
        }
        let mut d = [1u64; MAX_RANK];
        let mut s = [0u64; MAX_RANK];
        let r = dims.len();
        for (i, &extent) in dims.iter().enumerate() {
            d[i] = extent;
        }
        let mut stride = 1u64;
        for i in (0..r).rev() {
            s[i] = stride;
            stride = stride.checked_mul(d[i].max(1))?;
        }
        Some(Self {
            rank: r as u8,
            dims: d,
            strides: s,
            offset: 0,
            elem_bytes,
        })
    }

    /// Total logical element count (checked for overflow).
    pub fn numel(&self) -> Option<u64> {
        let mut n = 1u64;
        for &dim in self.dims.iter().take(usize::from(self.rank)) {
            n = n.checked_mul(dim)?;
        }
        Some(n)
    }

    /// True iff elements occupy one dense row-major region with no gaps.
    pub fn is_contiguous(&self) -> bool {
        let r = usize::from(self.rank);
        if r > MAX_RANK {
            return false;
        }
        let mut want = 1u64;
        for i in (0..r).rev() {
            if self.dims[i] > 1 && self.strides[i] != want {
                return false;
            }
            let Some(next) = want.checked_mul(self.dims[i].max(1)) else {
                return false;
            };
            want = next;
        }
        true
    }

    /// True iff every addressed index fits in `i32` (Tinygrad `weakint` late
    /// index-width lowering: inner tile indices stay `i32`, `1M * D` strides
    /// promote to `i64`).
    pub fn fits_i32(&self) -> bool {
        let Some((_, end_bytes)) = self.byte_span() else {
            return false;
        };
        let end_elems = end_bytes / self.elem_bytes.max(1);
        end_elems <= i32::MAX as u64
    }

    /// Zero-copy axis swap (pure by-value FBIP).
    #[must_use]
    pub fn transpose(mut self, a: usize, b: usize) -> Option<Self> {
        let r = usize::from(self.rank);
        if a >= r || b >= r {
            return None;
        }
        self.dims.swap(a, b);
        self.strides.swap(a, b);
        Some(self)
    }

    /// Zero-copy half-open slice `start..start + len` along `axis`.
    #[must_use]
    pub fn slice(mut self, axis: usize, start: u64, len: u64) -> Option<Self> {
        if axis >= usize::from(self.rank) {
            return None;
        }
        let end = start.checked_add(len)?;
        if end > self.dims[axis] {
            return None;
        }
        let delta = start.checked_mul(self.strides[axis])?;
        self.offset = self.offset.checked_add(delta)?;
        self.dims[axis] = len;
        Some(self)
    }

    /// Zero-copy contiguous reshape preserving total element count.
    #[must_use]
    pub fn reshape(self, dims: &[u64]) -> Option<Self> {
        if !self.is_contiguous() {
            return None;
        }
        let old_n = self.numel()?;
        let mut next = Self::contiguous(dims, self.elem_bytes)?;
        if next.numel()? != old_n {
            return None;
        }
        next.offset = self.offset;
        Some(next)
    }

    /// Zero-copy broadcast of a size-1 axis to `extent` (`stride = 0`).
    #[must_use]
    pub fn expand(mut self, axis: usize, extent: u64) -> Option<Self> {
        if axis >= usize::from(self.rank) || self.dims[axis] != 1 {
            return None;
        }
        self.dims[axis] = extent;
        self.strides[axis] = 0;
        Some(self)
    }

    /// Element index in the backing buffer for `coords`.
    pub fn elem_offset(&self, coords: &[u64]) -> Option<u64> {
        let r = usize::from(self.rank);
        if r > MAX_RANK || coords.len() != r {
            return None;
        }
        let mut pos = i128::from(self.offset);
        for (i, &c) in coords.iter().enumerate() {
            if c >= self.dims[i] {
                return None;
            }
            pos = pos.checked_add(i128::from(c) * i128::from(self.strides[i]))?;
        }
        u64::try_from(pos).ok()
    }

    /// Conservative half-open physical byte span `[start, end)` touched by
    /// view.
    pub fn byte_span(&self) -> Option<(u64, u64)> {
        let r = usize::from(self.rank);
        if r > MAX_RANK {
            return None;
        }
        let start = self.offset.checked_mul(self.elem_bytes)?;
        let n = self.numel()?;
        if n == 0 {
            return Some((start, start));
        }
        let mut max_rel = 0i128;
        for i in 0..r {
            let last = i128::from(self.dims[i].saturating_sub(1));
            max_rel = max_rel.checked_add(last * i128::from(self.strides[i]))?;
        }
        let end_elem = i128::from(self.offset)
            .checked_add(max_rel)?
            .checked_add(1)?;
        let end = u64::try_from(end_elem.checked_mul(i128::from(self.elem_bytes))?).ok()?;
        Some((start, end))
    }

    /// Verify that this view fits inside a buffer of `capacity` bytes.
    pub fn fits_in(&self, capacity: u64) -> bool {
        let Some((start, end)) = self.byte_span() else {
            return false;
        };
        span_end(capacity, start, end - start).is_some()
    }
}

/// Disjoint tile partition along axis 0 proving `0` cross-CTA write aliasing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisjointSplit {
    pub base: ViewSpec,
    pub tile_rows: u64,
    pub tiles: u64,
}

impl DisjointSplit {
    /// Partition `base` along axis 0 into non-overlapping strips of
    /// `tile_rows`.
    pub fn rows(base: ViewSpec, tile_rows: u64) -> Option<Self> {
        if base.rank == 0 || tile_rows == 0 || base.strides[0] == 0 {
            return None;
        }
        let mut inner_max = 0u64;
        for i in 1..usize::from(base.rank) {
            let last = base.dims[i].saturating_sub(1);
            inner_max = inner_max.checked_add(last.checked_mul(base.strides[i])?)?;
        }
        if inner_max >= base.strides[0] {
            return None;
        }
        let tiles = base.dims[0].div_ceil(tile_rows);
        Some(Self {
            base,
            tile_rows,
            tiles,
        })
    }

    /// Exclusive view owned by tile `idx` (`0..self.tiles`).
    pub fn tile(&self, idx: u64) -> Option<ViewSpec> {
        if idx >= self.tiles {
            return None;
        }
        let start = idx.checked_mul(self.tile_rows)?;
        let len = (self.base.dims[0] - start).min(self.tile_rows);
        self.base.slice(0, start, len)
    }

    /// True iff two distinct tiles write strictly disjoint byte spans.
    pub fn disjoint(&self, a: u64, b: u64) -> bool {
        if a == b {
            return false;
        }
        let (Some(va), Some(vb)) = (self.tile(a), self.tile(b)) else {
            return false;
        };
        let (Some((as_, ae)), Some((bs, be))) = (va.byte_span(), vb.byte_span()) else {
            return false;
        };
        !overlaps(as_, ae, bs, be)
    }
}

/// Exact integer-exponent shape anchor (CubeCL `tune/key/anchor.rs`) avoiding
/// `ln(2^k)/ln(2)` overshoot on exact powers of two.
pub fn anchor_size(size: u64, min_bucket: u64, max_bucket: u64) -> u64 {
    let lo = min_bucket.max(1);
    let hi = max_bucket.max(lo);
    if size <= lo {
        return lo;
    }
    if size >= hi {
        return hi;
    }
    size.next_power_of_two().clamp(lo, hi)
}

/// Block-scaled low-bit storage layout covering unscaled (`F32`, `F16`, `FP8`)
/// and microscaled (`MXFP4`, `NVFP4`) tensor buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockLayout {
    /// Payload bits per logical element (`4`, `8`, `16`, or `32`).
    pub elem_bits: u8,
    /// Elements sharing one block scale (`0` = unscaled scalar).
    pub group_size: u16,
    /// Scale factor bytes per group (`0` when unscaled, `1` for E8M0/FP8, `2`
    /// for F16).
    pub scale_bytes: u8,
}

impl BlockLayout {
    /// Unscaled 32-bit IEEE-754 floating-point layout.
    pub const fn f32() -> Self {
        Self {
            elem_bits: 32,
            group_size: 0,
            scale_bytes: 0,
        }
    }

    /// Unscaled 16-bit floating-point layout (`FP16` / `BF16`).
    pub const fn f16() -> Self {
        Self {
            elem_bits: 16,
            group_size: 0,
            scale_bytes: 0,
        }
    }

    /// Unscaled 8-bit floating-point layout (`E4M3` / `E5M2`).
    pub const fn fp8() -> Self {
        Self {
            elem_bits: 8,
            group_size: 0,
            scale_bytes: 0,
        }
    }

    /// OCP MXFP4 (`E2M1` 4-bit payload, 32-element blocks, 1-byte `E8M0`
    /// exponent scale).
    pub const fn mx_fp4() -> Self {
        Self {
            elem_bits: 4,
            group_size: 32,
            scale_bytes: 1,
        }
    }

    /// NVIDIA NVFP4 (`E2M1` 4-bit payload, 16-element blocks, 1-byte `E4M3`
    /// block scale).
    pub const fn nv_fp4() -> Self {
        Self {
            elem_bits: 4,
            group_size: 16,
            scale_bytes: 1,
        }
    }

    /// Checked packed payload bytes `ceil(numel * elem_bits / 8)`.
    pub fn data_bytes(self, numel: u64) -> Option<u64> {
        if self.elem_bits == 0 {
            return None;
        }
        let bits = u128::from(numel).checked_mul(u128::from(self.elem_bits))?;
        u64::try_from(bits.div_ceil(8)).ok()
    }

    /// Checked block-scale metadata bytes (`0` when `group_size == 0`, else
    /// `ceil(numel / group_size) * scale_bytes`).
    pub fn scale_bytes(self, numel: u64) -> Option<u64> {
        if self.group_size == 0 {
            return Some(0);
        }
        let groups = numel.div_ceil(u64::from(self.group_size));
        groups.checked_mul(u64::from(self.scale_bytes))
    }

    /// Checked total storage bytes (`data_bytes + scale_bytes`).
    pub fn total_bytes(self, numel: u64) -> Option<u64> {
        self.data_bytes(numel)?
            .checked_add(self.scale_bytes(numel)?)
    }
}

/// Checked byte size for 2D matrix buffers.
pub fn matrix_bytes(rows: u64, cols: u64, elem_bytes: u64) -> Option<u64> {
    view_bytes(rows, cols, elem_bytes)
}
