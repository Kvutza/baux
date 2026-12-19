//! Zero-copy views, slab sharing predicates, and row accessors on [`ImLog`].

use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use super::{CHUNK_ROWS, ImLog, SealedSlab};
use crate::error::ENNError;

impl ImLog {
    #[inline(always)]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.nrows
    }

    #[inline(always)]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.nrows == 0
    }

    #[inline(always)]
    pub fn num_slabs(&self) -> usize {
        self.sealed_slabs().len()
    }

    /// Borrow all write-once sealed 256-row slabs.
    #[inline(always)]
    pub fn sealed_slabs(&self) -> &[Arc<SealedSlab>] {
        self.slabs.as_deref().map_or(&[], Vec::as_slice)
    }

    #[inline(always)]
    fn tail_slice(&self) -> &[f64] {
        self.tail
            .as_deref()
            .map_or(&[], super::AlignedBuffer::as_slice)
    }

    /// Borrow the unsealed tail rows `(tail_start_row, tail_slice,
    /// tail_nrows)`.
    #[inline(always)]
    pub fn tail_rows(&self) -> (usize, &[f64], usize) {
        let tail_start = self.num_slabs() * CHUNK_ROWS;
        let nrows = self.nrows.saturating_sub(tail_start);
        let len = nrows * self.ncols;
        (tail_start, &self.tail_slice()[..len], nrows)
    }

    /// True if `self` and `other` share identical `Arc` slab directory and tail
    /// pointers.
    #[inline(always)]
    pub fn shares_storage(&self, other: &Self) -> bool {
        let same_slabs = match (&self.slabs, &other.slabs) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        let same_tail = match (&self.tail, &other.tail) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        same_slabs && same_tail
    }

    /// True if `self` and `other` share the sealed slab directory `Arc`, or if
    /// all sealed slab `Arc<SealedSlab>` entries up to `min(len)` are
    /// pointer-equal.
    pub fn shares_slabs(&self, other: &Self) -> bool {
        if let (Some(a), Some(b)) = (&self.slabs, &other.slabs)
            && Arc::ptr_eq(a, b)
        {
            return true;
        }
        let s1 = self.sealed_slabs();
        let s2 = other.sealed_slabs();
        let common = s1.len().min(s2.len());
        (0..common).all(|i| Arc::ptr_eq(&s1[i], &s2[i]))
    }

    /// Raw allocation pointer of the active tail chunk (for verifying zero-copy
    /// FBIP append in unit tests).
    #[inline(always)]
    pub fn tail_ptr(&self) -> *const f64 {
        self.tail
            .as_deref()
            .map_or(core::ptr::null(), super::AlignedBuffer::allocation_ptr)
    }

    /// Borrow row `i` directly from its 64-byte-aligned chunk without copying.
    #[inline]
    pub fn row_slice(&self, i: usize) -> &[f64] {
        assert!(i < self.nrows, "row index {i} out of bounds {}", self.nrows);
        if self.ncols == 0 {
            return &[];
        }
        let chunk_idx = i / CHUNK_ROWS;
        let row_in_chunk = i % CHUNK_ROWS;
        let start = row_in_chunk * self.ncols;
        let end = start + self.ncols;
        let slabs = self.sealed_slabs();
        if chunk_idx < slabs.len() {
            &slabs[chunk_idx].raw_slice()[start..end]
        } else {
            &self.tail_slice()[start..end]
        }
    }

    /// Fallible zero-copy row slice accessor.
    #[inline]
    pub fn checked_slice(&self, i: usize) -> Result<&[f64], ENNError> {
        if i >= self.nrows {
            return Err(ENNError::InvalidParameter(format!(
                "ImLog row index {i} out of range [0, {})",
                self.nrows
            )));
        }
        Ok(self.row_slice(i))
    }

    pub fn row_vec(&self, i: usize) -> Array1<f64> {
        Array1::from(self.row_slice(i).to_vec())
    }

    pub fn checked_row(&self, i: usize) -> Result<Array1<f64>, ENNError> {
        Ok(Array1::from(self.checked_slice(i)?.to_vec()))
    }

    pub fn gather_rows(&self, indices: &[usize]) -> Array2<f64> {
        let mut out = Array2::zeros((indices.len(), self.ncols));
        if self.ncols == 0 {
            return out;
        }
        for (new_i, &old_i) in indices.iter().enumerate() {
            let slice = self.row_slice(old_i);
            out.row_mut(new_i).assign(&ArrayView1::from(slice));
        }
        out
    }

    pub fn to_array(&self) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((self.nrows, self.ncols));
        if self.nrows == 0 || self.ncols == 0 {
            return out;
        }
        let slabs = self.sealed_slabs();
        if let Some(out_slice) = out.as_slice_mut() {
            let chunk_elems = CHUNK_ROWS * self.ncols;
            let mut offset = 0;
            for slab in slabs.iter() {
                out_slice[offset..offset + chunk_elems].copy_from_slice(slab.raw_slice());
                offset += chunk_elems;
            }
            let tail_rows = self.nrows - slabs.len() * CHUNK_ROWS;
            let tail_len = tail_rows * self.ncols;
            if tail_len > 0 {
                out_slice[offset..offset + tail_len]
                    .copy_from_slice(&self.tail_slice()[..tail_len]);
            }
        } else {
            for (i, mut row) in out.axis_iter_mut(Axis(0)).enumerate() {
                row.assign(&ArrayView1::from(self.row_slice(i)));
            }
        }
        out
    }

    /// Zero-copy contiguous 2D view when all rows fit in the active tail chunk
    /// (`nrows <= CHUNK_ROWS`).
    pub fn view(&self) -> Option<ArrayView2<'_, f64>> {
        if self.sealed_slabs().is_empty() {
            ArrayView2::from_shape(
                (self.nrows, self.ncols),
                &self.tail_slice()[..self.nrows * self.ncols],
            )
            .ok()
        } else {
            None
        }
    }

    pub fn view_owned(&self) -> std::borrow::Cow<'_, [f64]> {
        if self.sealed_slabs().is_empty() {
            std::borrow::Cow::Borrowed(&self.tail_slice()[..self.nrows * self.ncols])
        } else {
            std::borrow::Cow::Owned(self.to_array().into_raw_vec_and_offset().0)
        }
    }

    /// Iterate over contiguous 64-byte-aligned `(start_row_index, chunk_view)`
    /// blocks without copying.
    pub fn iter_chunks(&self) -> impl Iterator<Item = (usize, ArrayView2<'_, f64>)> + '_ {
        let ncols = self.ncols;
        let slabs = self.sealed_slabs();
        let slab_iter = slabs.iter().enumerate().filter_map(move |(idx, slab)| {
            let start_row = idx * CHUNK_ROWS;
            ArrayView2::from_shape((CHUNK_ROWS, ncols), slab.raw_slice())
                .ok()
                .map(|v| (start_row, v))
        });
        let tail_start = slabs.len() * CHUNK_ROWS;
        let tail_rows = self.nrows.saturating_sub(tail_start);
        let tail_iter = (tail_rows > 0).then(|| {
            let len = tail_rows * ncols;
            ArrayView2::from_shape((tail_rows, ncols), &self.tail_slice()[..len])
                .ok()
                .map(|v| (tail_start, v))
        });
        slab_iter.chain(tail_iter.flatten())
    }
}
