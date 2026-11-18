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
        self.slabs.len()
    }

    /// Borrow all write-once sealed 256-row slabs.
    #[inline(always)]
    pub fn sealed_slabs(&self) -> &[Arc<SealedSlab>] {
        &self.slabs
    }

    /// Borrow the unsealed tail rows `(tail_start_row, tail_slice,
    /// tail_nrows)`.
    #[inline(always)]
    pub fn tail_rows(&self) -> (usize, &[f64], usize) {
        let tail_start = self.slabs.len() * CHUNK_ROWS;
        let nrows = self.nrows.saturating_sub(tail_start);
        let len = nrows * self.ncols;
        (tail_start, &self.tail.as_slice()[..len], nrows)
    }

    /// True if `self` and `other` share identical `Arc` slab directory and tail
    /// pointers.
    #[inline(always)]
    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.slabs, &other.slabs) && Arc::ptr_eq(&self.tail, &other.tail)
    }

    /// True if `self` and `other` share the sealed slab directory `Arc`, or if
    /// all sealed slab `Arc<SealedSlab>` entries up to `min(len)` are
    /// pointer-equal.
    pub fn shares_slabs(&self, other: &Self) -> bool {
        if Arc::ptr_eq(&self.slabs, &other.slabs) {
            return true;
        }
        let common = self.slabs.len().min(other.slabs.len());
        (0..common).all(|i| Arc::ptr_eq(&self.slabs[i], &other.slabs[i]))
    }

    /// Raw allocation pointer of the active tail chunk (for verifying zero-copy
    /// FBIP append in unit tests).
    #[inline(always)]
    pub fn tail_ptr(&self) -> *const f64 {
        self.tail.allocation_ptr()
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
        if chunk_idx < self.slabs.len() {
            &self.slabs[chunk_idx].raw_slice()[start..end]
        } else {
            &self.tail.as_slice()[start..end]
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
        if let Some(out_slice) = out.as_slice_mut() {
            let chunk_elems = CHUNK_ROWS * self.ncols;
            let mut offset = 0;
            for slab in self.slabs.iter() {
                out_slice[offset..offset + chunk_elems].copy_from_slice(slab.raw_slice());
                offset += chunk_elems;
            }
            let tail_rows = self.nrows - self.slabs.len() * CHUNK_ROWS;
            let tail_len = tail_rows * self.ncols;
            if tail_len > 0 {
                out_slice[offset..offset + tail_len]
                    .copy_from_slice(&self.tail.as_slice()[..tail_len]);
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
        if self.slabs.is_empty() {
            ArrayView2::from_shape(
                (self.nrows, self.ncols),
                &self.tail.as_slice()[..self.nrows * self.ncols],
            )
            .ok()
        } else {
            None
        }
    }

    pub fn view_owned(&self) -> std::borrow::Cow<'_, [f64]> {
        if self.slabs.is_empty() {
            std::borrow::Cow::Borrowed(&self.tail.as_slice()[..self.nrows * self.ncols])
        } else {
            std::borrow::Cow::Owned(self.to_array().into_raw_vec_and_offset().0)
        }
    }

    /// Iterate over contiguous 64-byte-aligned `(start_row_index, chunk_view)`
    /// blocks without copying.
    pub fn iter_chunks(&self) -> impl Iterator<Item = (usize, ArrayView2<'_, f64>)> + '_ {
        let ncols = self.ncols;
        let slab_iter = self
            .slabs
            .iter()
            .enumerate()
            .filter_map(move |(idx, slab)| {
                let start_row = idx * CHUNK_ROWS;
                ArrayView2::from_shape((CHUNK_ROWS, ncols), slab.raw_slice())
                    .ok()
                    .map(|v| (start_row, v))
            });
        let tail_start = self.slabs.len() * CHUNK_ROWS;
        let tail_rows = self.nrows.saturating_sub(tail_start);
        let tail_iter = (tail_rows > 0).then(|| {
            let len = tail_rows * ncols;
            ArrayView2::from_shape((tail_rows, ncols), &self.tail.as_slice()[..len])
                .ok()
                .map(|v| (tail_start, v))
        });
        slab_iter.chain(tail_iter.flatten())
    }
}
