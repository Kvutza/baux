//! FBIP construction and append transitions for [`ImLog`].

use std::sync::Arc;

use ndarray::{Array2, ArrayView2, Axis};

use super::{AlignedBuffer, CHUNK_ROWS, ImLog, SealedSlab};
use crate::error::ENNError;

fn append_view(buf: &mut AlignedBuffer, view: ArrayView2<'_, f64>) {
    if let Some(slice) = view.as_slice() {
        buf.extend_slice(slice);
    } else {
        for row in view.axis_iter(Axis(0)) {
            if let Some(row_slice) = row.as_slice() {
                buf.extend_slice(row_slice);
            } else {
                for &val in row.iter() {
                    buf.extend_slice(core::slice::from_ref(&val));
                }
            }
        }
    }
}

impl Default for ImLog {
    fn default() -> Self {
        Self::empty()
    }
}

impl ImLog {
    /// Construct an empty log whose column width is adopted on the first write
    /// (or kept at 0).
    pub fn empty() -> Self {
        Self {
            slabs: Arc::new(Vec::new()),
            tail: Arc::new(AlignedBuffer::default()),
            nrows: 0,
            ncols: 0,
        }
    }

    /// Construct an empty log with fixed column count `ncols` and pre-reserved
    /// 64-byte-aligned tail chunk capacity.
    pub fn with_cols(ncols: usize) -> Self {
        let cap = CHUNK_ROWS.saturating_mul(ncols);
        Self {
            slabs: Arc::new(Vec::new()),
            tail: Arc::new(AlignedBuffer::with_capacity(cap)),
            nrows: 0,
            ncols,
        }
    }

    /// Construct an [`ImLog`] from an owned 2D array.
    pub fn from_array(a: Array2<f64>) -> Self {
        let (nrows, ncols) = a.dim();
        if ncols == 0 {
            return Self {
                slabs: Arc::new(Vec::new()),
                tail: Arc::new(AlignedBuffer::default()),
                nrows,
                ncols: 0,
            };
        }
        let a = a.as_standard_layout().into_owned();
        let slice = a.as_slice().expect("standard layout slice");
        let chunk_elems = CHUNK_ROWS * ncols;
        let full_chunks = nrows / CHUNK_ROWS;
        let mut slabs = Vec::with_capacity(full_chunks);
        let mut offset = 0;
        for _ in 0..full_chunks {
            let mut chunk = AlignedBuffer::with_capacity(chunk_elems);
            chunk.extend_slice(&slice[offset..offset + chunk_elems]);
            slabs.push(Arc::new(SealedSlab::new(chunk, ncols)));
            offset += chunk_elems;
        }
        let remainder = &slice[offset..];
        let mut tail = AlignedBuffer::with_capacity(chunk_elems.max(remainder.len()));
        tail.extend_slice(remainder);
        Self {
            slabs: Arc::new(slabs),
            tail: Arc::new(tail),
            nrows,
            ncols,
        }
    }

    /// Append a single row slice using FBIP (`Arc::make_mut` on the active
    /// tail).
    pub fn push_slice(self, row: &[f64]) -> Result<Self, ENNError> {
        let view =
            ArrayView2::from_shape((1, row.len()), row).map_err(|_| ENNError::InvalidShape {
                expected: vec![1, self.ncols],
                got: vec![1, row.len()],
            })?;
        self.push_rows(&view)
    }

    /// Append a 2D batch of rows using FBIP (`Arc::make_mut` on the active tail
    /// chunk when uniquely owned, copy-on-write on only the active tail chunk
    /// when shared across forks).
    pub fn push_rows(mut self, extra: &ArrayView2<f64>) -> Result<Self, ENNError> {
        if self.nrows == 0 && self.ncols == 0 {
            self.ncols = extra.ncols();
            if self.ncols > 0 {
                let cap = CHUNK_ROWS * self.ncols;
                let tail_mut = Arc::make_mut(&mut self.tail);
                tail_mut.reserve_floats(cap);
            }
        } else if extra.ncols() != self.ncols {
            return Err(ENNError::InvalidShape {
                expected: vec![self.nrows, self.ncols],
                got: vec![extra.nrows(), extra.ncols()],
            });
        }

        let n_extra = extra.nrows();
        if n_extra == 0 {
            return Ok(self);
        }
        if self.ncols == 0 {
            self.nrows += n_extra;
            return Ok(self);
        }

        let chunk_elems = CHUNK_ROWS * self.ncols;
        let current_tail_rows = self.tail.len() / self.ncols;
        let needed = CHUNK_ROWS - current_tail_rows;

        if n_extra < needed {
            let tail_mut = Arc::make_mut(&mut self.tail);
            tail_mut.reserve_floats(chunk_elems);
            append_view(tail_mut, *extra);
            self.nrows += n_extra;
            return Ok(self);
        }

        let mut extra_row_start = 0;
        if current_tail_rows > 0 {
            let tail_mut = Arc::make_mut(&mut self.tail);
            tail_mut.reserve_floats(chunk_elems);
            let head_view = extra.slice_axis(Axis(0), ndarray::Slice::from(..needed));
            append_view(tail_mut, head_view);
            let sealed_arc = core::mem::replace(
                &mut self.tail,
                Arc::new(AlignedBuffer::with_capacity(chunk_elems)),
            );
            let raw_buf = Arc::try_unwrap(sealed_arc).unwrap_or_else(|shared| (*shared).clone());
            Arc::make_mut(&mut self.slabs).push(Arc::new(SealedSlab::new(raw_buf, self.ncols)));
            extra_row_start = needed;
        }

        if extra_row_start + CHUNK_ROWS <= n_extra {
            let slabs_mut = Arc::make_mut(&mut self.slabs);
            while extra_row_start + CHUNK_ROWS <= n_extra {
                let end = extra_row_start + CHUNK_ROWS;
                let chunk_view =
                    extra.slice_axis(Axis(0), ndarray::Slice::from(extra_row_start..end));
                let mut chunk_buf = AlignedBuffer::with_capacity(chunk_elems);
                append_view(&mut chunk_buf, chunk_view);
                slabs_mut.push(Arc::new(SealedSlab::new(chunk_buf, self.ncols)));
                extra_row_start = end;
            }
        }

        let rem = n_extra - extra_row_start;
        if rem > 0 {
            let tail_mut = Arc::make_mut(&mut self.tail);
            tail_mut.reserve_floats(chunk_elems);
            let rem_view =
                extra.slice_axis(Axis(0), ndarray::Slice::from(extra_row_start..n_extra));
            append_view(tail_mut, rem_view);
        }

        self.nrows += n_extra;
        Ok(self)
    }
}
