//! Pure geometric bounds and column-view accessors on [`SlabGeometry`].

use ndarray::ArrayView2;

use super::{CHUNK_ROWS, SlabGeometry};

impl SlabGeometry {
    #[inline(always)]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    #[inline(always)]
    pub fn lo(&self) -> &[f64] {
        &self.lo
    }

    #[inline(always)]
    pub fn hi(&self) -> &[f64] {
        &self.hi
    }

    #[inline(always)]
    pub fn row_sq(&self) -> &[f32; CHUNK_ROWS] {
        &self.row_sq
    }

    /// Contiguous 64-byte-aligned 256-lane centered column `j`.
    #[inline(always)]
    pub fn col_slice(&self, j: usize) -> &[f32] {
        let base = j * CHUNK_ROWS;
        &self.cols_slice()[base..base + CHUNK_ROWS]
    }

    /// Standard-layout `(ncols, 256)` view ready for `general_mat_mul`.
    #[inline(always)]
    pub fn cols_view(&self) -> ArrayView2<'_, f32> {
        ArrayView2::from_shape((self.ncols, CHUNK_ROWS), self.cols_slice())
            .expect("SlabGeometry cols shape matches")
    }

    /// Compute scaled squared centered row norms `sum_j inv_sq[j] * c_{r,
    /// j}^2`.
    pub fn scaled_sq(&self, inv_sq: &[f32], out: &mut [f32; CHUNK_ROWS]) {
        out.fill(0.0);
        let all_cols = self.cols_slice();
        for (j, &w2) in inv_sq.iter().enumerate().take(self.ncols) {
            let col = &all_cols[j * CHUNK_ROWS..(j + 1) * CHUNK_ROWS];
            for r in 0..CHUNK_ROWS {
                let c = col[r];
                out[r] = (w2 * c).mul_add(c, out[r]);
            }
        }
    }

    /// Exact minimum squared distance between query box `[q_lo, q_hi]` and this
    /// slab's AABB `[lo, hi]`.
    pub fn box_dist2(&self, q_lo: &[f64], q_hi: &[f64], x_scale: Option<&[f64]>) -> f64 {
        let mut sum = 0.0_f64;
        if let Some(sc) = x_scale {
            for j in 0..self.ncols {
                let gap = (self.lo[j] - q_hi[j]).max(q_lo[j] - self.hi[j]).max(0.0);
                if gap > 0.0 {
                    let g = gap / sc[j];
                    sum += g * g;
                }
            }
        } else {
            for j in 0..self.ncols {
                let gap = (self.lo[j] - q_hi[j]).max(q_lo[j] - self.hi[j]).max(0.0);
                sum += gap * gap;
            }
        }
        sum
    }

    /// Exact minimum squared distance between point `q` and this slab's AABB,
    /// early-exiting once partial sum exceeds `limit`.
    #[inline]
    pub fn point_dist2(&self, q: &[f64], x_scale: Option<&[f64]>, limit: f64) -> f64 {
        let mut sum = 0.0_f64;
        if let Some(sc) = x_scale {
            for j in 0..self.ncols {
                let v = q[j];
                let gap = (self.lo[j] - v).max(v - self.hi[j]);
                if gap > 0.0 {
                    let g = gap / sc[j];
                    sum += g * g;
                    if sum > limit {
                        return sum;
                    }
                }
            }
        } else {
            for j in 0..self.ncols {
                let v = q[j];
                let gap = (self.lo[j] - v).max(v - self.hi[j]);
                if gap > 0.0 {
                    sum += gap * gap;
                    if sum > limit {
                        return sum;
                    }
                }
            }
        }
        sum
    }
}
