//! Incremental local-scale tables and characteristic-distance estimators.

use super::Real;

/// Per-row `k`th off-diagonal squared distance (floored at `1e-12`) for an
/// `n x n` distance matrix.
pub fn local_scales(n: usize, k: usize, dist_at: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    (0..n)
        .map(|row| {
            let mut values = (0..n)
                .filter(|&col| col != row)
                .map(|col| dist_at(row, col))
                .filter(|&d| d.is_finite() && d > 0.0)
                .collect::<Vec<_>>();
            if values.is_empty() {
                1.0e-12
            } else {
                values.sort_by(f64::total_cmp);
                values[k.min(values.len()) - 1].max(1.0e-12)
            }
        })
        .collect()
}

#[inline(always)]
fn insert_sorted<T: Real>(slots: &mut [T], d: T, positive_only: bool) {
    let k = slots.len();
    if k == 0 || !d.is_finite() || (positive_only && d <= T::ZERO) || d >= slots[k - 1] {
        return;
    }
    let mut pos = k - 1;
    while pos > 0 && d < slots[pos - 1] {
        slots[pos] = slots[pos - 1];
        pos -= 1;
    }
    slots[pos] = d;
}

fn extend_top<T: Real>(
    prev: &[T],
    old_n: usize,
    added: usize,
    k: usize,
    positive_only: bool,
    dist_at: impl Fn(usize, usize) -> T,
) -> Vec<T> {
    let new_n = old_n + added;
    let mut top = Vec::with_capacity(new_n * k);
    top.extend_from_slice(prev);
    top.resize(new_n * k, T::INFINITY);
    for p in old_n..new_n {
        for j in 0..old_n {
            let d = dist_at(p, j);
            if d.is_finite() && (!positive_only || d > T::ZERO) {
                insert_sorted(&mut top[p * k..(p + 1) * k], d, positive_only);
                insert_sorted(&mut top[j * k..(j + 1) * k], d, positive_only);
            }
        }
        for q in (p + 1)..new_n {
            let d = dist_at(p, q);
            if d.is_finite() && (!positive_only || d > T::ZERO) {
                insert_sorted(&mut top[p * k..(p + 1) * k], d, positive_only);
                insert_sorted(&mut top[q * k..(q + 1) * k], d, positive_only);
            }
        }
    }
    top
}

fn row_tails<T: Real>(top: &[T], rows: usize, k: usize, fallback: T) -> Vec<T> {
    (0..rows)
        .map(|r| {
            let row = &top[r * k..(r + 1) * k];
            row.iter()
                .rev()
                .copied()
                .find(|v| v.is_finite())
                .map_or(fallback, |v| v.max(T::NOISE_FLOOR))
        })
        .collect()
}

/// Incremental per-row top-`k` positive squared-distance table for local-scale
/// non-Euclidean geometries (`O(added * N)` updates on append instead of
/// `O(N^2)` rebuilds).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScaleTable {
    pub k: usize,
    pub rows: usize,
    pub top: Vec<f64>,
}

impl ScaleTable {
    pub fn empty(k: usize) -> Self {
        Self {
            k: k.max(1),
            rows: 0,
            top: Vec::new(),
        }
    }

    pub fn build(n: usize, k: usize, dist_at: impl Fn(usize, usize) -> f64) -> Self {
        Self::empty(k).extend(n, dist_at)
    }

    pub fn extend(&self, added: usize, dist_at: impl Fn(usize, usize) -> f64) -> Self {
        let k = self.k.max(1);
        let top = extend_top(&self.top, self.rows, added, k, true, dist_at);
        Self {
            k,
            rows: self.rows + added,
            top,
        }
    }

    pub fn sq_scales(&self) -> Vec<f64> {
        row_tails(&self.top, self.rows, self.k.max(1), 1.0e-12)
    }

    pub fn sqrt_scales(&self) -> Vec<f64> {
        self.sq_scales().into_iter().map(Real::sqrt).collect()
    }
}

/// Incremental `f32` per-row top-`k` squared-distance table matching
/// device-side `local_radii` bit-for-bit in `O(added * N)` on append.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RadiiTable {
    pub k: usize,
    pub rows: usize,
    pub top: Vec<f32>,
}

impl RadiiTable {
    pub fn empty(k: usize) -> Self {
        Self::with_rows(k, 0, Vec::new())
    }

    fn with_rows(k: usize, rows: usize, top: Vec<f32>) -> Self {
        Self {
            k: k.max(1),
            rows,
            top,
        }
    }

    pub fn build(n: usize, k: usize, dist_at: impl Fn(usize, usize) -> f32) -> Self {
        Self::empty(k).extend(n, dist_at)
    }

    pub fn extend(&self, added: usize, dist_at: impl Fn(usize, usize) -> f32) -> Self {
        let k = self.k.max(1);
        let top = extend_top(&self.top, self.rows, added, k, false, dist_at);
        Self::with_rows(k, self.rows + added, top)
    }

    pub fn radii(&self) -> Vec<f32> {
        row_tails(&self.top, self.rows, self.k.max(1), 1.0_f32)
    }
}

/// Mean positive finite off-diagonal squared distance across an `n x n`
/// distance matrix, floored at `1e-12` (fallback `1.0`).
pub fn characteristic_distance(n: usize, dist_at: impl Fn(usize, usize) -> f64) -> f64 {
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for row in 0..n {
        for col in 0..n {
            let d = dist_at(row, col);
            if row != col && d.is_finite() && d > 0.0 {
                sum += d;
                count += 1;
            }
        }
    }
    if count > 0 {
        (sum / count as f64).max(1.0e-12)
    } else {
        1.0
    }
}
