//! Tiled slab search, sparse-delta scoring, and exact candidate refinement.

use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2};

use super::context::{StreamCtx, TileScratch, TopKScratch, exact_dist2};
use crate::candidates::PullPool;
use crate::scratch::{CHUNK_ROWS, SlabGeometry};

fn tile_pruned(shortlists: &[TopKScratch], tile_len: usize, box_lb: f64) -> bool {
    if box_lb <= 0.0 {
        return false;
    }
    let mut max_worst = 0.0_f64;
    for sl in shortlists.iter().take(tile_len) {
        if !sl.full() {
            return false;
        }
        let w = sl.worst();
        if !w.is_finite() {
            return false;
        }
        if w > max_worst {
            max_worst = w;
        }
    }
    box_lb > max_worst * 1.0001 + 1e-9
}

fn cand_pruned(sl: &TopKScratch, box_lb: f64) -> bool {
    box_lb > 0.0 && sl.full() && sl.worst().is_finite() && box_lb > sl.worst() * 1.0001 + 1e-9
}

fn sparse_alpha(
    p_i: &[usize],
    p_v: &[f64],
    ctr: &[f64],
    mean: &[f64],
    is2_64: Option<&[f64]>,
    betas: &mut [f32],
) -> f32 {
    let mut sum_alpha = 0.0_f64;
    if let Some(w2) = is2_64 {
        for (p, (&j, &qv)) in p_i.iter().zip(p_v).enumerate() {
            let cv = ctr[j];
            let mv = mean[j];
            let delta = qv - cv;
            let sw2 = w2[j];
            sum_alpha += delta * ((qv - mv) + (cv - mv)) * sw2;
            betas[p] = (-2.0 * delta * sw2) as f32;
        }
    } else {
        for (p, (&j, &qv)) in p_i.iter().zip(p_v).enumerate() {
            let cv = ctr[j];
            let mv = mean[j];
            let delta = qv - cv;
            sum_alpha += delta * ((qv - mv) + (cv - mv));
            betas[p] = (-2.0 * delta) as f32;
        }
    }
    sum_alpha as f32
}

#[allow(clippy::too_many_arguments)]
fn center_dense(
    q_all: &[f64],
    tile_len: usize,
    d: usize,
    mean: &[f64],
    inv_scale: Option<&[f32]>,
    inv_sq: Option<&[f32]>,
    a_buf: &mut [f32],
    q_sq: &mut [f32],
) {
    if let (Some(is), Some(is2)) = (inv_scale, inv_sq) {
        for b in 0..tile_len {
            let q_row = &q_all[b * d..(b + 1) * d];
            let a_row = &mut a_buf[b * d..(b + 1) * d];
            let mut sq = 0.0_f32;
            for j in 0..d {
                let diff = (q_row[j] - mean[j]) as f32;
                let qs = diff * is[j];
                sq = qs.mul_add(qs, sq);
                a_row[j] = diff * is2[j];
            }
            q_sq[b] = sq;
        }
    } else {
        for b in 0..tile_len {
            let q_row = &q_all[b * d..(b + 1) * d];
            let a_row = &mut a_buf[b * d..(b + 1) * d];
            let mut sq = 0.0_f32;
            for j in 0..d {
                let diff = (q_row[j] - mean[j]) as f32;
                sq = diff.mul_add(diff, sq);
                a_row[j] = diff;
            }
            q_sq[b] = sq;
        }
    }
}

impl<P: PullPool + ?Sized> StreamCtx<'_, P> {
    fn find_small(&self, cand_start: usize, tile_len: usize, scratch: &mut TileScratch) {
        let d = self.num_dim;
        let (tail_start, tail_slice, tail_nrows) = self.x_log.tail_rows();
        for b in 0..tile_len {
            let q_mut = &mut scratch.q_rows.slice_mut()[b * d..(b + 1) * d];
            self.pool.write_row(cand_start + b, q_mut);
            let mut sl = core::mem::take(&mut scratch.shortlists[b]).reset(self.k);
            if d == 0 {
                for r in 0..self.x_log.nrows() {
                    sl = sl.push(0.0, r);
                }
            } else {
                for r in 0..tail_nrows {
                    let target = &tail_slice[r * d..(r + 1) * d];
                    sl = sl.push(exact_dist2(q_mut, target, self.x_scale), tail_start + r);
                }
            }
            scratch.shortlists[b] = sl;
        }
    }

    fn load_queries(&self, cand_start: usize, tile_len: usize, scratch: &mut TileScratch) -> bool {
        let d = self.num_dim;
        let mut all_sparse = self.center.is_some() && self.d2_base.is_some();
        if let Some(ctr) = self.center {
            let cap = self.sparse_cap;
            for b in 0..tile_len {
                let cand = cand_start + b;
                let q_mut = &mut scratch.q_rows.slice_mut()[b * d..(b + 1) * d];
                let p_i = &mut scratch.pert_idx[b * cap..(b + 1) * cap];
                let p_v = &mut scratch.pert_val[b * cap..(b + 1) * cap];
                if let Some(kp) = self.pool.pack_deltas(cand, p_i, p_v)
                    && kp * 2 < d
                {
                    q_mut.copy_from_slice(ctr);
                    for p in 0..kp {
                        q_mut[p_i[p]] = p_v[p];
                    }
                    scratch.pert_len[b] = kp;
                    scratch.is_sparse[b] = true;
                } else {
                    self.pool.write_row(cand, q_mut);
                    scratch.pert_len[b] = 0;
                    scratch.is_sparse[b] = false;
                    all_sparse = false;
                }
                scratch.shortlists[b] =
                    core::mem::take(&mut scratch.shortlists[b]).reset(self.shortlist_k);
            }
        } else {
            for b in 0..tile_len {
                let q_mut = &mut scratch.q_rows.slice_mut()[b * d..(b + 1) * d];
                self.pool.write_row(cand_start + b, q_mut);
                scratch.is_sparse[b] = false;
                scratch.shortlists[b] =
                    core::mem::take(&mut scratch.shortlists[b]).reset(self.shortlist_k);
            }
        }
        all_sparse
    }

    fn scan_tail(&self, tile_len: usize, scratch: &mut TileScratch) {
        let (tail_start, tail_slice, tail_nrows) = self.x_log.tail_rows();
        if tail_nrows == 0 {
            return;
        }
        let d = self.num_dim;
        let q_all = scratch.q_rows.as_slice();
        for b in 0..tile_len {
            let q_row = &q_all[b * d..(b + 1) * d];
            let mut sl = core::mem::take(&mut scratch.shortlists[b]);
            for r in 0..tail_nrows {
                let target = &tail_slice[r * d..(r + 1) * d];
                sl = sl.push(exact_dist2(q_row, target, self.x_scale), tail_start + r);
            }
            scratch.shortlists[b] = sl;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn score_sparse(
        &self,
        geom: &SlabGeometry,
        base_d2: &[f32; CHUNK_ROWS],
        ctr: &[f64],
        start_r: usize,
        box_lb: f64,
        tile_len: usize,
        scratch: &mut TileScratch,
    ) {
        let mean = geom.mean();
        let cap = self.sparse_cap;
        let is2_64 = self.inv_sq64.as_deref();
        for b in 0..tile_len {
            if cand_pruned(&scratch.shortlists[b], box_lb) {
                continue;
            }
            let mut sl = core::mem::take(&mut scratch.shortlists[b]);
            let kp = scratch.pert_len[b];
            let p_i = &scratch.pert_idx[b * cap..b * cap + kp];
            let p_v = &scratch.pert_val[b * cap..b * cap + kp];
            let alpha32 = sparse_alpha(p_i, p_v, ctr, mean, is2_64, &mut scratch.betas);
            let acc = &mut scratch.acc.0;
            for r in 0..CHUNK_ROWS {
                acc[r] = base_d2[r] + alpha32;
            }
            for p in 0..kp {
                let col = geom.col_slice(p_i[p]);
                let beta = scratch.betas[p];
                for r in 0..CHUNK_ROWS {
                    acc[r] = beta.mul_add(col[r], acc[r]);
                }
            }
            let mut worst = if sl.full() { sl.worst() } else { f64::INFINITY };
            let d = self.num_dim;
            let q_row = &scratch.q_rows.as_slice()[b * d..(b + 1) * d];
            for (r, &acc_r) in acc.iter().enumerate().take(CHUNK_ROWS) {
                let est = if acc_r.is_finite() {
                    f64::from(acc_r.max(0.0))
                } else {
                    exact_dist2(q_row, self.x_log.row_slice(start_r + r), self.x_scale)
                };
                if est < worst || !sl.full() {
                    sl = sl.push(est, start_r + r);
                    if sl.full() {
                        worst = sl.worst();
                    }
                }
            }
            scratch.shortlists[b] = sl;
        }
    }

    fn score_dense(
        &self,
        geom: &SlabGeometry,
        s_idx: usize,
        start_r: usize,
        box_lb: f64,
        tile_len: usize,
        scratch: &mut TileScratch,
    ) {
        let d = self.num_dim;
        center_dense(
            scratch.q_rows.as_slice(),
            tile_len,
            d,
            geom.mean(),
            self.inv_scale.as_deref(),
            self.inv_sq.as_deref(),
            &mut scratch.a_buf,
            &mut scratch.q_sq,
        );
        let a_view = ArrayView2::from_shape((tile_len, d), &scratch.a_buf[..tile_len * d])
            .expect("a_view shape");
        let mut dots_view = ArrayViewMut2::from_shape(
            (tile_len, CHUNK_ROWS),
            &mut scratch.dots[..tile_len * CHUNK_ROWS],
        )
        .expect("dots_view shape");
        general_mat_mul(
            -2.0_f32,
            &a_view,
            &geom.cols_view(),
            0.0_f32,
            &mut dots_view,
        );

        let norms = &self.slab_norms[s_idx];
        for b in 0..tile_len {
            if cand_pruned(&scratch.shortlists[b], box_lb) {
                continue;
            }
            let mut sl = core::mem::take(&mut scratch.shortlists[b]);
            let q2 = scratch.q_sq[b];
            let d_row = &scratch.dots[b * CHUNK_ROWS..(b + 1) * CHUNK_ROWS];
            let q_row = &scratch.q_rows.as_slice()[b * d..(b + 1) * d];
            let mut worst = if sl.full() { sl.worst() } else { f64::INFINITY };
            for r in 0..CHUNK_ROWS {
                let raw = q2 + norms[r] + d_row[r];
                let est = if raw.is_finite() {
                    f64::from(raw.max(0.0))
                } else {
                    exact_dist2(q_row, self.x_log.row_slice(start_r + r), self.x_scale)
                };
                if est < worst || !sl.full() {
                    sl = sl.push(est, start_r + r);
                    if sl.full() {
                        worst = sl.worst();
                    }
                }
            }
            scratch.shortlists[b] = sl;
        }
    }

    pub(super) fn find_tile(&self, cand_start: usize, tile_len: usize, scratch: &mut TileScratch) {
        let slabs = self.x_log.sealed_slabs();
        if slabs.is_empty() || self.num_dim == 0 {
            self.find_small(cand_start, tile_len, scratch);
            return;
        }
        let all_sparse = self.load_queries(cand_start, tile_len, scratch);
        self.scan_tail(tile_len, scratch);

        for &(s_idx, box_lb) in &self.slab_order {
            if tile_pruned(&scratch.shortlists, tile_len, box_lb) {
                break;
            }
            let geom = slabs[s_idx].geometry();
            let start_r = s_idx * CHUNK_ROWS;
            if all_sparse
                && let (Some(ctr), Some(d2_slabs)) = (self.center, self.d2_base.as_deref())
            {
                self.score_sparse(
                    geom,
                    &d2_slabs[s_idx],
                    ctr,
                    start_r,
                    box_lb,
                    tile_len,
                    scratch,
                );
            } else {
                self.score_dense(geom, s_idx, start_r, box_lb, tile_len, scratch);
            }
        }
    }

    #[inline]
    pub(super) fn refine_cand(&self, b: usize, scratch: &mut TileScratch) {
        let d = self.num_dim;
        if self.x_log.sealed_slabs().is_empty() || d == 0 {
            core::mem::swap(&mut scratch.topk, &mut scratch.shortlists[b]);
            return;
        }
        let mut topk = core::mem::take(&mut scratch.topk).reset(self.k);
        let q_row = &scratch.q_rows.as_slice()[b * d..(b + 1) * d];
        for &(_, t) in scratch.shortlists[b].as_slice() {
            let d2_exact = exact_dist2(q_row, self.x_log.row_slice(t), self.x_scale);
            topk = topk.push(d2_exact, t);
        }
        scratch.topk = topk;
    }
}
