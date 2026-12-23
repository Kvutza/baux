//! Streaming evaluation context, bounded top-$k$ accumulator, and tile scratch.

use core::cmp::Ordering;

use baux::semantics::neighbor::UncertaintyLaw;
use baux::semantics::neighbor::simd::{simd_l2, simd_scaled};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
use baux::neighbor_index::parallel::use_rayon;

use crate::candidates::PullPool;
use crate::model::ENN;
use crate::params::ENNParams;
use crate::scratch::{AlignedBuffer, CHUNK_ROWS, ImLog, SealedSlab};

/// Maximum tile height for non-exact / disk / non-Euclidean ENN backends so
/// `(num_candidates, num_dim)` is never allocated when `num_candidates > 64`.
pub const TILE_ROWS: usize = 64;

#[inline(always)]
fn cmp_neighbor(a: &(f64, usize), b: &(f64, usize)) -> Ordering {
    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
}

/// Bounded streaming top-$k$ nearest-neighbor accumulator with deterministic
/// `(dist2.total_cmp, obs_idx.cmp)` ordering.
#[derive(Default)]
pub(super) struct TopKScratch {
    k: usize,
    items: Vec<(f64, usize)>,
}

impl TopKScratch {
    pub(super) fn with_capacity(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k.saturating_add(1)),
        }
    }

    #[inline(always)]
    pub(super) fn reset(mut self, k: usize) -> Self {
        self.k = k;
        self.items.clear();
        self
    }

    #[inline(always)]
    pub(super) fn push(mut self, d2: f64, idx: usize) -> Self {
        if self.k == 0 || !d2.is_finite() {
            return self;
        }
        let cand = (d2, idx);
        let len = self.items.len();
        if len == self.k && cmp_neighbor(&cand, &self.items[len - 1]).is_ge() {
            return self;
        }
        let pos = self
            .items
            .binary_search_by(|probe| cmp_neighbor(probe, &cand))
            .unwrap_or_else(|e| e);
        if len < self.k {
            self.items.insert(pos, cand);
        } else if pos < self.k {
            self.items.copy_within(pos..self.k - 1, pos + 1);
            self.items[pos] = cand;
        }
        self
    }

    #[inline(always)]
    pub(super) fn as_slice(&self) -> &[(f64, usize)] {
        &self.items
    }

    #[inline(always)]
    pub(super) fn full(&self) -> bool {
        self.k > 0 && self.items.len() == self.k
    }

    #[inline(always)]
    pub(super) fn worst(&self) -> f64 {
        self.items.last().map_or(f64::INFINITY, |e| e.0)
    }
}

#[inline(always)]
pub(super) fn exact_dist2(q: &[f64], t: &[f64], x_scale: Option<&[f64]>) -> f64 {
    match x_scale {
        Some(sc) => simd_scaled(q, t, sc),
        None => simd_l2(q, t),
    }
}

#[repr(C, align(64))]
pub(super) struct SlabAcc(pub(super) [f32; CHUNK_ROWS]);

pub(super) struct TileScratch {
    pub(super) q_rows: AlignedBuffer,
    pub(super) pert_idx: Vec<usize>,
    pub(super) pert_val: Vec<f64>,
    pub(super) pert_len: [usize; TILE_ROWS],
    pub(super) is_sparse: [bool; TILE_ROWS],
    pub(super) betas: Vec<f32>,
    pub(super) a_buf: Vec<f32>,
    pub(super) q_sq: [f32; TILE_ROWS],
    pub(super) dots: Vec<f32>,
    pub(super) acc: SlabAcc,
    pub(super) shortlists: Vec<TopKScratch>,
    pub(super) topk: TopKScratch,
    pub(super) w_buf: Vec<f64>,
}

impl TileScratch {
    pub(super) fn new(num_dim: usize, k: usize, shortlist_k: usize, sparse_cap: usize) -> Self {
        let mut q_rows = AlignedBuffer::with_capacity(TILE_ROWS * num_dim.max(1));
        q_rows.resize(TILE_ROWS * num_dim, 0.0);
        Self {
            q_rows,
            pert_idx: vec![0usize; TILE_ROWS * sparse_cap],
            pert_val: vec![0.0f64; TILE_ROWS * sparse_cap],
            pert_len: [0; TILE_ROWS],
            is_sparse: [false; TILE_ROWS],
            betas: vec![0.0f32; sparse_cap.max(1)],
            a_buf: vec![0.0f32; TILE_ROWS * num_dim.max(1)],
            q_sq: [0.0f32; TILE_ROWS],
            dots: vec![0.0f32; TILE_ROWS * CHUNK_ROWS],
            acc: SlabAcc([0.0; CHUNK_ROWS]),
            shortlists: (0..TILE_ROWS)
                .map(|_| TopKScratch::with_capacity(shortlist_k))
                .collect(),
            topk: TopKScratch::with_capacity(k),
            w_buf: vec![0.0f64; k],
        }
    }
}

pub(super) struct StreamCtx<'a, P: PullPool + ?Sized> {
    pub(super) pool: &'a P,
    pub(super) x_log: &'a ImLog,
    pub(super) y_log: &'a ImLog,
    pub(super) yvar_log: Option<&'a ImLog>,
    pub(super) x_scale: Option<&'a [f64]>,
    pub(super) inv_scale: Option<Vec<f32>>,
    pub(super) inv_sq: Option<Vec<f32>>,
    pub(super) inv_sq64: Option<Vec<f64>>,
    pub(super) y_scale: &'a [f64],
    pub(super) y_scale_sq: Vec<f64>,
    pub(super) slab_order: Vec<(usize, f64)>,
    pub(super) slab_norms: Vec<[f32; CHUNK_ROWS]>,
    pub(super) d2_base: Option<Vec<[f32; CHUNK_ROWS]>>,
    pub(super) center: Option<&'a [f64]>,
    pub(super) num_dim: usize,
    pub(super) num_metrics: usize,
    pub(super) k: usize,
    pub(super) shortlist_k: usize,
    pub(super) sparse_cap: usize,
    pub(super) epistemic_scale: f64,
    pub(super) aleatoric_scale: f64,
    pub(super) adapt_neighbors: bool,
    pub(super) uncertainty_law: UncertaintyLaw,
}

fn warm_slabs(slabs: &[std::sync::Arc<SealedSlab>]) {
    #[cfg(not(target_arch = "wasm32"))]
    if slabs.len() >= 4 && use_rayon() {
        slabs.par_iter().for_each(|s| {
            let _ = s.geometry();
        });
    }
    #[cfg(target_arch = "wasm32")]
    for s in slabs {
        let _ = s.geometry();
    }
}

fn order_slabs(
    slabs: &[std::sync::Arc<SealedSlab>],
    bounds: Option<(&[f64], &[f64])>,
    num_dim: usize,
    x_scale: Option<&[f64]>,
) -> Vec<(usize, f64)> {
    let mut order: Vec<(usize, f64)> = match bounds {
        Some((p_lo, p_hi)) if p_lo.len() == num_dim && p_hi.len() == num_dim => slabs
            .iter()
            .enumerate()
            .map(|(idx, s)| (idx, s.geometry().box_dist2(p_lo, p_hi, x_scale)))
            .collect(),
        _ => (0..slabs.len()).map(|idx| (idx, 0.0)).collect(),
    };
    order.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
    order
}

fn build_norms(
    slabs: &[std::sync::Arc<SealedSlab>],
    inv_sq: Option<&[f32]>,
) -> Vec<[f32; CHUNK_ROWS]> {
    if slabs.is_empty() {
        return Vec::new();
    }
    match inv_sq {
        Some(is2) => slabs
            .iter()
            .map(|s| {
                let mut out = [0.0_f32; CHUNK_ROWS];
                s.geometry().scaled_sq(is2, &mut out);
                out
            })
            .collect(),
        None => slabs.iter().map(|s| *s.geometry().row_sq()).collect(),
    }
}

fn build_base(
    slabs: &[std::sync::Arc<SealedSlab>],
    center: Option<&[f64]>,
    num_dim: usize,
    x_scale: Option<&[f64]>,
) -> Option<Vec<[f32; CHUNK_ROWS]>> {
    center.map(|ctr| {
        slabs
            .iter()
            .map(|s| {
                let raw = s.raw_slice();
                let mut arr = [0.0_f32; CHUNK_ROWS];
                for r in 0..CHUNK_ROWS {
                    let t_row = &raw[r * num_dim..(r + 1) * num_dim];
                    arr[r] = exact_dist2(ctr, t_row, x_scale) as f32;
                }
                arr
            })
            .collect()
    })
}

impl<'a, P: PullPool + ?Sized> StreamCtx<'a, P> {
    pub(super) fn build(
        model: &'a ENN,
        params: &ENNParams,
        adapt_neighbors: bool,
        pool: &'a P,
        x_log: &'a ImLog,
        y_log: &'a ImLog,
        yvar_log: Option<&'a ImLog>,
    ) -> Self {
        let n_train = model.num_obs();
        let num_dim = model.num_dim();
        let k = (params.k_neighbors as usize).min(n_train);
        let shortlist_k = (k + 16).min(n_train);
        let x_scale = if model.scale_x {
            model.x_scale.as_slice()
        } else {
            None
        };
        let inv_scale: Option<Vec<f32>> =
            x_scale.map(|sc| sc.iter().map(|&v| (1.0 / v) as f32).collect());
        let inv_sq: Option<Vec<f32>> =
            x_scale.map(|sc| sc.iter().map(|&v| (1.0 / (v * v)) as f32).collect());
        let inv_sq64: Option<Vec<f64>> =
            x_scale.map(|sc| sc.iter().map(|&v| 1.0 / (v * v)).collect());
        let y_scale = model
            .output_scale()
            .as_slice()
            .expect("output_scale contiguous");
        let y_scale_sq: Vec<f64> = y_scale.iter().map(|&v| v * v).collect();

        let slabs = x_log.sealed_slabs();
        warm_slabs(slabs);
        let slab_order = order_slabs(slabs, pool.box_bounds(), num_dim, x_scale);
        let slab_norms = build_norms(slabs, inv_sq.as_deref());
        let center = pool
            .sparse_center()
            .filter(|c| c.len() == num_dim && num_dim >= 32 && !slabs.is_empty());
        let sparse_cap = if center.is_some() {
            (num_dim / 2).max(1)
        } else {
            0
        };
        let d2_base = build_base(slabs, center, num_dim, x_scale);

        Self {
            pool,
            x_log,
            y_log,
            yvar_log,
            x_scale,
            inv_scale,
            inv_sq,
            inv_sq64,
            y_scale,
            y_scale_sq,
            slab_order,
            slab_norms,
            d2_base,
            center,
            num_dim,
            num_metrics: model.num_metrics(),
            k,
            shortlist_k,
            sparse_cap,
            epistemic_scale: params.epistemic_scale,
            aleatoric_scale: params.aleatoric_scale,
            adapt_neighbors,
            uncertainty_law: model.uncertainty_law(),
        }
    }
}
