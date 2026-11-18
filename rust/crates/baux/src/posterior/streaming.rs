//! Zero-materialization streaming candidate evaluation (`PullPool` -> SIMD +
//! sparse-delta `TopK` -> ENN posterior moments and Thompson draws).
//!
//! Never allocates a `(num_candidates, num_dim)` `Array2<f64>` candidate
//! matrix: candidate rows are evaluated on the fly inside per-worker
//! 64-byte-aligned `1 x D` [`AlignedBuffer`] scratch (or via
//! $O(k_{\text{pert}})$ sparse deltas around `x_center` when `k_pert << D`),
//! streaming directly into `(C, M)` predictions or `(S, C, M)` posterior draws.

use baux::semantics::neighbor::DistanceMetric;
use ndarray::{Array2, Array3, ArrayView2, s};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[cfg(not(target_arch = "wasm32"))]
use baux::neighbor_index::parallel::use_rayon;

mod context;
mod moments;
mod search;

pub use context::TILE_ROWS;
use context::{StreamCtx, TileScratch};
use moments::{InternalSlices, MomentSlices};

use super::draw_compute::draw_internals;
use super::empty_internals;
pub use crate::candidates::{PullPool, RemappedPool, materialize_selected};
use crate::draw::DrawInternals;
use crate::error::ENNError;
use crate::knn::driver::IndexDriver;
use crate::model::ENN;
use crate::params::{ENNParams, PosteriorFlags};
use crate::scratch::ImLog;
use crate::surrogate_api::SurrogatePrediction;

fn rescale_se(se: &mut Array2<f64>, model: &ENN, fixed_y_scale: Option<f64>) {
    if let Some(ys) = fixed_y_scale {
        let cur = model.output_scale();
        for col in 0..se.ncols() {
            let factor = ys / cur[col].max(1.0e-12);
            for row in 0..se.nrows() {
                se[[row, col]] *= factor;
            }
        }
    }
}

fn eval_moments<P: PullPool + ?Sized>(
    ctx: &StreamCtx<'_, P>,
    c: usize,
    m: usize,
) -> (Array2<f64>, Array2<f64>, Array2<f64>, Array2<f64>) {
    let mut mu = Array2::zeros((c, m));
    let mut se = Array2::zeros((c, m));
    let mut se_epi = Array2::zeros((c, m));
    let mut se_ale = Array2::zeros((c, m));
    if c == 0 || m == 0 {
        return (mu, se, se_epi, se_ale);
    }

    let mu_s = mu.as_slice_memory_order_mut().unwrap();
    let se_s = se.as_slice_memory_order_mut().unwrap();
    let epi_s = se_epi.as_slice_memory_order_mut().unwrap();
    let ale_s = se_ale.as_slice_memory_order_mut().unwrap();

    #[cfg(not(target_arch = "wasm32"))]
    let ran_par = if c >= TILE_ROWS && use_rayon() {
        let tile_m = TILE_ROWS * m;
        mu_s.par_chunks_mut(tile_m)
            .zip(se_s.par_chunks_mut(tile_m))
            .zip(epi_s.par_chunks_mut(tile_m))
            .zip(ale_s.par_chunks_mut(tile_m))
            .enumerate()
            .for_each_init(
                || TileScratch::new(ctx.num_dim, ctx.k, ctx.shortlist_k, ctx.sparse_cap),
                |scratch, (tile_i, (((mu_t, se_t), epi_t), ale_t))| {
                    let tile_len = mu_t.len() / m;
                    ctx.find_tile(tile_i * TILE_ROWS, tile_len, scratch);
                    for b in 0..tile_len {
                        let (lo, hi) = (b * m, (b + 1) * m);
                        let mut out = MomentSlices {
                            mu: &mut mu_t[lo..hi],
                            se: &mut se_t[lo..hi],
                            epi: &mut epi_t[lo..hi],
                            ale: &mut ale_t[lo..hi],
                        };
                        ctx.write_moments(b, scratch, &mut out);
                    }
                },
            );
        true
    } else {
        false
    };
    #[cfg(target_arch = "wasm32")]
    let ran_par = false;

    if !ran_par {
        let mut scratch = TileScratch::new(ctx.num_dim, ctx.k, ctx.shortlist_k, ctx.sparse_cap);
        let mut cand_start = 0;
        while cand_start < c {
            let tile_len = (c - cand_start).min(TILE_ROWS);
            ctx.find_tile(cand_start, tile_len, &mut scratch);
            for b in 0..tile_len {
                let (lo, hi) = ((cand_start + b) * m, (cand_start + b + 1) * m);
                let mut out = MomentSlices {
                    mu: &mut mu_s[lo..hi],
                    se: &mut se_s[lo..hi],
                    epi: &mut epi_s[lo..hi],
                    ale: &mut ale_s[lo..hi],
                };
                ctx.write_moments(b, &mut scratch, &mut out);
            }
            cand_start += tile_len;
        }
    }
    (mu, se, se_epi, se_ale)
}

#[allow(clippy::too_many_arguments)]
fn predict_exact<P: PullPool + ?Sized>(
    model: &ENN,
    params: &ENNParams,
    adapt_neighbors: bool,
    fixed_y_scale: Option<f64>,
    pool: &P,
    logs: (&ImLog, &ImLog, Option<&ImLog>),
) -> Result<SurrogatePrediction, ENNError> {
    let c = pool.num_candidates();
    let m = model.num_metrics();
    let (mut mu, mut se, mut se_epi, mut se_ale) = if model.num_obs() == 0
        || params.k_neighbors <= 0
    {
        let empty = empty_internals(model, c);
        (empty.mu, empty.se, empty.se_epi, empty.se_ale)
    } else {
        let ctx = StreamCtx::build(model, params, adapt_neighbors, pool, logs.0, logs.1, logs.2);
        eval_moments(&ctx, c, m)
    };
    if model.bounded_outputs() {
        crate::y_bounds::naturalize(&mut mu, &mut se, &mut se_epi, &mut se_ale, model.y_bounds());
    }
    model.apply_codomain(&mut mu, &mut se, &mut se_epi, &mut se_ale)?;
    rescale_se(&mut se, model, fixed_y_scale);
    Ok(SurrogatePrediction { mu, se })
}

fn predict_tiled<P: PullPool + ?Sized>(
    model: &ENN,
    params: &ENNParams,
    adapt_neighbors: bool,
    fixed_y_scale: Option<f64>,
    pool: &P,
) -> Result<SurrogatePrediction, ENNError> {
    use crate::traits::PosteriorComputation;
    let c = pool.num_candidates();
    let d = pool.num_dim();
    let m = model.num_metrics();
    let flags = PosteriorFlags::new()
        .tie_neighbors(false)
        .adaptive_neighbors(adapt_neighbors);
    let tile_cap = c.min(4096);
    let mut tile_buf = Array2::zeros((tile_cap, d));
    let mut mu = Array2::zeros((c, m));
    let mut se = Array2::zeros((c, m));
    let mut offset = 0;
    while offset < c {
        let len = (c - offset).min(tile_cap);
        for r in 0..len {
            let mut row = tile_buf.row_mut(r);
            pool.write_row(offset + r, row.as_slice_mut().expect("tile row contiguous"));
        }
        let tile_view: ArrayView2<'_, f64> = tile_buf.slice(s![..len, ..]);
        let post = model.posterior(&tile_view, params, &flags)?;
        let mu_2d = post
            .mu
            .into_dimensionality::<ndarray::Ix2>()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        let mut se_2d = post
            .se
            .into_dimensionality::<ndarray::Ix2>()
            .map_err(|e| ENNError::InvalidParameter(e.to_string()))?;
        rescale_se(&mut se_2d, model, fixed_y_scale);
        mu.slice_mut(s![offset..offset + len, ..]).assign(&mu_2d);
        se.slice_mut(s![offset..offset + len, ..]).assign(&se_2d);
        offset += len;
    }
    Ok(SurrogatePrediction { mu, se })
}

/// Evaluate posterior `(mu, se)` for all candidates in `pool` without
/// materializing a `(num_candidates, num_dim)` matrix.
pub fn predict_model<P: PullPool + ?Sized>(
    model: &ENN,
    params: &ENNParams,
    adapt_neighbors: bool,
    fixed_y_scale: Option<f64>,
    pool: &P,
) -> Result<SurrogatePrediction, ENNError> {
    let c = pool.num_candidates();
    let d = pool.num_dim();
    if d != model.num_dim() {
        return Err(ENNError::InvalidShape {
            expected: vec![c, model.num_dim()],
            got: vec![c, d],
        });
    }
    let m = model.num_metrics();
    if c == 0 {
        return Ok(SurrogatePrediction {
            mu: Array2::zeros((0, m)),
            se: Array2::zeros((0, m)),
        });
    }
    if model.backend_driver() == IndexDriver::Exact
        && model.geometry() == DistanceMetric::Euclidean
        && let Some(logs) = model.backend.memory_logs()
    {
        return predict_exact(model, params, adapt_neighbors, fixed_y_scale, pool, logs);
    }
    predict_tiled(model, params, adapt_neighbors, fixed_y_scale, pool)
}

fn seq_internals<P: PullPool + ?Sized>(
    ctx: &StreamCtx<'_, P>,
    c: usize,
    m: usize,
    out: &mut InternalSlices<'_>,
) {
    let k = ctx.k;
    let km = k * m;
    let mut scratch = TileScratch::new(ctx.num_dim, k, ctx.shortlist_k, ctx.sparse_cap);
    let mut cand_start = 0;
    while cand_start < c {
        let tile_len = (c - cand_start).min(TILE_ROWS);
        ctx.find_tile(cand_start, tile_len, &mut scratch);
        for b in 0..tile_len {
            let cand = cand_start + b;
            let mut row = InternalSlices {
                idx: &mut out.idx[cand * k..(cand + 1) * k],
                w: &mut out.w[cand * km..(cand + 1) * km],
                l2: &mut out.l2[cand * m..(cand + 1) * m],
                mu: &mut out.mu[cand * m..(cand + 1) * m],
                se: &mut out.se[cand * m..(cand + 1) * m],
                epi: &mut out.epi[cand * m..(cand + 1) * m],
                ale: &mut out.ale[cand * m..(cand + 1) * m],
            };
            ctx.write_internals(b, &mut scratch, &mut row);
        }
        cand_start += tile_len;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn par_internals<P: PullPool + ?Sized>(
    ctx: &StreamCtx<'_, P>,
    m: usize,
    out: &mut InternalSlices<'_>,
) {
    let k = ctx.k;
    let km = k * m;
    let tile_m = TILE_ROWS * m;
    out.idx
        .par_chunks_mut(TILE_ROWS * k)
        .zip(out.w.par_chunks_mut(TILE_ROWS * km))
        .zip(out.l2.par_chunks_mut(tile_m))
        .zip(out.mu.par_chunks_mut(tile_m))
        .zip(out.se.par_chunks_mut(tile_m))
        .zip(out.epi.par_chunks_mut(tile_m))
        .zip(out.ale.par_chunks_mut(tile_m))
        .enumerate()
        .for_each_init(
            || TileScratch::new(ctx.num_dim, k, ctx.shortlist_k, ctx.sparse_cap),
            |scratch, (tile_i, ((((((idx_t, w_t), l2_t), mu_t), se_t), epi_t), ale_t))| {
                let tile_len = mu_t.len() / m;
                ctx.find_tile(tile_i * TILE_ROWS, tile_len, scratch);
                for b in 0..tile_len {
                    let mut row = InternalSlices {
                        idx: &mut idx_t[b * k..(b + 1) * k],
                        w: &mut w_t[b * km..(b + 1) * km],
                        l2: &mut l2_t[b * m..(b + 1) * m],
                        mu: &mut mu_t[b * m..(b + 1) * m],
                        se: &mut se_t[b * m..(b + 1) * m],
                        epi: &mut epi_t[b * m..(b + 1) * m],
                        ale: &mut ale_t[b * m..(b + 1) * m],
                    };
                    ctx.write_internals(b, scratch, &mut row);
                }
            },
        );
}

fn eval_internals<P: PullPool + ?Sized>(
    ctx: &StreamCtx<'_, P>,
    c: usize,
    m: usize,
) -> DrawInternals {
    let k = ctx.k;
    let mut flat_idx = vec![0usize; c * k];
    let mut w_normalized = Array3::zeros((c, k, m));
    let mut l2 = Array2::zeros((c, m));
    let mut mu = Array2::zeros((c, m));
    let mut se = Array2::zeros((c, m));
    let mut se_epi = Array2::zeros((c, m));
    let mut se_ale = Array2::zeros((c, m));
    if c == 0 || m == 0 || k == 0 {
        let idx_vecs = vec![vec![]; c];
        return DrawInternals::new(idx_vecs, w_normalized, l2, mu, se, se_epi, se_ale);
    }

    {
        let mut slices = InternalSlices {
            idx: &mut flat_idx,
            w: w_normalized.as_slice_memory_order_mut().unwrap(),
            l2: l2.as_slice_memory_order_mut().unwrap(),
            mu: mu.as_slice_memory_order_mut().unwrap(),
            se: se.as_slice_memory_order_mut().unwrap(),
            epi: se_epi.as_slice_memory_order_mut().unwrap(),
            ale: se_ale.as_slice_memory_order_mut().unwrap(),
        };
        #[cfg(not(target_arch = "wasm32"))]
        if c >= TILE_ROWS && use_rayon() {
            par_internals(ctx, m, &mut slices);
        } else {
            seq_internals(ctx, c, m, &mut slices);
        }
        #[cfg(target_arch = "wasm32")]
        seq_internals(ctx, c, m, &mut slices);
    }

    let idx_vecs: Vec<Vec<usize>> = flat_idx.chunks_exact(k).map(<[usize]>::to_vec).collect();
    DrawInternals::new(idx_vecs, w_normalized, l2, mu, se, se_epi, se_ale)
}

fn sample_exact<P: PullPool + ?Sized>(
    model: &ENN,
    params: &ENNParams,
    adapt_neighbors: bool,
    pool: &P,
    function_seeds: &[i64],
    logs: (&ImLog, &ImLog, Option<&ImLog>),
) -> Result<Array3<f64>, ENNError> {
    let c = pool.num_candidates();
    let m = model.num_metrics();
    let mut internals = if model.num_obs() == 0 || params.k_neighbors <= 0 {
        empty_internals(model, c)
    } else {
        let ctx = StreamCtx::build(model, params, adapt_neighbors, pool, logs.0, logs.1, logs.2);
        eval_internals(&ctx, c, m)
    };
    if !model.bounded_outputs() {
        model.apply_codomain(
            &mut internals.mu,
            &mut internals.se,
            &mut internals.se_epi,
            &mut internals.se_ale,
        )?;
    }
    let mut draws = draw_internals(model, &internals, function_seeds)?;
    if model.bounded_outputs() {
        crate::y_bounds::inverse_draws(&mut draws, model.y_bounds());
    }
    Ok(draws)
}

fn sample_tiled<P: PullPool + ?Sized>(
    model: &ENN,
    params: &ENNParams,
    adapt_neighbors: bool,
    pool: &P,
    function_seeds: &[i64],
) -> Result<Array3<f64>, ENNError> {
    use crate::traits::PosteriorComputation;
    let c = pool.num_candidates();
    let d = pool.num_dim();
    let m = model.num_metrics();
    let flags = PosteriorFlags::new()
        .tie_neighbors(false)
        .adaptive_neighbors(adapt_neighbors);
    let tile_cap = c.min(4096);
    let mut tile_buf = Array2::zeros((tile_cap, d));
    let mut draws = Array3::zeros((function_seeds.len(), c, m));
    let mut offset = 0;
    while offset < c {
        let len = (c - offset).min(tile_cap);
        for r in 0..len {
            let mut row = tile_buf.row_mut(r);
            pool.write_row(offset + r, row.as_slice_mut().expect("tile row contiguous"));
        }
        let tile_view: ArrayView2<'_, f64> = tile_buf.slice(s![..len, ..]);
        let (tile_draws, _) = model.posterior_draw(&tile_view, params, function_seeds, &flags)?;
        draws
            .slice_mut(s![.., offset..offset + len, ..])
            .assign(&tile_draws);
        offset += len;
    }
    Ok(draws)
}

/// Draw Thompson posterior samples `(num_samples, num_candidates, num_metrics)`
/// for `pool` without materializing a `(num_candidates, num_dim)` matrix.
pub fn sample_model<P: PullPool + ?Sized>(
    model: &ENN,
    params: &ENNParams,
    adapt_neighbors: bool,
    pool: &P,
    num_samples: usize,
    rng: crate::hash::Prng,
) -> Result<(Array3<f64>, crate::hash::Prng), ENNError> {
    let c = pool.num_candidates();
    let d = pool.num_dim();
    if d != model.num_dim() {
        return Err(ENNError::InvalidShape {
            expected: vec![c, model.num_dim()],
            got: vec![c, d],
        });
    }
    let m = model.num_metrics();
    let (rng, seed_bytes) = rng.next_bytes::<8>();
    let base_seed = u64::from_le_bytes(seed_bytes) as i64;
    let function_seeds: Vec<i64> = (0..num_samples as i64)
        .map(|i| base_seed.wrapping_add(i))
        .collect();

    if c == 0 || num_samples == 0 {
        return Ok((Array3::zeros((num_samples, c, m)), rng));
    }
    let draws = if model.backend_driver() == IndexDriver::Exact
        && model.geometry() == DistanceMetric::Euclidean
        && let Some(logs) = model.backend.memory_logs()
    {
        sample_exact(model, params, adapt_neighbors, pool, &function_seeds, logs)?
    } else {
        sample_tiled(model, params, adapt_neighbors, pool, &function_seeds)?
    };
    Ok((draws, rng))
}
