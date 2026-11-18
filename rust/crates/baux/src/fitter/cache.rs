//! Incremental steady-state LOO neighbor cache for `ENNFitter`.

use std::sync::Arc;

use baux::semantics::neighbor::DistanceMetric;
use baux::semantics::neighbor::simd::{simd_l2, simd_scaled};
use ndarray::Array1;

use crate::error::ENNError;
use crate::hash::Prng;
use crate::model::ENN;
use crate::params::ENNParams;
use crate::scratch::ImLog;

use super::ENNFitter;

#[derive(Debug, Clone)]
pub(super) struct LooCache {
    obs_len: usize,
    max_k: usize,
    scale_x: bool,
    x_scale: Arc<Array1<f64>>,
    first_ptr: usize,
    anchors: Vec<usize>,
    neighbors: Vec<Vec<(f64, usize)>>,
}

struct CacheProbe {
    n_now: usize,
    max_k: usize,
    scale_x: bool,
    x_scale: Arc<Array1<f64>>,
    first_ptr: usize,
    target_p: usize,
}

fn scale_drifted(a: &Array1<f64>, b: &Array1<f64>) -> bool {
    if a.len() != b.len() {
        return true;
    }
    a.iter().zip(b.iter()).any(|(&x, &y)| {
        if x <= 0.0 || y <= 0.0 || !x.is_finite() || !y.is_finite() {
            return true;
        }
        (x.ln() - y.ln()).abs() > 0.02
    })
}

fn cache_probe(model: &ENN, paramss: &[ENNParams], num_samples: usize) -> Option<CacheProbe> {
    let n_now = model.len();
    if n_now <= crate::scratch::CHUNK_ROWS
        || num_samples == 0
        || paramss.is_empty()
        || model.backend_driver() != crate::index::IndexDriver::Exact
        || model.geometry() != DistanceMetric::Euclidean
    {
        return None;
    }
    let (x_log, _, _) = model.backend.memory_logs()?;
    let first_slab = x_log.sealed_slabs().first()?;
    let first_ptr = Arc::as_ptr(first_slab) as usize;
    let max_k = paramss
        .iter()
        .map(|p| p.k_neighbors as usize)
        .max()
        .unwrap_or(1)
        .min(n_now - 1);
    Some(CacheProbe {
        n_now,
        max_k,
        scale_x: model.scales_x(),
        x_scale: model.x_scale.clone(),
        first_ptr,
        target_p: num_samples.min(n_now),
    })
}

fn cache_matches(prev: &LooCache, probe: &CacheProbe) -> bool {
    prev.first_ptr == probe.first_ptr
        && prev.obs_len <= probe.n_now
        && probe.n_now - prev.obs_len <= prev.obs_len
        && prev.anchors.len() == probe.target_p
        && prev.max_k >= probe.max_k
        && prev.scale_x == probe.scale_x
        && (Arc::ptr_eq(&prev.x_scale, &probe.x_scale)
            || !scale_drifted(&prev.x_scale, &probe.x_scale))
}

fn draw_anchors(
    mut anchors: Vec<usize>,
    start: usize,
    end: usize,
    mut rng: Prng,
) -> (Vec<usize>, Vec<bool>, Prng) {
    let target_p = anchors.len();
    let mut replaced = vec![false; target_p];
    for r in start..end {
        let (next, pick) = rng.closed_usize(0, r);
        rng = next;
        if pick < target_p {
            anchors[pick] = r;
            replaced[pick] = true;
        }
    }
    (anchors, replaced, rng)
}

fn cmp_neighbor(left: &(f64, usize), right: &(f64, usize)) -> std::cmp::Ordering {
    left.0
        .total_cmp(&right.0)
        .then_with(|| left.1.cmp(&right.1))
}

fn insert_neighbor(
    mut list: Vec<(f64, usize)>,
    cand: (f64, usize),
    keep_k: usize,
) -> Vec<(f64, usize)> {
    if list.len() == keep_k && cmp_neighbor(&cand, &list[keep_k - 1]).is_ge() {
        return list;
    }
    let pos = list
        .binary_search_by(|probe| cmp_neighbor(probe, &cand))
        .unwrap_or_else(|e| e);
    if list.len() < keep_k {
        list.insert(pos, cand);
    } else if pos < keep_k {
        list.copy_within(pos..keep_k - 1, pos + 1);
        list[pos] = cand;
    }
    list
}

fn merge_slot(
    mut list: Vec<(f64, usize)>,
    anchor: usize,
    x_log: &ImLog,
    sc_slice: Option<&[f64]>,
    start: usize,
    end: usize,
    keep_k: usize,
) -> Vec<(f64, usize)> {
    let q = x_log.row_slice(anchor);
    for r in start..end {
        if r == anchor {
            continue;
        }
        let d2 = match sc_slice {
            Some(sc) => simd_scaled(q, x_log.row_slice(r), sc),
            None => simd_l2(q, x_log.row_slice(r)),
        };
        list = insert_neighbor(list, (d2, r), keep_k);
    }
    list
}

fn advance_cache(
    prev: &LooCache,
    model: &ENN,
    probe: &CacheProbe,
    rng: Prng,
) -> Result<(Arc<LooCache>, Prng), ENNError> {
    let (x_log, _, _) = model
        .backend
        .memory_logs()
        .expect("exact memory logs checked");
    let sc_slice = probe
        .scale_x
        .then(|| probe.x_scale.as_slice().expect("x_scale contiguous"));
    let (anchors, replaced, rng) =
        draw_anchors(prev.anchors.clone(), prev.obs_len, probe.n_now, rng);
    let keep_k = prev.max_k;
    let mut neighbors: Vec<Vec<(f64, usize)>> = prev
        .neighbors
        .iter()
        .enumerate()
        .map(|(slot, list)| {
            if replaced[slot] {
                Vec::new()
            } else {
                merge_slot(
                    list.clone(),
                    anchors[slot],
                    x_log,
                    sc_slice,
                    prev.obs_len,
                    probe.n_now,
                    keep_k,
                )
            }
        })
        .collect();
    let fresh_slots: Vec<usize> = (0..probe.target_p).filter(|&s| replaced[s]).collect();
    if !fresh_slots.is_empty() {
        let fresh_ids: Vec<usize> = fresh_slots.iter().map(|&s| anchors[s]).collect();
        let fresh_nb = crate::fit::query_loo(model, &fresh_ids, keep_k)?;
        for (slot, nb) in fresh_slots.into_iter().zip(fresh_nb) {
            neighbors[slot] = nb;
        }
    }
    Ok((
        Arc::new(LooCache {
            obs_len: probe.n_now,
            max_k: keep_k,
            scale_x: probe.scale_x,
            x_scale: probe.x_scale.clone(),
            first_ptr: probe.first_ptr,
            anchors,
            neighbors,
        }),
        rng,
    ))
}

fn build_cache(
    model: &ENN,
    probe: &CacheProbe,
    num_samples: usize,
    rng: Prng,
) -> Result<(Arc<LooCache>, Prng), ENNError> {
    let (anchors, rng) = baux::semantics::neighbor::sampled_rows(probe.n_now, num_samples, rng);
    let neighbors = crate::fit::query_loo(model, &anchors, probe.max_k)?;
    Ok((
        Arc::new(LooCache {
            obs_len: probe.n_now,
            max_k: probe.max_k,
            scale_x: probe.scale_x,
            x_scale: probe.x_scale.clone(),
            first_ptr: probe.first_ptr,
            anchors,
            neighbors,
        }),
        rng,
    ))
}

impl ENNFitter {
    pub(super) fn step_cache(
        mut self,
        model: &ENN,
        paramss: &[ENNParams],
        num_samples: usize,
        rng: Prng,
    ) -> Result<(Self, Option<ENNParams>, Prng), ENNError> {
        let Some(probe) = cache_probe(model, paramss, num_samples) else {
            self.loo_cache = None;
            return Ok((self, None, rng));
        };
        let (updated, rng) = match self.loo_cache.as_deref() {
            Some(prev) if cache_matches(prev, &probe) && prev.obs_len == probe.n_now => {
                (self.loo_cache.clone().expect("loo_cache present"), rng)
            }
            Some(prev) if cache_matches(prev, &probe) => advance_cache(prev, model, &probe, rng)?,
            _ => build_cache(model, &probe, num_samples, rng)?,
        };
        if self.y_count != model.num_obs() || self.num_metrics != model.num_metrics() {
            self.y_count = model.num_obs();
            self.num_metrics = model.num_metrics();
            self.y_sum = model.y_sum.clone();
            self.y_sumsq = model.y_sumsq.clone();
        }
        let y_std = self.y_std();
        let logliks = crate::fit::score_cached(
            model,
            &updated.anchors,
            &updated.neighbors,
            paramss,
            Some(&y_std.view()),
        )?;
        let best_idx = logliks
            .iter()
            .enumerate()
            .filter(|(_, score)| score.is_finite())
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
            .ok_or_else(|| ENNError::InvalidParameter("no valid likelihood candidates".into()))?;
        let best = paramss[best_idx];
        self.params = Some(best);
        self.loo_cache = Some(updated);
        Ok((self, Some(best), rng))
    }
}
