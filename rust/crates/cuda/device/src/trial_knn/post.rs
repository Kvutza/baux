use baux::semantics::Real;
use baux::semantics::neighbor::query::neighbor_weight;
use baux::semantics::random::normal_metric;
use cuda_device::{DisjointSlice, SharedArray, thread};

use super::mods::eval_law;
use crate::THREADS;
use crate::knn::{
    BatchParams, BatchValue, DrawParams, KNN_K, PosteriorParams, WeightedParams, block_sum,
};

#[derive(Clone, Copy)]
pub(crate) struct FullIn<'a> {
    pub(crate) distances: &'a [f32],
    pub(crate) indices: &'a [u32],
    pub(crate) outcomes: &'a [f32],
    pub(crate) variances: &'a [f32],
}

#[derive(Clone, Copy)]
struct Sample {
    row: u32,
    dist: f32,
    variance: f32,
    weight: f32,
}

#[inline(always)]
pub(crate) fn run_postlight(
    distances: &[f32],
    indices: &[u32],
    outcomes: &[f32],
    scales: &[f32],
    means: &mut DisjointSlice<f32>,
    errors: &mut DisjointSlice<f32>,
    selected: &mut DisjointSlice<u32>,
    params: PosteriorParams,
) {
    static mut WEIGHTS: SharedArray<f32, KNN_K> = SharedArray::UNINIT;
    static mut SUMS: SharedArray<f32, { THREADS as usize }> = SharedArray::UNINIT;

    let query = thread::blockIdx_x();
    if query >= params.queries {
        return;
    }
    let tid = thread::threadIdx_x();
    let weights = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WEIGHTS) };
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let eps_shift = (params.epsilon - f32::PREC_EPS).max(0.0);
    let mut weight = 0.0_f32;
    if tid < params.used_k {
        let source = query as usize * params.input_k as usize + params.skip as usize + tid as usize;
        weight = neighbor_weight::<f32>(
            distances[source],
            params.epistemic_scale,
            params.aleatoric_scale + eps_shift,
            0.0,
        );
        unsafe {
            weights.add(tid as usize).write(weight);
            *selected.get_unchecked_mut(query as usize * params.used_k as usize + tid as usize) =
                indices[source];
        }
    }
    unsafe { sums.add(tid as usize).write(weight) };
    let denom = unsafe { block_sum(sums) }.max(params.epsilon.max(f32::NOISE_FLOOR));
    let inverse = 1.0 / denom;
    let mut metric = tid;
    while metric < params.metrics {
        let mut weighted = 0.0_f32;
        let mut neighbor = 0_u32;
        while neighbor < params.used_k {
            let source =
                query as usize * params.input_k as usize + params.skip as usize + neighbor as usize;
            let row = indices[source] as usize;
            weighted += unsafe { weights.add(neighbor as usize).read() }
                * outcomes[row * params.metrics as usize + metric as usize];
            neighbor += 1;
        }
        let (_, epi, _) = eval_law(
            0,
            denom,
            inverse.max(params.epsilon),
            0.0,
            0.0,
            0.0,
            params.epistemic_scale,
            scales[metric as usize],
        );
        let output = query as usize * params.metrics as usize + metric as usize;
        unsafe {
            *means.get_unchecked_mut(output) = weighted * inverse;
            *errors.get_unchecked_mut(output) = epi;
        }
        metric += THREADS;
    }
}

#[inline(always)]
fn full_neighbor(
    input: FullIn<'_>,
    selected: &mut DisjointSlice<u32>,
    query: u32,
    metric: u32,
    tid: u32,
    scale_sq: f32,
    params: WeightedParams,
) -> Sample {
    if tid >= params.used_k {
        return Sample {
            row: 0,
            dist: 0.0,
            variance: 0.0,
            weight: 0.0,
        };
    }
    let source = query as usize * params.input_k as usize + params.skip as usize + tid as usize;
    let row = input.indices[source];
    let dist = input.distances[source];
    let variance = if params.has_yvar != 0 {
        input.variances[row as usize * params.metrics as usize + metric as usize]
            / scale_sq.max(f32::NOISE_FLOOR)
    } else {
        0.0
    };
    let eps_shift = (params.epsilon - f32::PREC_EPS).max(0.0);
    let weight = neighbor_weight::<f32>(
        dist,
        params.epistemic_scale,
        params.aleatoric_scale + eps_shift,
        variance,
    );
    if metric == 0 {
        unsafe {
            *selected.get_unchecked_mut(query as usize * params.used_k as usize + tid as usize) =
                row;
        }
    }
    Sample {
        row,
        dist,
        variance,
        weight,
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn batch_neighbor(
    distances: &[f32],
    indices: &[u32],
    variances: &[f32],
    query: u32,
    metric: u32,
    tid: u32,
    scale_sq: f32,
    value: BatchValue,
    params: BatchParams,
) -> Sample {
    if tid >= value.used_k {
        return Sample {
            row: 0,
            dist: 0.0,
            variance: 0.0,
            weight: 0.0,
        };
    }
    let source = query as usize * params.input_k as usize + value.skip as usize + tid as usize;
    let row = indices[source];
    let dist = distances[source];
    let variance = if params.has_yvar != 0 {
        variances[row as usize * params.metrics as usize + metric as usize]
            / scale_sq.max(f32::NOISE_FLOOR)
    } else {
        0.0
    };
    let eps_shift = (params.epsilon - f32::PREC_EPS).max(0.0);
    let weight = neighbor_weight::<f32>(
        dist,
        value.epistemic_scale,
        value.aleatoric_scale + eps_shift,
        variance,
    );
    Sample {
        row,
        dist,
        variance,
        weight,
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn reduce_noise(
    sums: *mut f32,
    tid: u32,
    used_k: u32,
    obs_noise: u32,
    sample: Sample,
    norm_w: f32,
    ale_scale: f32,
) -> (f32, f32, f32) {
    let nz = ale_scale + sample.variance;
    let active = tid < used_k;
    let noise = if active && obs_noise != 0 {
        norm_w * nz
    } else {
        0.0
    };
    sums.add(tid as usize).write(noise);
    let noise_sum = block_sum(sums);
    let sq_n = if active && obs_noise != 0 {
        sample.weight * sample.weight * nz
    } else {
        0.0
    };
    sums.add(tid as usize).write(sq_n);
    let sq_noise = block_sum(sums);
    let d_term = if active { norm_w * sample.dist } else { 0.0 };
    sums.add(tid as usize).write(d_term);
    let dist_var = block_sum(sums);
    (noise_sum, sq_noise, dist_var)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn law_floored(
    law: u32,
    denom: f32,
    inverse: f32,
    noise_sum: f32,
    sq_noise: f32,
    dist_var: f32,
    epi_scale: f32,
    scale: f32,
    epsilon: f32,
) -> (f32, f32, f32) {
    let (mut error, mut epi, mut ale) = eval_law(
        law, denom, inverse, noise_sum, sq_noise, dist_var, epi_scale, scale,
    );
    if law == 0 && inverse + noise_sum < epsilon {
        let floor = epsilon.sqrt() * scale;
        error = floor;
        epi = floor;
        ale = 0.0;
    }
    (error, epi, ale)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_postfull(
    input: FullIn<'_>,
    weights_out: &mut DisjointSlice<f32>,
    l2_out: &mut DisjointSlice<f32>,
    means: &mut DisjointSlice<f32>,
    errors: &mut DisjointSlice<f32>,
    epistemic: &mut DisjointSlice<f32>,
    aleatoric: &mut DisjointSlice<f32>,
    selected: &mut DisjointSlice<u32>,
    params: WeightedParams,
) {
    static mut SUMS: SharedArray<f32, { THREADS as usize }> = SharedArray::UNINIT;

    let block = thread::blockIdx_x();
    if block >= params.queries * params.metrics {
        return;
    }
    let query = block / params.metrics;
    let metric = block - query * params.metrics;
    let tid = thread::threadIdx_x();
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let scale = unsafe { *(params.scales as usize as *const f32).add(metric as usize) };
    let sample = full_neighbor(input, selected, query, metric, tid, scale * scale, params);
    unsafe { sums.add(tid as usize).write(sample.weight) };
    let denom = unsafe { block_sum(sums) }.max(params.epsilon.max(f32::NOISE_FLOOR));
    let inverse = 1.0 / denom;
    let normalized = if tid < params.used_k {
        let value = sample.weight * inverse;
        let output = (query as usize * params.used_k as usize + tid as usize)
            * params.metrics as usize
            + metric as usize;
        unsafe { *weights_out.get_unchecked_mut(output) = value };
        value
    } else {
        0.0
    };
    unsafe { sums.add(tid as usize).write(normalized * normalized) };
    let l2 = unsafe { block_sum(sums) }.sqrt();
    let weighted = if tid < params.used_k {
        normalized * input.outcomes[sample.row as usize * params.metrics as usize + metric as usize]
    } else {
        0.0
    };
    unsafe { sums.add(tid as usize).write(weighted) };
    let mean = unsafe { block_sum(sums) };
    let (noise_sum, sq_noise, dist_var) = unsafe {
        reduce_noise(
            sums,
            tid,
            params.used_k,
            params.observation_noise,
            sample,
            normalized,
            params.aleatoric_scale,
        )
    };
    let (error, epi, ale) = law_floored(
        params.pad,
        denom,
        inverse,
        noise_sum,
        sq_noise,
        dist_var,
        params.epistemic_scale,
        scale,
        params.epsilon,
    );
    if tid == 0 {
        unsafe {
            *l2_out.get_unchecked_mut(block as usize) = l2;
            *means.get_unchecked_mut(block as usize) = mean;
            *errors.get_unchecked_mut(block as usize) = error;
            *epistemic.get_unchecked_mut(block as usize) = epi;
            *aleatoric.get_unchecked_mut(block as usize) = ale;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_postbatch(
    distances: &[f32],
    indices: &[u32],
    outcomes: &[f32],
    variances: &[f32],
    scales: &[f32],
    values: &[BatchValue],
    means: &mut DisjointSlice<f32>,
    errors: &mut DisjointSlice<f32>,
    epistemic: &mut DisjointSlice<f32>,
    aleatoric: &mut DisjointSlice<f32>,
    params: BatchParams,
) {
    static mut SUMS: SharedArray<f32, { THREADS as usize }> = SharedArray::UNINIT;

    let block = thread::blockIdx_x();
    let query_values = params.queries * params.metrics;
    if block >= params.param_count * query_values {
        return;
    }
    let param_index = block / query_values;
    let query_metric = block - param_index * query_values;
    let query = query_metric / params.metrics;
    let metric = query_metric - query * params.metrics;
    let value = values[param_index as usize];
    let tid = thread::threadIdx_x();
    let sums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    let scale = scales[metric as usize];
    let sample = batch_neighbor(
        distances,
        indices,
        variances,
        query,
        metric,
        tid,
        scale * scale,
        value,
        params,
    );
    unsafe { sums.add(tid as usize).write(sample.weight) };
    let denom = unsafe { block_sum(sums) }.max(params.epsilon.max(f32::NOISE_FLOOR));
    let inverse = 1.0 / denom;
    let weighted = if tid < value.used_k {
        sample.weight * outcomes[sample.row as usize * params.metrics as usize + metric as usize]
    } else {
        0.0
    };
    unsafe { sums.add(tid as usize).write(weighted) };
    let mean = unsafe { block_sum(sums) } * inverse;
    let (noise_sum, sq_noise, dist_var) = unsafe {
        reduce_noise(
            sums,
            tid,
            value.used_k,
            params.observation_noise,
            sample,
            sample.weight * inverse,
            value.aleatoric_scale,
        )
    };
    let (error, epi, ale) = law_floored(
        params.pad0,
        denom,
        inverse,
        noise_sum,
        sq_noise,
        dist_var,
        value.epistemic_scale,
        scale,
        params.epsilon,
    );
    if tid == 0 {
        unsafe {
            *means.get_unchecked_mut(block as usize) = mean;
            *errors.get_unchecked_mut(block as usize) = error;
            *epistemic.get_unchecked_mut(block as usize) = epi;
            *aleatoric.get_unchecked_mut(block as usize) = ale;
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_postdraw(
    weights: &[f32],
    l2: &[f32],
    means: &[f32],
    errors: &[f32],
    indices: &[u32],
    seeds: &[u64],
    draws: &mut DisjointSlice<f64>,
    params: DrawParams,
) {
    let output = thread::blockIdx_x() * THREADS + thread::threadIdx_x();
    let query_values = params.queries * params.metrics;
    if output >= params.seed_count * query_values {
        return;
    }
    let seed_index = output / query_values;
    let query_metric = output - seed_index * query_values;
    let query = query_metric / params.metrics;
    let metric = query_metric - query * params.metrics;
    let mut weighted = 0.0_f64;
    let mut neighbor = 0_u32;
    while neighbor < params.neighbors {
        let neighbor_offset = query as usize * params.neighbors as usize + neighbor as usize;
        let weight_offset = neighbor_offset * params.metrics as usize + metric as usize;
        weighted += f64::from(weights[weight_offset])
            * normal_metric(
                seeds[seed_index as usize],
                i64::from(indices[neighbor_offset]),
                metric as usize,
            );
        neighbor += 1;
    }
    let value_offset = query as usize * params.metrics as usize + metric as usize;
    let scale = f64::from(errors[value_offset]) / f64::from(l2[value_offset]).max(1.0e-12);
    unsafe {
        *draws.get_unchecked_mut(output as usize) =
            f64::from(means[value_offset]) + scale * weighted;
    }
}
