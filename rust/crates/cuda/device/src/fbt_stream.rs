use cuda_device::{DisjointSlice, SharedArray, thread, warp};

use super::fbt_math::sigmoid;

#[inline(always)]
fn predict_cat(output: u32) -> usize {
    if output < 4 {
        0
    } else if output < 20 {
        1
    } else {
        2
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn predict_dots(
    streams: &[f32],
    predictor: &[f32],
    bias: &[f32],
    control: &[f32],
    pred: *mut f32,
    srow: *mut f32,
    row: u32,
    rows: u32,
    tid: u32,
    warp: u32,
    lane: u32,
) -> f32 {
    let active = control[0].to_bits() & 0x7fff_ffff != 0
        || control[1].to_bits() & 0x7fff_ffff != 0
        || control[2].to_bits() & 0x7fff_ffff != 0;
    if !active {
        return if lane < 24 { bias[lane as usize] } else { 0.0 };
    }
    let col_active = lane < 24 && (control[predict_cat(lane)].to_bits() & 0x7fff_ffff != 0);
    let (mut dot, mut sq) = (0.0_f32, 0.0_f32);
    let row_base = (row as usize) * 2048;
    let sbase = (warp as usize) * 64;
    let mut k0 = 0usize;
    while k0 < 2048 {
        let pbase = k0 * 24;
        let mut idx = tid as usize;
        while idx < 1536 {
            pred.add(idx).write(*predictor.get_unchecked(pbase + idx));
            idx += 256;
        }
        if row < rows {
            let v0 = *streams.get_unchecked(row_base + k0 + lane as usize);
            let v1 = *streams.get_unchecked(row_base + k0 + lane as usize + 32);
            srow.add(sbase + lane as usize).write(v0);
            srow.add(sbase + lane as usize + 32).write(v1);
            sq = v0.mul_add(v0, v1.mul_add(v1, sq));
        }
        thread::sync_threads();
        if row < rows && col_active {
            let mut j = 0usize;
            while j < 64 {
                dot = srow
                    .add(sbase + j)
                    .read()
                    .mul_add(pred.add(j * 24 + lane as usize).read(), dot);
                j += 1;
            }
        }
        thread::sync_threads();
        k0 += 64;
    }
    if row >= rows {
        return 0.0;
    }
    let scale = (warp::reduce_sum_f32(sq) * (1.0 / 2048.0) + 1.0e-5)
        .sqrt()
        .recip();
    if lane < 24 {
        bias[lane as usize] + control[predict_cat(lane)] * dot * scale
    } else {
        0.0
    }
}

#[inline(always)]
unsafe fn predict_parallel(
    control: &[f32],
    coefficients: &mut DisjointSlice<f32>,
    raw_val: f32,
    row: u32,
    lane: u32,
) {
    let base = row as usize * 24;
    let h_pre = if lane < 4 { sigmoid(raw_val) } else { 0.0 };
    let total = warp::shuffle_f32_sync(u32::MAX, h_pre, 0)
        + warp::shuffle_f32_sync(u32::MAX, h_pre, 1)
        + warp::shuffle_f32_sync(u32::MAX, h_pre, 2)
        + warp::shuffle_f32_sync(u32::MAX, h_pre, 3);
    if lane < 4 {
        *coefficients.get_unchecked_mut(base + lane as usize) = h_pre / total.max(1.0e-20);
    } else if lane >= 20 && lane < 24 {
        *coefficients.get_unchecked_mut(base + lane as usize) = 2.0 * sigmoid(raw_val);
    }
    let entry = (lane & 15) as usize;
    let (r, c) = (entry >> 2, entry & 3);
    let mut value = warp::shuffle_f32_sync(u32::MAX, raw_val, 4 + (lane & 15));
    let mut maximum = value;
    let mut mask = 8u32;
    while mask > 0 {
        maximum = maximum.max(warp::shuffle_xor_f32(maximum, mask));
        mask >>= 1;
    }
    value = (value - maximum).max(-80.0).exp();
    for _ in 0..20 {
        let mut sum = 0.0;
        for column in 0..4 {
            sum += warp::shuffle_f32_sync(u32::MAX, value, (r * 4 + column) as u32);
        }
        value /= sum.max(1.0e-20);
        let mut sum = 0.0;
        for r_idx in 0..4 {
            sum += warp::shuffle_f32_sync(u32::MAX, value, (r_idx * 4 + c) as u32);
        }
        value /= sum.max(1.0e-20);
    }
    if lane < 16 {
        let lambda = control[3].clamp(0.0, 1.0);
        *coefficients.get_unchecked_mut(base + 4 + entry) =
            (1.0 - lambda) * if r == c { 1.0 } else { 0.0 } + lambda * value;
    }
}

#[inline(always)]
unsafe fn serial_sinkhorn(transport: *mut f32) {
    let mut maximum = f32::NEG_INFINITY;
    for index in 0..16 {
        maximum = maximum.max(unsafe { transport.add(index).read() });
    }
    for index in 0..16 {
        let value = (unsafe { transport.add(index).read() } - maximum)
            .max(-80.0)
            .exp();
        unsafe { transport.add(index).write(value) };
    }
    for _ in 0..20 {
        for r in 0..4 {
            let mut sum = 0.0;
            for c in 0..4 {
                sum += unsafe { transport.add(r * 4 + c).read() };
            }
            let denom = sum.max(1.0e-20);
            for c in 0..4 {
                unsafe {
                    let ptr = transport.add(r * 4 + c);
                    ptr.write(ptr.read() / denom);
                }
            }
        }
        for c in 0..4 {
            let mut sum = 0.0;
            for r in 0..4 {
                sum += unsafe { transport.add(r * 4 + c).read() };
            }
            let denom = sum.max(1.0e-20);
            for r in 0..4 {
                unsafe {
                    let ptr = transport.add(r * 4 + c);
                    ptr.write(ptr.read() / denom);
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn predict_serial(
    control: &[f32],
    coefficients: &mut DisjointSlice<f32>,
    raw: *mut f32,
    row: u32,
) {
    let base = row as usize * 24;
    let mut total = 0.0;
    for index in 0..4 {
        let v = sigmoid(unsafe { raw.add(index).read() });
        unsafe { *coefficients.get_unchecked_mut(base + index) = v };
        total += v;
    }
    for index in 0..4 {
        unsafe { *coefficients.get_unchecked_mut(base + index) /= total.max(1.0e-20) };
    }
    let transport = unsafe { raw.add(4) };
    unsafe { serial_sinkhorn(transport) };
    let lambda = control[3].clamp(0.0, 1.0);
    for r in 0..4 {
        for c in 0..4 {
            unsafe {
                *coefficients.get_unchecked_mut(base + 4 + r * 4 + c) = (1.0 - lambda)
                    * if r == c { 1.0 } else { 0.0 }
                    + lambda * transport.add(r * 4 + c).read();
            }
        }
    }
    for index in 0..4 {
        unsafe {
            *coefficients.get_unchecked_mut(base + 20 + index) =
                2.0 * sigmoid(raw.add(20 + index).read());
        }
    }
}

#[inline(always)]
pub(crate) fn run_predict(
    streams: &[f32],
    predictor: &[f32],
    bias: &[f32],
    control: &[f32],
    coefficients: &mut DisjointSlice<f32>,
    rows: u32,
    parallel: u32,
) {
    static mut PRED: SharedArray<f32, 1536, 16> = SharedArray::UNINIT;
    static mut SROW: SharedArray<f32, 512, 16> = SharedArray::UNINIT;
    let tid = thread::threadIdx_x();
    let (warp, lane) = (tid >> 5, tid & 31);
    let row = thread::blockIdx_x() * 8 + warp;
    let pred = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PRED) };
    let srow = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SROW) };
    let raw_val = unsafe {
        predict_dots(
            streams, predictor, bias, control, pred, srow, row, rows, tid, warp, lane,
        )
    };
    if parallel != 0 {
        if row < rows {
            unsafe { predict_parallel(control, coefficients, raw_val, row, lane) };
        }
    } else {
        if row < rows && lane < 24 {
            unsafe { srow.add((warp * 64 + lane) as usize).write(raw_val) };
        }
        thread::sync_threads();
        if row < rows && lane == 0 {
            unsafe {
                predict_serial(control, coefficients, srow.add((warp * 64) as usize), row);
            }
        }
    }
}

#[inline(always)]
pub(crate) fn run_mix(
    streams: &[f32],
    coefficients: &[f32],
    weight: &[f32],
    output: &mut DisjointSlice<f32>,
    rows: u32,
    mean: u32,
) {
    static mut WSUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    let row = thread::blockIdx_x();
    if row >= rows {
        return;
    }
    let tid = thread::threadIdx_x();
    let coefs = if mean == 1 {
        [0.25_f32; 4]
    } else {
        let c_base = (row * 24) as usize;
        unsafe {
            [
                *coefficients.get_unchecked(c_base),
                *coefficients.get_unchecked(c_base + 1),
                *coefficients.get_unchecked(c_base + 2),
                *coefficients.get_unchecked(c_base + 3),
            ]
        }
    };
    let row_stream_base = row << 11;
    let mut values = [0.0_f32; 2];
    let mut squared = 0.0;
    for item in 0..2 {
        let column = tid + (item << 8);
        let s_base = (row_stream_base + column) as usize;
        let mut value = 0.0_f32;
        for stream in 0..4 {
            value = coefs[stream].mul_add(
                unsafe { *streams.get_unchecked(s_base + (stream << 9)) },
                value,
            );
        }
        values[item as usize] = value;
        squared = values[item as usize].mul_add(values[item as usize], squared);
    }
    let (warp, lane) = (tid >> 5, tid & 31);
    let wsum = warp::reduce_sum_f32(squared);
    let wsums = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WSUMS) };
    if lane == 0 {
        unsafe { wsums.add(warp as usize).write(wsum) };
    }
    thread::sync_threads();
    let total = unsafe {
        wsums.read()
            + wsums.add(1).read()
            + wsums.add(2).read()
            + wsums.add(3).read()
            + wsums.add(4).read()
            + wsums.add(5).read()
            + wsums.add(6).read()
            + wsums.add(7).read()
    };
    let scale = (total * (1.0 / 512.0) + 1.0e-5).sqrt().recip();
    let out_base = row << 9;
    for item in 0..2 {
        let column = tid + (item << 8);
        unsafe {
            *output.get_unchecked_mut((out_base + column) as usize) =
                values[item as usize] * scale * *weight.get_unchecked(column as usize);
        }
    }
}

#[inline(always)]
pub(crate) fn run_update(
    streams: &mut DisjointSlice<f32>,
    branch: &[f32],
    coefficients: &[f32],
    rows: u32,
) {
    let index = thread::blockIdx_x() * 256 + thread::threadIdx_x();
    if index >= (rows << 9) {
        return;
    }
    let row = index >> 9;
    let column = index & 511;
    let base = ((row << 11) + column) as usize;
    let coef_base = (row * 24) as usize;
    let branch_val = unsafe { *branch.get_unchecked(index as usize) };
    let mut source = [0.0_f32; 4];
    for s in 0..4 {
        source[s] = unsafe { *streams.get_unchecked_mut(base + (s << 9)) };
    }
    for stream in 0..4 {
        let mut value =
            unsafe { *coefficients.get_unchecked(coef_base + 20 + stream) } * branch_val;
        for s in 0..4 {
            value = unsafe { *coefficients.get_unchecked(coef_base + 4 + (stream << 2) + s) }
                .mul_add(source[s], value);
        }
        unsafe {
            *streams.get_unchecked_mut(base + (stream << 9)) = value;
        }
    }
}
