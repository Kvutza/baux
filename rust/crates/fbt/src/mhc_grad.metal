#include <metal_stdlib>
using namespace metal;

struct MhcGradShape { uint rows, width, architecture, reserved; };

kernel void mhc_mean_rms_grad(
    device const half* streams [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device const float* output_grad [[buffer(2)]],
    device float* stream_grad [[buffer(3)]],
    device atomic<float>* weight_grad [[buffer(4)]],
    constant MhcGradShape& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float partial[4];
    threadgroup float scale;
    threadgroup float correction;
    const ulong stream_base = ulong(row) * 4 * p.width;
    const ulong output_base = ulong(row) * p.width;
    float squares = 0.0f;
    float product = 0.0f;
    for (uint column = tid; column < p.width; column += 128) {
        float x = 0.0f;
        for (uint stream = 0; stream < 4; ++stream)
            x += 0.25f * float(streams[stream_base + stream * p.width + column]);
        x = float(half(x));
        squares = fma(x, x, squares);
        product = fma(output_grad[output_base + column] * float(weight[column]), x, product);
    }
    squares = simd_sum(squares);
    product = simd_sum(product);
    if (lane == 0) partial[simd] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float total = simd_sum(lane < 4 ? partial[lane] : 0.0f);
        if (lane == 0) scale = rsqrt(total / float(p.width) + 1.0e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[simd] = product;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float total = simd_sum(lane < 4 ? partial[lane] : 0.0f);
        if (lane == 0) correction = total * scale * scale * scale / float(p.width);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint column = tid; column < p.width; column += 128) {
        float x = 0.0f;
        for (uint stream = 0; stream < 4; ++stream)
            x += 0.25f * float(streams[stream_base + stream * p.width + column]);
        x = float(half(x));
        const float dy = output_grad[output_base + column];
        const float dx = scale * dy * float(weight[column]) - x * correction;
        for (uint stream = 0; stream < 4; ++stream)
            stream_grad[stream_base + stream * p.width + column] += 0.25f * dx;
        atomic_fetch_add_explicit(weight_grad + column, dy * x * scale, memory_order_relaxed);
    }
}

kernel void mhc_mix_rms_grad(
    device const half* streams [[buffer(0)]],
    device const float* coefficients [[buffer(1)]],
    device const half* weight [[buffer(2)]],
    device const float* output_grad [[buffer(3)]],
    device float* stream_grad [[buffer(4)]],
    device float* coefficient_grad [[buffer(5)]],
    device atomic<float>* weight_grad [[buffer(6)]],
    constant MhcGradShape& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float partial[4];
    threadgroup float coef_part[4][4];
    threadgroup float scale;
    threadgroup float correction;
    const ulong stream_base = ulong(row) * 4 * p.width;
    const ulong output_base = ulong(row) * p.width;
    const device float* a = coefficients + ulong(row) * 24;
    float squares = 0.0f;
    float product = 0.0f;
    for (uint column = tid; column < p.width; column += 128) {
        float x = 0.0f;
        for (uint stream = 0; stream < 4; ++stream)
            x = fma(a[stream], float(streams[stream_base + stream * p.width + column]), x);
        x = float(half(x));
        squares = fma(x, x, squares);
        product = fma(output_grad[output_base + column] * float(weight[column]), x, product);
    }
    squares = simd_sum(squares);
    product = simd_sum(product);
    if (lane == 0) partial[simd] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float total = simd_sum(lane < 4 ? partial[lane] : 0.0f);
        if (lane == 0) scale = rsqrt(total / float(p.width) + 1.0e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[simd] = product;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float total = simd_sum(lane < 4 ? partial[lane] : 0.0f);
        if (lane == 0) correction = total * scale * scale * scale / float(p.width);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float dc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint column = tid; column < p.width; column += 128) {
        float x = 0.0f;
        for (uint stream = 0; stream < 4; ++stream)
            x = fma(a[stream], float(streams[stream_base + stream * p.width + column]), x);
        x = float(half(x));
        const float dy = output_grad[output_base + column];
        const float dx = scale * dy * float(weight[column]) - x * correction;
        for (uint stream = 0; stream < 4; ++stream) {
            const float state = float(streams[stream_base + stream * p.width + column]);
            stream_grad[stream_base + stream * p.width + column] += a[stream] * dx;
            dc[stream] = fma(state, dx, dc[stream]);
        }
        atomic_fetch_add_explicit(weight_grad + column, dy * x * scale, memory_order_relaxed);
    }
    for (uint stream = 0; stream < 4; ++stream) {
        const float v = simd_sum(dc[stream]);
        if (lane == 0) coef_part[stream][simd] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane < 4) {
        const float total = coef_part[lane][0] + coef_part[lane][1]
            + coef_part[lane][2] + coef_part[lane][3];
        coefficient_grad[ulong(row) * 24 + lane] += total;
    }
}

// Zero-atomic per-row threadgroup mHC update adjoint.
kernel void mhc_update_grad(
    device const half* streams [[buffer(0)]],
    device const half* branch [[buffer(1)]],
    device const float* coefficients [[buffer(2)]],
    device const float* output_grad [[buffer(3)]],
    device float* stream_grad [[buffer(4)]],
    device float* branch_grad [[buffer(5)]],
    device float* coefficient_grad [[buffer(6)]],
    constant MhcGradShape& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    threadgroup float red[20][4];
    const ulong base = ulong(row) * 4 * p.width;
    const device float* a = coefficients + ulong(row) * 24;
    float dc_res[16];
    float dc_post[4];
    for (uint i = 0; i < 16; ++i) dc_res[i] = 0.0f;
    for (uint i = 0; i < 4; ++i) dc_post[i] = 0.0f;

    for (uint column = tid; column < p.width; column += 128) {
        const float b = float(branch[ulong(row) * p.width + column]);
        float s[4];
        for (uint src = 0; src < 4; ++src) s[src] = float(streams[base + src * p.width + column]);
        float dy[4];
        for (uint dst = 0; dst < 4; ++dst) dy[dst] = output_grad[base + dst * p.width + column];

        float db = 0.0f;
        for (uint dst = 0; dst < 4; ++dst) {
            db = fma(a[20 + dst], dy[dst], db);
            dc_post[dst] = fma(dy[dst], b, dc_post[dst]);
            for (uint src = 0; src < 4; ++src) {
                dc_res[dst * 4 + src] = fma(dy[dst], s[src], dc_res[dst * 4 + src]);
            }
        }
        branch_grad[ulong(row) * p.width + column] += db;
        for (uint src = 0; src < 4; ++src) {
            float ds = 0.0f;
            for (uint dst = 0; dst < 4; ++dst) {
                ds = fma(a[4 + dst * 4 + src], dy[dst], ds);
            }
            stream_grad[base + src * p.width + column] += ds;
        }
    }

    for (uint i = 0; i < 16; ++i) {
        const float v = simd_sum(dc_res[i]);
        if (lane == 0) red[i][simd] = v;
    }
    for (uint i = 0; i < 4; ++i) {
        const float v = simd_sum(dc_post[i]);
        if (lane == 0) red[16 + i][simd] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane < 20) {
        const float total = red[lane][0] + red[lane][1] + red[lane][2] + red[lane][3];
        coefficient_grad[ulong(row) * 24 + 4 + lane] += total;
    }
}

inline void sinkhorn_start(thread const float* raw, thread float* state) {
    float maximum = raw[4];
    for (uint i = 1; i < 16; ++i) maximum = max(maximum, raw[4 + i]);
    for (uint i = 0; i < 16; ++i) state[i] = exp(max(raw[4 + i] - maximum, -80.0f));
}

inline void sinkhorn_row(thread float* state) {
    for (uint row = 0; row < 4; ++row) {
        float total = 0.0f;
        for (uint column = 0; column < 4; ++column) total += state[row * 4 + column];
        for (uint column = 0; column < 4; ++column) state[row * 4 + column] /= max(total, 1.0e-20f);
    }
}

inline void sinkhorn_column(thread float* state) {
    for (uint column = 0; column < 4; ++column) {
        float total = 0.0f;
        for (uint row = 0; row < 4; ++row) total += state[row * 4 + column];
        for (uint row = 0; row < 4; ++row) state[row * 4 + column] /= max(total, 1.0e-20f);
    }
}

inline void sinkhorn_state(thread const float* raw, uint iterations, thread float* state) {
    sinkhorn_start(raw, state);
    for (uint i = 0; i < iterations; ++i) {
        sinkhorn_row(state);
        sinkhorn_column(state);
    }
}

// Pass 1 of zero-atomic mHC predictor adjoint: computes per-row Sinkhorn
// adjoints (draw, factor, ctrl) and updates stream_grad exclusively per row.
kernel void mhc_predict_rows(
    device const half* streams [[buffer(0)]],
    device const half* predictor [[buffer(1)]],
    device const half* bias [[buffer(2)]],
    device const half* control [[buffer(3)]],
    device const float* coefficient_grad [[buffer(4)]],
    device float* stream_grad [[buffer(5)]],
    device float* draw_buf [[buffer(6)]],
    device float* factor_buf [[buffer(7)]],
    device float* ctrl_buf [[buffer(8)]],
    constant MhcGradShape& p [[buffer(9)]],
    uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    constexpr uint input_size = 2048;
    constexpr uint outputs = 24;
    const ulong state_base = ulong(row) * input_size;
    float squared = 0.0f;
    for (uint input = 0; input < input_size; ++input) {
        const float value = float(streams[state_base + input]);
        squared = fma(value, value, squared);
    }
    const float scale = rsqrt(squared / float(input_size) + 1.0e-5f);
    float dots[outputs];
    float raw[outputs];
    for (uint output = 0; output < outputs; ++output) {
        float dot = 0.0f;
        for (uint input = 0; input < input_size; ++input)
            dot = fma(float(streams[state_base + input]),
                      float(predictor[ulong(input) * outputs + output]), dot);
        dots[output] = dot;
        const uint group = output < 4 ? 0 : (output < 20 ? 1 : 2);
        raw[output] = float(bias[output]) + float(control[group]) * dot * scale;
    }

    const device float* dc = coefficient_grad + ulong(row) * outputs;
    float draw[outputs];
    for (uint i = 0; i < outputs; ++i) draw[i] = 0.0f;
    float sigmoid[4];
    float total = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        sigmoid[i] = 1.0f / (1.0f + exp(-raw[i]));
        total += sigmoid[i];
    }
    total = max(total, 1.0e-20f);
    float center = 0.0f;
    for (uint i = 0; i < 4; ++i) center += dc[i] * sigmoid[i] / total;
    for (uint i = 0; i < 4; ++i)
        draw[i] = (dc[i] - center) * sigmoid[i] * (1.0f - sigmoid[i]) / total;

    float dctrl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p.architecture == 1) {
        for (uint i = 0; i < 16; ++i) draw[4 + i] = dc[4 + i];
    } else {
        float state[16];
        sinkhorn_state(raw, 20, state);
        const float lambda = clamp(float(control[3]), 0.0f, 1.0f);
        float gradient[16];
        float dlambda = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            const float identity = i / 4 == i % 4 ? 1.0f : 0.0f;
            gradient[i] = lambda * dc[4 + i];
            dlambda += dc[4 + i] * (state[i] - identity);
        }
        if (float(control[3]) > 0.0f && float(control[3]) < 1.0f)
            dctrl[3] = dlambda;
        for (int iteration = 19; iteration >= 0; --iteration) {
            float before[16];
            float after_row[16];
            sinkhorn_state(raw, uint(iteration), before);
            for (uint i = 0; i < 16; ++i) after_row[i] = before[i];
            sinkhorn_row(after_row);
            float next[16];
            for (uint column = 0; column < 4; ++column) {
                float sum = 0.0f;
                for (uint r = 0; r < 4; ++r) sum += after_row[r * 4 + column];
                float dot = 0.0f;
                for (uint r = 0; r < 4; ++r)
                    dot += gradient[r * 4 + column] * after_row[r * 4 + column] / sum;
                for (uint r = 0; r < 4; ++r)
                    next[r * 4 + column] = (gradient[r * 4 + column] - dot) / sum;
            }
            for (uint r = 0; r < 4; ++r) {
                float sum = 0.0f;
                float dot = 0.0f;
                for (uint column = 0; column < 4; ++column) sum += before[r * 4 + column];
                for (uint column = 0; column < 4; ++column)
                    dot += next[r * 4 + column] * before[r * 4 + column] / sum;
                for (uint column = 0; column < 4; ++column)
                    gradient[r * 4 + column] = (next[r * 4 + column] - dot) / sum;
            }
        }
        float maximum = raw[4];
        uint maximum_index = 0;
        for (uint i = 1; i < 16; ++i) {
            if (raw[4 + i] > maximum) { maximum = raw[4 + i]; maximum_index = i; }
        }
        float dmaximum = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            if (raw[4 + i] - maximum > -80.0f) {
                const float value = gradient[i] * exp(raw[4 + i] - maximum);
                draw[4 + i] += value;
                dmaximum -= value;
            }
        }
        draw[4 + maximum_index] += dmaximum;
    }
    for (uint i = 0; i < 4; ++i) {
        const float s = 1.0f / (1.0f + exp(-raw[20 + i]));
        draw[20 + i] = dc[20 + i] * 2.0f * s * (1.0f - s);
    }

    float norm_term = 0.0f;
    float factors[outputs];
    for (uint output = 0; output < outputs; ++output) {
        const uint group = output < 4 ? 0 : (output < 20 ? 1 : 2);
        const float factor = draw[output] * float(control[group]) * scale;
        factors[output] = factor;
        draw_buf[ulong(row) * outputs + output] = draw[output];
        factor_buf[ulong(row) * outputs + output] = factor;
        dctrl[group] = fma(draw[output], dots[output] * scale, dctrl[group]);
        norm_term += draw[output] * float(control[group]) * dots[output];
    }
    for (uint g = 0; g < 4; ++g) ctrl_buf[ulong(row) * 4 + g] = dctrl[g];

    const float norm_correction = norm_term * scale * scale * scale / float(input_size);
    for (uint input = 0; input < input_size; ++input) {
        float ds = -float(streams[state_base + input]) * norm_correction;
        for (uint output = 0; output < outputs; ++output) {
            ds = fma(factors[output], float(predictor[ulong(input) * outputs + output]), ds);
        }
        stream_grad[state_base + input] += ds;
    }
}

// Pass 2 of zero-atomic mHC predictor adjoint: reduces predictor_grad[2048,24],
// bias_grad[24], and control_grad[4] with one exclusive thread per parameter.
kernel void mhc_predict_weights(
    device const half* streams [[buffer(0)]],
    device const float* draw_buf [[buffer(1)]],
    device const float* factor_buf [[buffer(2)]],
    device const float* ctrl_buf [[buffer(3)]],
    device float* predictor_grad [[buffer(4)]],
    device float* bias_grad [[buffer(5)]],
    device float* control_grad [[buffer(6)]],
    constant MhcGradShape& p [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    constexpr uint input_size = 2048;
    constexpr uint outputs = 24;
    constexpr uint pred_elems = input_size * outputs;
    if (gid < pred_elems) {
        const uint input = gid / outputs;
        const uint output = gid % outputs;
        float acc = 0.0f;
        for (uint row = 0; row < p.rows; ++row) {
            acc = fma(
                factor_buf[ulong(row) * outputs + output],
                float(streams[ulong(row) * input_size + input]),
                acc);
        }
        predictor_grad[gid] += acc;
    } else if (gid < pred_elems + outputs) {
        const uint output = gid - pred_elems;
        float acc = 0.0f;
        for (uint row = 0; row < p.rows; ++row) {
            acc += draw_buf[ulong(row) * outputs + output];
        }
        bias_grad[output] += acc;
    } else if (gid < pred_elems + outputs + 4) {
        const uint group = gid - pred_elems - outputs;
        float acc = 0.0f;
        for (uint row = 0; row < p.rows; ++row) {
            acc += ctrl_buf[ulong(row) * 4 + group];
        }
        control_grad[group] += acc;
    }
}
