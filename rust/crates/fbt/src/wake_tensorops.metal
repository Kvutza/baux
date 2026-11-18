#include <metal_stdlib>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct WakeSampleShape {
    uint rows;
    uint vocab;
    uint k_samples;
    uint reserved;
};

METAL_FUNC void push_tail(float logit, thread float& maximum, thread float& tail) {
    if (logit > maximum) {
        if (maximum > -INFINITY) {
            const float scale = exp(maximum - logit);
            tail = fma(tail, scale, scale);
        }
        maximum = logit;
    } else if (logit > -INFINITY) {
        tail += exp(logit - maximum);
    }
}

METAL_FUNC ulong wake_mix(ulong value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
    return value ^ (value >> 31);
}

// Single-pass Metal 4 TensorOps readout computing exact NLL + K <= 8 i.i.d.
// Gumbel-max forward samples from the ALREADY-computed logit tiles in SRAM.
// Zero derivatives, zero softmax buffer, zero W^T, Kx lower Wake-Sleep variance.
kernel void wake_sample_k_tiles(
    device half* input [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device float2* sample_partials [[buffer(2)]],
    constant WakeSampleShape& p [[buffer(3)]],
    device const ulong* seeds [[buffer(4)]],
    device const uint* labels [[buffer(5)]],
    device float4* loss_partials [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint stride = 68;
    threadgroup half logits[128 * stride];
    constexpr auto descriptor = matmul2d_descriptor(128, 64, 512);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    const uint first_row = group.y * 128;
    const uint first_column = group.x * 64;
    const uint rows = min(128u, p.rows - first_row);
    auto a = tensor(input + ulong(first_row) * 512,
                    dextents<int32_t, 2>{512, int32_t(rows)});
    auto b = tensor(weights + first_column,
                    dextents<int32_t, 2>{64, 512},
                    array<int32_t, 2>{1, int32_t(p.vocab)});
    auto c = tensor(logits,
                    dextents<int32_t, 2>{64, int32_t(rows)},
                    array<int32_t, 2>{1, int32_t(stride)});
    auto values = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
    op.run(a, b, values);
    values.store(c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= rows) return;
    const uint row = first_row + tid;
    const threadgroup half* row_logits = logits + tid * stride;
    const uint limit = min(64u, p.vocab - first_column);
    const uint tiles = p.vocab / 64u;
    const uint ks = min(p.k_samples, 8u);
    float best[8];
    uint idx[8];
    for (uint k = 0u; k < ks; ++k) {
        best[k] = -INFINITY;
        idx[k] = UINT_MAX;
    }
    float maximum = -INFINITY;
    float tail = 0.0f;
    const ulong row_seed = seeds[0] ^ (ulong(row) << 32);
    for (uint column = 0u; column < limit; ++column) {
        const uint token = first_column + column;
        const float logit = float(row_logits[column]);
        push_tail(logit, maximum, tail);
        ulong h = wake_mix(row_seed ^ ulong(token));
        for (uint k = 0u; k < ks; k += 2u) {
            if (k > 0u) h = wake_mix(h ^ 0x9e3779b97f4a7c15ul);
            const float u0 = (float(uint(h >> 41)) + 0.5f) * (1.0f / 8388608.0f);
            const float g0 = logit - fast::log(-fast::log(u0));
            if (g0 > best[k] || (g0 == best[k] && token < idx[k])) {
                best[k] = g0;
                idx[k] = token;
            }
            if (k + 1u < ks) {
                const float u1 = (float(uint((h >> 17) & 0x7ffffful)) + 0.5f) * (1.0f / 8388608.0f);
                const float g1 = logit - fast::log(-fast::log(u1));
                if (g1 > best[k + 1u] || (g1 == best[k + 1u] && token < idx[k + 1u])) {
                    best[k + 1u] = g1;
                    idx[k + 1u] = token;
                }
            }
        }
    }
    const uint label = labels[row];
    const float target = (label >= first_column && label < first_column + 64u)
        ? float(row_logits[label - first_column]) : 0.0f;
    loss_partials[ulong(row) * tiles + group.x] = float4(maximum, tail, target, 0.0f);
    for (uint k = 0u; k < ks; ++k) {
        sample_partials[(ulong(row) * ks + k) * tiles + group.x] =
            float2(best[k], as_type<float>(idx[k]));
    }
}

kernel void wake_sample_k_reduce(
    device const float2* partials [[buffer(0)]],
    device uint* samples_out [[buffer(1)]],
    constant WakeSampleShape& p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[4];
    threadgroup uint indices[4];
    const uint row = group.x;
    const uint k = group.y;
    const uint tiles = p.vocab / 64u;
    const uint slot = row * p.k_samples + k;
    device const float2* row_p = partials + ulong(slot) * tiles;
    float tmax = -INFINITY;
    uint tidx = UINT_MAX;
    for (uint tile = tid; tile < tiles; tile += 128u) {
        const float2 pk = row_p[tile];
        const uint cand = as_type<uint>(pk.y);
        if (pk.x > tmax || (pk.x == tmax && cand < tidx)) {
            tmax = pk.x;
            tidx = cand;
        }
    }
    const float lmax = simd_max(tmax);
    const uint lidx = simd_min(tmax == lmax ? tidx : UINT_MAX);
    if (lane == 0u) {
        maxima[simdgroup] = lmax;
        indices[simdgroup] = lidx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        const float v = (lane < 4u) ? maxima[lane] : -INFINITY;
        const uint idx = (lane < 4u) ? indices[lane] : UINT_MAX;
        const float gmax = simd_max(v);
        const uint gidx = simd_min(v == gmax ? idx : UINT_MAX);
        if (lane == 0u) {
            samples_out[slot] = gidx;
        }
    }
}
