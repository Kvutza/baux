#include <metal_stdlib>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct ReadoutShape {
    uint rows;
    uint vocab;
};
struct ProposalShape {
    uint rows;
    uint vocab;
    uint row_start;
    uint context;
};

static inline uint2 readout_snake(
    uint lin, uint m_iters, uint n_iters, bool minor_m, uint width
) {
    if (m_iters == 0u || n_iters == 0u) return uint2(0u, 0u);
    uint major_n = minor_m ? n_iters : m_iters;
    uint minor_n = minor_m ? m_iters : n_iters;
    uint w = min(max(width, 1u), major_n);
    uint panel = w * minor_n;
    uint pid = lin / panel;
    uint rem = lin - pid * panel;
    uint base = pid * w;
    uint pw = min(w, major_n - base);
    uint minor_raw = rem / pw;
    uint major_off = rem - minor_raw * pw;
    uint minor_idx = ((pid & 1u) == 1u) ? (minor_n - 1u - minor_raw) : minor_raw;
    uint major_idx = base + major_off;
    return minor_m ? uint2(minor_idx, major_idx) : uint2(major_idx, minor_idx);
}

// Track non-maximal log-sum-exp tail mass without adding +1.0f for the peak,
// avoiding Softmax Collapse (arXiv:2610.31642) prior to log1p reduction.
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

// Exact associative merge of two tail-only (maximum, tail) accumulators.
METAL_FUNC void merge_tail(
    float tile_max,
    float tile_tail,
    uint tile_best,
    thread float& maximum,
    thread float& tail,
    thread uint& best_index
) {
    if (tile_max <= -INFINITY) return;
    if (maximum <= -INFINITY) {
        maximum = tile_max;
        tail = tile_tail;
        best_index = tile_best;
    } else if (tile_max > maximum) {
        const float scale = exp(maximum - tile_max);
        tail = tile_tail + fma(tail, scale, scale);
        maximum = tile_max;
        best_index = tile_best;
    } else {
        const float scale = exp(tile_max - maximum);
        tail += fma(tile_tail, scale, scale);
        if (tile_max == maximum && tile_best < best_index) {
            best_index = tile_best;
        }
    }
}

METAL_FUNC ulong decode_mix(ulong value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ul;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebul;
    return value ^ (value >> 31);
}

// Preserve FP16 logit rounding and the complete vocabulary with 0 B register
// spills: `execution_simdgroups<8>` (256 threads) halves per-thread matrix
// register pressure, keeps persistent accumulators in 2 KB of threadgroup SRAM
// (zero live registers across `op.run`), pairs 2 threads per row with
// `simd_shuffle_xor` (32 columns/thread), and uses minor-M `planar_snake` so
// the 268 MB weight matrix streams once through L2.
kernel void fbt_readout_loss_tiles(
    device half* input [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device const uint* labels [[buffer(2)]],
    device float4* partials [[buffer(3)]],
    constant ReadoutShape& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint stride = 68u;
    threadgroup half logits[128 * stride];
    threadgroup float acc_max[128];
    threadgroup float acc_tail[128];
    threadgroup float acc_tgt[128];
    threadgroup uint acc_best[128];
    constexpr auto descriptor = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent));
    matmul2d<descriptor, execution_simdgroups<8>> op;

    const uint2 rc = readout_snake(group.y * grid.x + group.x, grid.y, grid.x, true, 4u);
    const uint row_tile = rc.x;
    const uint col_tile = rc.y;
    const uint first_row = row_tile * 128u;
    if (first_row >= p.rows) return;
    const uint rows = min(128u, p.rows - first_row);
    const uint sub_tiles = max(1u, (p.vocab / 64u) / max(1u, grid.x));
    const uint base_sub = col_tile * sub_tiles;

    if (tid < 128u) {
        acc_max[tid] = -INFINITY;
        acc_tail[tid] = 0.0f;
        acc_tgt[tid] = 0.0f;
        acc_best[tid] = base_sub * 64u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < sub_tiles; ++s) {
        const uint first_column = (base_sub + s) * 64u;
        {
            auto a = tensor(input + ulong(first_row) * 512u,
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint local_row = tid >> 1;
        const uint half_side = tid & 1u;
        if (local_row < rows) {
            const uint col_off = half_side * 32u;
            const threadgroup half* row_logits = logits + local_row * stride + col_off;
            float lmax = -INFINITY;
            uint lbest = col_off;
            for (uint c = 0u; c < 32u; ++c) {
                const float v = float(row_logits[c]);
                if (v > lmax) {
                    lmax = v;
                    lbest = col_off + c;
                }
            }
            float ltail = 0.0f;
            for (uint c = 0u; c < 32u; ++c) {
                if (col_off + c != lbest) {
                    ltail += exp(float(row_logits[c]) - lmax);
                }
            }
            const float omax = simd_shuffle_xor(lmax, 1u);
            const float otail = simd_shuffle_xor(ltail, 1u);
            const uint obest = simd_shuffle_xor(lbest, 1u);
            if (half_side == 0u) {
                float tmax = lmax;
                float ttail = ltail;
                uint tbest = first_column + lbest;
                merge_tail(omax, otail, first_column + obest, tmax, ttail, tbest);
                float rm = acc_max[local_row];
                float rt = acc_tail[local_row];
                uint rb = acc_best[local_row];
                merge_tail(tmax, ttail, tbest, rm, rt, rb);
                acc_max[local_row] = rm;
                acc_tail[local_row] = rt;
                acc_best[local_row] = rb;
                const uint label = labels[first_row + local_row];
                if (label >= first_column && label < first_column + 64u) {
                    acc_tgt[local_row] += float(logits[local_row * stride + (label - first_column)]);
                }
            }
        }
        if (s + 1u < sub_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < rows) {
        partials[ulong(first_row + tid) * grid.x + col_tile] =
            float4(acc_max[tid], acc_tail[tid], acc_tgt[tid], as_type<float>(acc_best[tid]));
    }
}

// One full-vocabulary proposal per row without materializing [rows, vocab].
// The same absolute-position Gumbel draw makes repeated Jacobi verification
// deterministic and therefore capable of reproducing sampled AR decoding.
kernel void fbt_readout_proposal_tiles(
    device half* input [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device float4* partials [[buffer(2)]],
    constant ProposalShape& p [[buffer(3)]],
    device const ulong* seeds [[buffer(4)]],
    constant float& temperature [[buffer(5)]],
    device const uint* labels [[buffer(6)]],
    device float4* loss_partials [[buffer(7)]],
    constant bool& score_targets [[buffer(8)]],
#ifdef DENOISE
    device float2* moments [[buffer(9)]],
#endif
    uint2 group [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint stride = 68u;
    threadgroup half logits[128 * stride];
    threadgroup float acc_max[128];
    threadgroup float acc_tail[128];
    threadgroup float acc_tgt[128];
    threadgroup uint acc_best[128];
    constexpr auto descriptor = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent));
    matmul2d<descriptor, execution_simdgroups<8>> op;

    const uint2 rc = readout_snake(group.y * grid.x + group.x, grid.y, grid.x, true, 4u);
    const uint row_tile = rc.x;
    const uint col_tile = rc.y;
    const uint first_row = row_tile * 128u;
    if (first_row >= p.rows) return;
    const uint rows = min(128u, p.rows - first_row);
    const uint sub_tiles = max(1u, (p.vocab / 64u) / max(1u, grid.x));
    const uint base_sub = col_tile * sub_tiles;

#ifndef DENOISE
    if (temperature == 0.0f) {
        if (tid < 128u) {
            acc_max[tid] = -INFINITY;
            acc_tail[tid] = 0.0f;
            acc_tgt[tid] = 0.0f;
            acc_best[tid] = UINT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0u; s < sub_tiles; ++s) {
            const uint first_column = (base_sub + s) * 64u;
            {
                auto a = tensor(input + ulong(first_row) * 512u,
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
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint local_row = tid >> 1;
            const uint half_side = tid & 1u;
            const uint limit = min(64u, p.vocab - first_column);
            if (local_row < rows) {
                const uint col_off = half_side * 32u;
                const uint c_end = (col_off < limit) ? min(32u, limit - col_off) : 0u;
                const threadgroup half* row_logits = logits + local_row * stride + col_off;
                float lmax = -INFINITY;
                uint lbest = UINT_MAX;
                for (uint c = 0u; c < c_end; ++c) {
                    const float v = float(row_logits[c]);
                    if (v > lmax) {
                        lmax = v;
                        lbest = col_off + c;
                    }
                }
                float ltail = 0.0f;
                if (score_targets && c_end > 0u) {
                    for (uint c = 0u; c < c_end; ++c) {
                        if (col_off + c != lbest) {
                            ltail += exp(float(row_logits[c]) - lmax);
                        }
                    }
                }
                const float omax = simd_shuffle_xor(lmax, 1u);
                const float otail = simd_shuffle_xor(ltail, 1u);
                const uint obest = simd_shuffle_xor(lbest, 1u);
                if (half_side == 0u) {
                    const uint g_lbest = (lbest == UINT_MAX) ? UINT_MAX : (first_column + lbest);
                    const uint g_obest = (obest == UINT_MAX) ? UINT_MAX : (first_column + obest);
                    if (score_targets) {
                        float tmax = lmax;
                        float ttail = ltail;
                        uint tbest = g_lbest;
                        merge_tail(omax, otail, g_obest, tmax, ttail, tbest);
                        float rm = acc_max[local_row];
                        float rt = acc_tail[local_row];
                        uint rb = acc_best[local_row];
                        merge_tail(tmax, ttail, tbest, rm, rt, rb);
                        acc_max[local_row] = rm;
                        acc_tail[local_row] = rt;
                        acc_best[local_row] = rb;
                        const uint label = labels[p.row_start + first_row + local_row];
                        if (label >= first_column && label < first_column + limit) {
                            acc_tgt[local_row] +=
                                float(logits[local_row * stride + (label - first_column)]);
                        }
                    } else {
                        float tmax = lmax;
                        uint tbest = g_lbest;
                        if (omax > tmax || (omax == tmax && g_obest < tbest)) {
                            tmax = omax;
                            tbest = g_obest;
                        }
                        float rm = acc_max[local_row];
                        uint rb = acc_best[local_row];
                        if (tmax > rm || (tmax == rm && tbest < rb)) {
                            acc_max[local_row] = tmax;
                            acc_best[local_row] = tbest;
                        }
                    }
                }
            }
            if (s + 1u < sub_tiles) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tid < rows) {
            const uint row = first_row + tid;
            if (score_targets) {
                loss_partials[ulong(row) * grid.x + col_tile] =
                    float4(acc_max[tid], acc_tail[tid], acc_tgt[tid], as_type<float>(acc_best[tid]));
            } else {
                partials[ulong(row) * grid.x + col_tile] =
                    float4(acc_max[tid], as_type<float>(acc_best[tid]), 0.0f, as_type<float>(acc_best[tid]));
            }
        }
        return;
    }
#endif

    // Gumbel-sampled and DENOISE paths (0 B spills: accumulators in threadgroup SRAM).
    if (tid < 128u) {
        acc_max[tid] = -INFINITY;
        acc_tail[tid] = 0.0f;
        acc_tgt[tid] = 0.0f;
        acc_best[tid] = UINT_MAX;
    }
    threadgroup float acc_gbest[128];
#ifdef DENOISE
    threadgroup float acc_chosen[128];
#endif
    if (tid < 128u) {
        acc_gbest[tid] = -INFINITY;
#ifdef DENOISE
        acc_chosen[tid] = 0.0f;
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0u; s < sub_tiles; ++s) {
        const uint first_column = (base_sub + s) * 64u;
        {
            auto a = tensor(input + ulong(first_row) * 512u,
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
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < rows) {
            const uint row = first_row + tid;
            const threadgroup half* row_logits = logits + tid * stride;
            const uint limit = min(64u, p.vocab - first_column);
            float best = acc_gbest[tid];
            uint index = acc_best[tid];
            float maximum = acc_max[tid];
            float tail = acc_tail[tid];
#ifdef DENOISE
            float chosen_logit = acc_chosen[tid];
            float scaled_max = -INFINITY;
            for (uint column = 0u; column < limit; ++column) {
                const uint token = first_column + column;
                const float logit = float(row_logits[column]);
                push_tail(logit, maximum, tail);
                scaled_max = max(scaled_max, logit / max(temperature, 1e-6f));
                float value = logit;
                if (temperature > 0.0f) {
                    const uint absolute_row = max(1u, p.row_start + row) - 1u;
                    const uint sequence = absolute_row / p.context;
                    const uint position = absolute_row % p.context;
                    const ulong bits = decode_mix(
                        seeds[sequence] ^ (ulong(position) << 32) ^ token);
                    const float uniform = (float(uint(bits >> 41)) + 0.5f) / 8388608.0f;
                    value -= temperature * log(-log(uniform));
                }
                if (value > best || (value == best && token < index)) {
                    best = value;
                    index = token;
                    chosen_logit = logit;
                }
            }
            float scaled_sum = 0.0f;
            for (uint column = 0u; column < 64u; ++column) {
                scaled_sum += exp(float(row_logits[column]) / max(temperature, 1e-6f) - scaled_max);
            }
            moments[ulong(row) * grid.x + col_tile] = float2(scaled_max, scaled_sum);
            acc_chosen[tid] = chosen_logit;
#else
            const uint absolute_row = p.row_start + row;
            const uint sequence = absolute_row / p.context;
            const uint position = absolute_row % p.context;
            const ulong row_seed = seeds[sequence] ^ (ulong(position) << 32);
            for (uint column = 0u; column < limit; ++column) {
                const uint token = first_column + column;
                const float logit = float(row_logits[column]);
                if (score_targets) {
                    push_tail(logit, maximum, tail);
                }
                const ulong bits = decode_mix(row_seed ^ token);
                const float uniform = (float(uint(bits >> 41)) + 0.5f) / 8388608.0f;
                const float value = logit - temperature * log(-log(uniform));
                if (value > best || (value == best && token < index)) {
                    best = value;
                    index = token;
                }
            }
#endif
            acc_gbest[tid] = best;
            acc_best[tid] = index;
            acc_max[tid] = maximum;
            acc_tail[tid] = tail;
            if (score_targets) {
                const uint label = labels[p.row_start + row];
                if (label >= first_column && label < first_column + limit) {
                    acc_tgt[tid] += float(row_logits[label - first_column]);
                }
            }
        }
        if (s + 1u < sub_tiles) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid >= rows) return;
    const uint row = first_row + tid;
#ifdef DENOISE
    partials[ulong(row) * grid.x + col_tile] =
        float4(acc_gbest[tid], as_type<float>(acc_best[tid]), acc_chosen[tid], as_type<float>(acc_best[tid]));
    if (score_targets) {
        loss_partials[ulong(row) * grid.x + col_tile] =
            float4(acc_max[tid], acc_tail[tid], acc_tgt[tid], as_type<float>(acc_best[tid]));
    }
#else
    partials[ulong(row) * grid.x + col_tile] =
        float4(acc_gbest[tid], as_type<float>(acc_best[tid]), 0.0f, as_type<float>(acc_best[tid]));
    if (score_targets) {
        loss_partials[ulong(row) * grid.x + col_tile] =
            float4(acc_max[tid], acc_tail[tid], acc_tgt[tid], as_type<float>(acc_best[tid]));
    }
#endif
}
