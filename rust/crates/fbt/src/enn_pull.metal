#include <metal_simdgroup_matrix>

inline float enn_metric(uint metric, float sq_dist, float sa, float sb) {
    float d2 = max(sq_dist, 0.0f);
    if (metric == METRIC_EUCLIDEAN) {
        return d2;
    }
    float prod = max(sa * sb, 1.0e-12f);
    if (metric == METRIC_CONFORMAL) {
        return d2 / prod;
    }
    float diff = sa - sb;
    if (metric == METRIC_HYPERBOLIC) {
        return (d2 + diff * diff) / (2.0f * prod);
    }
    return d2 / sqrt(prod) + diff * diff;
}

// 1. Exact per-row local scale sigma_i = sqrt(d2_{(scale_k)}) and row sum of d2
//    from Gram matrix G[T, T] = X @ X^T (1 TG per row, 128 threads, scale_k <= 16).
kernel void enn_row_scales(
    device const float* gram [[buffer(0)]],
    device float* scales_out [[buffer(1)]],
    device float* row_sum_out [[buffer(2)]],
    constant ChartArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    uint n = arg.rows;
    if (row >= n) return;
    uint lk = clamp(arg.scale_k, 1u, 16u);
    float gi = gram[ulong(row) * ulong(n) + row];

    float top[16];
    for (uint r = 0u; r < 16u; ++r) top[r] = INFINITY;
    float rsum = 0.0f;

    ulong base = ulong(row) * ulong(n);
    for (uint j = tid; j < n; j += 128u) {
        if (j == row) continue;
        float gj = gram[ulong(j) * ulong(n) + j];
        float d2 = max(gi + gj - 2.0f * gram[base + j], 0.0f);
        rsum += d2;
        if (d2 > 0.0f && d2 < top[lk - 1u]) {
            uint pos = lk - 1u;
            while (pos > 0u && d2 < top[pos - 1u]) {
                top[pos] = top[pos - 1u];
                pos -= 1u;
            }
            top[pos] = d2;
        }
    }

    threadgroup float sm_sum[128];
    threadgroup float sm_top[128 * 16];
    sm_sum[tid] = rsum;
    for (uint r = 0u; r < lk; ++r) {
        sm_top[tid * 16u + r] = top[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) {
            sm_sum[tid] += sm_sum[tid + off];
            float merged[16];
            uint ia = 0u;
            uint ib = 0u;
            uint ba = tid * 16u;
            uint bb = (tid + off) * 16u;
            for (uint r = 0u; r < lk; ++r) {
                float va = sm_top[ba + ia];
                float vb = sm_top[bb + ib];
                if (va <= vb) {
                    merged[r] = va;
                    ia += 1u;
                } else {
                    merged[r] = vb;
                    ib += 1u;
                }
            }
            for (uint r = 0u; r < lk; ++r) {
                sm_top[ba + r] = merged[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float dk = sm_top[lk - 1u];
        if (!isfinite(dk)) {
            dk = 1.0e-12f;
            for (int r = int(lk) - 1; r >= 0; --r) {
                if (isfinite(sm_top[r])) {
                    dk = sm_top[r];
                    break;
                }
            }
        }
        scales_out[row] = max(sqrt(max(dk, 1.0e-12f)), 1.0e-6f);
        row_sum_out[row] = sm_sum[0];
    }
}

// 2. Deterministic farthest-point landmark selection (1 TG x 256 threads).
kernel void enn_select_anchors(
    device const float* gram [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const float* row_sum [[buffer(2)]],
    device uint* anchors_out [[buffer(3)]],
    device float* min_dist [[buffer(4)]],
    constant ChartArg& arg [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint n = arg.rows;
    uint m_charts = arg.charts;
    threadgroup float red_val[256];
    threadgroup uint red_idx[256];

    float best_v = INFINITY;
    uint best_i = 0u;
    for (uint i = tid; i < n; i += 256u) {
        min_dist[i] = INFINITY;
        float v = row_sum[i];
        if (v < best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    red_val[tid] = best_v;
    red_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            float va = red_val[tid];
            uint ia = red_idx[tid];
            float vb = red_val[tid + off];
            uint ib = red_idx[tid + off];
            if (vb < va || (vb == va && ib < ia)) {
                red_val[tid] = vb;
                red_idx[tid] = ib;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint last_anc = red_idx[0];
    if (tid == 0u) anchors_out[0] = last_anc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint a = 1u; a < m_charts; ++a) {
        float g_last = gram[ulong(last_anc) * ulong(n) + last_anc];
        float s_last = scales[last_anc];
        ulong anc_row = ulong(last_anc) * ulong(n);
        float max_v = -1.0f;
        uint max_i = 0u;
        for (uint i = tid; i < n; i += 256u) {
            float gi = gram[ulong(i) * ulong(n) + i];
            float d2 = max(gi + g_last - 2.0f * gram[anc_row + i], 0.0f);
            float dm = enn_metric(arg.metric, d2, scales[i], s_last);
            float cur = min(min_dist[i], dm);
            min_dist[i] = cur;
            if (cur > max_v || (cur == max_v && i < max_i)) {
                max_v = cur;
                max_i = i;
            }
        }
        red_val[tid] = max_v;
        red_idx[tid] = max_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                float va = red_val[tid];
                uint ia = red_idx[tid];
                float vb = red_val[tid + off];
                uint ib = red_idx[tid + off];
                if (vb > va || (vb == va && ib < ia)) {
                    red_val[tid] = vb;
                    red_idx[tid] = ib;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        last_anc = red_idx[0];
        if (tid == 0u) anchors_out[a] = last_anc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3. Per-chart ENN weights with exact finite-K neighborhood cutoff.
kernel void enn_chart_weights(
    device const float* gram [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const uint* anchors [[buffer(2)]],
    device float* raw_w [[buffer(3)]],
    device float* chart_w [[buffer(4)]],
    constant ChartArg& arg [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint chart [[threadgroup_position_in_grid]]
) {
    uint n = arg.rows;
    if (chart >= arg.charts) return;
    uint anc = anchors[chart];
    float g_anc = gram[ulong(anc) * ulong(n) + anc];
    float s_anc = scales[anc];
    ulong anc_row = ulong(anc) * ulong(n);
    ulong out_base = ulong(chart) * ulong(n);

    threadgroup float red_lo[256];
    threadgroup float red_hi[256];
    threadgroup uint red_cnt[256];

    float lmin = INFINITY;
    float lmax = 0.0f;
    for (uint s = tid; s < n; s += 256u) {
        float gs = gram[ulong(s) * ulong(n) + s];
        float d2 = max(g_anc + gs - 2.0f * gram[anc_row + s], 0.0f);
        float dm = enn_metric(arg.metric, d2, s_anc, scales[s]);
        chart_w[out_base + s] = dm;
        raw_w[out_base + s] = 1.0f / max(arg.s0_sq + arg.c_e * dm, 1.0e-12f);
        lmin = min(lmin, dm);
        lmax = max(lmax, dm);
    }
    red_lo[tid] = lmin;
    red_hi[tid] = lmax;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            red_lo[tid] = min(red_lo[tid], red_lo[tid + off]);
            red_hi[tid] = max(red_hi[tid], red_hi[tid + off]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float thresh = red_hi[0];
    uint k_cut = arg.cutoff;
    if (k_cut > 0u && k_cut < n) {
        float lo = red_lo[0];
        float hi = red_hi[0];
        for (uint it = 0u; it < 24u; ++it) {
            float mid = 0.5f * (lo + hi);
            uint cnt = 0u;
            for (uint s = tid; s < n; s += 256u) {
                cnt += uint(chart_w[out_base + s] <= mid);
            }
            red_cnt[tid] = cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint off = 128u; off > 0u; off >>= 1u) {
                if (tid < off) red_cnt[tid] += red_cnt[tid + off];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (red_cnt[0] >= k_cut) {
                hi = mid;
            } else {
                lo = mid;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        thresh = hi;
    }

    float w_sum_loc = 0.0f;
    for (uint s = tid; s < n; s += 256u) {
        float dm_s = chart_w[out_base + s];
        float w = (k_cut == 0u || k_cut >= n || dm_s <= thresh)
            ? raw_w[out_base + s]
            : 0.0f;
        w_sum_loc += w;
    }
    red_lo[tid] = w_sum_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) red_lo[tid] += red_lo[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mult = float(n) / max(red_lo[0], 1.0e-30f);
    for (uint s = tid; s < n; s += 256u) {
        float dm_s = chart_w[out_base + s];
        float w = (k_cut == 0u || k_cut >= n || dm_s <= thresh)
            ? (raw_w[out_base + s] * mult)
            : 0.0f;
        chart_w[out_base + s] = w;
    }
}

// 4a. Per-token epistemic variance epi[t] = (sum_a raw_w[a, t])^{-1} and batch mean_epi.
kernel void enn_epi_stats(
    device const float* raw_w [[buffer(0)]],
    device float* epi_out [[buffer(1)]],
    device float* mean_epi_out [[buffer(2)]],
    constant ChartArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint n = arg.rows;
    uint m_charts = arg.charts;
    float sum_epi = 0.0f;
    for (uint t = tid; t < n; t += 256u) {
        float ws = 0.0f;
        for (uint a = 0u; a < m_charts; ++a) {
            ws += raw_w[ulong(a) * ulong(n) + t];
        }
        float ev = 1.0f / max(ws, 1.0e-30f);
        epi_out[t] = ev;
        sum_epi += ev;
    }
    threadgroup float red[256];
    red[tid] = sum_epi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        mean_epi_out[0] = max(red[0] / float(max(n, 1u)), 1.0e-12f);
    }
}

// 4b. Epistemic-damped chart-weighted residual slices.
kernel void enn_blend_delta(
    device const float* raw_w [[buffer(0)]],
    device const float* epi [[buffer(1)]],
    device const float* mean_epi [[buffer(2)]],
    device const float* delta [[buffer(3)]],
    device float* delta_chart [[buffer(4)]],
    constant ChartArg& arg [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    uint n = arg.rows;
    if (row >= n) return;
    uint m_charts = arg.charts;
    float ev = epi[row];
    float me = mean_epi[0];
    float damp = 1.0f / (1.0f + arg.gamma * (ev / me));
    float base_sc = damp * ev;

    ulong d_base = ulong(row) * 512u;
    float d0 = delta[d_base + tid];
    float d1 = delta[d_base + tid + 256u];
    ulong chart_stride = ulong(n) * 512u;
    for (uint a = 0u; a < m_charts; ++a) {
        float pi = raw_w[ulong(a) * ulong(n) + row] * base_sc;
        ulong dst = ulong(a) * chart_stride + d_base;
        delta_chart[dst + tid] = pi * d0;
        delta_chart[dst + tid + 256u] = pi * d1;
    }
}

// 5. Weighted centering + FP16 scaling for ALL M charts in one 2D dispatch.
kernel void enn_chart_center(
    device const half* x_ro [[buffer(0)]],
    device const float* chart_w [[buffer(1)]],
    device half* x_sqrt [[buffer(2)]],
    device half* u_chart [[buffer(3)]],
    constant ChartArg& arg [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    uint col = gid.x;
    uint chart = gid.y;
    uint n = arg.rows;
    if (col >= 512u || chart >= arg.charts) return;

    ulong w_base = ulong(chart) * ulong(n);
    float acc = 0.0f;
    for (uint s = tid; s < n; s += 128u) {
        acc = fma(chart_w[w_base + s], float(x_ro[ulong(s) * 512u + col]), acc);
    }
    threadgroup float red[128];
    red[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) red[tid] += red[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float x_bar = red[0] / float(max(n, 1u));
    ulong out_chart = ulong(chart) * ulong(n) * 512u;
    for (uint s = tid; s < n; s += 128u) {
        float w = chart_w[w_base + s];
        ulong pos = out_chart + ulong(s) * 512u + col;
        if (w > 0.0f) {
            float dx = float(x_ro[ulong(s) * 512u + col]) - x_bar;
            x_sqrt[pos] = half(sqrt(w) * dx);
            u_chart[pos] = half(w * dx);
        } else {
            x_sqrt[pos] = half(0.0f);
            u_chart[pos] = half(0.0f);
        }
    }
}

// 6a. Hardware simdgroup_float8x8 32x32 tiled C[m, n] (+)= A_f32[m, k] @ B_f32[k, n].
kernel void enn_gemm_acc_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup float as_t[32 * 16];
    threadgroup float bs_t[16 * 32];
    threadgroup float cs_t[32 * 32];
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 32u;
    uint sg_r = (sg >> 1) * 16u;
    uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kb = 0u; kb < arg.k_dim; kb += 16u) {
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 4;
            uint k = e & 15u;
            uint gr = row0 + r;
            uint gk = kb + k;
            as_t[e] = (gr < arg.m_dim && gk < arg.k_dim) ? a[ulong(gr) * arg.k_dim + gk] : 0.0f;
        }
        for (uint e = tid; e < 512u; e += 128u) {
            uint k = e >> 5;
            uint col = e & 31u;
            uint gk = kb + k;
            uint gc = col0 + col;
            bs_t[e] = (gk < arg.k_dim && gc < arg.n_dim) ? b[ulong(gk) * arg.n_dim + gc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, as_t + (sg_r + 0u) * 16u + kk, 16u);
            simdgroup_load(a1, as_t + (sg_r + 8u) * 16u + kk, 16u);
            simdgroup_load(b0, bs_t + kk * 32u + (sg_c + 0u), 32u);
            simdgroup_load(b1, bs_t + kk * 32u + (sg_c + 8u), 32u);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc00, cs_t + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);
    simdgroup_store(acc01, cs_t + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);
    simdgroup_store(acc10, cs_t + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);
    simdgroup_store(acc11, cs_t + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 1024u; e += 128u) {
        uint r = e >> 5;
        uint col = e & 31u;
        uint gr = row0 + r;
        uint gc = col0 + col;
        if (gr < arg.m_dim && gc < arg.n_dim) {
            ulong idx = ulong(gr) * arg.n_dim + gc;
            float val = cs_t[e] * arg.scale;
            c[idx] = (arg.accum != 0u) ? (c[idx] + val) : val;
        }
    }
}

// 6b. Copy a contiguous FP32 matrix slice (e.g. chart_y -> inv_chart[a]).
kernel void enn_copy_mat(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < count) {
        dst[tid] = src[tid];
    }
}

// 6c. Mean chart precision inv_avg[d, d] = (1/M) sum_a inv_chart[a, d, d].
kernel void enn_inv_avg(
    device const float* inv_chart [[buffer(0)]],
    device float* inv_out [[buffer(1)]],
    constant ChartArg& arg [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint elems = 512u * 512u;
    if (tid >= elems) return;
    float sum = 0.0f;
    for (uint a = 0u; a < arg.charts; ++a) {
        sum += inv_chart[ulong(a) * elems + tid];
    }
    inv_out[tid] = sum / float(max(arg.charts, 1u));
}
