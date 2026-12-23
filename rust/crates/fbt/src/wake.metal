#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct WakeArg {
    uint t_rows;
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint ro_start;
    uint vocab;
    uint accum;
    float scale;
};

// Hardware simdgroup_float8x8 32x32x16 coalesced tiled C[m, n] = A_f32[m, k] @ B_f32[k, n]
kernel void gemm_nn_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant WakeArg& arg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup float as_t[32 * 20];
    threadgroup float bs_t[16 * 36];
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
            as_t[r * 20u + k] = (gr < arg.m_dim && gk < arg.k_dim)
                ? a[ulong(gr) * ulong(arg.k_dim) + gk] : 0.0f;
        }
        for (uint e = tid; e < 512u; e += 128u) {
            uint k = e >> 5;
            uint col = e & 31u;
            uint gk = kb + k;
            uint gc = col0 + col;
            bs_t[k * 36u + col] = (gk < arg.k_dim && gc < arg.n_dim)
                ? b[ulong(gk) * ulong(arg.n_dim) + gc] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, as_t + (sg_r + 0u) * 20u + kk, 20u);
            simdgroup_load(a1, as_t + (sg_r + 8u) * 20u + kk, 20u);
            simdgroup_load(b0, bs_t + kk * 36u + (sg_c + 0u), 36u);
            simdgroup_load(b1, bs_t + kk * 36u + (sg_c + 8u), 36u);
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
            c[ulong(gr) * ulong(arg.n_dim) + gc] = cs_t[e];
        }
    }
}

// Compute T = 2*I - A*Y (in-place on ay_buf) for Newton-Schulz matrix inverse
kernel void ns_two_minus_f32(
    device float* ay [[buffer(0)]],
    constant uint& d [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = d * d;
    if (tid >= total) return;
    uint r = tid / d;
    uint c = tid - r * d;
    ay[tid] = ((r == c) ? 2.0f : 0.0f) - ay[tid];
}

// Pass 1: Parallel Frobenius squared norm + trace of d x d matrix A
kernel void frob_trace_part(
    device const float* a [[buffer(0)]],
    device float2* part_ft [[buffer(1)]],
    constant WakeArg& arg [[buffer(2)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]]
) {
    threadgroup float s_tr[256];
    threadgroup float s_fq[256];
    uint d = arg.m_dim;
    uint total = d * d;
    float tr = 0.0f;
    float fq = 0.0f;
    uint stride = ntg * 256u;
    for (uint idx = gid * 256u + ltid; idx < total; idx += stride) {
        float v = a[idx];
        fq += v * v;
        uint r = idx / d;
        uint c = idx - r * d;
        if (r == c) tr += max(v, 0.0f);
    }
    s_tr[ltid] = tr;
    s_fq[ltid] = fq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (ltid < off) {
            s_tr[ltid] += s_tr[ltid + off];
            s_fq[ltid] += s_fq[ltid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ltid == 0u) part_ft[gid] = float2(s_tr[0], s_fq[0]);
}

// Pass 2: Exact Frobenius-norm Newton-Schulz initialization (3.4x-20x tighter than 1/tr)
kernel void init_ridge_ns(
    device float* a [[buffer(0)]],
    device float* y [[buffer(1)]],
    device const float2* part_ft [[buffer(2)]],
    constant WakeArg& arg [[buffer(3)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint tid [[thread_position_in_grid]]
) {
    threadgroup float tg_tr[256];
    threadgroup float tg_fq[256];
    float2 pv = (ltid < arg.k_dim) ? part_ft[ltid] : float2(0.0f, 0.0f);
    tg_tr[ltid] = pv.x;
    tg_fq[ltid] = pv.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (ltid < off) {
            tg_tr[ltid] += tg_tr[ltid + off];
            tg_fq[ltid] += tg_fq[ltid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint d = arg.m_dim;
    uint total = d * d;
    if (tid >= total) return;
    float tr = tg_tr[0];
    float fq = tg_fq[0];
    float mean_d = max(tr / float(d), 1.0e-6f);
    float tau = arg.scale * mean_d;
    float norm_f = sqrt(max(fq + 2.0f * tau * tr + float(d) * tau * tau, 1.0e-12f));
    float inv_f = 1.0f / norm_f;
    uint r = tid / d;
    uint c = tid - r * d;
    if (r == c) {
        a[tid] += tau;
        y[tid] = inv_f;
    } else {
        y[tid] = 0.0f;
    }
}

// EM Posterior Router Target (ForwardCredit.lean em_ascent):
// Centers top-3 routed expert residual agreements r_k = <y_routed[p_k], delta[t]>
// into [T, 64] sparse target g_k * (r_k - r_bar) for Woodbury router update.
kernel void em_router_tgt(
    device const half* r_out [[buffer(0)]],
    device const uint* r_rows [[buffer(1)]],
    device const uint* r_exp [[buffer(2)]],
    device const half* r_rwt [[buffer(3)]],
    device const float* delta [[buffer(4)]],
    device float* rt_tgt [[buffer(5)]],
    constant WakeArg& arg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    if (t >= arg.t_rows) return;
    threadgroup float part[3][4];
    threadgroup uint exps[3];
    threadgroup float wts[3];
    threadgroup uint rows[3];
    if (tid < 3u) {
        uint a = t * 3u + tid;
        exps[tid] = r_exp[a];
        wts[tid] = float(r_rwt[a]);
        rows[tid] = r_rows[a];
    }
    if (tid < 64u) {
        rt_tgt[t * 64u + tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float d_loc[4];
    for (uint i = 0u; i < 4u; ++i) {
        d_loc[i] = delta[t * 512u + tid + i * 128u];
    }
    for (uint k = 0u; k < 3u; ++k) {
        float acc = 0.0f;
        uint p_base = rows[k] * 512u;
        for (uint i = 0u; i < 4u; ++i) {
            acc = fma(float(r_out[p_base + tid + i * 128u]), d_loc[i], acc);
        }
        float s = simd_sum(acc);
        if (lane == 0u) part[k][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float r[3];
        float r_bar = 0.0f;
        for (uint k = 0u; k < 3u; ++k) {
            r[k] = part[k][0] + part[k][1] + part[k][2] + part[k][3];
            r_bar += wts[k] * r[k];
        }
        for (uint k = 0u; k < 3u; ++k) {
            rt_tgt[t * 64u + exps[k]] = wts[k] * (r[k] - r_bar);
        }
    }
}

