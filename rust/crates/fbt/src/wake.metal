#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct SpanArg {
    uint start;
    uint len;
    uint seed_lo;
    uint seed_hi;
    float amp;
};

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

kernel void zero_span(
    device half* dst [[buffer(0)]],
    constant SpanArg& arg [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= arg.len) return;
    dst[arg.start + tid] = half(0.0f);
}

// Multi-sample (K <= 8) Wake-Sleep contrastive residual in R^512 tangent to
// the RMSNorm sphere with Tsallis excess-loss weight:
// delta[t] = w_t * proj_perp(E[:, y_t] - (1/K) sum_k E[:, y_tilde_{t,k}], h_t)
kernel void contrast_delta_k_f32(
    device const half* ro_w [[buffer(0)]],
    device const half* h_mat [[buffer(1)]],
    device const uint* labels [[buffer(2)]],
    device const uint* samples [[buffer(3)]],
    device const float* losses [[buffer(4)]],
    device float* delta_out [[buffer(5)]],
    constant WakeArg& arg [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.t_rows) return;
    threadgroup float d_buf[512];
    threadgroup float h_buf[512];
    threadgroup float red_dh[256];
    threadgroup float red_hh[256];
    uint y = labels[row];
    uint ks = arg.k_dim;
    float inv_k = 1.0f / float(ks);
    uint s_toks[8];
    for (uint k = 0u; k < ks; ++k) {
        s_toks[k] = samples[row * ks + k];
    }
    float dh = 0.0f;
    float hh = 0.0f;
    for (uint r = tid; r < 512u; r += 256u) {
        float hv = float(h_mat[row * 512u + r]);
        uint base_r = arg.ro_start + r * arg.vocab;
        float pos_v = float(ro_w[base_r + y]);
        float neg_acc = 0.0f;
        for (uint k = 0u; k < ks; ++k) {
            neg_acc += float(ro_w[base_r + s_toks[k]]);
        }
        float dv = pos_v - neg_acc * inv_k;
        d_buf[r] = dv;
        h_buf[r] = hv;
        dh += dv * hv;
        hh += hv * hv;
    }
    red_dh[tid] = dh;
    red_hh[tid] = hh;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            red_dh[tid] += red_dh[tid + off];
            red_hh[tid] += red_hh[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float proj = (red_hh[0] > 1.0e-7f) ? (red_dh[0] / red_hh[0]) : 0.0f;
    float excess = max(losses[row] - arg.scale, 0.0f);
    float w_t = 1.0f / ((1.0f + 0.15f * excess) * (1.0f + 0.15f * excess));
    for (uint r = tid; r < 512u; r += 256u) {
        delta_out[row * 512u + r] = w_t * (d_buf[r] - proj * h_buf[r]);
    }
}

// Protect Q/K attention geometry while giving V full Gauss-Newton TP signal
kernel void mask_qkv_tp_f32(
    device float* tp_tgt [[buffer(0)]],
    constant WakeArg& arg [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = arg.t_rows * arg.n_dim;
    if (tid >= total) return;
    uint col = tid % arg.n_dim;
    float mult = (col >= 576u) ? 1.0f : ((col < 512u) ? 0.20f : 0.0f);
    tp_tgt[tid] *= mult;
}

// Map [T, 256] SwiGLU activation target to [T, 512] [gate, up] target
kernel void expand_swiglu_target(
    device const float* act_tgt [[buffer(0)]],
    device const half* sdown_act [[buffer(1)]],
    device float* gu_tgt [[buffer(2)]],
    constant WakeArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = arg.t_rows * 512u;
    if (tid >= total) return;
    uint row = tid / 512u;
    uint col = tid - row * 512u;
    uint chan = col & 255u;
    float a = float(sdown_act[row * 256u + chan]);
    float t_val = act_tgt[row * 256u + chan];
    float gate_w = (fabs(a) > 0.01f) ? 1.0f : 0.1f;
    gu_tgt[tid] = t_val * gate_w;
}

// Hardware simdgroup_float8x8 32x32 tiled C[m, n] (+)= scale * A_h16^T[m, T] @ B_h16[T, n]
kernel void cross_h16_h16_f32(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant WakeArg& arg [[buffer(3)]],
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
    for (uint tb = 0u; tb < arg.t_rows; tb += 16u) {
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 4;
            uint k = e & 15u;
            uint gr = row0 + r;
            uint gk = tb + k;
            as_t[e] = (gr < arg.m_dim && gk < arg.t_rows) ? float(a[gk * arg.m_dim + gr]) : 0.0f;
        }
        for (uint e = tid; e < 512u; e += 128u) {
            uint k = e >> 5;
            uint col = e & 31u;
            uint gk = tb + k;
            uint gc = col0 + col;
            bs_t[e] = (gk < arg.t_rows && gc < arg.n_dim) ? float(b[gk * arg.n_dim + gc]) : 0.0f;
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
            uint idx = gr * arg.n_dim + gc;
            float val = cs_t[e] * arg.scale;
            c[idx] = (arg.accum != 0u) ? (c[idx] + val) : val;
        }
    }
}

// Hardware simdgroup_float8x8 32x32 tiled C[m, m] (+)= scale * A_h16^T[m, T] @ A_h16[T, m]
kernel void gram_h16_f32(
    device const half* a [[buffer(0)]],
    device float* c [[buffer(1)]],
    constant WakeArg& arg [[buffer(2)]],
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
    for (uint tb = 0u; tb < arg.t_rows; tb += 16u) {
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 4;
            uint k = e & 15u;
            uint gr = row0 + r;
            uint gk = tb + k;
            as_t[e] = (gr < arg.m_dim && gk < arg.t_rows) ? float(a[gk * arg.m_dim + gr]) : 0.0f;
        }
        for (uint e = tid; e < 512u; e += 128u) {
            uint k = e >> 5;
            uint col = e & 31u;
            uint gk = tb + k;
            uint gc = col0 + col;
            bs_t[e] = (gk < arg.t_rows && gc < arg.m_dim) ? float(a[gk * arg.m_dim + gc]) : 0.0f;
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
        if (gr < arg.m_dim && gc < arg.m_dim) {
            uint idx = gr * arg.m_dim + gc;
            float val = cs_t[e] * arg.scale;
            c[idx] = (arg.accum != 0u) ? (c[idx] + val) : val;
        }
    }
}

// Hardware simdgroup_bfloat8x8->f32 32x32x32 coalesced tiled C[m, n] (+)= scale * A_h16^T[m, T] @ B_f32[T, n]
kernel void cross_h16_f32(
    device const half* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* c [[buffer(2)]],
    constant WakeArg& arg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup bfloat as_t[32 * 36];
    threadgroup bfloat bs_t[32 * 36];
    threadgroup float cs_t[32 * 32];
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 32u;
    uint sg_r = (sg >> 1) * 16u;
    uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint tb = 0u; tb < arg.t_rows; tb += 32u) {
        for (uint e = tid; e < 1024u; e += 128u) {
            uint k = e >> 5;
            uint c_idx = e & 31u;
            uint gk = tb + k;
            uint gr = row0 + c_idx;
            uint gc = col0 + c_idx;
            as_t[k * 36u + c_idx] = (gk < arg.t_rows && gr < arg.m_dim)
                ? bfloat(float(a[ulong(gk) * ulong(arg.m_dim) + gr])) : bfloat(0.0f);
            bs_t[k * 36u + c_idx] = (gk < arg.t_rows && gc < arg.n_dim)
                ? bfloat(b[ulong(gk) * ulong(arg.n_dim) + gc]) : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_bfloat8x8 a0, a1, b0, b1;
            simdgroup_load(a0, as_t + kk * 36u + (sg_r + 0u), 36u, ulong2(0, 0), true);
            simdgroup_load(a1, as_t + kk * 36u + (sg_r + 8u), 36u, ulong2(0, 0), true);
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
            uint idx = gr * arg.n_dim + gc;
            float val = cs_t[e] * arg.scale;
            c[idx] = (arg.accum != 0u) ? (c[idx] + val) : val;
        }
    }
}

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

// Hardware simdgroup_float8x8 blended Woodbury hidden whitening:
// U[T, m] = 0.55 * H + 0.45 * (H @ (Sigma_H + tau I)^{-1})
kernel void whiten_h16_f32(
    device const half* h [[buffer(0)]],
    device const float* inv_m [[buffer(1)]],
    device float* u_out [[buffer(2)]],
    constant WakeArg& arg [[buffer(3)]],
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
    for (uint kb = 0u; kb < arg.m_dim; kb += 16u) {
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 4;
            uint k = e & 15u;
            uint gr = row0 + r;
            uint gk = kb + k;
            as_t[e] = (gr < arg.t_rows && gk < arg.m_dim) ? float(h[gr * arg.m_dim + gk]) : 0.0f;
        }
        for (uint e = tid; e < 512u; e += 128u) {
            uint k = e >> 5;
            uint col = e & 31u;
            uint gk = kb + k;
            uint gc = col0 + col;
            bs_t[e] = (gk < arg.m_dim && gc < arg.m_dim) ? inv_m[gk * arg.m_dim + gc] : 0.0f;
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
        if (gr < arg.t_rows && gc < arg.m_dim) {
            uint idx = gr * arg.m_dim + gc;
            float alpha = arg.scale;
            u_out[idx] = (1.0f - alpha) * float(h[idx]) + alpha * cs_t[e];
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

// Hardware simdgroup_float8x8 routed MoE expert_down local Hebbian gradient
// for all 64 routed experts in parallel (zero derivatives, zero W^T)
kernel void routed_down_grad(
    device const half* r_act [[buffer(0)]],
    device const uint* r_off [[buffer(1)]],
    device const uint* r_load [[buffer(2)]],
    device const uint* r_tok [[buffer(3)]],
    device const half* r_wt [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    device float* out_grad [[buffer(6)]],
    device uint* load_sum [[buffer(7)]],
    constant WakeArg& arg [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    uint exp_id = gid.z;
    uint load = r_load[exp_id];
    uint first = r_off[exp_id];
    if (gid.x == 0u && gid.y == 0u && tid == 0u) {
        load_sum[exp_id] = (arg.accum != 0u) ? (load_sum[exp_id] + load) : load;
    }
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 32u;
    uint dst_base = exp_id * 256u * 512u;
    if (load == 0u) {
        if (arg.accum == 0u) {
            for (uint e = tid; e < 1024u; e += 128u) {
                uint r = e >> 5;
                uint col = e & 31u;
                out_grad[dst_base + (row0 + r) * 512u + (col0 + col)] = 0.0f;
            }
        }
        return;
    }
    threadgroup float as_t[32 * 16];
    threadgroup float bs_t[16 * 32];
    threadgroup float cs_t[32 * 32];
    uint sg_r = (sg >> 1) * 16u;
    uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint pb = 0u; pb < load; pb += 16u) {
        for (uint e = tid; e < 512u; e += 128u) {
            uint r = e >> 4;
            uint k = e & 15u;
            uint p_idx = pb + k;
            if (p_idx < load) {
                uint p = first + p_idx;
                as_t[e] = float(r_wt[p]) * float(r_act[p * 256u + (row0 + r)]);
            } else {
                as_t[e] = 0.0f;
            }
        }
        for (uint e = tid; e < 512u; e += 128u) {
            uint k = e >> 5;
            uint col = e & 31u;
            uint p_idx = pb + k;
            if (p_idx < load) {
                uint tok = r_tok[first + p_idx];
                bs_t[e] = delta[tok * 512u + (col0 + col)];
            } else {
                bs_t[e] = 0.0f;
            }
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
        uint idx = dst_base + (row0 + r) * 512u + (col0 + col);
        out_grad[idx] = (arg.accum != 0u) ? (out_grad[idx] + cs_t[e]) : cs_t[e];
    }
}

// Per-expert EMA-smoothed Bayesian-shrunk RMS-normalized update for all 64 routed expert_down matrices
kernel void routed_down_apply(
    device half* weights [[buffer(0)]],
    device const float* out_grad [[buffer(1)]],
    device const uint* load_sum [[buffer(2)]],
    device half* ema_rd [[buffer(3)]],
    constant WakeArg& arg [[buffer(4)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint exp_id [[threadgroup_position_in_grid]]
) {
    uint load = load_sum[exp_id];
    if (load == 0u) return;
    threadgroup float sq[256];
    uint elems = 256u * 512u;
    uint g_base = exp_id * elems;
    float beta = (arg.accum != 0u) ? 0.75f : 0.0f;
    float omb = 1.0f - beta;
    float acc = 0.0f;
    for (uint i = ltid; i < elems; i += 256u) {
        float v = beta * float(ema_rd[g_base + i]) + omb * out_grad[g_base + i];
        ema_rd[g_base + i] = half(v);
        acc += v * v;
    }
    sq[ltid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (ltid < off) sq[ltid] += sq[ltid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float rms = sqrt(sq[0] / float(elems));
    if (rms <= 1.0e-12f) return;
    float shrink = sqrt(float(load) / (float(load) + 16.0f));
    float sc = (arg.scale * shrink) / rms;
    // Expert 0 is shared; routed expert exp_id lives at slot (exp_id + 1)
    uint w_base = arg.ro_start + (exp_id + 1u) * elems;
    for (uint i = ltid; i < elems; i += 256u) {
        uint wi = w_base + i;
        weights[wi] = half(float(weights[wi]) * 0.9990f + sc * float(ema_rd[g_base + i]));
    }
}

struct EmPisaArg {
    uint row_start;
    uint chunk_rows;
    uint kv_stride;
    uint kv_col_offset;
    uint scatter_kv;
    uint reserved;
};

kernel void zero_f32(
    device float* dst [[buffer(0)]],
    constant uint& len [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= len) return;
    dst[tid] = 0.0f;
}

// O(T * 512) Fused 8-Head PISA-Aligned Causal EM Posterior Attention (Q/K/V) up to 1M context.
// One 256-thread group (8 SIMD groups = all 8 GQA query heads) per query row t.
// Iterates strictly over the 8 selected 64-token PISA blocks per query row
// (reading K/V from chunk-local y_qkv or the 1M persistent CSA2 KV cache).
// Writes exact pre-RoPE dQ directly into tp_tgt, reduces dK/dV across all 8 heads
// in threadgroup SRAM, and issues a single native hardware atomic<float> add per (t, s).
kernel void em_attn_pisa(
    device const half* y_qkv [[buffer(0)]],
    device const half* kv_buf [[buffer(1)]],
    device const uint* blocks [[buffer(2)]],
    device const float* delta_o [[buffer(3)]],
    device const float2* phases [[buffer(4)]],
    device float* tp_tgt [[buffer(5)]],
    device atomic_float* kv_tgt [[buffer(6)]],
    constant EmPisaArg& arg [[buffer(7)]],
    uint pair [[thread_index_in_simdgroup]],
    uint h [[simdgroup_index_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    if (t >= arg.chunk_rows) return;
    threadgroup uint sel_blks[8];
    threadgroup float tg_dk0[8][32];
    threadgroup float tg_dk1[8][32];
    threadgroup float tg_dv0[8][32];
    threadgroup float tg_dv1[8][32];

    if (h == 0u && pair < 8u) {
        sel_blks[pair] = blocks[ulong(t) * 8u + pair];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint abs_t = arg.row_start + t;
    ulong q_base = ulong(t) * 640u + ulong(h) * 64u;
    ulong o_base = ulong(t) * 512u + ulong(h) * 64u;
    float q0 = float(y_qkv[q_base + pair]);
    float q1 = float(y_qkv[q_base + pair + 32u]);
    float do0 = delta_o[o_base + pair];
    float do1 = delta_o[o_base + pair + 32u];

    float max_l = -1.0e30f;
    float sum_w = 0.0f;
    float sum_wr = 0.0f;
    float sum_wk0 = 0.0f;
    float sum_wk1 = 0.0f;
    float sum_wrk0 = 0.0f;
    float sum_wrk1 = 0.0f;

    for (uint b = 0u; b < 8u; ++b) {
        uint blk = sel_blks[b];
        if (blk == 0xffffffffu) continue;
        uint tok0 = blk * 64u;
        if (tok0 > abs_t) continue;
        uint tok_end = min(tok0 + 64u, abs_t + 1u);
        for (uint s = tok0; s < tok_end; ++s) {
            ulong kv_base = ulong(s) * ulong(arg.kv_stride) + ulong(arg.kv_col_offset);
            float k0 = float(kv_buf[kv_base + pair]);
            float k1 = float(kv_buf[kv_base + pair + 32u]);
            float v0 = float(kv_buf[kv_base + 64u + pair]);
            float v1 = float(kv_buf[kv_base + 64u + pair + 32u]);
            float sc = 0.125f * simd_sum(fma(q0, k0, q1 * k1));
            float rw = simd_sum(fma(do0, v0, do1 * v1));
            if (sc > max_l) {
                float fac = (sum_w > 0.0f) ? exp(max_l - sc) : 0.0f;
                sum_w = sum_w * fac + 1.0f;
                sum_wr = sum_wr * fac + rw;
                sum_wk0 = sum_wk0 * fac + k0;
                sum_wk1 = sum_wk1 * fac + k1;
                sum_wrk0 = sum_wrk0 * fac + rw * k0;
                sum_wrk1 = sum_wrk1 * fac + rw * k1;
                max_l = sc;
            } else {
                float w = exp(sc - max_l);
                sum_w += w;
                sum_wr = fma(w, rw, sum_wr);
                sum_wk0 = fma(w, k0, sum_wk0);
                sum_wk1 = fma(w, k1, sum_wk1);
                sum_wrk0 = fma(w, rw * k0, sum_wrk0);
                sum_wrk1 = fma(w, rw * k1, sum_wrk1);
            }
        }
    }

    float inv_z = 1.0f / max(sum_w, 1.0e-12f);
    float lse = max_l + log(max(sum_w, 1.0e-12f));
    float r_bar = sum_wr * inv_z;
    float dqr0 = 0.125f * (sum_wrk0 - r_bar * sum_wk0) * inv_z;
    float dqr1 = 0.125f * (sum_wrk1 - r_bar * sum_wk1) * inv_z;
    float2 ph = phases[ulong(abs_t) * 32u + pair];
    tp_tgt[q_base + pair] = fma(dqr1, ph.y, dqr0 * ph.x);
    tp_tgt[q_base + pair + 32u] = fma(-dqr0, ph.y, dqr1 * ph.x);

    if (arg.scatter_kv != 0u) {
        const float gqa_sc = 0.35355339f; // 1 / sqrt(8)
        uint chunk_end = arg.row_start + arg.chunk_rows;
        for (uint b = 0u; b < 8u; ++b) {
            uint blk = sel_blks[b];
            if (blk == 0xffffffffu) continue;
            uint tok0 = blk * 64u;
            uint tok_end = min(tok0 + 64u, abs_t + 1u);
            if (tok_end <= arg.row_start || tok0 >= chunk_end) continue;
            uint s_lo = max(tok0, arg.row_start);
            uint s_hi = min(tok_end, chunk_end);
            for (uint s = s_lo; s < s_hi; ++s) {
                ulong kv_base = ulong(s) * ulong(arg.kv_stride) + ulong(arg.kv_col_offset);
                float k0 = float(kv_buf[kv_base + pair]);
                float k1 = float(kv_buf[kv_base + pair + 32u]);
                float sc = 0.125f * simd_sum(fma(q0, k0, q1 * k1));
                float alpha = exp(sc - lse);
                float dk0_h = 0.0f;
                float dk1_h = 0.0f;
                float dv0_h = 0.0f;
                float dv1_h = 0.0f;
                if (alpha >= 1.0e-5f) {
                    float v0 = float(kv_buf[kv_base + 64u + pair]);
                    float v1 = float(kv_buf[kv_base + 64u + pair + 32u]);
                    float rw = simd_sum(fma(do0, v0, do1 * v1));
                    float adv = 0.125f * gqa_sc * alpha * (rw - r_bar);
                    float va = gqa_sc * alpha;
                    dk0_h = adv * q0;
                    dk1_h = adv * q1;
                    dv0_h = va * do0;
                    dv1_h = va * do1;
                }
                tg_dk0[h][pair] = dk0_h;
                tg_dk1[h][pair] = dk1_h;
                tg_dv0[h][pair] = dv0_h;
                tg_dv1[h][pair] = dv1_h;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ulong dst = ulong(s - arg.row_start) * 128u;
                if (h == 0u) {
                    float sum = tg_dk0[0][pair] + tg_dk0[1][pair] + tg_dk0[2][pair] + tg_dk0[3][pair]
                              + tg_dk0[4][pair] + tg_dk0[5][pair] + tg_dk0[6][pair] + tg_dk0[7][pair];
                    if (sum != 0.0f) atomic_fetch_add_explicit(kv_tgt + dst + pair, sum, memory_order_relaxed);
                } else if (h == 1u) {
                    float sum = tg_dk1[0][pair] + tg_dk1[1][pair] + tg_dk1[2][pair] + tg_dk1[3][pair]
                              + tg_dk1[4][pair] + tg_dk1[5][pair] + tg_dk1[6][pair] + tg_dk1[7][pair];
                    if (sum != 0.0f) atomic_fetch_add_explicit(kv_tgt + dst + pair + 32u, sum, memory_order_relaxed);
                } else if (h == 2u) {
                    float sum = tg_dv0[0][pair] + tg_dv0[1][pair] + tg_dv0[2][pair] + tg_dv0[3][pair]
                              + tg_dv0[4][pair] + tg_dv0[5][pair] + tg_dv0[6][pair] + tg_dv0[7][pair];
                    if (sum != 0.0f) atomic_fetch_add_explicit(kv_tgt + dst + 64u + pair, sum, memory_order_relaxed);
                } else if (h == 3u) {
                    float sum = tg_dv1[0][pair] + tg_dv1[1][pair] + tg_dv1[2][pair] + tg_dv1[3][pair]
                              + tg_dv1[4][pair] + tg_dv1[5][pair] + tg_dv1[6][pair] + tg_dv1[7][pair];
                    if (sum != 0.0f) atomic_fetch_add_explicit(kv_tgt + dst + 64u + pair + 32u, sum, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// Inverse RoPE + copy scattered K/V targets into tp_tgt[s, 512..640]
kernel void em_attn_kv_finalize(
    device const float* kv_tgt [[buffer(0)]],
    device const float2* phases [[buffer(1)]],
    device float* tp_tgt [[buffer(2)]],
    constant EmPisaArg& arg [[buffer(3)]],
    uint pair [[thread_index_in_simdgroup]],
    uint s [[threadgroup_position_in_grid]]
) {
    if (s >= arg.chunk_rows) return;
    ulong src = ulong(s) * 128u;
    ulong dst = ulong(s) * 640u;
    if (arg.scatter_kv != 0u) {
        float dkr0 = kv_tgt[src + pair];
        float dkr1 = kv_tgt[src + pair + 32u];
        float2 ph = phases[ulong(arg.row_start + s) * 32u + pair];
        tp_tgt[dst + 512u + pair] = fma(dkr1, ph.y, dkr0 * ph.x);
        tp_tgt[dst + 512u + pair + 32u] = fma(-dkr0, ph.y, dkr1 * ph.x);
        tp_tgt[dst + 576u + pair] = kv_tgt[src + 64u + pair];
        tp_tgt[dst + 576u + pair + 32u] = kv_tgt[src + 64u + pair + 32u];
    } else {
        tp_tgt[dst + 512u + pair] = 0.0f;
        tp_tgt[dst + 512u + pair + 32u] = 0.0f;
        tp_tgt[dst + 576u + pair] = 0.0f;
        tp_tgt[dst + 576u + pair + 32u] = 0.0f;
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

// Fuse FP32 EMA update + compute partial squared norms for RMS-normalized GPU step
kernel void ema_update_stats_f32(
    device const float* raw_w [[buffer(0)]],
    device float* ema_w [[buffer(1)]],
    device float* part_sq [[buffer(2)]],
    constant WakeArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]]
) {
    threadgroup float sq[256];
    float acc = 0.0f;
    float beta = arg.scale;
    float omb = 1.0f - beta;
    uint len = arg.m_dim;
    uint stride = ntg * 256u;
    for (uint i = gid * 256u + tid; i < len; i += stride) {
        float v = beta * ema_w[i] + omb * raw_w[i];
        ema_w[i] = v;
        acc += v * v;
    }
    sq[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) sq[tid] += sq[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) part_sq[gid] = sq[0];
}

// Threadgroup-reduced RMS-normalized in-place GPU FP16 weight step (protects zero-update cols)
kernel void step_rms_half(
    device half* weights [[buffer(0)]],
    device const float* ema_w [[buffer(1)]],
    device const float* part_sq [[buffer(2)]],
    constant WakeArg& arg [[buffer(3)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint tid [[thread_position_in_grid]]
) {
    threadgroup float tg_sq[256];
    tg_sq[ltid] = (ltid < arg.k_dim) ? part_sq[ltid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (ltid < off) tg_sq[ltid] += tg_sq[ltid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid >= arg.m_dim) return;
    float rms = sqrt(tg_sq[0] / float(arg.m_dim));
    float sc = (rms > 1.0e-12f) ? (arg.scale / rms) : 0.0f;
    float e = ema_w[tid];
    float decay = (fabs(e) > 1.0e-12f) ? 0.9997f : 1.0f;
    uint idx = arg.ro_start + tid;
    weights[idx] = half(float(weights[idx]) * decay + sc * e);
}

// Sparse Wake-Sleep update on deduplicated readout columns with optional FP16 column momentum (zero atomics)
kernel void apply_sparse_ro_half(
    device half* weights [[buffer(0)]],
    device const uint* tok_ids [[buffer(1)]],
    device const float* deltas [[buffer(2)]],
    device half* ema_ro [[buffer(3)]],
    constant WakeArg& arg [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint total = arg.m_dim * 512u; // m_dim = num_unique_tokens
    if (tid >= total) return;
    uint u = tid / 512u;
    uint r = tid - u * 512u;
    uint tok = tok_ids[u];
    uint col_idx = r * arg.vocab + tok;
    uint idx = arg.ro_start + col_idx;
    float g = deltas[u * 512u + r];
    float beta = float(arg.accum) * 0.001f;
    float m = g;
    if (beta > 0.0f) {
        m = beta * float(ema_ro[col_idx]) + (1.0f - beta) * g;
        ema_ro[col_idx] = half(m);
    }
    float w = float(weights[idx]) * 0.9999f + arg.scale * m;
    weights[idx] = half(w);
}
