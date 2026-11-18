// Shared ABI (BeliefArg + static_asserts) and headers injected by belief::belief_source().

#ifndef RO_P_H16
#define RO_P_H16 0
#endif

// Exact derivative-free Polya-Gamma posterior mean precision
// omega_bar(psi) = (sigma(psi) - 0.5) / psi (Polson, Scott, & Windle 2013).
static inline float pg_prec(float psi) {
    float ap = fabs(psi);
    if (ap < 1.0e-4f) {
        return 0.25f - (psi * psi) * (1.0f / 48.0f);
    }
    float s = (psi >= 0.0f) ? (1.0f / (1.0f + exp(-psi))) : (exp(psi) / (1.0f + exp(psi)));
    return (s - 0.5f) / psi;
}

// Coalesced multinomial Fisher readout precision:
// prec_ro[offset + c] (+)= scale * sum_{r=0..m_dim} p * (1 - p), zero atomics.
kernel void boep_pg_prec_tile(
#if RO_P_H16 != 0
    device const half* p_bf16 [[buffer(0)]],
#else
    device const bfloat* p_bf16 [[buffer(0)]],
#endif
    device float* prec_ro [[buffer(1)]],
    constant BeliefArg& arg [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[256];
    uint tx = tid & 63u;
    uint ty = tid >> 6u;
    uint col = gid * 64u + tx;
    float acc = 0.0f;
    if (col < arg.n_dim) {
        ulong stride = ulong(arg.n_dim);
#if RO_P_H16 != 0
        constexpr float p_inv = 1.0f / 16384.0f;
#else
        constexpr float p_inv = 1.0f;
#endif
        for (uint r = ty; r < arg.m_dim; r += 4u) {
            float p = fabs(float(p_bf16[ulong(r) * stride + ulong(col)])) * p_inv;
            acc = fma(p, 1.0f - p, acc);
        }
    }
    sm[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < arg.n_dim) {
        float sum = sm[tx] + sm[64u + tx] + sm[128u + tx] + sm[192u + tx];
        float val = arg.scale * sum;
        ulong dst = ulong(arg.offset) + ulong(col);
        prec_ro[dst] = (arg.accum != 0u) ? (prec_ro[dst] + val) : val;
    }
}

// Exact CSR Polya-Gamma positive-label (aux != 0) or tied-input (aux == 0) precision.
// Unique token slots guarantee zero races and zero atomics.
kernel void boep_pg_csr_prec(
    device float* prec_ro [[buffer(0)]],
    device const uint* uniq_toks [[buffer(1)]],
    device const uint* tok_off [[buffer(2)]],
    device const uint* tok_cnt [[buffer(3)]],
    device const uint* tok_rows [[buffer(4)]],
    device const float* losses [[buffer(5)]],
    constant BeliefArg& arg [[buffer(6)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= arg.m_dim) return;
    uint cnt = tok_cnt[slot];
    if (cnt == 0u) return;
    float acc = 0.0f;
    if (arg.aux != 0u) {
        uint first = tok_off[slot];
        for (uint p = 0u; p < cnt; ++p) {
            float loss = losses[tok_rows[first + p]];
            if (isfinite(loss)) acc += pg_prec(-loss);
        }
    } else {
        acc = 0.25f * float(cnt);
    }
    prec_ro[uniq_toks[slot]] += arg.scale * acc;
}

// Exact diagonal gradient and Gauss-Newton precision for final_norm gain gamma[512].
kernel void boep_fn_prec(
    device const half* weights [[buffer(0)]],
    device const half* x_ro [[buffer(1)]],
    device const float* delta [[buffer(2)]],
    device float* g_fn [[buffer(3)]],
    device float* prec_fn [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= arg.m_dim) return;
    float gamma = float(weights[ulong(arg.offset) + ulong(tid)]);
    float inv_g = (isfinite(gamma) && fabs(gamma) > 1.0e-3f) ? (1.0f / gamma) : 0.0f;
    float g_acc = 0.0f;
    float p_acc = 0.0f;
    ulong stride = ulong(arg.m_dim);
    for (uint t = 0u; t < arg.k_dim; ++t) {
        ulong idx = ulong(t) * stride + ulong(tid);
        float xh = float(x_ro[idx]) * inv_g;
        g_acc = fma(xh, delta[idx], g_acc);
        p_acc = fma(xh, xh, p_acc);
    }
    float gv = isfinite(g_acc) ? (arg.rate * g_acc) : 0.0f;
    float pv = isfinite(p_acc) ? (arg.scale * p_acc) : 0.0f;
    g_fn[tid] = (arg.accum != 0u) ? (g_fn[tid] + gv) : gv;
    prec_fn[tid] = (arg.accum != 0u) ? (prec_fn[tid] + pv) : pv;
}

// Coalesced column mean-square diagonal precision: out[c] (+)= scale * sum_r src[r, c]^2.
kernel void boep_col_sq(
    device const float* src [[buffer(0)]],
    device float* out_d [[buffer(1)]],
    constant BeliefArg& arg [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[256];
    uint tx = tid & 63u;
    uint ty = tid >> 6u;
    uint col = gid * 64u + tx;
    float acc = 0.0f;
    if (col < arg.n_dim) {
        ulong stride = ulong(arg.n_dim);
        for (uint r = ty; r < arg.m_dim; r += 4u) {
            float v = src[ulong(r) * stride + ulong(col)];
            acc = fma(v, v, acc);
        }
    }
    sm[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < arg.n_dim) {
        float sum = sm[tx] + sm[64u + tx] + sm[128u + tx] + sm[192u + tx];
        float val = arg.scale * sum;
        out_d[col] = (arg.accum != 0u) ? (out_d[col] + val) : val;
    }
}

// Per-expert diagonal precision for routed activations / residuals.
template <typename ElemT>
METAL_FUNC void routed_sq(
    device const ElemT* src,
    device const uint* r_off,
    device const uint* r_load,
    device float* out_d,
    constant BeliefArg& arg,
    threadgroup float* sm,
    uint tid,
    uint2 gid
) {
    uint exp_id = gid.y;
    if (exp_id >= arg.batch) return;
    uint tx = tid & 63u;
    uint ty = tid >> 6u;
    uint col = gid.x * 64u + tx;
    uint off = r_off[exp_id];
    uint load = r_load[exp_id];
    float acc = 0.0f;
    if (col < arg.n_dim) {
        ulong stride = ulong(arg.n_dim);
        for (uint p = ty; p < load; p += 4u) {
            float v = float(src[ulong(off + p) * stride + ulong(col)]);
            acc = fma(v, v, acc);
        }
    }
    sm[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < arg.n_dim) {
        float sum = sm[tx] + sm[64u + tx] + sm[128u + tx] + sm[192u + tx];
        float val = arg.scale * sum;
        ulong dst = ulong(exp_id) * ulong(arg.n_dim) + ulong(col);
        out_d[dst] = (arg.accum != 0u) ? (out_d[dst] + val) : val;
    }
}

kernel void boep_routed_sq_h16(
    device const half* src [[buffer(0)]],
    device const uint* r_off [[buffer(1)]],
    device const uint* r_load [[buffer(2)]],
    device float* out_d [[buffer(3)]],
    constant BeliefArg& arg [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[256];
    routed_sq(src, r_off, r_load, out_d, arg, sm, tid, gid);
}

kernel void boep_routed_sq_f32(
    device const float* src [[buffer(0)]],
    device const uint* r_off [[buffer(1)]],
    device const uint* r_load [[buffer(2)]],
    device float* out_d [[buffer(3)]],
    constant BeliefArg& arg [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[256];
    routed_sq(src, r_off, r_load, out_d, arg, sm, tid, gid);
}

// Per-slice EMA + trace-normalized square-root inverse diagonal precision
// (Shampoo/K-FAC/Adafactor p = -1/2 whitening; Martens & Grosse 2015; Gupta et al. 2018):
// inv_d[b, c] = rsqrt(ema_d[b, c] / mean_d[b] + ridge). Launch: `batch` TGs of 256 threads.
kernel void boep_diag_inv(
    device const float* batch_d [[buffer(0)]],
    device float* ema_d [[buffer(1)]],
    device float* inv_d [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint b [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[256];
    if (b >= arg.batch) return;
    ulong base = ulong(b) * ulong(arg.n_dim);
    float sum = 0.0f;
    for (uint c = tid; c < arg.n_dim; c += 256u) {
        float bd_raw = batch_d[base + ulong(c)];
        float bd = isfinite(bd_raw) ? max(bd_raw, 0.0f) : 0.0f;
        float prev = ema_d[base + ulong(c)];
        float v = (arg.accum == 0u) ? bd : fma(arg.beta, prev, (1.0f - arg.beta) * bd);
        float clean = isfinite(v) ? max(v, 0.0f) : (isfinite(prev) ? max(prev, 0.0f) : 0.0f);
        ema_d[base + ulong(c)] = clean;
        sum += clean;
    }
    sm[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) sm[tid] += sm[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean_d = sm[0] / float(max(arg.n_dim, 1u));
    float inv_m = (mean_d > 1.0e-12f) ? (1.0f / mean_d) : 0.0f;
    for (uint c = tid; c < arg.n_dim; c += 256u) {
        float norm_v = (mean_d > 1.0e-12f) ? (max(ema_d[base + ulong(c)], 0.0f) * inv_m) : 1.0f;
        inv_d[base + ulong(c)] = rsqrt(norm_v + arg.ridge);
    }
}

// Per-matrix RMS reduction of Kronecker-preconditioned direction D (with optional right
// diagonal precision when arg.aux != 0). Launch: `batch` TGs of 256 threads. Zero atomics.
template <typename DirT, typename Dir4T>
METAL_FUNC void kron_rms(
    device const DirT* dir,
    device const float* inv_right,
    device float* rms_out,
    constant BeliefArg& arg,
    uint tid,
    uint b,
    threadgroup float* sm
) {
    if (b >= arg.batch) return;
    uint mn = arg.m_dim * arg.n_dim;
    ulong base = ulong(b) * ulong(mn);
    ulong r_base = ulong(b) * ulong(arg.n_dim);
    const uint n = arg.n_dim;
    const bool n_pow2 = (n & (n - 1u)) == 0u;
    const uint n_mask = n - 1u;
    float acc = 0.0f;
    if (arg.aux == 0u && (mn & 3u) == 0u) {
        const device Dir4T* d4 = reinterpret_cast<const device Dir4T*>(dir + base);
        const uint mn4 = mn >> 2u;
        for (uint i = tid; i < mn4; i += 256u) {
            float4 v = float4(d4[i]);
            acc = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, acc))));
        }
    } else if (n_pow2 && (n & 3u) == 0u && (mn & 3u) == 0u) {
        const device Dir4T* d4 = reinterpret_cast<const device Dir4T*>(dir + base);
        const device float4* r4 = reinterpret_cast<const device float4*>(inv_right + r_base);
        const uint mn4 = mn >> 2u;
        const uint n4_mask = (n >> 2u) - 1u;
        for (uint i = tid; i < mn4; i += 256u) {
            float4 v = float4(d4[i]) * r4[i & n4_mask];
            acc = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, acc))));
        }
    } else {
        for (uint idx = tid; idx < mn; idx += 256u) {
            float v = float(dir[base + ulong(idx)]);
            if (arg.aux != 0u) {
                uint col = n_pow2 ? (idx & n_mask) : (idx % n);
                v *= inv_right[r_base + ulong(col)];
            }
            acc = fma(v, v, acc);
        }
    }
    sm[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) sm[tid] += sm[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        rms_out[b] = sqrt(sm[0] / float(max(mn, 1u)));
    }
}

kernel void boep_kron_rms(
    device const float* dir [[buffer(0)]],
    device const float* inv_right [[buffer(1)]],
    device float* rms_out [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint b [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[256];
    kron_rms<float, float4>(dir, inv_right, rms_out, arg, tid, b, sm);
}

kernel void boep_kron_rms_bf16(
    device const bfloat* dir [[buffer(0)]],
    device const float* inv_right [[buffer(1)]],
    device float* rms_out [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint b [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[256];
    kron_rms<bfloat, bfloat4>(dir, inv_right, rms_out, arg, tid, b, sm);
}

// Vectorized float4/bfloat4->half4 BO-EP Kronecker natural-precision trust-region update
// (4x wider memory ops, 0 integer div/mod on power-of-2 shapes, 0 B spills, 0 FP atomics).
template <typename DirT, typename Dir4T>
METAL_FUNC void kron_apply(
    device half* weights,
    device float* master,
    device const DirT* dir,
    device const float* inv_right,
    device const float* rms_buf,
    constant BeliefArg& arg,
    uint tid
) {
    const uint mn = arg.m_dim * arg.n_dim;
    const uint total = mn * arg.batch;
    const uint base_idx = tid * 4u;
    if (base_idx >= total) return;
    const bool mn_pow2 = (mn & (mn - 1u)) == 0u;
    const uint mn_shift = ctz(mn);
    const uint mn_mask = mn - 1u;
    const uint n = arg.n_dim;
    const bool n_pow2 = (n & (n - 1u)) == 0u;
    const uint n_mask = n - 1u;
    const float dec = 1.0f - arg.rate * arg.decay;
    if (base_idx + 4u <= total && (mn & 3u) == 0u && (n & 3u) == 0u) {
        const uint b = mn_pow2 ? (base_idx >> mn_shift) : (base_idx / mn);
        const float rms = rms_buf[b];
        if (!(rms > 1.0e-12f) || !isfinite(rms)) return;
        float4 v = float4(reinterpret_cast<const device Dir4T*>(dir)[tid]);
        if (arg.aux != 0u) {
            const uint rem = mn_pow2 ? (base_idx & mn_mask) : (base_idx - b * mn);
            const uint col = n_pow2 ? (rem & n_mask) : (rem % n);
            v *= *reinterpret_cast<const device float4*>(inv_right + ulong(b) * ulong(n) + ulong(col));
        }
        const float4 vn = v / rms;
        const float4 vc = vn * rsqrt(fma(vn, vn * (1.0f / 9.0f), float4(1.0f)));
        const float4 step = (arg.rate * arg.scale) * vc;
        device float4* m4 = reinterpret_cast<device float4*>(master) + tid;
        const float4 w = fma(*m4, dec, -step);
        if (!all(isfinite(w)) || !all(fabs(w) <= 65000.0f)) return;
        *m4 = w;
        const ulong w_off = ulong(arg.offset) + ulong(base_idx);
        if ((w_off & 3ul) == 0ul) {
            *reinterpret_cast<device half4*>(weights + w_off) = half4(w);
        } else {
            weights[w_off + 0ul] = half(w.x);
            weights[w_off + 1ul] = half(w.y);
            weights[w_off + 2ul] = half(w.z);
            weights[w_off + 3ul] = half(w.w);
        }
        return;
    }
    const uint lim = min(base_idx + 4u, total);
    for (uint idx = base_idx; idx < lim; ++idx) {
        const uint b = mn_pow2 ? (idx >> mn_shift) : (idx / mn);
        const float rms = rms_buf[b];
        if (!(rms > 1.0e-12f) || !isfinite(rms)) continue;
        float v = float(dir[idx]);
        if (arg.aux != 0u) {
            const uint rem = mn_pow2 ? (idx & mn_mask) : (idx - b * mn);
            const uint col = n_pow2 ? (rem & n_mask) : (rem % n);
            v *= inv_right[ulong(b) * ulong(n) + ulong(col)];
        }
        const float vn = v / rms;
        const float vc = vn * rsqrt(fma(vn, vn * (1.0f / 9.0f), 1.0f));
        const float step = (arg.rate * arg.scale) * vc;
        const float w = fma(master[idx], dec, -step);
        if (!isfinite(w) || fabs(w) > 65000.0f) continue;
        master[idx] = w;
        weights[ulong(arg.offset) + ulong(idx)] = half(w);
    }
}

kernel void boep_kron_apply(
    device half* weights [[buffer(0)]],
    device float* master [[buffer(1)]],
    device const float* dir [[buffer(2)]],
    device const float* inv_right [[buffer(3)]],
    device const float* rms_buf [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    kron_apply<float, float4>(weights, master, dir, inv_right, rms_buf, arg, tid);
}

kernel void boep_kron_apply_bf16(
    device half* weights [[buffer(0)]],
    device float* master [[buffer(1)]],
    device const bfloat* dir [[buffer(2)]],
    device const float* inv_right [[buffer(3)]],
    device const float* rms_buf [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    kron_apply<bfloat, bfloat4>(weights, master, dir, inv_right, rms_buf, arg, tid);
}

// Vectorized float4 message EMA: msg = accum ? beta * msg + (1 - beta) * raw_g : raw_g.
// Launch: 256 threads/TG, 4 floats/thread (1024 floats/TG, 0 B spills, 0 FP atomics).
kernel void boep_msg_ema(
    device const float* raw_g [[buffer(0)]],
    device float* msg [[buffer(1)]],
    constant BeliefArg& arg [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint total = arg.m_dim * arg.n_dim;
    const uint base = tid * 4u;
    if (base >= total) return;
    const float b = arg.beta;
    const float omb = 1.0f - b;
    if (base + 4u <= total) {
        const float4 g_raw = reinterpret_cast<device const float4*>(raw_g)[tid];
        const float4 g = select(float4(0.0f), g_raw, isfinite(g_raw));
        device float4* m4 = reinterpret_cast<device float4*>(msg) + tid;
        const float4 mv = (arg.accum != 0u) ? fma(float4(b), *m4, float4(omb) * g) : g;
        *m4 = select(*m4, mv, isfinite(mv));
        return;
    }
    const uint lim = min(base + 4u, total);
    for (uint i = base; i < lim; ++i) {
        const float g_raw = raw_g[i];
        const float g = isfinite(g_raw) ? g_raw : 0.0f;
        const float mv = (arg.accum != 0u) ? fma(b, msg[i], omb * g) : g;
        if (isfinite(mv)) msg[i] = mv;
    }
}

// Vectorized float4 row-diagonal scaling: out_m[r, c] = msg[r, c] * inv_left[r].
// Launch: 256 threads/TG, 4 floats/thread (1024 floats/TG, 0 B spills, 0 FP atomics).
kernel void boep_diag_rows(
    device const float* msg [[buffer(0)]],
    device const float* inv_left [[buffer(1)]],
    device float* out_m [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint n = arg.n_dim;
    const uint total = arg.m_dim * n;
    const uint base = tid * 4u;
    if (base >= total) return;
    const bool n_pow2 = (n & (n - 1u)) == 0u;
    const uint n_shift = ctz(n);
    if (base + 4u <= total && (n & 3u) == 0u) {
        const uint row = n_pow2 ? (base >> n_shift) : (base / n);
        const float s = inv_left[row];
        reinterpret_cast<device float4*>(out_m)[tid] =
            reinterpret_cast<device const float4*>(msg)[tid] * s;
        return;
    }
    const uint lim = min(base + 4u, total);
    for (uint i = base; i < lim; ++i) {
        const uint row = n_pow2 ? (i >> n_shift) : (i / n);
        out_m[i] = msg[i] * inv_left[row];
    }
}

// Vectorized float4 -> bfloat4 cast (1024 elems/TG, 0 B spills, 0 FP atomics).
kernel void boep_cast_bf16(
    device const float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant BeliefArg& arg [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint total = arg.m_dim * arg.n_dim;
    const uint base = tid * 4u;
    if (base >= total) return;
    if (base + 4u <= total) {
        reinterpret_cast<device bfloat4*>(dst)[tid] = bfloat4(reinterpret_cast<device const float4*>(src)[tid]);
        return;
    }
    const uint lim = min(base + 4u, total);
    for (uint i = base; i < lim; ++i) dst[i] = bfloat(src[i]);
}

// Fused FP32 message EMA + BF16 staging for Kronecker TensorOps (1024 elems/TG, 0 B spills).
kernel void boep_msg_bf16(
    device const float* raw_g [[buffer(0)]],
    device float* msg [[buffer(1)]],
    device bfloat* out_bf16 [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint total = arg.m_dim * arg.n_dim;
    const uint base = tid * 4u;
    if (base >= total) return;
    const float b = arg.beta;
    const float omb = 1.0f - b;
    if (base + 4u <= total) {
        const float4 g_raw = reinterpret_cast<device const float4*>(raw_g)[tid];
        const float4 g = select(float4(0.0f), g_raw, isfinite(g_raw));
        device float4* m4 = reinterpret_cast<device float4*>(msg) + tid;
        const float4 mv_raw = (arg.accum != 0u) ? fma(float4(b), *m4, float4(omb) * g) : g;
        const float4 mv = select(*m4, mv_raw, isfinite(mv_raw));
        *m4 = mv;
        reinterpret_cast<device bfloat4*>(out_bf16)[tid] = bfloat4(mv);
        return;
    }
    const uint lim = min(base + 4u, total);
    for (uint i = base; i < lim; ++i) {
        const float g_raw = raw_g[i];
        const float g = isfinite(g_raw) ? g_raw : 0.0f;
        const float mv_raw = (arg.accum != 0u) ? fma(b, msg[i], omb * g) : g;
        const float mv = isfinite(mv_raw) ? mv_raw : msg[i];
        msg[i] = mv;
        out_bf16[i] = bfloat(mv);
    }
}

// Fused FP32 message EMA + row-diagonal scaling + BF16 staging for kron_dr (0 B spills).
kernel void boep_msg_diag(
    device const float* raw_g [[buffer(0)]],
    device float* msg [[buffer(1)]],
    device const float* inv_left [[buffer(2)]],
    device bfloat* out_bf16 [[buffer(3)]],
    constant BeliefArg& arg [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint n = arg.n_dim;
    const uint total = arg.m_dim * n;
    const uint base = tid * 4u;
    if (base >= total) return;
    const float b = arg.beta;
    const float omb = 1.0f - b;
    const bool n_pow2 = (n & (n - 1u)) == 0u;
    const uint n_shift = ctz(n);
    if (base + 4u <= total && (n & 3u) == 0u) {
        const uint row = n_pow2 ? (base >> n_shift) : (base / n);
        const float s = inv_left[row];
        const float4 g_raw = reinterpret_cast<device const float4*>(raw_g)[tid];
        const float4 g = select(float4(0.0f), g_raw, isfinite(g_raw));
        device float4* m4 = reinterpret_cast<device float4*>(msg) + tid;
        const float4 mv_raw = (arg.accum != 0u) ? fma(float4(b), *m4, float4(omb) * g) : g;
        const float4 mv = select(*m4, mv_raw, isfinite(mv_raw));
        *m4 = mv;
        reinterpret_cast<device bfloat4*>(out_bf16)[tid] = bfloat4(mv * s);
        return;
    }
    const uint lim = min(base + 4u, total);
    for (uint i = base; i < lim; ++i) {
        const uint row = n_pow2 ? (i >> n_shift) : (i / n);
        const float g_raw = raw_g[i];
        const float g = isfinite(g_raw) ? g_raw : 0.0f;
        const float mv_raw = (arg.accum != 0u) ? fma(b, msg[i], omb * g) : g;
        const float mv = isfinite(mv_raw) ? mv_raw : msg[i];
        msg[i] = mv;
        out_bf16[i] = bfloat(mv * inv_left[row]);
    }
}

// Hyperspherical load-balanced column projection for router weights [m_dim, n_dim]
// (Chi et al., NeurIPS 2022 arXiv:2204.09179; Wang et al., arXiv:2408.15664).
// Launch: n_dim threadgroups x 128 threads (1 TG per expert column, 0 B spills, 0 FP atomics).
kernel void boep_router_proj(
    device half* weights [[buffer(0)]],
    device float* master [[buffer(1)]],
    device const float* target_norm [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint col [[threadgroup_position_in_grid]]
) {
    if (col >= arg.n_dim) return;
    const uint m = arg.m_dim;
    const uint n = arg.n_dim;
    float acc = 0.0f;
    for (uint r = tid; r < m; r += 128u) {
        const float w = master[r * n + col];
        acc = fma(w, w, acc);
    }
    threadgroup float part[4];
    const float s = simd_sum(acc);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float norm_sq = part[0] + part[1] + part[2] + part[3];
    const float tgt = target_norm[col];
    const float scale = (norm_sq > 1.0e-12f && isfinite(norm_sq) && isfinite(tgt))
        ? (tgt * rsqrt(norm_sq))
        : 1.0f;
    const ulong w_base = ulong(arg.offset);
    for (uint r = tid; r < m; r += 128u) {
        const uint idx = r * n + col;
        const float w_new = master[idx] * scale;
        if (isfinite(w_new)) {
            master[idx] = w_new;
            weights[w_base + ulong(idx)] = half(w_new);
        }
    }
}
