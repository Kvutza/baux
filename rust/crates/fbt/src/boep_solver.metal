// Unified zero-Cholesky, zero-Newton-Schulz Metal 4 BO-EP solver kernels:
// 1. [Li24] SPD Congruence Whitening (LogCov.lie_spd, lie_below, lie_above,
//    lie_quad, spd_min_bound): persistent left-Lie factor Q ≈ S^{-1/2}
//    giving S^{-1} = Q^T Q, zero Cholesky, zero NS loops, arbitrary width d and batch B.
// 2. [HS52]/[Nec19] Matrix-Free Row-Normalized CGLS / Adaptive Block Kaczmarz
//    (LogCov.cgls_step, rbk_adapt): single-pass row normalization + TensorOps Krylov
//    projections touching B once per iteration, zero Cholesky, zero d x d matrix,
//    zero ridge, zero W^T, arbitrary (T, m, n, batch).
// 3. Width-generic tangent RMSNorm pullback & UnRoPE (zero hardcoded widths).

#ifndef BGEMM_BM
#define BGEMM_BM 32u
#endif
#ifndef BGEMM_BN
#define BGEMM_BN 64u
#endif
#ifndef BGEMM_SG
#define BGEMM_SG 4
#endif

// --- 1. [Li24] SPD Congruence Whitener ---

// Per-row symmetric statistics for [batch, d, d] matrix:
//   row_stats[b, i] = (max(diag_i, 0), sum_j |a_ij|, sum_j a_ij^2, sum_j (a_ij - delta_ij)^2)
// Launch: grid=(d, batch, 1), tg=256 (8 simdgroups). Zero atomics, 0B spills.
kernel void boep_spd_row_stats(
    device const float* mat [[buffer(0)]],
    device float4* row_stats [[buffer(1)]],
    constant BeliefArg& arg [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    uint d = arg.m_dim;
    uint i = gid.x;
    uint b = gid.y;
    if (i >= d || b >= arg.batch) return;
    ulong base = ulong(b) * ulong(d) * ulong(d);
    float abs_s = 0.0f;
    float sq_s = 0.0f;
    float err_s = 0.0f;
    for (uint j = tid; j < d; j += 256u) {
        float v = 0.5f * (mat[base + ulong(i) * ulong(d) + ulong(j)]
            + mat[base + ulong(j) * ulong(d) + ulong(i)]);
        abs_s += fabs(v);
        sq_s = fma(v, v, sq_s);
        if (arg.aux != 0u) {
            float e = v - ((i == j) ? 1.0f : 0.0f);
            err_s = fma(e, e, err_s);
        }
    }
    threadgroup float sm_abs[8];
    threadgroup float sm_sq[8];
    threadgroup float sm_err[8];
    abs_s = simd_sum(abs_s);
    sq_s = simd_sum(sq_s);
    err_s = simd_sum(err_s);
    if (lane == 0u) {
        sm_abs[sg] = abs_s;
        sm_sq[sg] = sq_s;
        sm_err[sg] = err_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ta = 0.0f;
        float tq = 0.0f;
        float te = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            ta += sm_abs[k];
            tq += sm_sq[k];
            te += sm_err[k];
        }
        float diag_i = max(mat[base + ulong(i) * ulong(d) + ulong(i)], 0.0f);
        row_stats[ulong(b) * ulong(d) + ulong(i)] = float4(diag_i, ta, tq, te);
    }
}

// Per-matrix reduction of row_stats[batch, d] -> mat_stats[batch]:
//   aux == 0 (ridge prep):  (tau, u0, rsqrt(u0), mean_diag)
//   aux != 0 ([Li24] step): (u_bound, eta, rms_err, err_frob)
//   where u_bound = min(||A||_inf, min(||A||_F, 1 + ||A - I||_F)) (LogCov.spd_min_bound).
// Launch: grid=(batch, 1, 1), tg=256.
kernel void boep_spd_reduce(
    device const float4* row_stats [[buffer(0)]],
    device float4* mat_stats [[buffer(1)]],
    constant BeliefArg& arg [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint b [[threadgroup_position_in_grid]]
) {
    if (b >= arg.batch) return;
    uint d = arg.m_dim;
    ulong base = ulong(b) * ulong(d);
    float tr = 0.0f;
    float u_inf = 0.0f;
    float sq = 0.0f;
    float err2 = 0.0f;
    for (uint i = tid; i < d; i += 256u) {
        float4 rs = row_stats[base + ulong(i)];
        tr += rs.x;
        u_inf = max(u_inf, rs.y);
        sq += rs.z;
        err2 += rs.w;
    }
    threadgroup float sm_tr[8];
    threadgroup float sm_inf[8];
    threadgroup float sm_sq[8];
    threadgroup float sm_err[8];
    tr = simd_sum(tr);
    u_inf = simd_max(u_inf);
    sq = simd_sum(sq);
    err2 = simd_sum(err2);
    if (lane == 0u) {
        sm_tr[sg] = tr;
        sm_inf[sg] = u_inf;
        sm_sq[sg] = sq;
        sm_err[sg] = err2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t_tr = 0.0f;
        float t_inf = 0.0f;
        float t_sq = 0.0f;
        float t_err = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            t_tr += sm_tr[k];
            t_inf = max(t_inf, sm_inf[k]);
            t_sq += sm_sq[k];
            t_err += sm_err[k];
        }
        float df = float(max(d, 1u));
        if (arg.aux == 0u) {
            if (!isfinite(t_tr) || !isfinite(t_inf) || !isfinite(t_sq)) {
                mat_stats[b] = float4(1.0f, 1.0f, 1.0f, 1.0f);
            } else {
                float mean_d = t_tr / df;
                float tau = max(arg.ridge * mean_d, 1.0e-9f);
                float u_inf_s = t_inf + tau;
                float u_frob_s = sqrt(max(t_sq + 2.0f * tau * t_tr + df * tau * tau, 0.0f));
                float u0 = max(min(u_inf_s, u_frob_s), 1.0e-12f);
                mat_stats[b] = float4(tau, u0, rsqrt(u0), mean_d);
            }
        } else if (arg.aux == 2u) {
            // Exact `[FTU23]` tail-floor bound (`LogCov.ftu_floor_bound`):
            // tau_inv = min(1 / ridge, min(||P_core_inv||_inf, ||P_core_inv||_F)).
            float inv_lam = 1.0f / max(arg.ridge, 1.0e-12f);
            if (!isfinite(t_inf) || !isfinite(t_sq)) {
                mat_stats[b] = float4(inv_lam, inv_lam, max(arg.ridge, 1.0e-12f), 1.0f);
            } else {
                float u_inv = max(min(t_inf, sqrt(max(t_sq, 0.0f))), 1.0e-12f);
                float tau_inv = min(inv_lam, u_inv);
                mat_stats[b] = float4(tau_inv, u_inv, 1.0f / max(tau_inv, 1.0e-12f), t_tr / df);
            }
        } else {
            if (!isfinite(t_inf) || !isfinite(t_sq) || !isfinite(t_err)) {
                // Non-finite congruence stats -> zero step (M = I), preventing permanent Q poison.
                mat_stats[b] = float4(1.0f, 0.0f, 0.0f, 0.0f);
            } else {
                float u_frob = sqrt(max(t_sq, 0.0f));
                float err_frob = sqrt(max(t_err, 0.0f));
                float u_bound = min(t_inf, min(u_frob, 1.0f + err_frob));
                float eta = 0.5f / max(1.0f, u_bound);
                float rms_err = err_frob * rsqrt(df);
                mat_stats[b] = float4(u_bound, eta, rms_err, err_frob);
            }
        }
    }
}

// Elementwise symmetric ridge / [Li24] M = I - eta (A - I) / direct copy kernel:
//   aux == 0: dst = sym(src) + tau * I; if accum == 0, p_buf = rsqrt(u0) * I
//   aux == 1: dst = I - eta * (sym(src) - I)
//   aux == 2: dst = src (preserves non-symmetric Lie-group factor Q = M Q)
// Launch: grid=((batch * d * d).div_ceil(256), 1, 1), tg=256.
kernel void boep_spd_apply(
    device const float* src [[buffer(0)]],
    device const float4* mat_stats [[buffer(1)]],
    device float* dst [[buffer(2)]],
    device float* p_buf [[buffer(3)]],
    constant BeliefArg& arg [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint d = arg.m_dim;
    ulong dd = ulong(d) * ulong(d);
    ulong total = dd * ulong(arg.batch);
    if (ulong(tid) >= total) return;
    if (arg.aux == 2u) {
        const float v = src[tid];
        if (isfinite(v)) dst[tid] = v;
        return;
    }
    uint b = uint(ulong(tid) / dd);
    ulong rem = ulong(tid) - ulong(b) * dd;
    uint i = uint(rem / ulong(d));
    uint j = uint(rem - ulong(i) * ulong(d));
    ulong base = ulong(b) * dd;
    float sv = 0.5f * (src[base + ulong(i) * ulong(d) + ulong(j)]
        + src[base + ulong(j) * ulong(d) + ulong(i)]);
    float4 st = mat_stats[b];
    if (arg.aux == 0u) {
        const float eye = (i == j) ? 1.0f : 0.0f;
        dst[tid] = isfinite(sv) ? (sv + ((i == j) ? st.x : 0.0f)) : eye;
        if (arg.accum == 0u) {
            p_buf[tid] = (i == j) ? st.z : 0.0f;
        }
    } else {
        float eye = (i == j) ? 1.0f : 0.0f;
        const float mv = eye - st.y * (sv - eye);
        dst[tid] = isfinite(mv) ? mv : eye;
    }
}

// --- 2. [HS52]/[Nec19] Matrix-Free Row-Normalized CGLS / Adaptive Kaczmarz ---

// Single-pass row normalization (`[Nec19]` / `[SV09]`):
//   x_hat[b, t, :] = x_in[b, t, :] / ||x_in[b, t, :]||_2
//   r_buf[b, t, :] = y_in[b, t, :] / ||x_in[b, t, :]||_2  (zeroed if ||x||^2 <= 1e-12)
// BeliefArg: m_dim=m, n_dim=n, k_dim=rows, batch=batch.
// Launch: grid=(rows, batch, 1), tg=256. Zero atomics, 0B spills.
template <typename YType>
METAL_FUNC void cgls_norm(
    device const half* x_in,
    device const YType* y_in,
    device float* x_hat,
    device float* r_buf,
    constant BeliefArg& arg,
    threadgroup float* sm,
    uint tid,
    uint lane,
    uint sg,
    uint2 gid
) {
    uint row = gid.x;
    uint b = gid.y;
    uint rows = arg.k_dim;
    if (row >= rows || b >= arg.batch) return;
    uint m = arg.m_dim;
    uint n = arg.n_dim;
    ulong xb_out = (ulong(b) * ulong(rows) + ulong(row)) * ulong(m);
    ulong yb_out = (ulong(b) * ulong(rows) + ulong(row)) * ulong(n);
    ulong xb_in = xb_out;
    ulong yb_in = yb_out;
    if (arg.aux == 2u) {
        // Strided `r`-row Dual Block Kaczmarz extractor (`LogCov.kacz_dual_proj`):
        // `arg.accum` = source total rows, `arg.offset` = rotating start phase.
        uint tot = max(arg.accum, rows);
        uint stride = max(tot / max(rows, 1u), 1u);
        uint src_row = (arg.offset + row * stride) % tot;
        xb_in = (ulong(b) * ulong(tot) + ulong(src_row)) * ulong(m);
        yb_in = (ulong(b) * ulong(tot) + ulong(src_row)) * ulong(n);
    }
    float sc = 1.0f;
    if (arg.aux == 0u) {
        float x2 = 0.0f;
        for (uint j = tid; j < m; j += 256u) {
            float v = float(x_in[xb_in + ulong(j)]);
            x2 = fma(v, v, x2);
        }
        x2 = simd_sum(x2);
        if (lane == 0u) sm[sg] = x2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint k = 0u; k < 8u; ++k) tot += sm[k];
            sm[0] = (tot > 1.0e-12f) ? rsqrt(tot) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sc = sm[0];
    }
    for (uint j = tid; j < m; j += 256u) {
        x_hat[xb_out + ulong(j)] = float(x_in[xb_in + ulong(j)]) * sc;
    }
    for (uint c = tid; c < n; c += 256u) {
        r_buf[yb_out + ulong(c)] = float(y_in[yb_in + ulong(c)]) * sc;
    }
}

kernel void boep_cgls_norm_hh(
    device const half* x_in [[buffer(0)]],
    device const half* y_in [[buffer(1)]],
    device float* x_hat [[buffer(2)]],
    device float* r_buf [[buffer(3)]],
    constant BeliefArg& arg [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[8];
    cgls_norm<half>(x_in, y_in, x_hat, r_buf, arg, sm, tid, lane, sg, gid);
}

kernel void boep_cgls_norm_hf(
    device const half* x_in [[buffer(0)]],
    device const float* y_in [[buffer(1)]],
    device float* x_hat [[buffer(2)]],
    device float* r_buf [[buffer(3)]],
    constant BeliefArg& arg [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[8];
    cgls_norm<float>(x_in, y_in, x_hat, r_buf, arg, sm, tid, lane, sg, gid);
}

// Coalesced 64-col initial residual in-place:
//   r_buf[b, t, c] = y_hat[b, t, c] - u_buf[b, t, c]
//   r2_out[b, c] = ||r_buf[b, :, c]||^2, y2_out[b, c] = ||y_hat[b, :, c]||^2.
// BeliefArg: m_dim=rows, n_dim=n, batch=batch.
// Launch: grid=(n.div_ceil(64), batch, 1), tg=256. Zero atomics, 0B spills.
kernel void boep_cgls_res0(
    device float* r_buf [[buffer(0)]],
    device const float* u_buf [[buffer(1)]],
    device float* r2_out [[buffer(2)]],
    device float* y2_out [[buffer(3)]],
    constant BeliefArg& arg [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    uint b = gid.y;
    if (b >= arg.batch) return;
    uint rows = arg.m_dim;
    uint n = arg.n_dim;
    uint tx = tid & 63u;
    uint ty = tid >> 6u;
    uint col = gid.x * 64u + tx;
    float acc_r2 = 0.0f;
    float acc_y2 = 0.0f;
    if (col < n) {
        ulong base = ulong(b) * ulong(rows) * ulong(n) + ulong(col);
        for (uint r = ty; r < rows; r += 4u) {
            ulong idx = base + ulong(r) * ulong(n);
            float yv = r_buf[idx];
            float rv = yv - u_buf[idx];
            r_buf[idx] = rv;
            acc_r2 = fma(rv, rv, acc_r2);
            acc_y2 = fma(yv, yv, acc_y2);
        }
    }
    threadgroup float sm_r[256];
    threadgroup float sm_y[256];
    sm_r[tid] = acc_r2;
    sm_y[tid] = acc_y2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < n) {
        ulong sb = ulong(b) * ulong(n) + ulong(col);
        r2_out[sb] = sm_r[tx] + sm_r[64u + tx] + sm_r[128u + tx] + sm_r[192u + tx];
        y2_out[sb] = sm_y[tx] + sm_y[64u + tx] + sm_y[128u + tx] + sm_y[192u + tx];
    }
}

// Coalesced 64-col exact [HS52] CGLS residual step (LogCov.cgls_step):
//   alpha[b, c] = (r_buf[:, c] . u_buf[:, c]) / ||u_buf[:, c]||^2  (guarded by FP16 Morozov tol)
//   r_buf[:, c] -= alpha * u_buf[:, c], r2_buf[b, c] = ||r_new[:, c]||^2.
// BeliefArg: m_dim=rows, n_dim=n, batch=batch, scale=tol.
// Launch: grid=(n.div_ceil(64), batch, 1), tg=256. Zero atomics, 0B spills.
kernel void boep_cgls_step_r(
    device float* r_buf [[buffer(0)]],
    device const float* u_buf [[buffer(1)]],
    device float* r2_buf [[buffer(2)]],
    device const float* y2_buf [[buffer(3)]],
    device float* alpha_out [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    uint b = gid.y;
    if (b >= arg.batch) return;
    uint rows = arg.m_dim;
    uint n = arg.n_dim;
    uint tx = tid & 63u;
    uint ty = tid >> 6u;
    uint col = gid.x * 64u + tx;
    float acc_u2 = 0.0f;
    float acc_ru = 0.0f;
    ulong base = ulong(b) * ulong(rows) * ulong(n) + ulong(col);
    if (col < n) {
        for (uint r = ty; r < rows; r += 4u) {
            ulong idx = base + ulong(r) * ulong(n);
            float rv = r_buf[idx];
            float uv = u_buf[idx];
            acc_u2 = fma(uv, uv, acc_u2);
            acc_ru = fma(rv, uv, acc_ru);
        }
    }
    threadgroup float sm_u[256];
    threadgroup float sm_ru[256];
    sm_u[tid] = acc_u2;
    sm_ru[tid] = acc_ru;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < n) {
        float u2 = sm_u[tx] + sm_u[64u + tx] + sm_u[128u + tx] + sm_u[192u + tx];
        float ru = sm_ru[tx] + sm_ru[64u + tx] + sm_ru[128u + tx] + sm_ru[192u + tx];
        ulong sb = ulong(b) * ulong(n) + ulong(col);
        float r2 = r2_buf[sb];
        float y2 = y2_buf[sb];
        bool active = (r2 > arg.scale * max(y2, 1.0e-24f)) && (ru > 0.0f) && (u2 > 1.0e-24f);
        float alpha = active ? (ru / u2) : 0.0f;
        sm_u[tx] = alpha;
        alpha_out[sb] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float alpha = sm_u[tx];
    float acc_rn = 0.0f;
    if (col < n && alpha != 0.0f) {
        for (uint r = ty; r < rows; r += 4u) {
            ulong idx = base + ulong(r) * ulong(n);
            float rn = fma(-alpha, u_buf[idx], r_buf[idx]);
            r_buf[idx] = rn;
            acc_rn = fma(rn, rn, acc_rn);
        }
    }
    sm_ru[tid] = acc_rn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < n && alpha != 0.0f) {
        ulong sb = ulong(b) * ulong(n) + ulong(col);
        r2_buf[sb] = sm_ru[tx] + sm_ru[64u + tx] + sm_ru[128u + tx] + sm_ru[192u + tx];
    }
}

// Coalesced per-row search direction init/update (`[HS52]` PCGLS & `[Nec19]` adaptive 1-step):
//   aux == 0: init P_0 = Z_0 (or 0 if converged), g2 = <G_0, Z_0>
//   aux == 1: update P = Z + (<G, Z> / g2_old) * P (or 0 if converged), g2 = <G, Z>
//   aux == 2: [Nec19] adaptive alpha = r2 / ||G||^2 (LogCov.rbk_adapt), zero touch to P.
// Pass z_buf == g_buf for unpreconditioned CGLS, or z_buf = G @ S_X^{-1} for [Li24]-PCGLS.
// BeliefArg: m_dim=m, n_dim=n, batch=batch, aux=mode, scale=tol.
// Launch: grid=(n, batch, 1), tg=256. Zero atomics, 0B spills.
kernel void boep_cgls_upd_p(
    device const float* g_buf [[buffer(0)]],
    device float* p_buf [[buffer(1)]],
    device const float* r2_buf [[buffer(2)]],
    device const float* y2_buf [[buffer(3)]],
    device float* g2_buf [[buffer(4)]],
    device float* alpha_buf [[buffer(5)]],
    device const float* z_buf [[buffer(6)]],
    constant BeliefArg& arg [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    uint c = gid.x;
    uint b = gid.y;
    uint m = arg.m_dim;
    uint n = arg.n_dim;
    if (c >= n || b >= arg.batch) return;
    ulong row_base = (ulong(b) * ulong(n) + ulong(c)) * ulong(m);
    float gz = 0.0f;
    for (uint j = tid; j < m; j += 256u) {
        ulong idx = row_base + ulong(j);
        gz = fma(g_buf[idx], z_buf[idx], gz);
    }
    threadgroup float sm[8];
    gz = simd_sum(gz);
    if (lane == 0u) sm[sg] = gz;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gzn = 0.0f;
        for (uint k = 0u; k < 8u; ++k) gzn += sm[k];
        ulong sb = ulong(b) * ulong(n) + ulong(c);
        float r2 = r2_buf[sb];
        float y2 = y2_buf[sb];
        bool active = (r2 > arg.scale * max(y2, 1.0e-24f)) && (gzn > 1.0e-24f);
        if (arg.aux == 2u) {
            alpha_buf[sb] = active ? (r2 / gzn) : 0.0f;
            sm[0] = 0.0f;
        } else if (arg.aux == 0u) {
            g2_buf[sb] = active ? gzn : 0.0f;
            sm[0] = active ? 1.0f : 0.0f;
        } else {
            float gzo = g2_buf[sb];
            float beta = (active && gzo > 1.0e-24f) ? (gzn / gzo) : 0.0f;
            g2_buf[sb] = active ? gzn : 0.0f;
            sm[0] = active ? beta : -1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (arg.aux == 2u) return;
    float ctrl = sm[0];
    if (arg.aux == 0u) {
        for (uint j = tid; j < m; j += 256u) {
            p_buf[row_base + ulong(j)] = (ctrl > 0.0f) ? z_buf[row_base + ulong(j)] : 0.0f;
        }
    } else if (ctrl < 0.0f) {
        for (uint j = tid; j < m; j += 256u) {
            p_buf[row_base + ulong(j)] = 0.0f;
        }
    } else {
        for (uint j = tid; j < m; j += 256u) {
            ulong idx = row_base + ulong(j);
            p_buf[idx] = fma(ctrl, p_buf[idx], z_buf[idx]);
        }
    }
}

// Coalesced operator update: B[b, c, j] += alpha[b, c] * P[b, c, j].
// BeliefArg: m_dim=m, n_dim=n, batch=batch.
// Launch: grid=((batch * n * m).div_ceil(256), 1, 1), tg=256. Zero atomics, 0B spills.
kernel void boep_cgls_upd_b(
    device float* b_mat [[buffer(0)]],
    device const float* p_buf [[buffer(1)]],
    device const float* alpha_buf [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint m = arg.m_dim;
    ulong total = ulong(arg.batch) * ulong(arg.n_dim) * ulong(m);
    if (ulong(tid) >= total) return;
    uint row_id = uint(ulong(tid) / ulong(m));
    float alpha = alpha_buf[row_id];
    if (alpha != 0.0f) {
        b_mat[tid] = fma(alpha, p_buf[tid], b_mat[tid]);
    }
}

// --- 3. Width-Generic Tangent RMSNorm Pullback & UnRoPE ---

// Exact tangent RMSNorm pullback for arbitrary width dim = arg.n_dim:
//   g_gamma[c] (+)= scale * sum_t u[t, c] * dx[t, c] (optional separate pass)
//   dm[t, c] = inv_rms[t] * (gamma[c] * dx[t, c] - (mean_c (gamma[c]*dx[t,c]*u[t,c])) * u[t, c])
// where u[t, c] = x_norm[t, c] / gamma[c].
// Launch: grid=(rows, 1, 1), tg=256. Zero hardcoded widths, zero atomics, 0B spills.
kernel void boep_rms_pull_gen(
    device const float* dx [[buffer(0)]],
    device const half* x_norm [[buffer(1)]],
    device const half* weights [[buffer(2)]],
    device const float* inv_rms [[buffer(3)]],
    device float* dm_out [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.m_dim) return;
    uint dim = arg.n_dim;
    ulong base = ulong(row) * ulong(dim);
    ulong g_off = ulong(arg.offset);
    float dot = 0.0f;
    for (uint c = tid; c < dim; c += 256u) {
        float g = float(weights[g_off + ulong(c)]);
        float u = (fabs(g) > 1.0e-6f) ? (float(x_norm[base + ulong(c)]) / g) : 0.0f;
        dot = fma(g * dx[base + ulong(c)], u, dot);
    }
    threadgroup float sm[8];
    dot = simd_sum(dot);
    if (lane == 0u) sm[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float s_corr;
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint k = 0u; k < 8u; ++k) tot += sm[k];
        s_corr = tot / float(max(dim, 1u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ir = inv_rms[row];
    float corr = s_corr;
    for (uint c = tid; c < dim; c += 256u) {
        float g = float(weights[g_off + ulong(c)]);
        float u = (fabs(g) > 1.0e-6f) ? (float(x_norm[base + ulong(c)]) / g) : 0.0f;
        dm_out[base + ulong(c)] = ir * fma(-corr, u, g * dx[base + ulong(c)]);
    }
}

// Width-generic inverse RoPE on y_qkv[rows, (q_heads + 2*kv_heads)*64]:
// BeliefArg: m_dim=rows, n_dim=q_heads, k_dim=kv_heads, offset=row_start.
// Launch: grid=(rows, 1, 1), tg=256. Zero hardcoded widths.
kernel void boep_unrope_gen(
    device const half* y_qkv [[buffer(0)]],
    device const float2* phases [[buffer(1)]],
    device half* y_pre [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.m_dim) return;
    uint qh = arg.n_dim;
    uint kvh = arg.k_dim;
    uint rot_h = qh + kvh;
    uint total_cols = (qh + 2u * kvh) * 64u;
    ulong base = ulong(row) * ulong(total_cols);
    ulong ph_base = ulong(arg.offset + row) * 32ul;

    uint rot_pairs = rot_h * 32u;
    for (uint i = tid; i < rot_pairs; i += 256u) {
        uint h = i >> 5;
        uint p = i & 31u;
        float2 ph = phases[ph_base + ulong(p)];
        ulong hb = base + ulong(h) * 64ul;
        float xr = float(y_qkv[hb + ulong(p)]);
        float yr = float(y_qkv[hb + ulong(p + 32u)]);
        y_pre[hb + ulong(p)] = half(fma(yr, ph.y, xr * ph.x));
        y_pre[hb + ulong(p + 32u)] = half(fma(-xr, ph.y, yr * ph.x));
    }
    uint v_cols = kvh * 64u;
    ulong v_off = base + ulong(rot_h) * 64ul;
    for (uint c = tid; c < v_cols; c += 256u) {
        y_pre[v_off + ulong(c)] = y_qkv[v_off + ulong(c)];
    }
}

// --- 4. mHC-4 Stream Pullback, inv_rms Capture, and Router Sigmoid Scale ---

// Captures per-row inv_rms[rows] = rsqrt(mean_c (sum_{s=0}^3 w_s * streams[r, s, c])^2 + 1e-5).
// BeliefArg: m_dim=rows, n_dim=width, aux=1 uses coefs[r, 0..4], aux=0 uses uniform 0.25.
// Launch: grid=(rows, 1, 1), tg=256. Zero atomics, 0B spills.
kernel void boep_mhc_inv_rms(
    device const half* streams [[buffer(0)]],
    device const float* coefs [[buffer(1)]],
    device float* inv_rms_out [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.m_dim) return;
    uint d = arg.n_dim;
    float w0 = 0.25f, w1 = 0.25f, w2 = 0.25f, w3 = 0.25f;
    if (arg.aux != 0u) {
        ulong cb = ulong(row) * 24ul;
        w0 = coefs[cb + 0ul];
        w1 = coefs[cb + 1ul];
        w2 = coefs[cb + 2ul];
        w3 = coefs[cb + 3ul];
    }
    ulong sb = ulong(row) * 4ul * ulong(d);
    float sq = 0.0f;
    for (uint c = tid; c < d; c += 256u) {
        float m = w0 * float(streams[sb + ulong(c)])
            + w1 * float(streams[sb + ulong(d) + ulong(c)])
            + w2 * float(streams[sb + 2ul * ulong(d) + ulong(c)])
            + w3 * float(streams[sb + 3ul * ulong(d) + ulong(c)]);
        sq = fma(m, m, sq);
    }
    threadgroup float sm[8];
    sq = simd_sum(sq);
    if (lane == 0u) sm[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint k = 0u; k < 8u; ++k) tot += sm[k];
        inv_rms_out[row] = rsqrt(tot / float(max(d, 1u)) + 1.0e-5f);
    }
}

// Initializes 4-stream gradient buffer from final RMSNorm pullback:
//   streams[r, s, c] = 0.25 * dm_fin[r, c]  (s in 0..4).
// Launch: grid=((rows * 4 * width).div_ceil(256), 1, 1), tg=256.
kernel void boep_mhc_init_streams(
    device const float* dm_fin [[buffer(0)]],
    device float* streams [[buffer(1)]],
    constant BeliefArg& arg [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint d = arg.n_dim;
    ulong total = ulong(arg.m_dim) * 4ul * ulong(d);
    if (ulong(tid) >= total) return;
    ulong rc = ulong(tid);
    uint row = uint(rc / (4ul * ulong(d)));
    uint rem = uint(rc - ulong(row) * 4ul * ulong(d));
    uint c = rem % d;
    streams[rc] = 0.25f * dm_fin[ulong(row) * ulong(d) + ulong(c)];
}

// Extracts branch message from 4 streams using H_post = coefs[r, 20..24]:
//   branch[r, c] = sum_{s=0}^3 H_post[r, s] * streams[r, s, c].
// Launch: grid=((rows * width).div_ceil(256), 1, 1), tg=256.
kernel void boep_mhc_branch_msg(
    device const float* streams [[buffer(0)]],
    device const float* coefs [[buffer(1)]],
    device float* branch [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    uint d = arg.n_dim;
    ulong total = ulong(arg.m_dim) * ulong(d);
    if (ulong(tid) >= total) return;
    uint row = uint(ulong(tid) / ulong(d));
    uint c = uint(ulong(tid) - ulong(row) * ulong(d));
    ulong cb = ulong(row) * 24ul + 20ul;
    ulong sb = ulong(row) * 4ul * ulong(d) + ulong(c);
    float acc = coefs[cb + 0ul] * streams[sb]
        + coefs[cb + 1ul] * streams[sb + ulong(d)]
        + coefs[cb + 2ul] * streams[sb + 2ul * ulong(d)]
        + coefs[cb + 3ul] * streams[sb + 3ul * ulong(d)];
    branch[tid] = acc;
}

// Backward mHC-4 stream transport across one sublayer:
//   streams_out[r, sp, c] = H_pre[r, sp] * dm[r, c] + sum_{s=0}^3 H_res[r, s, sp] * streams_in[r, s, c]
//   where H_pre = coefs[r, 0..4], H_res = coefs[r, 4..20].
// Launch: grid=((rows * 4 * width).div_ceil(256), 1, 1), tg=256.
kernel void boep_mhc_stream_step(
    device const float* streams_in [[buffer(0)]],
    device const float* dm [[buffer(1)]],
    device const float* coefs [[buffer(2)]],
    device float* streams_out [[buffer(3)]],
    constant BeliefArg& arg [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    uint d = arg.n_dim;
    ulong total = ulong(arg.m_dim) * 4ul * ulong(d);
    if (ulong(tid) >= total) return;
    ulong rc = ulong(tid);
    uint row = uint(rc / (4ul * ulong(d)));
    uint rem = uint(rc - ulong(row) * 4ul * ulong(d));
    uint sp = rem / d;
    uint c = rem - sp * d;
    ulong cb = ulong(row) * 24ul;
    ulong sb = ulong(row) * 4ul * ulong(d) + ulong(c);
    float acc = coefs[cb + ulong(sp)] * dm[ulong(row) * ulong(d) + ulong(c)];
    for (uint s = 0u; s < 4u; ++s) {
        acc = fma(coefs[cb + 4ul + ulong(s * 4u + sp)], streams_in[sb + ulong(s) * ulong(d)], acc);
    }
    streams_out[rc] = acc;
}

// Collapses 4 streams into tied input embedding credit:
//   dx_in[r, c] = sum_{s=0}^3 streams[r, s, c].
// Launch: grid=((rows * width).div_ceil(256), 1, 1), tg=256.
kernel void boep_mhc_sum_streams(
    device const float* streams [[buffer(0)]],
    device float* dx_in [[buffer(1)]],
    constant BeliefArg& arg [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint d = arg.n_dim;
    ulong total = ulong(arg.m_dim) * ulong(d);
    if (ulong(tid) >= total) return;
    uint row = uint(ulong(tid) / ulong(d));
    uint c = uint(ulong(tid) - ulong(row) * ulong(d));
    ulong sb = ulong(row) * 4ul * ulong(d) + ulong(c);
    dx_in[tid] = streams[sb]
        + streams[sb + ulong(d)]
        + streams[sb + 2ul * ulong(d)]
        + streams[sb + 3ul * ulong(d)];
}

// Exact normalized-sigmoid router factor:
//   out[i] = (rt_tgt[i] != 0) ? rt_tgt[i] * (1 - sigm(scores[i])) : 0.
// Launch: grid=((rows * experts).div_ceil(256), 1, 1), tg=256.
kernel void boep_router_sigm_scale(
    device const float* rt_tgt [[buffer(0)]],
    device const half* scores [[buffer(1)]],
    device float* out_buf [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    ulong total = ulong(arg.m_dim) * ulong(arg.n_dim);
    if (ulong(tid) >= total) return;
    float v = rt_tgt[tid];
    if (v == 0.0f) {
        out_buf[tid] = 0.0f;
        return;
    }
    float s = float(scores[tid]);
    float sig = 1.0f / (1.0f + exp(-s));
    out_buf[tid] = v * (1.0f - sig);
}

// --- 5. Variable-Load Routed Expert [HS52]/[Nec19] Matrix-Free CGLS & TensorOps Pull ---

template <bool GatherX, typename YType>
METAL_FUNC void cgls_rnorm(
    device const half* x_in,
    device const YType* y_in,
    device const uint* r_off,
    device const uint* r_load,
    device const uint* r_tok,
    device float* x_hat,
    device float* r_buf,
    constant BeliefArg& arg,
    threadgroup float* sm,
    uint tid,
    uint lane,
    uint sg,
    uint2 gid
) {
    uint p = gid.x;
    uint e = gid.y;
    if (e >= arg.batch) return;
    uint load = r_load[e];
    uint m = arg.m_dim;
    uint n = arg.n_dim;
    if (arg.aux == 2u) {
        // Fixed-shape `[batch, r, m]` / `[batch, r, n]` Dual Block Kaczmarz
        // extractor with exact zero-padding for `p >= load`.
        uint r = max(arg.k_dim, 1u);
        if (p >= r) return;
        ulong xb_out = (ulong(e) * ulong(r) + ulong(p)) * ulong(m);
        ulong yb_out = (ulong(e) * ulong(r) + ulong(p)) * ulong(n);
        if (p >= load) {
            for (uint j = tid; j < m; j += 256u) x_hat[xb_out + ulong(j)] = 0.0f;
            for (uint c = tid; c < n; c += 256u) r_buf[yb_out + ulong(c)] = 0.0f;
            return;
        }
        uint stride = max(load / r, 1u);
        uint idx_p = (arg.offset + p * stride) % load;
        uint slot = r_off[e] + idx_p;
        ulong xb_in = GatherX ? (ulong(r_tok[slot]) * ulong(m)) : (ulong(slot) * ulong(m));
        ulong yb_in = ulong(slot) * ulong(n);
        for (uint j = tid; j < m; j += 256u) x_hat[xb_out + ulong(j)] = float(x_in[xb_in + ulong(j)]);
        for (uint c = tid; c < n; c += 256u) r_buf[yb_out + ulong(c)] = float(y_in[yb_in + ulong(c)]);
        return;
    }
    if (p >= load) return;
    uint slot = r_off[e] + p;
    ulong xb_out = ulong(slot) * ulong(m);
    ulong yb = ulong(slot) * ulong(n);
    ulong xb_in = GatherX ? (ulong(r_tok[slot]) * ulong(m)) : xb_out;
    float sc = 1.0f;
    if (arg.aux == 0u) {
        float x2 = 0.0f;
        for (uint j = tid; j < m; j += 256u) {
            float v = float(x_in[xb_in + ulong(j)]);
            x2 = fma(v, v, x2);
        }
        x2 = simd_sum(x2);
        if (lane == 0u) sm[sg] = x2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint k = 0u; k < 8u; ++k) tot += sm[k];
            sm[0] = (tot > 1.0e-12f) ? rsqrt(tot) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sc = sm[0];
    }
    for (uint j = tid; j < m; j += 256u) {
        x_hat[xb_out + ulong(j)] = float(x_in[xb_in + ulong(j)]) * sc;
    }
    for (uint c = tid; c < n; c += 256u) {
        r_buf[yb + ulong(c)] = float(y_in[yb + ulong(c)]) * sc;
    }
}

kernel void boep_cgls_norm_r_hh(
    device const half* x_in [[buffer(0)]],
    device const half* y_in [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device const uint* r_tok [[buffer(4)]],
    device float* x_hat [[buffer(5)]],
    device float* r_buf [[buffer(6)]],
    constant BeliefArg& arg [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[8];
    cgls_rnorm<false, half>(x_in, y_in, r_off, r_load, r_tok, x_hat, r_buf, arg, sm, tid, lane, sg, gid);
}

kernel void boep_cgls_norm_r_ghh(
    device const half* x_in [[buffer(0)]],
    device const half* y_in [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device const uint* r_tok [[buffer(4)]],
    device float* x_hat [[buffer(5)]],
    device float* r_buf [[buffer(6)]],
    constant BeliefArg& arg [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[8];
    cgls_rnorm<true, half>(x_in, y_in, r_off, r_load, r_tok, x_hat, r_buf, arg, sm, tid, lane, sg, gid);
}

// Variable-load routed coalesced initial residual in-place:
//   r_buf[off..+load, c] = y_hat - u_buf, writing r2_out[e, c] and y2_out[e, c].
// Launch: grid=(n.div_ceil(64), experts, 1), tg=256. Zero atomics, 0B spills.
kernel void boep_cgls_res0_r(
    device float* r_buf [[buffer(0)]],
    device const float* u_buf [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device float* r2_out [[buffer(4)]],
    device float* y2_out [[buffer(5)]],
    constant BeliefArg& arg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    uint e = gid.y;
    if (e >= arg.batch) return;
    uint n = arg.n_dim;
    uint tx = tid & 63u;
    uint ty = tid >> 6u;
    uint col = gid.x * 64u + tx;
    uint off = r_off[e];
    uint load = r_load[e];
    float acc_r2 = 0.0f;
    float acc_y2 = 0.0f;
    if (col < n) {
        ulong base = ulong(off) * ulong(n) + ulong(col);
        for (uint p = ty; p < load; p += 4u) {
            ulong idx = base + ulong(p) * ulong(n);
            float yv = r_buf[idx];
            float rv = yv - u_buf[idx];
            r_buf[idx] = rv;
            acc_r2 = fma(rv, rv, acc_r2);
            acc_y2 = fma(yv, yv, acc_y2);
        }
    }
    threadgroup float sm_r[256];
    threadgroup float sm_y[256];
    sm_r[tid] = acc_r2;
    sm_y[tid] = acc_y2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < n) {
        ulong sb = ulong(e) * ulong(n) + ulong(col);
        r2_out[sb] = sm_r[tx] + sm_r[64u + tx] + sm_r[128u + tx] + sm_r[192u + tx];
        y2_out[sb] = sm_y[tx] + sm_y[64u + tx] + sm_y[128u + tx] + sm_y[192u + tx];
    }
}

// Variable-load routed coalesced [HS52] CGLS residual step (LogCov.cgls_step).
// Launch: grid=(n.div_ceil(64), experts, 1), tg=256. Zero atomics, 0B spills.
kernel void boep_cgls_step_r_r(
    device float* r_buf [[buffer(0)]],
    device const float* u_buf [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device float* r2_buf [[buffer(4)]],
    device const float* y2_buf [[buffer(5)]],
    device float* alpha_out [[buffer(6)]],
    constant BeliefArg& arg [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    uint e = gid.y;
    if (e >= arg.batch) return;
    uint n = arg.n_dim;
    uint tx = tid & 63u;
    uint ty = tid >> 6u;
    uint col = gid.x * 64u + tx;
    uint off = r_off[e];
    uint load = r_load[e];
    float acc_u2 = 0.0f;
    float acc_ru = 0.0f;
    ulong base = ulong(off) * ulong(n) + ulong(col);
    if (col < n) {
        for (uint p = ty; p < load; p += 4u) {
            ulong idx = base + ulong(p) * ulong(n);
            float rv = r_buf[idx];
            float uv = u_buf[idx];
            acc_u2 = fma(uv, uv, acc_u2);
            acc_ru = fma(rv, uv, acc_ru);
        }
    }
    threadgroup float sm_u[256];
    threadgroup float sm_ru[256];
    sm_u[tid] = acc_u2;
    sm_ru[tid] = acc_ru;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < n) {
        float u2 = sm_u[tx] + sm_u[64u + tx] + sm_u[128u + tx] + sm_u[192u + tx];
        float ru = sm_ru[tx] + sm_ru[64u + tx] + sm_ru[128u + tx] + sm_ru[192u + tx];
        ulong sb = ulong(e) * ulong(n) + ulong(col);
        float r2 = r2_buf[sb];
        float y2 = y2_buf[sb];
        bool active = (load > 0u) && (r2 > arg.scale * max(y2, 1.0e-24f)) && (ru > 0.0f) && (u2 > 1.0e-24f);
        float alpha = active ? (ru / u2) : 0.0f;
        sm_u[tx] = alpha;
        alpha_out[sb] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float alpha = sm_u[tx];
    float acc_rn = 0.0f;
    if (col < n && alpha != 0.0f) {
        for (uint p = ty; p < load; p += 4u) {
            ulong idx = base + ulong(p) * ulong(n);
            float rn = fma(-alpha, u_buf[idx], r_buf[idx]);
            r_buf[idx] = rn;
            acc_rn = fma(rn, rn, acc_rn);
        }
    }
    sm_ru[tid] = acc_rn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && col < n && alpha != 0.0f) {
        ulong sb = ulong(e) * ulong(n) + ulong(col);
        r2_buf[sb] = sm_ru[tx] + sm_ru[64u + tx] + sm_ru[128u + tx] + sm_ru[192u + tx];
    }
}

// Variable-load routed TensorOps forward map:
//   U[off+p0..+p_rows, n] = X_hat[off+p0..+p_rows, m] @ P[e, n, m]^T.
// BeliefArg: m_dim=m, n_dim=n, batch=experts.
// Launch: grid=(n.div_ceil(BGEMM_BN), max_load.div_ceil(BGEMM_BM), experts), tg=BGEMM_SG*32.
kernel void boep_cgls_u_routed(
    device float* x_hat [[buffer(0)]],
    device float* p_mat [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device float* u_out [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    uint e = gid.z;
    if (e >= arg.batch) return;
    uint load = r_load[e];
    uint p0 = gid.y * BGEMM_BM;
    uint col0 = gid.x * BGEMM_BN;
    uint n_cols = arg.n_dim;
    if (p0 >= load || col0 >= n_cols) return;
    uint off = r_off[e];
    uint p_rows = min(uint(BGEMM_BM), load - p0);
    uint m_cols = arg.m_dim;

    constexpr auto desc = matmul2d_descriptor(
        BGEMM_BM, BGEMM_BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<BGEMM_SG>> op;

    ulong x_base = ulong(off + p0) * ulong(m_cols);
    ulong p_base = ulong(e) * ulong(n_cols) * ulong(m_cols);
    ulong u_base = ulong(off + p0) * ulong(n_cols);

    auto a = tensor(x_hat + x_base, dextents<int32_t, 2>{int32_t(m_cols), int32_t(p_rows)});
    auto bm = tensor(p_mat + p_base, dextents<int32_t, 2>{int32_t(m_cols), int32_t(n_cols)});
    auto c = tensor(u_out + u_base, dextents<int32_t, 2>{int32_t(n_cols), int32_t(p_rows)});
    if (p_rows == BGEMM_BM && col0 + BGEMM_BN <= n_cols) {
        auto a_t = a.slice<dynamic_extent, BGEMM_BM>(0, 0);
        auto b_t = bm.slice<dynamic_extent, BGEMM_BN>(0, int32_t(col0));
        auto c_t = c.slice<BGEMM_BN, BGEMM_BM>(int32_t(col0), 0);
        op.run(a_t, b_t, c_t);
    } else {
        auto a_t = a.slice(0, 0);
        auto b_t = bm.slice(0, int32_t(col0));
        auto c_t = c.slice(int32_t(col0), 0);
        op.run(a_t, b_t, c_t);
    }
}

// Variable-load routed TensorOps adjoint normal gradient:
//   G[e, n, m] = R[off..+load, n]^T @ X_hat[off..+load, m] (zeros G[e] when load == 0).
// BeliefArg: m_dim=n, n_dim=m, batch=experts.
// Launch: grid=(m.div_ceil(BGEMM_BN), n.div_ceil(BGEMM_BM), experts), tg=BGEMM_SG*32.
kernel void boep_cgls_g_routed(
    device float* r_buf [[buffer(0)]],
    device float* x_hat [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device float* g_out [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    uint e = gid.z;
    if (e >= arg.batch) return;
    uint n_rows = arg.m_dim;
    uint m_cols = arg.n_dim;
    uint row0 = gid.y * BGEMM_BM;
    uint col0 = gid.x * BGEMM_BN;
    if (row0 >= n_rows || col0 >= m_cols) return;
    uint load = r_load[e];
    ulong g_base = ulong(e) * ulong(n_rows) * ulong(m_cols);
    if (load == 0u) {
        uint rows = min(uint(BGEMM_BM), n_rows - row0);
        uint cols = min(uint(BGEMM_BN), m_cols - col0);
        uint tot = rows * cols;
        constexpr uint tg_sz = uint(BGEMM_SG) * 32u;
        for (uint i = tid; i < tot; i += tg_sz) {
            uint r = i / cols;
            uint c = i - r * cols;
            g_out[g_base + ulong(row0 + r) * ulong(m_cols) + ulong(col0 + c)] = 0.0f;
        }
        return;
    }
    uint off = r_off[e];
    constexpr auto desc = matmul2d_descriptor(
        BGEMM_BM, BGEMM_BN, static_cast<int>(dynamic_extent), true, false, false);
    matmul2d<desc, execution_simdgroups<BGEMM_SG>> op;

    ulong r_base = ulong(off) * ulong(n_rows);
    ulong x_base = ulong(off) * ulong(m_cols);
    auto a = tensor(r_buf + r_base, dextents<int32_t, 2>{int32_t(n_rows), int32_t(load)});
    auto bm = tensor(x_hat + x_base, dextents<int32_t, 2>{int32_t(m_cols), int32_t(load)});
    auto c = tensor(g_out + g_base, dextents<int32_t, 2>{int32_t(m_cols), int32_t(n_rows)});
    if (row0 + BGEMM_BM <= n_rows && col0 + BGEMM_BN <= m_cols) {
        auto a_t = a.slice<BGEMM_BM, dynamic_extent>(int32_t(row0), 0);
        auto b_t = bm.slice<BGEMM_BN, dynamic_extent>(int32_t(col0), 0);
        auto c_t = c.slice<BGEMM_BN, BGEMM_BM>(int32_t(col0), int32_t(row0));
        op.run(a_t, b_t, c_t);
    } else {
        auto a_t = a.slice(int32_t(row0), 0);
        auto b_t = bm.slice(int32_t(col0), 0);
        auto c_t = c.slice(int32_t(col0), int32_t(row0));
        op.run(a_t, b_t, c_t);
    }
}

// Variable-load routed TensorOps pull (`float` or `half` inputs -> `float` out):
//   out[r_off[e]+p0..+p_rows, m] = dy[r_off[e]+p0..+p_rows, n] @ B[e, n, m].
// BeliefArg: m_dim=m, n_dim=n, batch=experts.
// Launch: grid=(m.div_ceil(BGEMM_BN), max_load.div_ceil(BGEMM_BM), experts), tg=BGEMM_SG*32.
template <typename ElemT>
METAL_FUNC void pull_routed(
    device ElemT* dy,
    device ElemT* b_mat,
    device const uint* r_off,
    device const uint* r_load,
    device float* dx_out,
    constant BeliefArg& arg,
    uint3 gid
) {
    uint e = gid.z;
    if (e >= arg.batch) return;
    uint load = r_load[e];
    uint p0 = gid.y * BGEMM_BM;
    uint col0 = gid.x * BGEMM_BN;
    uint m_cols = arg.m_dim;
    if (p0 >= load || col0 >= m_cols) return;
    uint off = r_off[e];
    uint p_rows = min(uint(BGEMM_BM), load - p0);
    uint n_cols = arg.n_dim;

    constexpr auto desc = matmul2d_descriptor(
        BGEMM_BM, BGEMM_BN, static_cast<int>(dynamic_extent), false, false, false);
    matmul2d<desc, execution_simdgroups<BGEMM_SG>> op;

    ulong dy_base = ulong(off + p0) * ulong(n_cols);
    ulong b_base = ulong(e) * ulong(n_cols) * ulong(m_cols);
    ulong dx_base = ulong(off + p0) * ulong(m_cols);

    auto a = tensor(dy + dy_base, dextents<int32_t, 2>{int32_t(n_cols), int32_t(p_rows)});
    auto bm = tensor(b_mat + b_base, dextents<int32_t, 2>{int32_t(m_cols), int32_t(n_cols)});
    auto c = tensor(dx_out + dx_base, dextents<int32_t, 2>{int32_t(m_cols), int32_t(p_rows)});
    if (p_rows == BGEMM_BM && col0 + BGEMM_BN <= m_cols) {
        auto a_t = a.template slice<dynamic_extent, BGEMM_BM>(0, 0);
        auto b_t = bm.template slice<BGEMM_BN, dynamic_extent>(int32_t(col0), 0);
        auto c_t = c.template slice<BGEMM_BN, BGEMM_BM>(int32_t(col0), 0);
        op.run(a_t, b_t, c_t);
    } else {
        auto a_t = a.slice(0, 0);
        auto b_t = bm.slice(int32_t(col0), 0);
        auto c_t = c.slice(int32_t(col0), 0);
        op.run(a_t, b_t, c_t);
    }
}

kernel void boep_kacz_pull_routed(
    device float* dy [[buffer(0)]],
    device float* b_mat [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device float* dx_out [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    pull_routed<float>(dy, b_mat, r_off, r_load, dx_out, arg, gid);
}

kernel void boep_kacz_pull_r_h16(
    device half* dy [[buffer(0)]],
    device half* b_mat [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device float* dx_out [[buffer(4)]],
    constant BeliefArg& arg [[buffer(5)]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    pull_routed<half>(dy, b_mat, r_off, r_load, dx_out, arg, gid);
}

// Deterministic zero-atomic gather-add from packed routed slots back to tokens:
//   dst[t, c] += sum_{k=0}^{topk-1} src[r_rows[t * topk + k], c].
// BeliefArg: m_dim=rows, n_dim=width, aux=topk.
// Launch: grid=(rows, 1, 1), tg=256. Zero FP atomics, 0B spills.
kernel void boep_routed_gather_add(
    device const float* src [[buffer(0)]],
    device const uint* r_rows [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant BeliefArg& arg [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.m_dim) return;
    uint d = arg.n_dim;
    uint topk = arg.aux;
    ulong dst_b = ulong(row) * ulong(d);
    ulong rr_b = ulong(row) * ulong(topk);
    for (uint c = tid; c < d; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < topk; ++k) {
            uint slot = r_rows[rr_b + ulong(k)];
            acc += src[ulong(slot) * ulong(d) + ulong(c)];
        }
        dst[dst_b + ulong(c)] += acc;
    }
}
