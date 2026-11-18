    if (b >= @B@) return;
    uint d = min(@D@, 32u);
    if (d == 0u) return;
    ulong base = ulong(b) * ulong(d) * ulong(d);
    threadgroup float sm_s[1024];
    threadgroup float sm_q[1024];
    threadgroup float sm_a[1024];
    threadgroup float sm_t[1024];
    threadgroup float sm_red[16];
    uint r = tid >> 2;
    uint c0 = (tid & 3u) * 8u;
    float r_abs = 0.0f;
    float r_sq = 0.0f;
    float r_diag = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        uint c = c0 + k;
        float v = 0.0f;
        if (r < d && c < d) {
            v = 0.5f * (@G@[base + ulong(r) * d + c] + @G@[base + ulong(c) * d + r]);
            if (!isfinite(v)) v = (r == c) ? 1.0f : 0.0f;
            r_abs += fabs(v);
            r_sq = fma(v, v, r_sq);
            if (r == c) r_diag = max(v, 0.0f);
        }
        sm_s[r * 32u + c] = v;
    }
    r_abs += simd_shuffle_xor(r_abs, 1u);
    r_abs += simd_shuffle_xor(r_abs, 2u);
    float row_l1 = ((lane & 3u) == 0u && r < d) ? r_abs : 0.0f;
    float sg_tr = simd_sum(r_diag);
    float sg_inf = simd_max(row_l1);
    float sg_sq = simd_sum(r_sq);
    if (lane == 0u) {
        sm_red[sg] = sg_tr;
        sm_red[4u + sg] = sg_inf;
        sm_red[8u + sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tr = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
        float inf_g = max(max(sm_red[4], sm_red[5]), max(sm_red[6], sm_red[7]));
        float sq_g = sm_red[8] + sm_red[9] + sm_red[10] + sm_red[11];
        float df = float(d);
        float scale = (inf_g > 1.0e-24f) ? inf_g : 1.0f;
        float inv_s = 1.0f / scale;
        float tr_s = tr * inv_s;
        float inf_s = inf_g * inv_s;
        float sq_s = sq_g * inv_s * inv_s;
        float tau = max(@RIDGE@ * (tr_s / df), 1.0e-9f);
        float u_inf = inf_s + tau;
        float u_frob = sqrt(max(sq_s + 2.0f * tau * tr_s + df * tau * tau, 0.0f));
        float u0 = max(min(u_inf, u_frob), 1.0e-12f);
        sm_red[0] = tau;
        sm_red[1] = rsqrt(u0);
        sm_red[2] = inv_s;
        sm_red[3] = rsqrt(scale);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tau = sm_red[0];
    float q0 = sm_red[1];
    float inv_s = sm_red[2];
    float rsqrt_s = sm_red[3];
    for (uint k = 0u; k < 8u; ++k) {
        uint c = c0 + k;
        if (r < d && c < d) {
            sm_s[r * 32u + c] *= inv_s;
        }
        if (r == c) {
            if (r < d) {
                sm_s[r * 32u + c] += tau;
                sm_q[r * 32u + c] = q0;
            } else {
                sm_s[r * 32u + c] = 1.0f;
                sm_q[r * 32u + c] = 1.0f;
            }
        } else {
            sm_q[r * 32u + c] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row0 = sg * 8u;
    uint n_steps = @STEPS@;
    for (uint step = 0u; step < n_steps; ++step) {
        simdgroup_float8x8 c0m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c1m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c2m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c3m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, sm_q + row0 * 32u + kk, 32u);
            simdgroup_load(mb, sm_s + kk * 32u + 0u, 32u);
            simdgroup_multiply_accumulate(c0m, ma, mb, c0m);
            simdgroup_load(mb, sm_s + kk * 32u + 8u, 32u);
            simdgroup_multiply_accumulate(c1m, ma, mb, c1m);
            simdgroup_load(mb, sm_s + kk * 32u + 16u, 32u);
            simdgroup_multiply_accumulate(c2m, ma, mb, c2m);
            simdgroup_load(mb, sm_s + kk * 32u + 24u, 32u);
            simdgroup_multiply_accumulate(c3m, ma, mb, c3m);
        }
        simdgroup_store(c0m, sm_t + row0 * 32u + 0u, 32u);
        simdgroup_store(c1m, sm_t + row0 * 32u + 8u, 32u);
        simdgroup_store(c2m, sm_t + row0 * 32u + 16u, 32u);
        simdgroup_store(c3m, sm_t + row0 * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c1m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c2m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c3m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, sm_t + row0 * 32u + kk, 32u);
            simdgroup_load(mb, sm_q + 0u * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c0m, ma, mb, c0m);
            simdgroup_load(mb, sm_q + 8u * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c1m, ma, mb, c1m);
            simdgroup_load(mb, sm_q + 16u * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c2m, ma, mb, c2m);
            simdgroup_load(mb, sm_q + 24u * 32u + kk, 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(c3m, ma, mb, c3m);
        }
        simdgroup_store(c0m, sm_a + row0 * 32u + 0u, 32u);
        simdgroup_store(c1m, sm_a + row0 * 32u + 8u, 32u);
        simdgroup_store(c2m, sm_a + row0 * 32u + 16u, 32u);
        simdgroup_store(c3m, sm_a + row0 * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float a_abs = 0.0f;
        float a_sq = 0.0f;
        float e_sq = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uint c = c0 + k;
            float sv = 0.5f * (sm_a[r * 32u + c] + sm_a[c * 32u + r]);
            sm_t[r * 32u + c] = sv;
            if (r < d && c < d) {
                a_abs += fabs(sv);
                a_sq = fma(sv, sv, a_sq);
                float ev = sv - ((r == c) ? 1.0f : 0.0f);
                e_sq = fma(ev, ev, e_sq);
            }
        }
        a_abs += simd_shuffle_xor(a_abs, 1u);
        a_abs += simd_shuffle_xor(a_abs, 2u);
        float a_l1 = ((lane & 3u) == 0u && r < d) ? a_abs : 0.0f;
        float sg_ainf = simd_max(a_l1);
        float sg_asq = simd_sum(a_sq);
        float sg_esq = simd_sum(e_sq);
        if (lane == 0u) {
            sm_red[sg] = sg_ainf;
            sm_red[4u + sg] = sg_asq;
            sm_red[8u + sg] = sg_esq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float ainf = max(max(sm_red[0], sm_red[1]), max(sm_red[2], sm_red[3]));
            float asq = sm_red[4] + sm_red[5] + sm_red[6] + sm_red[7];
            float esq = sm_red[8] + sm_red[9] + sm_red[10] + sm_red[11];
            float ef = sqrt(max(esq, 0.0f));
            float ub = min(ainf, min(sqrt(max(asq, 0.0f)), 1.0f + ef));
            float eta = (isfinite(ainf) && isfinite(asq) && isfinite(esq)) ? (0.5f / max(1.0f, ub)) : 0.0f;
            float rms = ef * rsqrt(float(d));
            sm_red[0] = eta;
            sm_red[1] = (rms <= @TOL@ && @TOL@ > 0.0f) ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm_red[1] > 0.5f) break;
        float eta = sm_red[0];
        for (uint k = 0u; k < 8u; ++k) {
            uint c = c0 + k;
            float eye = (r == c) ? 1.0f : 0.0f;
            float mv = eye - eta * (sm_t[r * 32u + c] - eye);
            sm_a[r * 32u + c] = isfinite(mv) ? mv : eye;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c1m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c2m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c3m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, sm_a + row0 * 32u + kk, 32u);
            simdgroup_load(mb, sm_q + kk * 32u + 0u, 32u);
            simdgroup_multiply_accumulate(c0m, ma, mb, c0m);
            simdgroup_load(mb, sm_q + kk * 32u + 8u, 32u);
            simdgroup_multiply_accumulate(c1m, ma, mb, c1m);
            simdgroup_load(mb, sm_q + kk * 32u + 16u, 32u);
            simdgroup_multiply_accumulate(c2m, ma, mb, c2m);
            simdgroup_load(mb, sm_q + kk * 32u + 24u, 32u);
            simdgroup_multiply_accumulate(c3m, ma, mb, c3m);
        }
        simdgroup_store(c0m, sm_t + row0 * 32u + 0u, 32u);
        simdgroup_store(c1m, sm_t + row0 * 32u + 8u, 32u);
        simdgroup_store(c2m, sm_t + row0 * 32u + 16u, 32u);
        simdgroup_store(c3m, sm_t + row0 * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 8u; ++k) {
            uint c = c0 + k;
            float qv = sm_t[r * 32u + c];
            if (isfinite(qv)) sm_q[r * 32u + c] = qv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        simdgroup_float8x8 c0m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c1m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c2m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 c3m = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, sm_q + kk * 32u + row0, 32u, ulong2(0, 0), true);
            simdgroup_load(mb, sm_q + kk * 32u + 0u, 32u);
            simdgroup_multiply_accumulate(c0m, ma, mb, c0m);
            simdgroup_load(mb, sm_q + kk * 32u + 8u, 32u);
            simdgroup_multiply_accumulate(c1m, ma, mb, c1m);
            simdgroup_load(mb, sm_q + kk * 32u + 16u, 32u);
            simdgroup_multiply_accumulate(c2m, ma, mb, c2m);
            simdgroup_load(mb, sm_q + kk * 32u + 24u, 32u);
            simdgroup_multiply_accumulate(c3m, ma, mb, c3m);
        }
        simdgroup_store(c0m, sm_t + row0 * 32u + 0u, 32u);
        simdgroup_store(c1m, sm_t + row0 * 32u + 8u, 32u);
        simdgroup_store(c2m, sm_t + row0 * 32u + 16u, 32u);
        simdgroup_store(c3m, sm_t + row0 * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (r < d) {
        for (uint k = 0u; k < 8u; ++k) {
            uint c = c0 + k;
            if (c < d) {
                @Q@[base + ulong(r) * d + c] = sm_q[r * 32u + c] * rsqrt_s;
                @INV@[base + ulong(r) * d + c] = sm_t[r * 32u + c] * inv_s;
            }
        }
    }
}
