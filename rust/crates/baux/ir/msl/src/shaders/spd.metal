    uint d = min(@D@, 32u);
    if (d == 0u) return;
    threadgroup float sm_s[1024];
    threadgroup float sm_q[1024];
    threadgroup float sm_a[1024];
    threadgroup float sm_t[1024];
    threadgroup float sm_red[16];
    if (d <= 16u) {
        uint mb = b * 4u + sg;
        if (mb >= @B@) return;
        ulong base = ulong(mb) * ulong(d) * ulong(d);
        threadgroup float* ms = sm_s + sg * 256u;
        threadgroup float* mq = sm_q + sg * 256u;
        threadgroup float* ma = sm_a + sg * 256u;
        threadgroup float* mt = sm_t + sg * 256u;
        uint lr = lane >> 1;
        uint lc0 = (lane & 1u) * 8u;
        float r_abs = 0.0f;
        float r_sq = 0.0f;
        float r_diag = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            uint c = lc0 + k;
            float v = 0.0f;
            if (lr < d && c < d) {
                v = 0.5f * (@G@[base + ulong(lr) * d + c] + @G@[base + ulong(c) * d + lr]);
                if (!isfinite(v)) v = (lr == c) ? 1.0f : 0.0f;
                r_abs += fabs(v);
                r_sq = fma(v, v, r_sq);
                if (lr == c) r_diag = max(v, 0.0f);
            }
            ms[lr * 16u + c] = v;
        }
        r_abs += simd_shuffle_xor(r_abs, 1u);
        float row_l1 = ((lane & 1u) == 0u && lr < d) ? r_abs : 0.0f;
        float tr = simd_sum(r_diag);
        float inf_g = simd_max(row_l1);
        float sq_g = simd_sum(r_sq);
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
        float q0 = rsqrt(u0);
        float rsqrt_s = rsqrt(scale);
        for (uint k = 0u; k < 8u; ++k) {
            uint c = lc0 + k;
            if (lr < d && c < d) {
                ms[lr * 16u + c] *= inv_s;
            }
            if (lr == c) {
                if (lr < d) {
                    ms[lr * 16u + c] += tau;
                    mq[lr * 16u + c] = q0;
                } else {
                    ms[lr * 16u + c] = 1.0f;
                    mq[lr * 16u + c] = 1.0f;
                }
            } else {
                mq[lr * 16u + c] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint n_steps = @STEPS@;
        for (uint step = 0u; step < n_steps; ++step) {
            simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, mq + 0u * 16u + kk, 16u);
                simdgroup_load(a1, mq + 8u * 16u + kk, 16u);
                simdgroup_load(b0, ms + kk * 16u + 0u, 16u);
                simdgroup_load(b1, ms + kk * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            simdgroup_store(c00, mt + 0u * 16u + 0u, 16u);
            simdgroup_store(c01, mt + 0u * 16u + 8u, 16u);
            simdgroup_store(c10, mt + 8u * 16u + 0u, 16u);
            simdgroup_store(c11, mt + 8u * 16u + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, mt + 0u * 16u + kk, 16u);
                simdgroup_load(a1, mt + 8u * 16u + kk, 16u);
                simdgroup_load(b0, mq + 0u * 16u + kk, 16u, ulong2(0, 0), true);
                simdgroup_load(b1, mq + 8u * 16u + kk, 16u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            simdgroup_store(c00, ma + 0u * 16u + 0u, 16u);
            simdgroup_store(c01, ma + 0u * 16u + 8u, 16u);
            simdgroup_store(c10, ma + 8u * 16u + 0u, 16u);
            simdgroup_store(c11, ma + 8u * 16u + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float a_abs = 0.0f;
            float a_sq = 0.0f;
            float e_sq = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint c = lc0 + k;
                float sv = 0.5f * (ma[lr * 16u + c] + ma[c * 16u + lr]);
                mt[lr * 16u + c] = sv;
                if (lr < d && c < d) {
                    a_abs += fabs(sv);
                    a_sq = fma(sv, sv, a_sq);
                    float ev = sv - ((lr == c) ? 1.0f : 0.0f);
                    e_sq = fma(ev, ev, e_sq);
                }
            }
            a_abs += simd_shuffle_xor(a_abs, 1u);
            float a_l1 = ((lane & 1u) == 0u && lr < d) ? a_abs : 0.0f;
            float ainf = simd_max(a_l1);
            float asq = simd_sum(a_sq);
            float esq = simd_sum(e_sq);
            float ef = sqrt(max(esq, 0.0f));
            float ub = min(ainf, min(sqrt(max(asq, 0.0f)), 1.0f + ef));
            float eta = (isfinite(ainf) && isfinite(asq) && isfinite(esq)) ? (0.5f / max(1.0f, ub)) : 0.0f;
            float rms = ef * rsqrt(df);
            if (rms <= @TOL@ && @TOL@ > 0.0f) break;
            for (uint k = 0u; k < 8u; ++k) {
                uint c = lc0 + k;
                float eye = (lr == c) ? 1.0f : 0.0f;
                float mv = eye - eta * (mt[lr * 16u + c] - eye);
                ma[lr * 16u + c] = isfinite(mv) ? mv : eye;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, ma + 0u * 16u + kk, 16u);
                simdgroup_load(a1, ma + 8u * 16u + kk, 16u);
                simdgroup_load(b0, mq + kk * 16u + 0u, 16u);
                simdgroup_load(b1, mq + kk * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            simdgroup_store(c00, mt + 0u * 16u + 0u, 16u);
            simdgroup_store(c01, mt + 0u * 16u + 8u, 16u);
            simdgroup_store(c10, mt + 8u * 16u + 0u, 16u);
            simdgroup_store(c11, mt + 8u * 16u + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0u; k < 8u; ++k) {
                uint c = lc0 + k;
                float qv = mt[lr * 16u + c];
                if (isfinite(qv)) mq[lr * 16u + c] = qv;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, mq + kk * 16u + 0u, 16u, ulong2(0, 0), true);
                simdgroup_load(a1, mq + kk * 16u + 8u, 16u, ulong2(0, 0), true);
                simdgroup_load(b0, mq + kk * 16u + 0u, 16u);
                simdgroup_load(b1, mq + kk * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(c00, a0, b0, c00);
                simdgroup_multiply_accumulate(c01, a0, b1, c01);
                simdgroup_multiply_accumulate(c10, a1, b0, c10);
                simdgroup_multiply_accumulate(c11, a1, b1, c11);
            }
            simdgroup_store(c00, mt + 0u * 16u + 0u, 16u);
            simdgroup_store(c01, mt + 0u * 16u + 8u, 16u);
            simdgroup_store(c10, mt + 8u * 16u + 0u, 16u);
            simdgroup_store(c11, mt + 8u * 16u + 8u, 16u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lr < d) {
            for (uint k = 0u; k < 8u; ++k) {
                uint c = lc0 + k;
                if (c < d) {
                    @Q@[base + ulong(lr) * d + c] = mq[lr * 16u + c] * rsqrt_s;
                    @INV@[base + ulong(lr) * d + c] = mt[lr * 16u + c] * inv_s;
                }
            }
        }
        return;
    }
    if (b >= @B@) return;
    ulong base = ulong(b) * ulong(d) * ulong(d);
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
