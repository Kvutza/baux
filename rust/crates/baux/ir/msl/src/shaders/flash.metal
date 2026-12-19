#ifdef FLASH_FWD_TOPS
    // Zero-spill Metal 4 FlashAttention parameterized by schedule (BM, BN, NSG, P_TY, RELAX_FP):
    // Direct `mode::multiply_accumulate` into O_tg eliminates S_tg bounces, cuts barriers from 6
    // to 2 per KV block, and fits single-pass D=128 in 22-28 KB SRAM for F16/BF16.
    threadgroup float S_tg[BM * BN];
    threadgroup P_TY P_tg[BM * BN];
    threadgroup float O_tg[BM * D_TILE];
    threadgroup float m_row[BM];
    threadgroup float l_row[BM];
    uint q0 = tg.x * BM;
    uint h = tg.y;
    uint D = D_DIM;
    uint SQ = SQ_DIM;
    uint SK = SK_DIM;
    if (q0 >= SQ) return;
    uint q_len = min(BM, SQ - q0);
    float scale_log2 = (SCALE_EXPR) * 1.4426950408889634f;
    uint i_last = q0 + q_len - 1u;
#if CAUSAL
    uint jmax_tile = ((int(i_last) + int(SK) - int(SQ) + 1) <= 0)
        ? 0u
        : min(SK, uint(int(i_last) + int(SK) - int(SQ) + 1));
#else
    uint jmax_tile = SK;
#endif
#if CANVAS
    uint j_full_lim = min((C0_DIM), ((int(q0) + int(SK) - int(SQ) + 1) <= 0)
        ? 0u
        : min(SK, uint(int(q0) + int(SK) - int(SQ) + 1)));
#elif CAUSAL
    uint j_full_lim = ((int(q0) + int(SK) - int(SQ) + 1) <= 0)
        ? 0u
        : min(SK, uint(int(q0) + int(SK) - int(SQ) + 1));
#else
    uint j_full_lim = SK;
#endif
    constexpr uint C_ITERS = BN / 32u;
    constexpr auto qk_desc = matmul2d_descriptor(
        BM, BN, int(dynamic_extent), false, true, RELAX_FP, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        BM, int(D_TILE), BN, false, false, RELAX_FP, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<NSG>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<NSG>> pv_op;
    for (uint d_blk = 0u; d_blk < D; d_blk += D_TILE) {
        uint d_span = min(D_TILE, D - d_blk);
        for (uint idx = tid; idx < BM * D_TILE; idx += T_THREADS) {
            O_tg[idx] = 0.0f;
        }
        if (tid < BM) {
            m_row[tid] = NEG_VAL;
            l_row[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j0 = 0u; j0 < jmax_tile; j0 += BN) {
            uint k_len = min(BN, jmax_tile - j0);
            bool full_unmasked = (q_len == BM) && (j0 + BN <= j_full_lim);
            {
                auto Q_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device Q_TY*>(Q_BUF + ulong(h) * SQ * D),
                    dextents<int32_t, 2>{int32_t(D), int32_t(SQ)});
                auto K_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device Q_TY*>(K_BUF + ulong(h) * SK * D),
                    dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                    S_tg, dextents<int32_t, 2>{int32_t(BN), int32_t(BM)});
                auto q_sl = Q_t.slice(0, int32_t(q0));
                auto k_sl = K_t.slice(0, int32_t(j0));
                auto s_reg = qk_op.template get_destination_cooperative_tensor<
                    decltype(q_sl), decltype(k_sl), float>();
                qk_op.run(q_sl, k_sl, s_reg);
                s_reg.store(S_t);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (full_unmasked) {
                for (uint r = sg; r < BM; r += uint(NSG)) {
                    float sv[C_ITERS];
                    float loc_m = NEG_VAL;
                    #pragma unroll
                    for (uint ci = 0u; ci < C_ITERS; ++ci) {
                        uint c = ci * 32u + lane;
                        sv[ci] = S_tg[r * BN + c] * scale_log2;
                        loc_m = max(loc_m, sv[ci]);
                    }
                    float row_max = simd_max(loc_m);
                    float m_old = m_row[r];
                    float m_new = max(m_old, row_max);
                    float alpha = (m_old == NEG_VAL) ? 0.0f : exp2(m_old - m_new);
                    float loc_s = 0.0f;
                    #pragma unroll
                    for (uint ci = 0u; ci < C_ITERS; ++ci) {
                        uint c = ci * 32u + lane;
                        float p = exp2(sv[ci] - m_new);
                        P_tg[r * BN + c] = P_TY(p);
                        loc_s += p;
                    }
                    float row_sum = simd_sum(loc_s);
                    if (lane == 0u) {
                        l_row[r] = fma(l_row[r], alpha, row_sum);
                        m_row[r] = m_new;
                    }
                    #pragma unroll
                    for (uint di = lane; di < D_TILE; di += 32u) {
                        O_tg[r * D_TILE + di] *= alpha;
                    }
                }
            } else {
                for (uint r = sg; r < BM; r += uint(NSG)) {
                    float sv[C_ITERS];
                    bool ok_c[C_ITERS];
                    float loc_m = NEG_VAL;
                    #pragma unroll
                    for (uint ci = 0u; ci < C_ITERS; ++ci) {
                        uint c = ci * 32u + lane;
                        bool ok = (r < q_len) && (c < k_len);
#if CANVAS
                        if (ok) {
                            uint qi = q0 + r;
                            int qa = int(qi) + int(SK) - int(SQ);
                            uint col = j0 + c;
                            if (qa < int(C0_DIM)) {
                                uint j_lim = (qa + 1 <= 0) ? 0u : min(SK, uint(qa + 1));
                                ok = col < j_lim;
                            } else {
                                ok = (col < (C0_DIM)) || (col == uint(qa));
                            }
                        }
#elif CAUSAL
                        if (ok) {
                            uint qi = q0 + r;
                            uint j_lim = ((int(qi) + int(SK) - int(SQ) + 1) <= 0)
                                ? 0u
                                : min(SK, uint(int(qi) + int(SK) - int(SQ) + 1));
                            ok = (j0 + c) < j_lim;
                        }
#endif
                        ok_c[ci] = ok;
                        sv[ci] = ok ? (S_tg[r * BN + c] * scale_log2) : NEG_VAL;
                        loc_m = max(loc_m, sv[ci]);
                    }
                    float row_max = simd_max(loc_m);
                    float m_old = m_row[r];
                    float m_new = max(m_old, row_max);
                    float alpha = (m_old == NEG_VAL) ? 0.0f : exp2(m_old - m_new);
                    float loc_s = 0.0f;
                    #pragma unroll
                    for (uint ci = 0u; ci < C_ITERS; ++ci) {
                        uint c = ci * 32u + lane;
                        float p = ok_c[ci] ? exp2(sv[ci] - m_new) : 0.0f;
                        P_tg[r * BN + c] = P_TY(p);
                        loc_s += p;
                    }
                    float row_sum = simd_sum(loc_s);
                    if (lane == 0u) {
                        l_row[r] = fma(l_row[r], alpha, row_sum);
                        m_row[r] = m_new;
                    }
                    float a_o = (r < q_len) ? alpha : 1.0f;
                    #pragma unroll
                    for (uint di = lane; di < D_TILE; di += 32u) {
                        O_tg[r * D_TILE + di] *= a_o;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto P_t = tensor<threadgroup P_TY, dextents<int32_t, 2>, tensor_inline>(
                    P_tg, dextents<int32_t, 2>{int32_t(BN), int32_t(BM)});
                auto V_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                    const_cast<device Q_TY*>(V_BUF + ulong(h) * SK * D),
                    dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                auto O_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                    O_tg, dextents<int32_t, 2>{int32_t(D_TILE), int32_t(BM)});
                auto v_sl = V_t.slice(int32_t(d_blk), int32_t(j0));
                pv_op.run(P_t, v_sl, O_t);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if HAS_LSE
        if (d_blk == 0u && tid < q_len) {
            float li = l_row[tid];
            float mi = m_row[tid];
            LSE_BUF[ulong(h) * SQ + q0 + tid] =
                (li > 0.0f) ? (mi + metal::log2(li)) : 1.0e30f;
        }
#endif
        for (uint idx = tid; idx < q_len * d_span; idx += T_THREADS) {
            uint r = idx / d_span;
            uint c = idx - r * d_span;
            float li = l_row[r];
            float inv = li > 0.0f ? 1.0f / li : 0.0f;
            OUT_BUF[(ulong(h) * SQ + q0 + r) * D + d_blk + c] = OUT_TY(O_tg[r * D_TILE + c] * inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

#ifdef FLASH_FWD
    threadgroup float sm[NSG];
    threadgroup float ps[T_THREADS];
    uint i = tg.x;
    uint h = tg.y;
    uint D = D_DIM;
    uint SQ = SQ_DIM;
    uint SK = SK_DIM;
    uint jmax = JMAX;
    float scale = SCALE_EXPR;
    ulong qb = (ulong(h) * SQ + i) * D;
    ulong kv = ulong(h) * SK * D;
    for (uint d0 = 0u; d0 < D; d0 += CH) {
        float m_i = NEG_VAL;
        float l_i = 0.0f;
        float acc[PER];
        for (uint x = 0u; x < PER; ++x) acc[x] = 0.0f;
        for (uint j0 = 0u; j0 < jmax; j0 += T_THREADS) {
            uint j = j0 + tid;
            bool ok = j < jmax;
#if CANVAS
            {
                int qa = int(i) + int(SK) - int(SQ);
                if (qa < int(C0_DIM)) {
                    ok = ok && (j <= uint(qa));
                } else {
                    ok = ok && ((j < (C0_DIM)) || (j == uint(qa)));
                }
            }
#endif
            float s = NEG_VAL;
            if (ok) {
                float dot = 0.0f;
                ulong kb = kv + ulong(j) * D;
                for (uint d = 0u; d < D; ++d) dot = fma(float(Q_BUF[qb + d]), float(K_BUF[kb + d]), dot);
                s = dot * scale;
            }
            float tm = simd_max(s);
            if (lane == 0) sm[sg] = tm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tm = sm[0];
            for (uint x = 1u; x < NSG; ++x) tm = max(tm, sm[x]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float m_new = max(m_i, tm);
            float p = ok ? exp(s - m_new) : 0.0f;
            ps[tid] = p;
            float ts = simd_sum(p);
            if (lane == 0) sm[sg] = ts;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ts = sm[0];
            for (uint x = 1u; x < NSG; ++x) ts += sm[x];
            float alpha = exp(m_i - m_new);
            l_i = l_i * alpha + ts;
            m_i = m_new;
            uint cnt = min(uint(T_THREADS), jmax - j0);
            for (uint x = 0u; x < PER; ++x) {
                uint d = d0 + tid + x * T_THREADS;
                if (d < D) {
                    float a = acc[x] * alpha;
                    for (uint jj = 0u; jj < cnt; ++jj) {
                        a = fma(ps[jj], float(V_BUF[kv + ulong(j0 + jj) * D + d]), a);
                    }
                    acc[x] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = l_i > 0.0f ? 1.0f / l_i : 0.0f;
#if HAS_LSE
        if (d0 == 0u) {
            LSE_BUF[ulong(h) * SQ + i] =
                (l_i > 0.0f) ? fma(m_i, 1.44269504f, metal::log2(l_i)) : 1.0e30f;
        }
#endif
        for (uint x = 0u; x < PER; ++x) {
            uint d = d0 + tid + x * T_THREADS;
            if (d < D) OUT_BUF[qb + d] = OUT_TY(acc[x] * inv);
        }
    }
}
#endif

#ifdef FLASH_PULL_DENSE_TOPS
    constexpr uint D_BLK = (sizeof(Q_TY) <= 2u) ? 64u : 32u;
    threadgroup float S_tg[32 * 32];
    threadgroup float dP_tg[32 * 32];
    threadgroup Q_TY P_tg[32 * 32];
    threadgroup Q_TY dS_tg[32 * 32];
    threadgroup float A_tg[32 * D_BLK];
    threadgroup float B_tg[32 * D_BLK];
    uint D = D_DIM;
    uint SQ = SQ_DIM;
    uint SK = SK_DIM;
    uint H = H_DIM;
    uint KVH = max(1u, KVH_DIM);
    float scale = SCALE_EXPR;
    float scale_log2 = scale * 1.4426950408889634f;
    constexpr auto mm32_desc = matmul2d_descriptor(
        32, 32, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto acc64_desc = matmul2d_descriptor(
        32, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply);
    matmul2d<mm32_desc, execution_simdgroups<NSG>> mm32_op;
    matmul2d<acc64_desc, execution_simdgroups<NSG>> acc64_op;
    if (tg.y == 0u) {
        uint q_tiles = (SQ + 31u) / 32u;
        if (tg.x >= H * q_tiles) return;
        uint h = tg.x / q_tiles;
        uint q0 = (tg.x - h * q_tiles) * 32u;
        uint q_len = min(32u, SQ - q0);
        uint kvh = (h * KVH) / max(1u, H);
        uint i_last = q0 + q_len - 1u;
#if CAUSAL
        uint jmax_tile = ((int(i_last) + int(SK) - int(SQ) + 1) <= 0)
            ? 0u
            : min(SK, uint(int(i_last) + int(SK) - int(SQ) + 1));
        uint j_full_lim = ((int(q0) + int(SK) - int(SQ) + 1) <= 0)
            ? 0u
            : min(SK, uint(int(q0) + int(SK) - int(SQ) + 1));
#else
        uint jmax_tile = SK;
        uint j_full_lim = SK;
#endif
#if CANVAS
        // Cap the unmasked fast path at the committed prefix: tiles at or
        // beyond C0_DIM contain canvas rows whose anti-leak cut is
        // per-element (see masked branch below).
        j_full_lim = min(j_full_lim, (C0_DIM));
#endif
        for (uint d_blk = 0u; d_blk < D; d_blk += D_BLK) {
            uint d_span = min(D_BLK, D - d_blk);
            for (uint idx = tid; idx < 32u * D_BLK; idx += T_THREADS) {
                A_tg[idx] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j0 = 0u; j0 < jmax_tile; j0 += 32u) {
                uint k_len = min(32u, jmax_tile - j0);
                bool full_unmasked = (q_len == 32u) && (j0 + 32u <= j_full_lim);
                {
                    auto Q_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device Q_TY*>(Q_BUF + ulong(h) * SQ * D), dextents<int32_t, 2>{int32_t(D), int32_t(SQ)});
                    auto K_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device Q_TY*>(K_BUF + ulong(kvh) * SK * D), dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                    auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                        S_tg, dextents<int32_t, 2>{32, 32});
                    auto q_sl = Q_t.slice(0, int32_t(q0));
                    auto k_sl = K_t.slice(0, int32_t(j0));
                    auto s_reg = mm32_op.get_destination_cooperative_tensor<
                        decltype(q_sl), decltype(k_sl), float>();
                    mm32_op.run(q_sl, k_sl, s_reg);
                    s_reg.store(S_t);
                }
                {
                    auto dO_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device Q_TY*>(DO_BUF + ulong(h) * SQ * D), dextents<int32_t, 2>{int32_t(D), int32_t(SQ)});
                    auto V_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device Q_TY*>(V_BUF + ulong(kvh) * SK * D), dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                    auto dP_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                        dP_tg, dextents<int32_t, 2>{32, 32});
                    auto do_sl = dO_t.slice(0, int32_t(q0));
                    auto v_sl = V_t.slice(0, int32_t(j0));
                    auto dp_reg = mm32_op.get_destination_cooperative_tensor<
                        decltype(do_sl), decltype(v_sl), float>();
                    mm32_op.run(do_sl, v_sl, dp_reg);
                    dp_reg.store(dP_t);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (full_unmasked) {
                    for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                        uint r = idx >> 5;
                        ulong iq = ulong(h) * SQ + (q0 + r);
                        float p = exp2(fma(S_tg[idx], scale_log2, -float(LSE_BUF[iq])));
                        dS_tg[idx] = Q_TY(p * (dP_tg[idx] - float(DDOT_BUF[iq])));
                    }
                } else {
                    for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                        uint r = idx >> 5;
                        uint c = idx & 31u;
                        float ds = 0.0f;
                        if (r < q_len && c < k_len) {
                            uint qi = q0 + r;
                            uint kj = j0 + c;
#if CANVAS
                            int qa = int(qi) + int(SK) - int(SQ);
                            bool ok = qa < int(C0_DIM) ? (kj <= uint(qa)) : ((kj < (C0_DIM)) || (kj == uint(qa)));
#elif CAUSAL
                            uint j_lim = ((int(qi) + int(SK) - int(SQ) + 1) <= 0)
                                ? 0u
                                : min(SK, uint(int(qi) + int(SK) - int(SQ) + 1));
                            bool ok = kj < j_lim;
#else
                            bool ok = true;
#endif
                            if (ok) {
                                ulong iq = ulong(h) * SQ + qi;
                                float p = exp2(fma(S_tg[idx], scale_log2, -float(LSE_BUF[iq])));
                                ds = p * (dP_tg[idx] - float(DDOT_BUF[iq]));
                            }
                        }
                        dS_tg[idx] = Q_TY(ds);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint d_sub = 0u; d_sub < d_span; d_sub += 32u) {
                    {
                        auto K_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(K_BUF + ulong(kvh) * SK * D), dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                        auto dS_t = tensor<threadgroup Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            dS_tg, dextents<int32_t, 2>{32, 32});
                        auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                            S_tg, dextents<int32_t, 2>{32, 32});
                        auto kd_sl = K_t.slice(int32_t(d_blk + d_sub), int32_t(j0));
                        auto a_reg = acc64_op.get_destination_cooperative_tensor<
                            decltype(dS_t), decltype(kd_sl), float>();
                        acc64_op.run(dS_t, kd_sl, a_reg);
                        a_reg.store(S_t);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                        uint r = idx >> 5;
                        uint c = idx & 31u;
                        A_tg[r * D_BLK + d_sub + c] += S_tg[idx];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            for (uint idx = tid; idx < q_len * d_span; idx += T_THREADS) {
                uint r = idx / d_span;
                uint c = idx - r * d_span;
                ulong qb = (ulong(h) * SQ + q0 + r) * D + d_blk + c;
                DQ_BUF[qb] = DQ_TY(A_tg[r * D_BLK + c] * scale);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint kv_tiles = (SK + 31u) / 32u;
        if (tg.x >= KVH * kv_tiles) return;
        uint kvh = tg.x / kv_tiles;
        uint k0 = (tg.x - kvh * kv_tiles) * 32u;
        uint k_len = min(32u, SK - k0);
        uint h_lo = (kvh * H + KVH - 1u) / KVH;
        uint h_hi = min(H, ((kvh + 1u) * H + KVH - 1u) / KVH);
#if CAUSAL
        uint qi_start_tile = ((int(k0) + int(SQ) - int(SK)) > 0)
            ? uint(int(k0) + int(SQ) - int(SK))
            : 0u;
        qi_start_tile = (qi_start_tile / 32u) * 32u;
        uint qi_full_start = ((int(k0 + k_len - 1u) + int(SQ) - int(SK)) > 0)
            ? uint(int(k0 + k_len - 1u) + int(SQ) - int(SK))
            : 0u;
#else
        uint qi_start_tile = 0u;
        uint qi_full_start = 0u;
#endif
#if CANVAS
        // K-tiles reaching canvas keys have no fully-visible query tile
        // (only diagonal queries see them): force the masked branch.
        if (k0 + k_len > (C0_DIM)) qi_full_start = SQ;
#endif
        for (uint d_blk = 0u; d_blk < D; d_blk += D_BLK) {
            uint d_span = min(D_BLK, D - d_blk);
            for (uint idx = tid; idx < 32u * D_BLK; idx += T_THREADS) {
                A_tg[idx] = 0.0f;
                B_tg[idx] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint h = h_lo; h < h_hi; ++h) {
                for (uint qi0 = qi_start_tile; qi0 < SQ; qi0 += 32u) {
                    uint q_len = min(32u, SQ - qi0);
                    bool full_unmasked = (k_len == 32u) && (q_len == 32u) && (qi0 >= qi_full_start);
                    {
                        auto K_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(K_BUF + ulong(kvh) * SK * D), dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                        auto Q_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(Q_BUF + ulong(h) * SQ * D), dextents<int32_t, 2>{int32_t(D), int32_t(SQ)});
                        auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                            S_tg, dextents<int32_t, 2>{32, 32});
                        auto k_sl = K_t.slice(0, int32_t(k0));
                        auto q_sl = Q_t.slice(0, int32_t(qi0));
                        auto s_reg = mm32_op.get_destination_cooperative_tensor<
                            decltype(k_sl), decltype(q_sl), float>();
                        mm32_op.run(k_sl, q_sl, s_reg);
                        s_reg.store(S_t);
                    }
                    {
                        auto V_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(V_BUF + ulong(kvh) * SK * D), dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                        auto dO_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(DO_BUF + ulong(h) * SQ * D), dextents<int32_t, 2>{int32_t(D), int32_t(SQ)});
                        auto dP_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                            dP_tg, dextents<int32_t, 2>{32, 32});
                        auto v_sl = V_t.slice(0, int32_t(k0));
                        auto do_sl = dO_t.slice(0, int32_t(qi0));
                        auto dp_reg = mm32_op.get_destination_cooperative_tensor<
                            decltype(v_sl), decltype(do_sl), float>();
                        mm32_op.run(v_sl, do_sl, dp_reg);
                        dp_reg.store(dP_t);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (full_unmasked) {
                        for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                            uint c = idx & 31u;
                            ulong iq = ulong(h) * SQ + (qi0 + c);
                            float p = exp2(fma(S_tg[idx], scale_log2, -float(LSE_BUF[iq])));
                            P_tg[idx] = Q_TY(p);
                            dS_tg[idx] = Q_TY(p * (dP_tg[idx] - float(DDOT_BUF[iq])));
                        }
                    } else {
                        for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                            uint r = idx >> 5;
                            uint c = idx & 31u;
                            float p = 0.0f;
                            float ds = 0.0f;
                            if (r < k_len && c < q_len) {
                                uint kj = k0 + r;
                                uint qi = qi0 + c;
#if CANVAS
                                int qa = int(qi) + int(SK) - int(SQ);
                                bool ok = qa < int(C0_DIM) ? (kj <= uint(qa)) : ((kj < (C0_DIM)) || (kj == uint(qa)));
#elif CAUSAL
                                uint j_lim = ((int(qi) + int(SK) - int(SQ) + 1) <= 0)
                                    ? 0u
                                    : min(SK, uint(int(qi) + int(SK) - int(SQ) + 1));
                                bool ok = kj < j_lim;
#else
                                bool ok = true;
#endif
                                if (ok) {
                                    ulong iq = ulong(h) * SQ + qi;
                                    p = exp2(fma(S_tg[idx], scale_log2, -float(LSE_BUF[iq])));
                                    ds = p * (dP_tg[idx] - float(DDOT_BUF[iq]));
                                }
                            }
                            P_tg[idx] = Q_TY(p);
                            dS_tg[idx] = Q_TY(ds);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint d_sub = 0u; d_sub < d_span; d_sub += 32u) {
                        {
                            auto Q_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                const_cast<device Q_TY*>(Q_BUF + ulong(h) * SQ * D), dextents<int32_t, 2>{int32_t(D), int32_t(SQ)});
                            auto dS_t = tensor<threadgroup Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                dS_tg, dextents<int32_t, 2>{32, 32});
                            auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                                S_tg, dextents<int32_t, 2>{32, 32});
                            auto qd_sl = Q_t.slice(int32_t(d_blk + d_sub), int32_t(qi0));
                            auto a_reg = acc64_op.get_destination_cooperative_tensor<
                                decltype(dS_t), decltype(qd_sl), float>();
                            acc64_op.run(dS_t, qd_sl, a_reg);
                            a_reg.store(S_t);
                        }
                        {
                            auto dO_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                const_cast<device Q_TY*>(DO_BUF + ulong(h) * SQ * D), dextents<int32_t, 2>{int32_t(D), int32_t(SQ)});
                            auto P_t = tensor<threadgroup Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                P_tg, dextents<int32_t, 2>{32, 32});
                            auto dP_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                                dP_tg, dextents<int32_t, 2>{32, 32});
                            auto dod_sl = dO_t.slice(int32_t(d_blk + d_sub), int32_t(qi0));
                            auto b_reg = acc64_op.get_destination_cooperative_tensor<
                                decltype(P_t), decltype(dod_sl), float>();
                            acc64_op.run(P_t, dod_sl, b_reg);
                            b_reg.store(dP_t);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                            uint r = idx >> 5;
                            uint c = idx & 31u;
                            uint oi = r * D_BLK + d_sub + c;
                            A_tg[oi] += S_tg[idx];
                            B_tg[oi] += dP_tg[idx];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            for (uint idx = tid; idx < k_len * d_span; idx += T_THREADS) {
                uint r = idx / d_span;
                uint c = idx - r * d_span;
                ulong kb = (ulong(kvh) * SK + k0 + r) * D + d_blk + c;
                DK_BUF[kb] = DK_TY(A_tg[r * D_BLK + c] * scale);
                DV_BUF[kb] = DV_TY(B_tg[r * D_BLK + c]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#endif

#ifdef FLASH_PULL_DENSE
    threadgroup float sm[NSG];
    threadgroup float ps[T_THREADS];
    uint D = D_DIM;
    uint SQ = SQ_DIM;
    uint SK = SK_DIM;
    uint H = H_DIM;
    uint KVH = max(1u, KVH_DIM);
    float scale = SCALE_EXPR;
    float scale_log2 = scale * 1.44269504f;
    if (tg.y == 0u) {
        uint idx_q = tg.x;
        if (idx_q >= H * SQ) return;
        uint h = idx_q / SQ;
        uint qi = idx_q - h * SQ;
        uint kvh = (h * KVH) / max(1u, H);
        uint j_lim = JLIM;
        float lse_i = float(LSE_BUF[idx_q]);
        float d_i = float(DDOT_BUF[idx_q]);
        ulong qb = (ulong(h) * SQ + qi) * D;
        ulong kv = ulong(kvh) * SK * D;
        for (uint d0 = 0u; d0 < D; d0 += CH) {
            float acc[PER];
            #pragma unroll
            for (uint x = 0u; x < PER; ++x) acc[x] = 0.0f;
            for (uint j0 = 0u; j0 < j_lim; j0 += T_THREADS) {
                uint j = j0 + tid;
                float ds = 0.0f;
                bool ok = j < j_lim;
#if CANVAS
                {
                    int qa = int(qi) + int(SK) - int(SQ);
                    ok = ok && (qa < int(C0_DIM) ? (j <= uint(qa)) : ((j < (C0_DIM)) || (j == uint(qa))));
                }
#endif
                if (ok) {
                    float dot = 0.0f;
                    float dp = 0.0f;
                    ulong kb = kv + ulong(j) * D;
                    for (uint d = 0u; d < D; ++d) {
                        dot = fma(float(Q_BUF[qb + d]), float(K_BUF[kb + d]), dot);
                        dp = fma(float(DO_BUF[qb + d]), float(V_BUF[kb + d]), dp);
                    }
                    float p = exp2(dot * scale_log2 - lse_i);
                    ds = p * (dp - d_i);
                }
                ps[tid] = ds;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint cnt_t = min(uint(T_THREADS), j_lim - j0);
                #pragma unroll
                for (uint x = 0u; x < PER; ++x) {
                    uint d = d0 + tid + x * T_THREADS;
                    if (d < D) {
                        float a = acc[x];
                        for (uint jj = 0u; jj < cnt_t; ++jj) {
                            a = fma(ps[jj], float(K_BUF[kv + ulong(j0 + jj) * D + d]), a);
                        }
                        acc[x] = a;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            #pragma unroll
            for (uint x = 0u; x < PER; ++x) {
                uint d = d0 + tid + x * T_THREADS;
                if (d < D) DQ_BUF[qb + d] = DQ_TY(acc[x] * scale);
            }
        }
    } else {
        uint idx_kv = tg.x;
        if (idx_kv >= KVH * SK) return;
        uint kvh = idx_kv / SK;
        uint kj = idx_kv - kvh * SK;
        ulong kv_off = (ulong(kvh) * SK + kj) * D;
        uint h_lo = (kvh * H + KVH - 1u) / KVH;
        uint h_hi = min(H, ((kvh + 1u) * H + KVH - 1u) / KVH);
        uint qi_start = QISTART;
        for (uint d0 = 0u; d0 < D; d0 += CH) {
            float dk[PER];
            float dv[PER];
            #pragma unroll
            for (uint x = 0u; x < PER; ++x) { dk[x] = 0.0f; dv[x] = 0.0f; }
            for (uint h = h_lo; h < h_hi; ++h) {
                for (uint qi = qi_start; qi < SQ; ++qi) {
                    ulong idx_q = ulong(h) * SQ + qi;
                    ulong qb = idx_q * D;
                    float lse_i = float(LSE_BUF[idx_q]);
                    float d_i = float(DDOT_BUF[idx_q]);
                    float p_qk = 0.0f;
                    float p_ov = 0.0f;
                    for (uint d = tid; d < D; d += T_THREADS) {
                        p_qk = fma(float(Q_BUF[qb + d]), float(K_BUF[kv_off + d]), p_qk);
                        p_ov = fma(float(DO_BUF[qb + d]), float(V_BUF[kv_off + d]), p_ov);
                    }
                    p_qk = simd_sum(p_qk);
                    if (lane == 0u) sm[sg] = p_qk;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float s_tgt = sm[0];
                    for (uint x = 1u; x < NSG; ++x) s_tgt += sm[x];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    p_ov = simd_sum(p_ov);
                    if (lane == 0u) sm[sg] = p_ov;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float dp_tgt = sm[0];
                    for (uint x = 1u; x < NSG; ++x) dp_tgt += sm[x];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float p_t = exp2(s_tgt * scale_log2 - lse_i);
#if CANVAS
                    if (kj >= (C0_DIM) && int(qi) != int(kj) + int(SQ) - int(SK)) p_t = 0.0f;
#endif
                    float w_k = p_t * (dp_tgt - d_i);
                    #pragma unroll
                    for (uint x = 0u; x < PER; ++x) {
                        uint d = d0 + tid + x * T_THREADS;
                        if (d < D) {
                            dk[x] = fma(w_k, float(Q_BUF[qb + d]), dk[x]);
                            dv[x] = fma(p_t, float(DO_BUF[qb + d]), dv[x]);
                        }
                    }
                }
            }
            #pragma unroll
            for (uint x = 0u; x < PER; ++x) {
                uint d = d0 + tid + x * T_THREADS;
                if (d < D) {
                    DK_BUF[kv_off + d] = DK_TY(dk[x] * scale);
                    DV_BUF[kv_off + d] = DV_TY(dv[x]);
                }
            }
        }
    }
}
#endif

#undef FLASH_FWD_TOPS
#undef FLASH_PULL_DENSE_TOPS
#undef FLASH_FWD
#undef FLASH_PULL_DENSE
#undef BM
#undef BN
#undef D_TILE
#undef P_TY
#undef RELAX_FP
#undef CAUSAL
#undef CANVAS
#undef C0_DIM
#undef Q_TY
#undef NSG
#undef T_THREADS
#undef PER
#undef CH
#undef D_DIM
#undef SQ_DIM
#undef SK_DIM
#undef H_DIM
#undef KVH_DIM
#undef JMAX
#undef JLIM
#undef QISTART
#undef SCALE_EXPR
#undef NEG_VAL
#undef HAS_LSE
#undef Q_BUF
#undef K_BUF
#undef V_BUF
#undef OUT_BUF
#undef LSE_BUF
#undef DO_BUF
#undef DDOT_BUF
#undef DQ_BUF
#undef DK_BUF
#undef DV_BUF
#undef OUT_TY
#undef DQ_TY
#undef DK_TY
#undef DV_TY
