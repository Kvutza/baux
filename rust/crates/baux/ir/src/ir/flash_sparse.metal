#ifdef FLASH_SPARSE_TOPS
    // Zero-spill Metal 4 TensorOps (`32x32` matmul2d) block-sparse GQA forward
    // (requires `BS >= 32` and `BS % 32 == 0`, enforced by `use_tensorops` lowering).
    threadgroup float S_tg[32 * 32];
    threadgroup Q_TY P_tg[32 * 32];
    threadgroup float O_tg[32 * 64];
    threadgroup float m_row[32];
    threadgroup float l_row[32];
    threadgroup float alpha_row[32];
    uint q0 = tg.x * 32u;
    uint h = tg.y;
    uint D = @D@; uint SQ = @SQ@; uint SK = @SK@;
    uint H = @H@; uint KVH = max(1u, @KVH@);
    uint BS = max(32u, @BS@); uint SELK = @SELK@;
    if (q0 >= SQ) return;
    uint q_len = min(32u, SQ - q0);
    uint kvh = (h * KVH) / max(1u, H);
    uint q_blk = q0 / BS;
    uint cnt_b = min(@CNT@[q_blk], SELK);
    float scale_log2 = (@SCALE@) * 1.4426950408889634f;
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
    if (@CANVAS@ != 0u) {
        j_full_lim = min((@C0@), j_full_lim);
    }
    constexpr auto qk_desc = matmul2d_descriptor(
        32, 32, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        32, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<@NSG@>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<@NSG@>> pv_op;
    for (uint d_blk = 0u; d_blk < D; d_blk += 64u) {
        uint d_span = min(64u, D - d_blk);
        if (tid < 32u) {
            m_row[tid] = @NEG@;
            l_row[tid] = 0.0f;
            alpha_row[tid] = 1.0f;
        }
        for (uint idx = tid; idx < 32u * 64u; idx += @T@u) {
            O_tg[idx] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sb = 0u; sb < cnt_b; ++sb) {
            uint blk = @SEL@[ulong(q_blk) * SELK + sb];
            uint b_start = blk * BS;
            if (b_start >= jmax_tile) continue;
            uint b_end = min(b_start + BS, jmax_tile);
            for (uint j0 = b_start; j0 < b_end; j0 += 32u) {
                uint k_len = min(32u, b_end - j0);
                bool full_unmasked = (q_len == 32u) && (k_len == 32u) && (j0 + 32u <= j_full_lim);
                {
                    auto Q_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device Q_TY*>(@Q@ + ulong(h) * SQ * D),
                        dextents<int32_t, 2>{int32_t(D), int32_t(SQ)});
                    auto K_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                        const_cast<device Q_TY*>(@K@ + ulong(kvh) * SK * D),
                        dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                    auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                        S_tg, dextents<int32_t, 2>{32, 32});
                    auto q_sl = Q_t.slice(0, int32_t(q0));
                    auto k_sl = K_t.slice(0, int32_t(j0));
                    auto s_reg = qk_op.get_destination_cooperative_tensor<
                        decltype(q_sl), decltype(k_sl), float>();
                    qk_op.run(q_sl, k_sl, s_reg);
                    s_reg.store(S_t);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (full_unmasked) {
                    for (uint r = sg; r < 32u; r += uint(@NSG@)) {
                        float sv = S_tg[r * 32u + lane] * scale_log2;
                        float row_max = simd_max(sv);
                        float m_old = m_row[r];
                        float m_new = max(m_old, row_max);
                        float alpha = (m_old == @NEG@) ? 0.0f : exp2(m_old - m_new);
                        float p = exp2(sv - m_new);
                        P_tg[r * 32u + lane] = Q_TY(p);
                        float row_sum = simd_sum(p);
                        if (lane == 0u) {
                            l_row[r] = fma(l_row[r], alpha, row_sum);
                            m_row[r] = m_new;
                            alpha_row[r] = alpha;
                        }
                    }
                } else {
                    for (uint r = sg; r < 32u; r += uint(@NSG@)) {
                        bool ok = (r < q_len) && (lane < k_len);
                        if (ok) {
                            uint qi = q0 + r;
                            uint col = j0 + lane;
                            if (@CANVAS@ != 0u) {
                                int qa = int(qi) + int(SK) - int(SQ);
                                if (qa < int(@C0@)) {
                                    uint jl = (qa + 1 <= 0) ? 0u : min(SK, uint(qa + 1));
                                    ok = col < jl;
                                } else {
                                    ok = (col < (@C0@)) || (col == uint(qa));
                                }
                            } else {
#if CAUSAL
                                uint jl = ((int(qi) + int(SK) - int(SQ) + 1) <= 0)
                                    ? 0u
                                    : min(SK, uint(int(qi) + int(SK) - int(SQ) + 1));
                                ok = col < jl;
#endif
                            }
                        }
                        float sv = ok ? (S_tg[r * 32u + lane] * scale_log2) : @NEG@;
                        float row_max = simd_max(sv);
                        float m_old = m_row[r];
                        float m_new = max(m_old, row_max);
                        float alpha = (m_old == @NEG@) ? 0.0f : exp2(m_old - m_new);
                        float p = ok ? exp2(sv - m_new) : 0.0f;
                        P_tg[r * 32u + lane] = Q_TY(p);
                        float row_sum = simd_sum(p);
                        if (lane == 0u) {
                            l_row[r] = fma(l_row[r], alpha, row_sum);
                            m_row[r] = m_new;
                            alpha_row[r] = (r < q_len) ? alpha : 1.0f;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint d_sub = 0u; d_sub < d_span; d_sub += 32u) {
                    {
                        auto V_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(@V@ + ulong(kvh) * SK * D),
                            dextents<int32_t, 2>{int32_t(D), int32_t(SK)});
                        auto P_t = tensor<threadgroup Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            P_tg, dextents<int32_t, 2>{32, 32});
                        auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                            S_tg, dextents<int32_t, 2>{32, 32});
                        auto v_sl = V_t.slice(int32_t(d_blk + d_sub), int32_t(j0));
                        auto o_reg = pv_op.get_destination_cooperative_tensor<
                            decltype(P_t), decltype(v_sl), float>();
                        pv_op.run(P_t, v_sl, o_reg);
                        o_reg.store(S_t);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint idx = tid; idx < 32u * 32u; idx += @T@u) {
                        uint r = idx >> 5;
                        uint c = idx & 31u;
                        uint oi = r * 64u + d_sub + c;
                        O_tg[oi] = fma(O_tg[oi], alpha_row[r], S_tg[idx]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
#ifdef SPARSE_LSE_BUF
        if (d_blk == 0u && tid < q_len) {
            float li = l_row[tid];
            float mi = m_row[tid];
            SPARSE_LSE_BUF[ulong(h) * SQ + q0 + tid] =
                (li > 0.0f) ? (mi + metal::log2(li)) : 1.0e30f;
        }
#endif
        for (uint idx = tid; idx < q_len * d_span; idx += @T@u) {
            uint r = idx / d_span;
            uint c = idx - r * d_span;
            float li = l_row[r];
            float inv = li > 0.0f ? 1.0f / li : 0.0f;
            ulong ob = (ulong(h) * SQ + q0 + r) * D + d_blk + c;
            @OUT@[ob] = @OTY@(O_tg[r * 64u + c] * inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#else
    threadgroup float sm[@NSG@];
    threadgroup float ps[@T@];
    uint i = tg.x; uint h = tg.y;
    uint D = @D@; uint SQ = @SQ@; uint SK = @SK@;
    uint H = @H@; uint KVH = max(1u, @KVH@);
    uint BS = max(1u, @BS@); uint SELK = @SELK@;
    uint kvh = (h * KVH) / max(1u, H);
    uint q_blk = i / BS;
    uint cnt_b = min(@CNT@[q_blk], SELK);
    uint j_lim = @JLIM@;
    float scale_log2 = (@SCALE@) * 1.44269504f;
    ulong qb = (ulong(h) * SQ + i) * D;
    ulong kv = ulong(kvh) * SK * D;
    for (uint d0 = 0u; d0 < D; d0 += @CH@u) {
        float m_i = @NEG@; float l_i = 0.0f;
        float acc[@PER@];
        for (uint x = 0u; x < @PER@u; ++x) acc[x] = 0.0f;
        for (uint sb = 0u; sb < cnt_b; ++sb) {
            uint blk = @SEL@[ulong(q_blk) * SELK + sb];
            uint b_start = blk * BS;
            if (b_start >= j_lim) continue;
            uint b_end = min(b_start + BS, j_lim);
            for (uint j0 = b_start; j0 < b_end; j0 += @T@u) {
                uint j = j0 + tid;
                bool ok = j < b_end;
                if (@CANVAS@ != 0u) {
                    int qa = int(i) + int(SK) - int(SQ);
                    ok = ok && (qa < int(@C0@) ? (j <= uint(qa)) : ((j < (@C0@)) || (j == uint(qa))));
                }
                float s = @NEG@;
                if (ok) {
                    float dot = 0.0f;
                    ulong kb = kv + ulong(j) * D;
                    for (uint d = 0u; d < D; ++d) dot = fma(float(@Q@[qb + d]), float(@K@[kb + d]), dot);
                    s = dot * scale_log2;
                }
                float tm = simd_max(s);
                if (lane == 0u) sm[sg] = tm;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tm = sm[0];
                for (uint x = 1u; x < @NSG@u; ++x) tm = max(tm, sm[x]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float m_new = max(m_i, tm);
                float p = ok ? fast::exp2(s - m_new) : 0.0f;
                ps[tid] = p;
                float ts = simd_sum(p);
                if (lane == 0u) sm[sg] = ts;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ts = sm[0];
                for (uint x = 1u; x < @NSG@u; ++x) ts += sm[x];
                float alpha = (m_i == @NEG@) ? 0.0f : fast::exp2(m_i - m_new);
                l_i = l_i * alpha + ts;
                m_i = m_new;
                uint cnt_t = min(@T@u, b_end - j0);
                for (uint x = 0u; x < @PER@u; ++x) {
                    uint d = d0 + tid + x * @T@u;
                    if (d < D) {
                        float a = acc[x] * alpha;
                        for (uint jj = 0u; jj < cnt_t; ++jj)
                            a = fma(ps[jj], float(@V@[kv + ulong(j0 + jj) * D + d]), a);
                        acc[x] = a;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        float inv = l_i > 0.0f ? 1.0f / l_i : 0.0f;
        for (uint x = 0u; x < @PER@u; ++x) {
            uint d = d0 + tid + x * @T@u;
            if (d < D) @OUT@[qb + d] = @OTY@(acc[x] * inv);
        }
#ifdef SPARSE_LSE_BUF
        if (d0 == 0u && tid == 0u) {
            SPARSE_LSE_BUF[ulong(h) * SQ + i] = l_i > 0.0f ? (m_i + log2(l_i)) : 1.0e30f;
        }
#endif
    }
}
#endif
