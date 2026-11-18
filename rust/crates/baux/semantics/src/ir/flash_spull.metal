    threadgroup float sm[NSG];
    threadgroup float ps[T_THREADS];
    uint D = D_DIM; uint SQ = SQ_DIM; uint SK = SK_DIM;
    uint H = H_DIM; uint KVH = max(1u, KVH_DIM);
    uint BS = max(1u, BS_DIM); uint SELK = SELK_DIM;
    float scale = SCALE_EXPR;
    float scale_log2 = scale * 1.44269504f;
    if (tg.y == 0u) {
        uint idx_q = tg.x;
        if (idx_q >= H * SQ) return;
        uint h = idx_q / SQ;
        uint qi = idx_q - h * SQ;
        uint kvh = (h * KVH) / max(1u, H);
        uint q_blk = qi / BS;
        uint cnt_b = min(CNT_BUF[q_blk], SELK);
        uint j_lim = JLIM;
        ulong qb = (ulong(h) * SQ + qi) * D;
        ulong kv = ulong(kvh) * SK * D;
        float lse_i = float(LSE_BUF[ulong(h) * SQ + qi]);
        float d_i = float(DDOT_BUF[ulong(h) * SQ + qi]);
        for (uint d0 = 0u; d0 < D; d0 += CH) {
            float acc[PER];
            #pragma unroll
            for (uint x = 0u; x < PER; ++x) acc[x] = 0.0f;
            for (uint sb = 0u; sb < cnt_b; ++sb) {
                uint blk = SEL_BUF[ulong(q_blk) * SELK + sb];
                uint b_start = blk * BS;
                if (b_start >= j_lim) continue;
                uint b_end = min(b_start + BS, j_lim);
                for (uint j0 = b_start; j0 < b_end; j0 += T_THREADS) {
                    uint j = j0 + tid;
                    bool ok = j < b_end;
                    float ds = 0.0f;
                    if (ok) {
                        float dot = 0.0f; float dp = 0.0f;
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
                    uint cnt_t = min(T_THREADS, b_end - j0);
                    #pragma unroll
                    for (uint x = 0u; x < PER; ++x) {
                        uint d = d0 + tid + x * T_THREADS;
                        if (d < D) {
                            float a = acc[x];
                            for (uint jj = 0u; jj < cnt_t; ++jj)
                                a = fma(ps[jj], float(K_BUF[kv + ulong(j0 + jj) * D + d]), a);
                            acc[x] = a;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            #pragma unroll
            for (uint x = 0u; x < PER; ++x) {
                uint d = d0 + tid + x * T_THREADS;
                if (d < D) DQ_BUF[qb + d] = DQ_TY(acc[x] * scale);
            }
        }
    } else {
        uint idx_kv = tg.x;
#if SPLIT_H
        if (idx_kv >= H * SK) return;
        uint h_one = idx_kv / SK;
        uint kj = idx_kv - h_one * SK;
        uint kvh = (h_one * KVH) / max(1u, H);
        uint h_lo = h_one;
        uint h_hi = h_one + 1u;
        ulong out_off = (ulong(h_one) * SK + kj) * D;
#else
        if (idx_kv >= KVH * SK) return;
        uint kvh = idx_kv / SK;
        uint kj = idx_kv - kvh * SK;
        uint h_lo = (kvh * H + KVH - 1u) / KVH;
        uint h_hi = min(H, ((kvh + 1u) * H + KVH - 1u) / KVH);
        ulong out_off = (ulong(kvh) * SK + kj) * D;
#endif
        uint kv_blk = kj / BS;
        ulong kv = ulong(kvh) * SK * D;
        ulong kv_off = kv + ulong(kj) * D;
        uint qi_start = QISTART;
        uint n_qblk = (SQ + BS - 1u) / BS;
        for (uint d0 = 0u; d0 < D; d0 += CH) {
            float dk[PER];
            float dv[PER];
            #pragma unroll
            for (uint x = 0u; x < PER; ++x) { dk[x] = 0.0f; dv[x] = 0.0f; }
            for (uint q_blk = qi_start / BS; q_blk < n_qblk; ++q_blk) {
                uint cnt_b = min(CNT_BUF[q_blk], SELK);
                uint mult = 0u;
                for (uint sb = 0u; sb < cnt_b; ++sb) {
                    if (SEL_BUF[ulong(q_blk) * SELK + sb] == kv_blk) mult += 1u;
                }
                if (mult == 0u) continue;
                uint qi0 = max(q_blk * BS, qi_start);
                uint qi1 = min((q_blk + 1u) * BS, SQ);
                for (uint h = h_lo; h < h_hi; ++h) {
                    for (uint qi = qi0; qi < qi1; ++qi) {
                        ulong qb = (ulong(h) * SQ + qi) * D;
                        float p_qk = 0.0f; float p_ov = 0.0f;
                        for (uint d = tid; d < D; d += T_THREADS) {
                            p_qk = fma(float(Q_BUF[qb + d]), float(K_BUF[kv_off + d]), p_qk);
                            p_ov = fma(float(DO_BUF[qb + d]), float(V_BUF[kv_off + d]), p_ov);
                        }
                        p_qk = simd_sum(p_qk);
                        if (lane == 0u) sm[sg] = p_qk;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float s_tgt = sm[0];
                        for (uint x = 1u; x < NSG; ++x) s_tgt += sm[x];
                        s_tgt *= scale_log2;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        p_ov = simd_sum(p_ov);
                        if (lane == 0u) sm[sg] = p_ov;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float dp_tgt = sm[0];
                        for (uint x = 1u; x < NSG; ++x) dp_tgt += sm[x];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float lse_i = float(LSE_BUF[ulong(h) * SQ + qi]);
                        float d_i = float(DDOT_BUF[ulong(h) * SQ + qi]);
                        float p_t = exp2(s_tgt - lse_i);
                        float w_v = float(mult) * p_t;
                        float w_k = w_v * (dp_tgt - d_i);
                        #pragma unroll
                        for (uint x = 0u; x < PER; ++x) {
                            uint d = d0 + tid + x * T_THREADS;
                            if (d < D) {
                                dk[x] = fma(w_k, float(Q_BUF[qb + d]), dk[x]);
                                dv[x] = fma(w_v, float(DO_BUF[qb + d]), dv[x]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (uint x = 0u; x < PER; ++x) {
                uint d = d0 + tid + x * T_THREADS;
                if (d < D) {
                    DK_BUF[out_off + d] = DK_TY(dk[x] * scale);
                    DV_BUF[out_off + d] = DV_TY(dv[x]);
                }
            }
        }
    }
}
