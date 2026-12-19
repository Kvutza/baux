#ifdef FLASH_SPULL_TOPS
    // Zero-spill Metal 4 TensorOps (`32x32` matmul2d) block-sparse GQA backward
    // (`tg.y == 0` -> dQ, `tg.y == 1` -> dK/dV, `SPLIT_H = 0/1`, `CANVAS = 0/1`, `0` FP atomics;
    // requires `BS >= 32` and `BS % 32 == 0`, enforced by `use_tensorops` lowering).
    // Uses `threadgroup uint meta[8]` for outer loop bounds so scalar metadata stays out of
    // live GPRs across the 32x32 `matmul2d` cooperative tensors (strictly <= 96 GPRs, 0 B spills).
    constexpr uint D_BLK = (sizeof(Q_TY) <= 2u) ? 64u : 32u;
    threadgroup float S_tg[32 * 32];
    threadgroup float dP_tg[32 * 32];
    threadgroup Q_TY P_tg[32 * 32];
    threadgroup Q_TY dS_tg[32 * 32];
    threadgroup float A_tg[32 * D_BLK];
    threadgroup float B_tg[32 * D_BLK];
    threadgroup uint meta[10];
    constexpr auto mm32_desc = matmul2d_descriptor(
        32, 32, int(dynamic_extent), false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto acc64_desc = matmul2d_descriptor(
        32, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply);
    matmul2d<mm32_desc, execution_simdgroups<NSG>> mm32_op;
    matmul2d<acc64_desc, execution_simdgroups<NSG>> acc64_op;
    if (tg.y == 0u) {
        uint q_tiles = (SQ_DIM + 31u) / 32u;
        if (tg.x >= H_DIM * q_tiles) return;
        if (tid == 0u) {
            uint h = tg.x / q_tiles;
            uint q0 = (tg.x - h * q_tiles) * 32u;
            uint q_len = min(32u, SQ_DIM - q0);
            uint kvh = (h * max(1u, KVH_DIM)) / max(1u, H_DIM);
            uint bs = max(32u, BS_DIM);
            uint q_blk = q0 / bs;
            uint cnt_b = min(CNT_BUF[q_blk], SELK_DIM);
            uint i_last = q0 + q_len - 1u;
#if CAUSAL
            uint jmax_tile = ((int(i_last) + int(SK_DIM) - int(SQ_DIM) + 1) <= 0)
                ? 0u
                : min(SK_DIM, uint(int(i_last) + int(SK_DIM) - int(SQ_DIM) + 1));
            uint j_full_lim = ((int(q0) + int(SK_DIM) - int(SQ_DIM) + 1) <= 0)
                ? 0u
                : min(SK_DIM, uint(int(q0) + int(SK_DIM) - int(SQ_DIM) + 1));
#else
            uint jmax_tile = SK_DIM;
            uint j_full_lim = SK_DIM;
#endif
#if CANVAS
            j_full_lim = min(j_full_lim, (C0_DIM));
#endif
            meta[0] = h;
            meta[1] = q0;
            meta[2] = q_len;
            meta[3] = kvh;
            meta[4] = q_blk;
            meta[5] = cnt_b;
            meta[6] = jmax_tile;
            meta[7] = j_full_lim;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d_blk = 0u; d_blk < D_DIM; d_blk += D_BLK) {
            for (uint idx = tid; idx < 32u * D_BLK; idx += T_THREADS) {
                A_tg[idx] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sb = 0u; sb < meta[5]; ++sb) {
                uint blk = SEL_BUF[ulong(meta[4]) * SELK_DIM + sb];
                uint b_start = blk * max(32u, BS_DIM);
                if (b_start >= meta[6]) continue;
                uint b_end = min(b_start + max(32u, BS_DIM), meta[6]);
                for (uint j0 = b_start; j0 < b_end; j0 += 32u) {
                    {
                        auto Q_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(Q_BUF + ulong(meta[0]) * SQ_DIM * D_DIM),
                            dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SQ_DIM)});
                        auto K_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(K_BUF + ulong(meta[3]) * SK_DIM * D_DIM),
                            dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SK_DIM)});
                        auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                            S_tg, dextents<int32_t, 2>{32, 32});
                        auto q_sl = Q_t.slice(0, int32_t(meta[1]));
                        auto k_sl = K_t.slice(0, int32_t(j0));
                        auto s_reg = mm32_op.get_destination_cooperative_tensor<
                            decltype(q_sl), decltype(k_sl), float>();
                        mm32_op.run(q_sl, k_sl, s_reg);
                        s_reg.store(S_t);
                    }
                    {
                        auto dO_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(DO_BUF + ulong(meta[0]) * SQ_DIM * D_DIM),
                            dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SQ_DIM)});
                        auto V_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                            const_cast<device Q_TY*>(V_BUF + ulong(meta[3]) * SK_DIM * D_DIM),
                            dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SK_DIM)});
                        auto dP_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                            dP_tg, dextents<int32_t, 2>{32, 32});
                        auto do_sl = dO_t.slice(0, int32_t(meta[1]));
                        auto v_sl = V_t.slice(0, int32_t(j0));
                        auto dp_reg = mm32_op.get_destination_cooperative_tensor<
                            decltype(do_sl), decltype(v_sl), float>();
                        mm32_op.run(do_sl, v_sl, dp_reg);
                        dp_reg.store(dP_t);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float scale_log2 = (SCALE_EXPR) * 1.4426950408889634f;
                    uint k_len = min(32u, b_end - j0);
                    if (meta[2] == 32u && k_len == 32u && (j0 + 32u <= meta[7])) {
                        for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                            uint r = idx >> 5;
                            ulong iq = ulong(meta[0]) * SQ_DIM + (meta[1] + r);
                            float p = exp2(fma(S_tg[idx], scale_log2, -float(LSE_BUF[iq])));
                            dS_tg[idx] = Q_TY(p * (dP_tg[idx] - float(DDOT_BUF[iq])));
                        }
                    } else {
                        for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                            uint r = idx >> 5;
                            uint c = idx & 31u;
                            float ds = 0.0f;
                            if (r < meta[2] && c < k_len) {
                                uint qi = meta[1] + r;
                                uint kj = j0 + c;
#if CANVAS
                                int qa = int(qi) + int(SK_DIM) - int(SQ_DIM);
                                bool ok = qa < int(C0_DIM) ? (kj <= uint(qa)) : ((kj < (C0_DIM)) || (kj == uint(qa)));
#elif CAUSAL
                                uint jl = ((int(qi) + int(SK_DIM) - int(SQ_DIM) + 1) <= 0)
                                    ? 0u
                                    : min(SK_DIM, uint(int(qi) + int(SK_DIM) - int(SQ_DIM) + 1));
                                bool ok = kj < jl;
#else
                                bool ok = true;
#endif
                                if (ok) {
                                    ulong iq = ulong(meta[0]) * SQ_DIM + qi;
                                    float p = exp2(fma(S_tg[idx], scale_log2, -float(LSE_BUF[iq])));
                                    ds = p * (dP_tg[idx] - float(DDOT_BUF[iq]));
                                }
                            }
                            dS_tg[idx] = Q_TY(ds);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint d_span = min(D_BLK, D_DIM - d_blk);
                    for (uint d_sub = 0u; d_sub < d_span; d_sub += 32u) {
                        {
                            auto K_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                const_cast<device Q_TY*>(K_BUF + ulong(meta[3]) * SK_DIM * D_DIM),
                                dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SK_DIM)});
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
            }
            uint d_span = min(D_BLK, D_DIM - d_blk);
            float scale = SCALE_EXPR;
            for (uint idx = tid; idx < meta[2] * d_span; idx += T_THREADS) {
                uint r = idx / d_span;
                uint c = idx - r * d_span;
                ulong qb = (ulong(meta[0]) * SQ_DIM + meta[1] + r) * D_DIM + d_blk + c;
                DQ_BUF[qb] = DQ_TY(A_tg[r * D_BLK + c] * scale);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint kv_tiles = (SK_DIM + 31u) / 32u;
#if REV_MODE
        if (tg.x >= DKH_DIM * kv_tiles) return;
#elif SPLIT_H
        if (tg.x >= H_DIM * kv_tiles) return;
#else
        if (tg.x >= max(1u, KVH_DIM) * kv_tiles) return;
#endif
        if (tid == 0u) {
            uint kvh_n = max(1u, KVH_DIM);
#if REV_MODE
            uint slice_id = tg.x / kv_tiles;
            uint k0 = (tg.x - slice_id * kv_tiles) * 32u;
            uint h_one = slice_id % max(1u, H_DIM);
            uint sp = slice_id / max(1u, H_DIM);
            uint kvh = (h_one * kvh_n) / max(1u, H_DIM);
            uint h_lo = h_one;
            uint h_hi = h_one + 1u;
            uint out_h = slice_id;
#elif SPLIT_H
            uint h_one = tg.x / kv_tiles;
            uint k0 = (tg.x - h_one * kv_tiles) * 32u;
            uint kvh = (h_one * kvh_n) / max(1u, H_DIM);
            uint h_lo = h_one;
            uint h_hi = h_one + 1u;
            uint out_h = h_one;
#else
            uint kvh = tg.x / kv_tiles;
            uint k0 = (tg.x - kvh * kv_tiles) * 32u;
            uint h_lo = (kvh * H_DIM + kvh_n - 1u) / kvh_n;
            uint h_hi = min(H_DIM, ((kvh + 1u) * H_DIM + kvh_n - 1u) / kvh_n);
            uint out_h = kvh;
#endif
            uint k_len = min(32u, SK_DIM - k0);
#if CAUSAL
            uint qi_start_tile = ((int(k0) + int(SQ_DIM) - int(SK_DIM)) > 0)
                ? uint(int(k0) + int(SQ_DIM) - int(SK_DIM))
                : 0u;
            qi_start_tile = (qi_start_tile / 32u) * 32u;
            uint qi_full_start = ((int(k0 + k_len - 1u) + int(SQ_DIM) - int(SK_DIM)) > 0)
                ? uint(int(k0 + k_len - 1u) + int(SQ_DIM) - int(SK_DIM))
                : 0u;
#else
            uint qi_start_tile = 0u;
            uint qi_full_start = 0u;
#endif
#if CANVAS
            if (k0 + k_len > (C0_DIM)) qi_full_start = SQ_DIM;
#endif
            meta[0] = kvh;
            meta[1] = k0;
            meta[2] = k_len;
            meta[3] = h_lo;
            meta[4] = h_hi;
            meta[5] = out_h;
            meta[6] = qi_start_tile;
            meta[7] = qi_full_start;
#if REV_MODE
            meta[8] = sp;
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d_blk = 0u; d_blk < D_DIM; d_blk += D_BLK) {
            for (uint idx = tid; idx < 32u * D_BLK; idx += T_THREADS) {
                A_tg[idx] = 0.0f;
                B_tg[idx] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint bs = max(32u, BS_DIM);
            uint kv_blk = meta[1] / bs;
            uint n_qblk = (SQ_DIM + bs - 1u) / bs;
#if REV_MODE
            {
                uint e_lo = REV_OFF_BUF[kv_blk];
                uint e_hi = REV_OFF_BUF[kv_blk + 1u];
                uint sq_parts = max(1u, DKH_DIM / max(1u, H_DIM));
                uint rem = e_hi - e_lo;
                uint chunk = (rem + sq_parts - 1u) / sq_parts;
                uint lo = min(e_lo + meta[8] * chunk, e_hi);
                uint hi = min(e_hi, lo + chunk);
                for (uint ei = lo; ei < hi; ++ei) {
                    uint q_blk = REV_Q_BUF[ei];
                    uint mult = 1u;
                    uint qb_start = max(q_blk * bs, meta[6]);
                    uint qb_end = min((q_blk + 1u) * bs, SQ_DIM);
#else
            for (uint q_blk = meta[6] / bs; q_blk < n_qblk; ++q_blk) {
                uint cnt_b = min(CNT_BUF[q_blk], SELK_DIM);
                uint mult = 0u;
                for (uint sb = 0u; sb < cnt_b; ++sb) {
                    if (SEL_BUF[ulong(q_blk) * SELK_DIM + sb] == kv_blk) mult += 1u;
                }
                if (mult == 0u) continue;
                uint qb_start = max(q_blk * bs, meta[6]);
                uint qb_end = min((q_blk + 1u) * bs, SQ_DIM);
#endif
                for (uint h = meta[3]; h < meta[4]; ++h) {
                    for (uint qi0 = qb_start; qi0 < qb_end; qi0 += 32u) {
                        {
                            auto K_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                const_cast<device Q_TY*>(K_BUF + ulong(meta[0]) * SK_DIM * D_DIM),
                                dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SK_DIM)});
                            auto Q_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                const_cast<device Q_TY*>(Q_BUF + ulong(h) * SQ_DIM * D_DIM),
                                dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SQ_DIM)});
                            auto S_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                                S_tg, dextents<int32_t, 2>{32, 32});
                            auto k_sl = K_t.slice(0, int32_t(meta[1]));
                            auto q_sl = Q_t.slice(0, int32_t(qi0));
                            auto s_reg = mm32_op.get_destination_cooperative_tensor<
                                decltype(k_sl), decltype(q_sl), float>();
                            mm32_op.run(k_sl, q_sl, s_reg);
                            s_reg.store(S_t);
                        }
                        {
                            auto V_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                const_cast<device Q_TY*>(V_BUF + ulong(meta[0]) * SK_DIM * D_DIM),
                                dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SK_DIM)});
                            auto dO_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                const_cast<device Q_TY*>(DO_BUF + ulong(h) * SQ_DIM * D_DIM),
                                dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SQ_DIM)});
                            auto dP_t = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                                dP_tg, dextents<int32_t, 2>{32, 32});
                            auto v_sl = V_t.slice(0, int32_t(meta[1]));
                            auto do_sl = dO_t.slice(0, int32_t(qi0));
                            auto dp_reg = mm32_op.get_destination_cooperative_tensor<
                                decltype(v_sl), decltype(do_sl), float>();
                            mm32_op.run(v_sl, do_sl, dp_reg);
                            dp_reg.store(dP_t);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float scale_log2 = (SCALE_EXPR) * 1.4426950408889634f;
                        float mult_f = float(mult);
                        uint q_len = min(32u, qb_end - qi0);
                        if (meta[2] == 32u && q_len == 32u && qi0 >= meta[7]) {
                            for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                                uint c = idx & 31u;
                                ulong iq = ulong(h) * SQ_DIM + (qi0 + c);
                                float p = mult_f * exp2(fma(S_tg[idx], scale_log2, -float(LSE_BUF[iq])));
                                P_tg[idx] = Q_TY(p);
                                dS_tg[idx] = Q_TY(p * (dP_tg[idx] - float(DDOT_BUF[iq])));
                            }
                        } else {
                            for (uint idx = tid; idx < 32u * 32u; idx += T_THREADS) {
                                uint r = idx >> 5;
                                uint c = idx & 31u;
                                float p = 0.0f;
                                float ds = 0.0f;
                                if (r < meta[2] && c < q_len) {
                                    uint kj = meta[1] + r;
                                    uint qi = qi0 + c;
#if CANVAS
                                    int qa = int(qi) + int(SK_DIM) - int(SQ_DIM);
                                    bool ok = qa < int(C0_DIM) ? (kj <= uint(qa)) : ((kj < (C0_DIM)) || (kj == uint(qa)));
#elif CAUSAL
                                    uint jl = ((int(qi) + int(SK_DIM) - int(SQ_DIM) + 1) <= 0)
                                        ? 0u
                                        : min(SK_DIM, uint(int(qi) + int(SK_DIM) - int(SQ_DIM) + 1));
                                    bool ok = kj < jl;
#else
                                    bool ok = true;
#endif
                                    if (ok) {
                                        ulong iq = ulong(h) * SQ_DIM + qi;
                                        p = mult_f * exp2(fma(S_tg[idx], scale_log2, -float(LSE_BUF[iq])));
                                        ds = p * (dP_tg[idx] - float(DDOT_BUF[iq]));
                                    }
                                }
                                P_tg[idx] = Q_TY(p);
                                dS_tg[idx] = Q_TY(ds);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint d_span = min(D_BLK, D_DIM - d_blk);
                        for (uint d_sub = 0u; d_sub < d_span; d_sub += 32u) {
                            {
                                auto Q_t = tensor<device Q_TY, dextents<int32_t, 2>, tensor_inline>(
                                    const_cast<device Q_TY*>(Q_BUF + ulong(h) * SQ_DIM * D_DIM),
                                    dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SQ_DIM)});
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
                                    const_cast<device Q_TY*>(DO_BUF + ulong(h) * SQ_DIM * D_DIM),
                                    dextents<int32_t, 2>{int32_t(D_DIM), int32_t(SQ_DIM)});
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
            }
#if REV_MODE
            }
#endif
            uint d_span = min(D_BLK, D_DIM - d_blk);
            float scale = SCALE_EXPR;
            for (uint idx = tid; idx < meta[2] * d_span; idx += T_THREADS) {
                uint r = idx / d_span;
                uint c = idx - r * d_span;
                ulong ob = (ulong(meta[5]) * SK_DIM + meta[1] + r) * D_DIM + d_blk + c;
                DK_BUF[ob] = DK_TY(A_tg[r * D_BLK + c] * scale);
                DV_BUF[ob] = DV_TY(B_tg[r * D_BLK + c]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#else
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
#if CANVAS
                    {
                        int qa = int(qi) + int(SK) - int(SQ);
                        ok = ok && (qa < int(C0_DIM) ? (j <= uint(qa)) : ((j < (C0_DIM)) || (j == uint(qa))));
                    }
#endif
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
#if CANVAS
                        // Canvas keys (>= C0_DIM) are seen only by their
                        // diagonal query; zero every other contribution.
                        if (kj >= (C0_DIM) && int(qi) != int(kj) + int(SQ) - int(SK)) {
                            w_v = 0.0f;
                            w_k = 0.0f;
                        }
#endif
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
#endif
