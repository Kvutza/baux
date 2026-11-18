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
