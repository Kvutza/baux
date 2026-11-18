// Shared ABI (GemmArg, EmArg + static_asserts) and headers injected by state::boep_metal_source().

// Exact log1p-tail reduction of fbt_readout_loss_tiles partials[T, V/64].
// Computes exact full-vocabulary lse[t] and exact cross-entropy losses[t] in FP32.
kernel void boep_exact_lse(
    device const float4* partials [[buffer(0)]],
    device float* lse_out [[buffer(1)]],
    device float* loss_out [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.m_dim) return;
    uint tiles = arg.n_dim;
    ulong base = ulong(row) * ulong(tiles);

    float m_loc = -INFINITY;
    float tail_loc = 0.0f;
    float tgt_loc = 0.0f;
    for (uint i = tid; i < tiles; i += 128u) {
        float4 p = partials[base + i];
        tgt_loc += p.z;
        float pm = p.x;
        float pt = p.y;
        if (pm > -INFINITY) {
            if (m_loc == -INFINITY) {
                m_loc = pm;
                tail_loc = pt;
            } else if (pm > m_loc) {
                float sc = exp(m_loc - pm);
                tail_loc = fma(1.0f + tail_loc, sc, pt);
                m_loc = pm;
            } else {
                float sc = exp(pm - m_loc);
                tail_loc = fma(1.0f + pt, sc, tail_loc);
            }
        }
    }

    threadgroup float sm_m[128];
    threadgroup float sm_t[128];
    threadgroup float sm_y[128];
    sm_m[tid] = m_loc;
    sm_t[tid] = tail_loc;
    sm_y[tid] = tgt_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint off = 64u; off > 0u; off >>= 1u) {
        if (tid < off) {
            float ma = sm_m[tid];
            float ta = sm_t[tid];
            float mb = sm_m[tid + off];
            float tb = sm_t[tid + off];
            if (mb > -INFINITY) {
                if (ma == -INFINITY) {
                    sm_m[tid] = mb;
                    sm_t[tid] = tb;
                } else if (mb > ma) {
                    float sc = exp(ma - mb);
                    sm_t[tid] = fma(1.0f + ta, sc, tb);
                    sm_m[tid] = mb;
                } else {
                    float sc = exp(mb - ma);
                    sm_t[tid] = fma(1.0f + tb, sc, ta);
                }
            }
            sm_y[tid] += sm_y[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float lse = sm_m[0] + log(1.0f + sm_t[0]);
        lse_out[row] = lse;
        loss_out[row] = max(lse - sm_y[0], 0.0f);
    }
}

// Exact per-row sqrt(max_p) exponent equilibration for native M4 FP16 TensorOps:
// Finds s_t = max(sqrt(max_j exp(logits[t, j] - lse[t])), 2e-4f), writes:
//   p_eq[t, j] = half(exp(logits[t, j] - lse[t]) / s_t)
//   x_eq[t, r] = half(s_t * x_ro[t, r])
//   row_s[t]   = s_t
// Exact identity: X_eq^T @ P_eq == X_ro^T @ P and (-s_t) * (P_eq @ E^T) == -(P @ E^T)
// with zero FP16 subnormal loss and zero magic rescale constants.
kernel void boep_ro_prob_eq(
    device const float* logits [[buffer(0)]],
    device const float* lse [[buffer(1)]],
    device const half* x_ro [[buffer(2)]],
    device half* p_eq [[buffer(3)]],
    device half* x_eq [[buffer(4)]],
    device float* row_s [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.m_dim) return;
    uint tile_v = arg.n_dim;
    ulong base = ulong(row) * ulong(tile_v);
    threadgroup float red[256];

    float zmax = -INFINITY;
    for (uint j = ltid; j < tile_v; j += 256u) {
        zmax = max(zmax, logits[base + j]);
    }
    red[ltid] = zmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (ltid < off) red[ltid] = max(red[ltid], red[ltid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float lse_t = lse[row];
    float m_t = exp(red[0] - lse_t);
    float s_t = max(sqrt(max(m_t, 0.0f)), 2.0e-4f);
    float inv_s = 1.0f / s_t;
    if (ltid == 0u) row_s[row] = s_t;

    for (uint j = ltid; j < tile_v; j += 256u) {
        float p = exp(logits[base + j] - lse_t);
        p_eq[base + j] = half(p * inv_s);
    }
    ulong x_base = ulong(row) * 512u;
    x_eq[x_base + ltid] = half(s_t * float(x_ro[x_base + ltid]));
    x_eq[x_base + ltid + 256u] = half(s_t * float(x_ro[x_base + ltid + 256u]));
}

// Accumulate exact tile embedding expectation into delta_buf:
// delta_buf[t, r] (+)= -row_s[t] * delta_tmp[t, r].
kernel void boep_delta_acc(
    device const float* delta_tmp [[buffer(0)]],
    device const float* row_s [[buffer(1)]],
    device float* delta_buf [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.rows) return;
    float neg_s = -row_s[row];
    ulong base = ulong(row) * 512u;
    float v0 = neg_s * delta_tmp[base + tid];
    float v1 = neg_s * delta_tmp[base + tid + 256u];
    if (arg.accum != 0u) {
        delta_buf[base + tid] += v0;
        delta_buf[base + tid + 256u] += v1;
    } else {
        delta_buf[base + tid] = v0;
        delta_buf[base + tid + 256u] = v1;
    }
}

// Add positive target column +E_ro[:, labels[t]] to delta_buf and project
// in-place tangent to RMSNorm sphere x_ro[T, 512].
kernel void boep_proj_perp(
    device float* delta_buf [[buffer(0)]],
    device const half* x_ro [[buffer(1)]],
    device const half* weights [[buffer(2)]],
    device const uint* labels [[buffer(3)]],
    constant GemmArg& arg [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.rows) return;
    threadgroup float red_dh[256];
    threadgroup float red_hh[256];
    ulong base = ulong(row) * 512u;
    uint y = labels[row];
    ulong v_stride = ulong(arg.aux);
    float sc = (arg.scale == 0.0f) ? 1.0f : arg.scale;
    float d0 = delta_buf[base + tid] * sc
        + float(weights[ulong(arg.offset) + ulong(tid) * v_stride + y]);
    float d1 = delta_buf[base + tid + 256u] * sc
        + float(weights[ulong(arg.offset) + ulong(tid + 256u) * v_stride + y]);
    float h0 = float(x_ro[base + tid]);
    float h1 = float(x_ro[base + tid + 256u]);
    red_dh[tid] = fma(d0, h0, d1 * h1);
    red_hh[tid] = fma(h0, h0, h1 * h1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) {
            red_dh[tid] += red_dh[tid + off];
            red_hh[tid] += red_hh[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float proj = (arg.accum == 0u && red_hh[0] > 1.0e-7f) ? (red_dh[0] / red_hh[0]) : 0.0f;
    delta_buf[base + tid] = d0 - proj * h0;
    delta_buf[base + tid + 256u] = d1 - proj * h1;
}

// Zero-atomic CSR accumulation of positive label readout descent gradient:
// g_ro[r, tok] += scale * sum_{p in slot} float(x_ro[lbl_rows[p], r]) (scale = -1 / T).
kernel void boep_lbl_accum(
    device float* g_ro [[buffer(0)]],
    device const uint* uniq_toks [[buffer(1)]],
    device const half* x_ro [[buffer(2)]],
    device const uint* lbl_off [[buffer(3)]],
    device const uint* lbl_cnt [[buffer(4)]],
    device const uint* lbl_rows [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint slot [[threadgroup_position_in_grid]]
) {
    if (slot >= arg.m_dim) return;
    uint cnt = lbl_cnt[slot];
    if (cnt == 0u) return;
    uint first = lbl_off[slot];
    float g0 = 0.0f;
    float g1 = 0.0f;
    for (uint p = 0u; p < cnt; ++p) {
        ulong row_base = ulong(lbl_rows[first + p]) * 512u;
        g0 += float(x_ro[row_base + ltid]);
        g1 += float(x_ro[row_base + ltid + 256u]);
    }
    uint tok = uniq_toks[slot];
    ulong v_stride = ulong(arg.aux);
    g_ro[ulong(ltid) * v_stride + tok] += arg.scale * g0;
    g_ro[ulong(ltid + 256u) * v_stride + tok] += arg.scale * g1;
}

// Gather input token embeddings X_0[T, 512] (FP16) from E_ro[512, VOCAB] for direct input credit.
kernel void boep_tok_gather(
    device const half* weights [[buffer(0)]],
    device const uint* tokens [[buffer(1)]],
    device half* x0 [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.m_dim) return;
    uint tok = tokens[row];
    ulong dst = ulong(row) * 512u;
    for (uint r = ltid; r < 512u; r += 256u) {
        x0[dst + r] = weights[ulong(arg.offset) + ulong(r) * ulong(arg.aux) + tok];
    }
}

// Zero-atomic CSR accumulation of direct input-embedding descent gradient into g_ro[512, VOCAB]:
// g_ro[r, tok] += scale * sum_{p in slot} dx_in[in_rows[p], r] (scale = -1 / T).
kernel void boep_in_accum(
    device float* g_ro [[buffer(0)]],
    device const uint* uniq_toks [[buffer(1)]],
    device const float* dx_in [[buffer(2)]],
    device const uint* in_off [[buffer(3)]],
    device const uint* in_cnt [[buffer(4)]],
    device const uint* in_rows [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint slot [[threadgroup_position_in_grid]]
) {
    if (slot >= arg.m_dim) return;
    uint cnt = in_cnt[slot];
    if (cnt == 0u) return;
    uint first = in_off[slot];
    float g0 = 0.0f;
    float g1 = 0.0f;
    for (uint p = 0u; p < cnt; ++p) {
        ulong row_base = ulong(in_rows[first + p]) * 512u;
        g0 += dx_in[row_base + ltid];
        g1 += dx_in[row_base + ltid + 256u];
    }
    uint tok = uniq_toks[slot];
    ulong v_stride = ulong(arg.aux);
    g_ro[ulong(ltid) * v_stride + tok] += arg.scale * g0;
    g_ro[ulong(ltid + 256u) * v_stride + tok] += arg.scale * g1;
}

// Coalesced 4-channel conditional 8x8 quantile-cell Bayesian inversion for shared SwiGLU
// (BayesOp.cell_id, cell_err, cell_unblind): 64 TGs x 256 threads (4 channels x 64 cells),
// 1 thread per (channel, cell) pair in registers -> 0 stats TGEM reduction, 0 atomics, 0 B spills.
struct CellSm {
    float ta[64][4];
    float tb[64][4];
    float tz[64][4];
    float inv_a_sm[4];
    float inv_b_sm[4];
    float beta_a[64][4];
    float beta_b[64][4];
};

template <typename PreT>
METAL_FUNC void cell_invert(
    device const PreT* pre_gu,
    device const half* z_out,
    device const float* act_tgt,
    device float* gu_tgt,
    constant GemmArg& arg,
    threadgroup CellSm& sm,
    uint tid,
    uint blk
) {
    const uint width_s = arg.m_dim;
    const uint c_base = blk * 4u;
    if (c_base >= width_s) return;
    const uint rows = arg.rows;
    const uint gu_stride = width_s * 2u;
    const uint ch = tid & 3u;
    const uint cell = tid >> 2u;
    const uint chan = c_base + ch;
    const bool valid = chan < width_s;

    float sq_a = 0.0f;
    float sq_b = 0.0f;
    if (valid) {
        for (uint t = cell; t < rows; t += 64u) {
            const float av = float(pre_gu[ulong(t) * gu_stride + chan]);
            const float bv = float(pre_gu[ulong(t) * gu_stride + width_s + chan]);
            sq_a = fma(av, av, sq_a);
            sq_b = fma(bv, bv, sq_b);
        }
    }
    sm.ta[cell][ch] = sq_a;
    sm.tb[cell][ch] = sq_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cell == 0u) {
        float sa = 0.0f, sb = 0.0f;
        for (uint r = 0u; r < 64u; ++r) {
            sa += sm.ta[r][ch];
            sb += sm.tb[r][ch];
        }
        sm.inv_a_sm[ch] = 1.0f / max(sqrt(sa / float(max(rows, 1u))), 1.0e-4f);
        sm.inv_b_sm[ch] = 1.0f / max(sqrt(sb / float(max(rows, 1u))), 1.0e-4f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_a = sm.inv_a_sm[ch];
    const float inv_b = sm.inv_b_sm[ch];

    float cnt = 0.0f, sa = 0.0f, sb = 0.0f, sz = 0.0f;
    float saa = 0.0f, sab = 0.0f, sbb = 0.0f, saz = 0.0f, sbz = 0.0f;
    for (uint base = 0u; base < rows; base += 64u) {
        const uint gt = base + cell;
        if (valid && gt < rows) {
            sm.ta[cell][ch] = float(pre_gu[ulong(gt) * gu_stride + chan]);
            sm.tb[cell][ch] = float(pre_gu[ulong(gt) * gu_stride + width_s + chan]);
            sm.tz[cell][ch] = float(z_out[ulong(gt) * width_s + chan]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tile_n = valid ? min(64u, rows - base) : 0u;
        for (uint r = 0u; r < tile_n; ++r) {
            const float av = sm.ta[r][ch];
            const float bv = sm.tb[r][ch];
            const int ba = clamp(int(floor((av * inv_a + 2.0f) * 2.0f)), 0, 7);
            const int bb = clamp(int(floor((bv * inv_b + 2.0f) * 2.0f)), 0, 7);
            if (uint(ba * 8 + bb) == cell) {
                const float zv = sm.tz[r][ch];
                cnt += 1.0f;
                sa += av;
                sb += bv;
                sz += zv;
                saa = fma(av, av, saa);
                sab = fma(av, bv, sab);
                sbb = fma(bv, bv, sbb);
                saz = fma(av, zv, saz);
                sbz = fma(bv, zv, sbz);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float ba_val = 0.0f;
    float bb_val = 0.0f;
    if (cnt >= 3.0f) {
        const float inv_c = 1.0f / cnt;
        const float ma = sa * inv_c;
        const float mb = sb * inv_c;
        const float mz = sz * inv_c;
        const float reg = max(arg.scale, 1.0e-5f) * cnt;
        const float vaa = max(saa - cnt * ma * ma, 0.0f) + reg / (inv_a * inv_a);
        const float vab = sab - cnt * ma * mb;
        const float vbb = max(sbb - cnt * mb * mb, 0.0f) + reg / (inv_b * inv_b);
        const float vaz = saz - cnt * ma * mz;
        const float vbz = sbz - cnt * mb * mz;
        const float det = vaa * vbb - vab * vab;
        if (det > 1.0e-18f) {
            ba_val = clamp((vbb * vaz - vab * vbz) / det, -8.0f, 8.0f);
            bb_val = clamp((-vab * vaz + vaa * vbz) / det, -8.0f, 8.0f);
        }
    }
    sm.beta_a[cell][ch] = ba_val;
    sm.beta_b[cell][ch] = bb_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!valid) return;
    for (uint t = cell; t < rows; t += 64u) {
        const float av = float(pre_gu[ulong(t) * gu_stride + chan]);
        const float bv = float(pre_gu[ulong(t) * gu_stride + width_s + chan]);
        const int ba = clamp(int(floor((av * inv_a + 2.0f) * 2.0f)), 0, 7);
        const int bb = clamp(int(floor((bv * inv_b + 2.0f) * 2.0f)), 0, 7);
        const uint c_id = uint(ba * 8 + bb);
        const float rz = act_tgt[ulong(t) * width_s + chan];
        gu_tgt[ulong(t) * gu_stride + chan] = rz * sm.beta_a[c_id][ch];
        gu_tgt[ulong(t) * gu_stride + width_s + chan] = rz * sm.beta_b[c_id][ch];
    }
}

kernel void boep_cell(
    device const float* pre_gu [[buffer(0)]],
    device const half* z_out [[buffer(1)]],
    device const float* act_tgt [[buffer(2)]],
    device float* gu_tgt [[buffer(3)]],
    constant GemmArg& arg [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint blk [[threadgroup_position_in_grid]]
) {
    threadgroup CellSm sm;
    cell_invert(pre_gu, z_out, act_tgt, gu_tgt, arg, sm, tid, blk);
}

kernel void boep_cell_h16(
    device const half* pre_gu [[buffer(0)]],
    device const half* z_out [[buffer(1)]],
    device const float* act_tgt [[buffer(2)]],
    device float* gu_tgt [[buffer(3)]],
    constant GemmArg& arg [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint blk [[threadgroup_position_in_grid]]
) {
    threadgroup CellSm sm;
    cell_invert(pre_gu, z_out, act_tgt, gu_tgt, arg, sm, tid, blk);
}

// Dedicated scatter of PISA block-to-query adjacency lists (`blk_cnt`, `blk_qs`)
// separated from `boep_em_q` so `boep_em_q` compiles with 0B stack/spills and 0 atomics.
// Grid: (chunk_rows.div_ceil(16), 1, 1), TG: 128 threads (16 queries x 8 slots).
kernel void boep_em_scatter(
    device const uint* blocks [[buffer(0)]],
    device atomic_uint* blk_cnt [[buffer(1)]],
    device uint* blk_qs [[buffer(2)]],
    constant EmArg& arg [[buffer(3)]],
    uint ltid [[thread_index_in_threadgroup]],
    uint q_tile [[threadgroup_position_in_grid]]
) {
    uint qi = ltid >> 3;
    uint slot = ltid & 7u;
    uint t = q_tile * 16u + qi;
    threadgroup uint tg_sel[128];
    uint blk = (t < arg.chunk_rows) ? blocks[ulong(t) * 8u + slot] : 0xffffffffu;
    tg_sel[ltid] = blk;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t >= arg.chunk_rows || blk == 0xffffffffu) return;
    uint abs_t = arg.row_start + t;
    uint first_lb = arg.row_start >> 6;
    uint num_lb = arg.chunk_rows >> 6;
    if (blk >= first_lb && blk < first_lb + num_lb && (blk << 6) <= abs_t) {
        uint row_base = qi * 8u;
        bool dup = false;
        for (uint p = 0u; p < slot; ++p) {
            if (tg_sel[row_base + p] == blk) dup = true;
        }
        if (!dup) {
            uint lb = blk - first_lb;
            uint pos = atomic_fetch_add_explicit(blk_cnt + lb, 1u, memory_order_relaxed);
            blk_qs[ulong(lb) * ulong(arg.chunk_rows) + pos] = t;
        }
    }
}

// High-occupancy 8-head GQA-fused Flash simdgroup-matrix Pass 1 of PISA-aligned causal
// EM attention (128 threads, 1 query x 8 GQA heads/TG -> full 8x KV reuse, split S/R and
// WK/WRK passes, 1-cycle exp2, <= 14.5 KB TGEM, 0 B spills, 0 atomics).
kernel void boep_em_q(
    device const half* y_qkv [[buffer(0)]],
    device const half* kv_buf [[buffer(1)]],
    device const uint* blocks [[buffer(2)]],
    device const float* delta_o [[buffer(3)]],
    device const float2* phases [[buffer(4)]],
    device float* tp_tgt [[buffer(5)]],
    device float2* q_stats [[buffer(6)]],
    constant EmArg& arg [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint t [[threadgroup_position_in_grid]]
) {
    if (t >= arg.chunk_rows) return;
    uint ltid = sg * 32u + lane;
    threadgroup uint sel_blks[8];
    if (ltid < 8u) {
        sel_blks[ltid] = blocks[ulong(t) * 8u + ltid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint abs_t = arg.row_start + t;
    threadgroup half tg_q[8 * 64];
    threadgroup half tg_do[8 * 64];
    threadgroup half tg_k[32 * 64];
    threadgroup half tg_v[32 * 64];   // 4 KB: aliases tg_sr (1 KB), tg_wh+tg_wrh (1 KB), tg_tmp (2 KB)
    threadgroup float tg_wk[8 * 64];  // 2 KB
    threadgroup float tg_wrk[8 * 64]; // 2 KB
    threadgroup float tg_max[8];
    threadgroup float tg_sumw[8];
    threadgroup float tg_sumwr[8];
    threadgroup float tg_fac[8];
    threadgroup float tg_dosc[1];

    threadgroup float* tg_tmp = reinterpret_cast<threadgroup float*>(tg_v);
    threadgroup float* tg_sr = tg_tmp;
    threadgroup half* tg_wh = reinterpret_cast<threadgroup half*>(tg_v);
    threadgroup half* tg_wrh = tg_wh + 8 * 32;

    ulong q_row = ulong(t) * 640u;
    ulong o_row = ulong(t) * 512u;
    {
        uint e4 = ltid << 2;
        *reinterpret_cast<threadgroup half4*>(tg_q + e4) =
            *reinterpret_cast<const device half4*>(y_qkv + q_row + e4);
        *reinterpret_cast<threadgroup float4*>(tg_wk + e4) = float4(0.0f);
        *reinterpret_cast<threadgroup float4*>(tg_wrk + e4) = float4(0.0f);
        float4 v4 = *reinterpret_cast<const device float4*>(delta_o + o_row + e4);
        *reinterpret_cast<threadgroup float4*>(tg_tmp + e4) = v4;
        float4 av = fabs(v4);
        float dm = max(max(av.x, av.y), max(av.z, av.w));
        float sm = simd_max(dm);
        if (lane == 0u) tg_fac[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ltid == 0u) {
            float m = max(max(tg_fac[0], tg_fac[1]), max(tg_fac[2], tg_fac[3]));
            tg_dosc[0] = max(m, 1.0e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_dosc = 1.0f / tg_dosc[0];
        *reinterpret_cast<threadgroup half4*>(tg_do + e4) =
            half4(*reinterpret_cast<threadgroup float4*>(tg_tmp + e4) * inv_dosc);
    }
    if (ltid < 8u) {
        tg_max[ltid] = -1.0e30f;
        tg_sumw[ltid] = 0.0f;
        tg_sumwr[ltid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float do_sc = tg_dosc[0];
    const float sc_log2 = 0.125f * 1.44269504f;
    const uint col_blk = sg * 8u;
    const uint d0 = sg * 16u;

    for (uint b = 0u; b < 8u; ++b) {
        uint blk = sel_blks[b];
        if (blk == 0xffffffffu) continue;
        uint tok0 = blk * 64u;
        if (tok0 > abs_t) continue;
        uint tok_end = min(tok0 + 64u, abs_t + 1u);
        for (uint s_base = tok0; s_base < tok_end; s_base += 32u) {
            uint tile_len = min(32u, tok_end - s_base);
            for (uint e4 = ltid; e4 < 512u; e4 += 128u) {
                uint tk = e4 >> 4;
                uint d4 = (e4 & 15u) << 2;
                uint dst = e4 << 2;
                if (tk < tile_len) {
                    ulong kv_base = ulong(s_base + tk) * ulong(arg.kv_stride)
                        + ulong(arg.kv_col_offset);
                    *reinterpret_cast<threadgroup half4*>(tg_k + dst) =
                        *reinterpret_cast<const device half4*>(kv_buf + kv_base + d4);
                    *reinterpret_cast<threadgroup half4*>(tg_v + dst) =
                        *reinterpret_cast<const device half4*>(kv_buf + kv_base + 64u + d4);
                } else {
                    *reinterpret_cast<threadgroup half4*>(tg_k + dst) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(tg_v + dst) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Split R = dO @ V^T first (frees tg_v!), then S = Q @ K^T (low peak registers!).
            simdgroup_float8x8 r_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 ado, bv;
                simdgroup_load(ado, tg_do + kk, 64u);
                simdgroup_load(bv, tg_v + col_blk * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(r_acc, ado, bv, r_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup); // tg_v reads done; safe to alias tg_sr onto tg_v
            simdgroup_store(r_acc, tg_sr + col_blk, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r_h0 = tg_sr[(sg * 2u + 0u) * 32u + lane];
            float r_h1 = tg_sr[(sg * 2u + 1u) * 32u + lane];

            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 aq, bk;
                simdgroup_load(aq, tg_q + kk, 64u);
                simdgroup_load(bk, tg_k + col_blk * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, aq, bk, s_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(s_acc, tg_sr + col_blk, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s_h0 = tg_sr[(sg * 2u + 0u) * 32u + lane];
            float s_h1 = tg_sr[(sg * 2u + 1u) * 32u + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool active = (lane < tile_len);
            #define EMQ8_SOFT(HH, SVAL, RVAL) do { \
                uint h = sg * 2u + (HH); \
                float sc = active ? (sc_log2 * (SVAL)) : -1.0e30f; \
                float t_max = simd_max(sc); \
                float old_m = tg_max[h]; \
                float new_m = max(old_m, t_max); \
                float fac = (tg_sumw[h] > 0.0f) ? exp2(old_m - new_m) : 0.0f; \
                float w = active ? exp2(sc - new_m) : 0.0f; \
                float rw_norm = active ? (RVAL) : 0.0f; \
                float sw = simd_sum(w); \
                float swr = simd_sum(w * (rw_norm * do_sc)); \
                if (lane == 0u) { \
                    tg_fac[h] = fac; \
                    tg_max[h] = new_m; \
                    tg_sumw[h] = tg_sumw[h] * fac + sw; \
                    tg_sumwr[h] = tg_sumwr[h] * fac + swr; \
                } \
                tg_wh[h * 32u + lane] = half(w); \
                float wr = w * rw_norm; \
                tg_wrh[h * 32u + lane] = half(isfinite(wr) ? clamp(wr, -65504.0f, 65504.0f) : 0.0f); \
            } while (false)

            EMQ8_SOFT(0u, s_h0, r_h0);
            EMQ8_SOFT(1u, s_h1, r_h1);
            #undef EMQ8_SOFT
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Split WK and WRK passes (halves peak live simdgroup matrices -> higher occupancy).
            {
                simdgroup_float8x8 wk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 wk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 aw, bk0, bk1;
                    simdgroup_load(aw, tg_wh + kk, 32u);
                    simdgroup_load(bk0, tg_k + kk * 64u + d0, 64u);
                    simdgroup_load(bk1, tg_k + kk * 64u + d0 + 8u, 64u);
                    simdgroup_multiply_accumulate(wk0, aw, bk0, wk0);
                    simdgroup_multiply_accumulate(wk1, aw, bk1, wk1);
                }
                simdgroup_store(wk0, tg_tmp + 512u + d0, 64u);
                simdgroup_store(wk1, tg_tmp + 512u + d0 + 8u, 64u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint e4 = ltid << 2;
                float f = tg_fac[ltid >> 4];
                *reinterpret_cast<threadgroup float4*>(tg_wk + e4) = fma(
                    *reinterpret_cast<threadgroup float4*>(tg_wk + e4),
                    float4(f),
                    *reinterpret_cast<threadgroup float4*>(tg_tmp + 512u + e4)
                );
            }
            {
                simdgroup_float8x8 wr0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_float8x8 wr1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 awr, bk0, bk1;
                    simdgroup_load(awr, tg_wrh + kk, 32u);
                    simdgroup_load(bk0, tg_k + kk * 64u + d0, 64u);
                    simdgroup_load(bk1, tg_k + kk * 64u + d0 + 8u, 64u);
                    simdgroup_multiply_accumulate(wr0, awr, bk0, wr0);
                    simdgroup_multiply_accumulate(wr1, awr, bk1, wr1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_store(wr0, tg_tmp + d0, 64u);
                simdgroup_store(wr1, tg_tmp + d0 + 8u, 64u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint e4 = ltid << 2;
                float f = tg_fac[ltid >> 4];
                *reinterpret_cast<threadgroup float4*>(tg_wrk + e4) = fma(
                    *reinterpret_cast<threadgroup float4*>(tg_wrk + e4),
                    float4(f),
                    *reinterpret_cast<threadgroup float4*>(tg_tmp + e4) * do_sc
                );
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = ltid; i < 256u; i += 128u) {
        uint h = i >> 5;
        uint pair = i & 31u;
        float sw = max(tg_sumw[h], 1.0e-12f);
        float inv_z = 1.0f / sw;
        float r_bar = tg_sumwr[h] * inv_z;
        uint base_h = h * 64u;
        float dqr0 = 0.125f * (tg_wrk[base_h + pair] - r_bar * tg_wk[base_h + pair]) * inv_z;
        float dqr1 = 0.125f
            * (tg_wrk[base_h + pair + 32u] - r_bar * tg_wk[base_h + pair + 32u]) * inv_z;
        float2 ph = phases[ulong(abs_t) * 32u + pair];
        tp_tgt[q_row + base_h + pair] = fma(dqr1, ph.y, dqr0 * ph.x);
        tp_tgt[q_row + base_h + pair + 32u] = fma(-dqr0, ph.y, dqr1 * ph.x);
        if (arg.scatter_kv != 0u && pair == 0u) {
            q_stats[ulong(t) * 8u + h] = float2(tg_max[h] * 0.69314718f + log(sw), r_bar);
        }
    }
    if (arg.scatter_kv == 0u) {
        tp_tgt[q_row + 512u + ltid] = 0.0f;
    }
}

// Flash simdgroup-matrix Pass 2a of PISA-aligned causal EM attention (256 threads, 32-key x 16-query
// tiles, 4 GQA heads fused per TG -> 4x fewer KV/blk_qs/kv_part DRAM ops, zero atomics, 0 B spills).
kernel void boep_em_kv_part(
    device const half* y_qkv [[buffer(0)]],
    device const half* kv_buf [[buffer(1)]],
    device const half* delta_o [[buffer(2)]],
    device const float2* q_stats [[buffer(3)]],
    device const uint* blk_cnt [[buffer(4)]],
    device const uint* blk_qs [[buffer(5)]],
    device float* kv_part [[buffer(6)]],
    constant EmArg& arg [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    uint lb = gid.x;
    uint h_grp = gid.y; // 0 or 1 (4 query heads per TG, sharing 1 KV head!)
    uint k_sub = gid.z & 1u;
    uint stripe = gid.z >> 1u;
    uint n_q = blk_cnt[lb];
    uint q_step = max((n_q + 15u) >> 4, 64u);
    uint q_lo = stripe * q_step;
    if (q_lo >= n_q) return;
    uint q_hi = min(q_lo + q_step, n_q);

    uint ltid = sg * 32u + lane;
    uint s_base = lb * 64u + k_sub * 32u;

    threadgroup half tg_kv[2 * 32 * 64]; // 8 KB: tg_k (first 4 KB) + tg_v (second 4 KB), aliased as tg_out at end
    threadgroup half* tg_k = tg_kv;
    threadgroup half* tg_v = tg_kv + 32 * 64;
    threadgroup half tg_q[16 * 64];
    threadgroup half tg_do[16 * 64];
    threadgroup float tg_sr[16 * 32]; // 2 KB: reused for S, R, then aliased as tg_sh + tg_rh
    threadgroup uint tg_nz[8];
    threadgroup float2 tg_st[16];
    threadgroup uint tg_t[16];
    threadgroup uint tg_skip;

    for (uint e4 = ltid; e4 < 512u; e4 += 256u) {
        uint ki = e4 >> 4;
        uint d4 = (e4 & 15u) << 2;
        uint dst = e4 << 2;
        ulong kv_base = ulong(arg.row_start + s_base + ki) * ulong(arg.kv_stride)
            + ulong(arg.kv_col_offset);
        *reinterpret_cast<threadgroup half4*>(tg_k + dst) =
            *reinterpret_cast<const device half4*>(kv_buf + kv_base + d4);
        *reinterpret_cast<threadgroup half4*>(tg_v + dst) =
            *reinterpret_cast<const device half4*>(kv_buf + kv_base + 64u + d4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_sq = (sg >> 2) * 8u;  // 0 or 8 (query tile for S/R)
    uint sg_sk = (sg & 3u) * 8u;  // 0, 8, 16, 24 (key tile for S/R)
    uint sg_kr = (sg >> 1) * 8u;  // 0, 8, 16, 24 (key tile for dK/dV)
    uint sg_kd = (sg & 1u) * 32u; // 0 or 32 (head dim for dK/dV)

    simdgroup_float8x8 dk0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 dk1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 dk2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 dk3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 dv0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 dv1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 dv2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 dv3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const float gqa_sc = 0.35355339f; // 1 / sqrt(8)
    ulong q_list_base = ulong(lb) * ulong(arg.chunk_rows);
    uint h0 = h_grp * 4u;

    for (uint qb = q_lo; qb < q_hi; qb += 16u) {
        uint batch_n = min(16u, q_hi - qb);
        if (ltid < 32u) {
            uint tv = 0u;
            if (ltid < batch_n) {
                tv = blk_qs[q_list_base + qb + ltid];
                tg_t[ltid] = tv;
            } else if (ltid < 16u) {
                tg_t[ltid] = 0u;
            }
            uint tmax = simd_max(tv);
            if (ltid == 0u) tg_skip = (tmax < s_base) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_skip != 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        for (uint hh = 0u; hh < 4u; ++hh) {
            uint h = h0 + hh;
            if (ltid < 16u) {
                tg_st[ltid] = (ltid < batch_n) ? q_stats[ulong(tg_t[ltid]) * 8u + h] : float2(0.0f, 0.0f);
            }
            {
                uint qi = ltid >> 4;
                uint d4 = (ltid & 15u) << 2;
                uint dst = ltid << 2;
                if (qi < batch_n) {
                    uint t = tg_t[qi];
                    *reinterpret_cast<threadgroup half4*>(tg_q + dst) =
                        *reinterpret_cast<const device half4*>(y_qkv + ulong(t) * 640u + ulong(h) * 64u + d4);
                    *reinterpret_cast<threadgroup half4*>(tg_do + dst) =
                        *reinterpret_cast<const device half4*>(delta_o + ulong(t) * 512u + ulong(h) * 64u + d4);
                } else {
                    *reinterpret_cast<threadgroup half4*>(tg_q + dst) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(tg_do + dst) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 aq, bk;
                simdgroup_load(aq, tg_q + sg_sq * 64u + kk, 64u);
                simdgroup_load(bk, tg_k + sg_sk * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, aq, bk, s_acc);
            }
            simdgroup_store(s_acc, tg_sr + sg_sq * 32u + sg_sk, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s0 = tg_sr[ltid];
            float s1 = tg_sr[ltid + 256u];

            simdgroup_float8x8 r_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 64u; kk += 8u) {
                simdgroup_half8x8 ado, bv;
                simdgroup_load(ado, tg_do + sg_sq * 64u + kk, 64u);
                simdgroup_load(bv, tg_v + sg_sk * 64u + kk, 64u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(r_acc, ado, bv, r_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(r_acc, tg_sr + sg_sq * 32u + sg_sk, 32u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float r0 = tg_sr[ltid];
            float r1 = tg_sr[ltid + 256u];

            half sh0 = half(0.0f), rh0 = half(0.0f);
            uint nz = 0u;
            if (sg < batch_n && tg_t[sg] >= s_base + lane) {
                float2 st0 = tg_st[sg];
                float a0 = exp(0.125f * s0 - st0.x);
                if (a0 >= 1.0e-5f) {
                    float s_v0 = 0.125f * gqa_sc * a0 * (r0 - st0.y);
                    sh0 = half(isfinite(s_v0) ? clamp(s_v0, -65504.0f, 65504.0f) : 0.0f);
                    rh0 = half(gqa_sc * a0);
                    nz = 1u;
                }
            }
            half sh1 = half(0.0f), rh1 = half(0.0f);
            uint qi1 = sg + 8u;
            if (qi1 < batch_n && tg_t[qi1] >= s_base + lane) {
                float2 st1 = tg_st[qi1];
                float a1 = exp(0.125f * s1 - st1.x);
                if (a1 >= 1.0e-5f) {
                    float s_v1 = 0.125f * gqa_sc * a1 * (r1 - st1.y);
                    sh1 = half(isfinite(s_v1) ? clamp(s_v1, -65504.0f, 65504.0f) : 0.0f);
                    rh1 = half(gqa_sc * a1);
                    nz = 1u;
                }
            }
            uint s_nz = simd_or(nz);
            if (lane == 0u) tg_nz[sg] = s_nz;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint any_nz = tg_nz[0] | tg_nz[1] | tg_nz[2] | tg_nz[3]
                        | tg_nz[4] | tg_nz[5] | tg_nz[6] | tg_nz[7];
            if (any_nz == 0u) continue;

            threadgroup half* tg_sh = reinterpret_cast<threadgroup half*>(tg_sr);
            threadgroup half* tg_rh = tg_sh + 512u;
            tg_sh[ltid] = sh0;
            tg_sh[ltid + 256u] = sh1;
            tg_rh[ltid] = rh0;
            tg_rh[ltid + 256u] = rh1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_half8x8 ap, ads, b0, b1, b2, b3, q0, q1, q2, q3;
                simdgroup_load(ap, tg_rh + kk * 32u + sg_kr, 32u, ulong2(0, 0), true);
                simdgroup_load(b0, tg_do + kk * 64u + sg_kd, 64u);
                simdgroup_load(b1, tg_do + kk * 64u + sg_kd + 8u, 64u);
                simdgroup_load(b2, tg_do + kk * 64u + sg_kd + 16u, 64u);
                simdgroup_load(b3, tg_do + kk * 64u + sg_kd + 24u, 64u);
                simdgroup_multiply_accumulate(dv0, ap, b0, dv0);
                simdgroup_multiply_accumulate(dv1, ap, b1, dv1);
                simdgroup_multiply_accumulate(dv2, ap, b2, dv2);
                simdgroup_multiply_accumulate(dv3, ap, b3, dv3);

                simdgroup_load(ads, tg_sh + kk * 32u + sg_kr, 32u, ulong2(0, 0), true);
                simdgroup_load(q0, tg_q + kk * 64u + sg_kd, 64u);
                simdgroup_load(q1, tg_q + kk * 64u + sg_kd + 8u, 64u);
                simdgroup_load(q2, tg_q + kk * 64u + sg_kd + 16u, 64u);
                simdgroup_load(q3, tg_q + kk * 64u + sg_kd + 24u, 64u);
                simdgroup_multiply_accumulate(dk0, ads, q0, dk0);
                simdgroup_multiply_accumulate(dk1, ads, q1, dk1);
                simdgroup_multiply_accumulate(dk2, ads, q2, dk2);
                simdgroup_multiply_accumulate(dk3, ads, q3, dk3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint slot = h_grp * 16u + stripe;
    ulong slot_base = ulong(slot) * ulong(arg.chunk_rows);
    threadgroup float* tg_out = reinterpret_cast<threadgroup float*>(tg_kv);

    simdgroup_store(dk0, tg_out + sg_kr * 64u + sg_kd, 64u);
    simdgroup_store(dk1, tg_out + sg_kr * 64u + sg_kd + 8u, 64u);
    simdgroup_store(dk2, tg_out + sg_kr * 64u + sg_kd + 16u, 64u);
    simdgroup_store(dk3, tg_out + sg_kr * 64u + sg_kd + 24u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e4 = ltid; e4 < 512u; e4 += 256u) {
        uint ki = e4 >> 4;
        uint d4 = (e4 & 15u) << 2;
        *reinterpret_cast<device float4*>(kv_part + (slot_base + ulong(s_base + ki)) * 128u + d4) =
            *reinterpret_cast<threadgroup float4*>(tg_out + (e4 << 2));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(dv0, tg_out + sg_kr * 64u + sg_kd, 64u);
    simdgroup_store(dv1, tg_out + sg_kr * 64u + sg_kd + 8u, 64u);
    simdgroup_store(dv2, tg_out + sg_kr * 64u + sg_kd + 16u, 64u);
    simdgroup_store(dv3, tg_out + sg_kr * 64u + sg_kd + 24u, 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e4 = ltid; e4 < 512u; e4 += 256u) {
        uint ki = e4 >> 4;
        uint d4 = (e4 & 15u) << 2;
        *reinterpret_cast<device float4*>(kv_part + (slot_base + ulong(s_base + ki)) * 128u + 64u + d4) =
            *reinterpret_cast<threadgroup float4*>(tg_out + (e4 << 2));
    }
}

// Pass 2b: Sum active (head-group, stripe) K/V partials (8 slots vs 32), apply inverse RoPE once.
kernel void boep_em_kv_reduce(
    device const float* kv_part [[buffer(0)]],
    device const float2* phases [[buffer(1)]],
    device const uint* blk_cnt [[buffer(2)]],
    device float* tp_tgt [[buffer(3)]],
    constant EmArg& arg [[buffer(4)]],
    uint pair [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]]
) {
    uint s = gid * 8u + sg;
    if (s >= arg.chunk_rows) return;
    uint lb = s >> 6;
    uint n_q = blk_cnt[lb];
    uint q_step = max((n_q + 15u) >> 4, 64u);
    uint n_str = (n_q == 0u) ? 0u : min(16u, (n_q + q_step - 1u) / q_step);

    float dkr0 = 0.0f, dkr1 = 0.0f, dv0 = 0.0f, dv1 = 0.0f;
    for (uint hg = 0u; hg < 2u; ++hg) {
        for (uint st = 0u; st < n_str; ++st) {
            uint slot = hg * 16u + st;
            ulong src = (ulong(slot) * ulong(arg.chunk_rows) + ulong(s)) * 128u;
            dkr0 += kv_part[src + pair];
            dkr1 += kv_part[src + 32u + pair];
            dv0 += kv_part[src + 64u + pair];
            dv1 += kv_part[src + 96u + pair];
        }
    }
    uint abs_s = arg.row_start + s;
    float2 ph = phases[ulong(abs_s) * 32u + pair];
    ulong dst = ulong(s) * 640u;
    tp_tgt[dst + 512u + pair] = fma(dkr1, ph.y, dkr0 * ph.x);
    tp_tgt[dst + 512u + pair + 32u] = fma(-dkr0, ph.y, dkr1 * ph.x);
    tp_tgt[dst + 576u + pair] = dv0;
    tp_tgt[dst + 576u + pair + 32u] = dv1;
}

// Exact FP32 routed expert_down descent gradient across all 64 routed experts (FP16 delta input):
// out_grad[e, 256, 512] (+)= scale * sum_{p in e} w_p * r_act[p]^T @ delta_h16[r_tok[p]].
kernel void boep_rdown_grad_h16(
    device const half* r_act [[buffer(0)]],
    device const uint* r_off [[buffer(1)]],
    device const uint* r_load [[buffer(2)]],
    device const uint* r_tok [[buffer(3)]],
    device const half* r_wt [[buffer(4)]],
    device const half* delta [[buffer(5)]],
    device float* out_grad [[buffer(6)]],
    constant GemmArg& arg [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    uint exp_id = gid.z;
    uint load = r_load[exp_id];
    uint first = r_off[exp_id];
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 32u;
    ulong dst_base = ulong(exp_id) * 256u * 512u;
    if (load == 0u) {
        if (arg.accum == 0u) {
            for (uint e4 = tid; e4 < 256u; e4 += 128u) {
                uint r = e4 >> 3;
                uint col4 = (e4 & 7u) << 2;
                *reinterpret_cast<device float4*>(out_grad + dst_base + ulong(row0 + r) * 512u + (col0 + col4)) = float4(0.0f);
            }
        }
        return;
    }

    threadgroup half as_t[32 * 36];
    threadgroup half bs_t[32 * 36];
    threadgroup float cs_t[32 * 32];
    threadgroup uint tg_tok[32];
    threadgroup half tg_wt[32];
    uint sg_r = (sg >> 1) * 16u;
    uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint pb = 0u; pb < load; pb += 32u) {
        if (tid < 32u) {
            uint p_idx = pb + tid;
            if (p_idx < load) {
                uint p = first + p_idx;
                tg_tok[tid] = r_tok[p];
                tg_wt[tid] = r_wt[p];
            } else {
                tg_tok[tid] = 0u;
                tg_wt[tid] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e4 = tid; e4 < 256u; e4 += 128u) {
            uint k = e4 >> 3;
            uint c4 = (e4 & 7u) << 2;
            uint p_idx = pb + k;
            if (p_idx < load) {
                uint p = first + p_idx;
                float w = float(tg_wt[k]);
                half4 ra = *reinterpret_cast<device const half4*>(r_act + ulong(p) * 256u + (row0 + c4));
                *reinterpret_cast<threadgroup half4*>(as_t + k * 36u + c4) = half4(float4(ra) * w);
                *reinterpret_cast<threadgroup half4*>(bs_t + k * 36u + c4) =
                    *reinterpret_cast<device const half4*>(delta + ulong(tg_tok[k]) * 512u + (col0 + c4));
            } else {
                *reinterpret_cast<threadgroup half4*>(as_t + k * 36u + c4) = half4(0.0f);
                *reinterpret_cast<threadgroup half4*>(bs_t + k * 36u + c4) = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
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
    for (uint e4 = tid; e4 < 256u; e4 += 128u) {
        uint r = e4 >> 3;
        uint col4 = (e4 & 7u) << 2;
        device float4* dst = reinterpret_cast<device float4*>(out_grad + dst_base + ulong(row0 + r) * 512u + (col0 + col4));
        float4 val = (*reinterpret_cast<threadgroup float4*>(cs_t + (e4 << 2))) * arg.scale;
        *dst = (arg.accum != 0u) ? (*dst + val) : val;
    }
}

// Direct Multi-Hop routed cross-covariance C_e[512, 256] (+)= sum_{p in e} X_ro[r_tok[p]]^T @ r_act[p]
// (identical Direct Operator principle as attention and shared FFN; 0 FD, 0 derivatives, 0 W^T).
kernel void boep_rxz(
    device const half* x_ro [[buffer(0)]],
    device const half* r_act [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device const uint* r_tok [[buffer(4)]],
    device float* out_xz [[buffer(5)]],
    device uint* load_sum [[buffer(6)]],
    constant GemmArg& arg [[buffer(7)]],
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
    ulong dst_base = ulong(exp_id) * 512u * 256u;
    if (load == 0u) {
        if (arg.accum == 0u) {
            for (uint e = tid; e < 1024u; e += 128u) {
                uint r = e >> 5;
                uint col = e & 31u;
                out_xz[dst_base + ulong(row0 + r) * 256u + (col0 + col)] = 0.0f;
            }
        }
        return;
    }

    threadgroup half as_t[32 * 36];
    threadgroup half bs_t[32 * 36];
    threadgroup float cs_t[32 * 32];
    threadgroup uint tg_tok[32];
    uint sg_r = (sg >> 1) * 16u;
    uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint pb = 0u; pb < load; pb += 32u) {
        if (tid < 32u) {
            uint p_idx = pb + tid;
            tg_tok[tid] = (p_idx < load) ? r_tok[first + p_idx] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e4 = tid; e4 < 256u; e4 += 128u) {
            uint k = e4 >> 3;
            uint c4 = (e4 & 7u) << 2;
            uint p_idx = pb + k;
            if (p_idx < load) {
                *reinterpret_cast<threadgroup half4*>(as_t + k * 36u + c4) =
                    *reinterpret_cast<device const half4*>(x_ro + ulong(tg_tok[k]) * 512u + (row0 + c4));
                *reinterpret_cast<threadgroup half4*>(bs_t + k * 36u + c4) =
                    *reinterpret_cast<device const half4*>(r_act + ulong(first + p_idx) * 256u + (col0 + c4));
            } else {
                *reinterpret_cast<threadgroup half4*>(as_t + k * 36u + c4) = half4(0.0f);
                *reinterpret_cast<threadgroup half4*>(bs_t + k * 36u + c4) = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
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
    for (uint e4 = tid; e4 < 256u; e4 += 128u) {
        uint r = e4 >> 3;
        uint col4 = (e4 & 7u) << 2;
        device float4* dst = reinterpret_cast<device float4*>(out_xz + dst_base + ulong(row0 + r) * 256u + (col0 + col4));
        float4 val = *reinterpret_cast<threadgroup float4*>(cs_t + (e4 << 2));
        *dst = (arg.accum != 0u) ? (*dst + val) : val;
    }
}

// Streaming Bayesian cross-covariance EMA per routed expert (KronScreen.stream_pd):
// ema_c[e] = rho * ema_c[e] + (1 - rho) * (batch_xz[e] / load_sum[e]).
kernel void boep_rxz_ema(
    device const float* batch_xz [[buffer(0)]],
    device const uint* load_sum [[buffer(1)]],
    device float* ema_xz [[buffer(2)]],
    device uint* seen_flag [[buffer(3)]],
    constant GemmArg& arg [[buffer(4)]],
    uint ltid [[thread_position_in_threadgroup]],
    uint exp_id [[threadgroup_position_in_grid]]
) {
    uint load = load_sum[exp_id];
    if (load == 0u) return;
    uint was_seen = seen_flag[exp_id];
    float rho = (was_seen != 0u) ? arg.scale : 0.0f;
    float omr = (1.0f - rho) / float(load);
    ulong base4 = (ulong(exp_id) * 512u * 256u) >> 2;
    device const float4* src4 = reinterpret_cast<device const float4*>(batch_xz) + base4;
    device float4* dst4 = reinterpret_cast<device float4*>(ema_xz) + base4;
    constexpr uint elems4 = (512u * 256u) >> 2;
    for (uint i = ltid; i < elems4; i += 256u) {
        dst4[i] = fma(float4(rho), dst4[i], float4(omr) * src4[i]);
    }
    if (ltid == 0u) {
        seen_flag[exp_id] = 1u;
    }
}

METAL_FUNC half4 load_h4(device const half* p) {
    return *reinterpret_cast<device const half4*>(p);
}
METAL_FUNC half4 load_h4(device const float* p) {
    float4 v = *reinterpret_cast<device const float4*>(p);
    return half4(select(float4(0.0f), clamp(v, -65504.0f, 65504.0f), isfinite(v)));
}
METAL_FUNC float4 load_f4(device const half* p) {
    return float4(*reinterpret_cast<device const half4*>(p));
}
METAL_FUNC float4 load_f4(device const float* p) {
    return *reinterpret_cast<device const float4*>(p);
}

struct RpullSm {
    half as_t[32 * 36];
    half bs_t[32 * 36];
    float cs_t[32 * 32];
    uint tg_tok[32];
    half tg_wt[32];
};

// Direct Multi-Hop pullback for all 64 routed experts:
// r_act_tgt[p, 256] = w_p * (delta[r_tok[p], 512] @ B_e[512, 256]).
template <typename DeltaT, typename OpT>
METAL_FUNC void rpull_dir(
    device const DeltaT* delta,
    device const OpT* b_op,
    device const uint* r_off,
    device const uint* r_load,
    device const uint* r_tok,
    device const half* r_wt,
    device float* r_act_tgt,
    threadgroup RpullSm& sm,
    uint tid,
    uint sg,
    uint3 gid,
    uint3 ntg
) {
    uint exp_id = gid.z;
    uint load = r_load[exp_id];
    uint first = r_off[exp_id];
    uint col0 = gid.x * 32u;
    ulong b_base = ulong(exp_id) * 512u * 256u;
    uint p_step = ntg.y * 32u;
    uint sg_r = (sg >> 1) * 16u;
    uint sg_c = (sg & 1u) * 16u;

    for (uint p0 = gid.y * 32u; p0 < load; p0 += p_step) {
        if (tid < 32u) {
            uint p_idx = p0 + tid;
            if (p_idx < load) {
                uint p = first + p_idx;
                sm.tg_tok[tid] = r_tok[p];
                sm.tg_wt[tid] = r_wt[p];
            } else {
                sm.tg_tok[tid] = 0u;
                sm.tg_wt[tid] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kb = 0u; kb < 512u; kb += 32u) {
            for (uint e4 = tid; e4 < 256u; e4 += 128u) {
                uint r = e4 >> 3;
                uint k4 = (e4 & 7u) << 2;
                uint p_idx = p0 + r;
                if (p_idx < load) {
                    float w = float(sm.tg_wt[r]);
                    float4 dl = load_f4(delta + ulong(sm.tg_tok[r]) * 512u + (kb + k4)) * w;
                    *reinterpret_cast<threadgroup half4*>(sm.as_t + r * 36u + k4) =
                        half4(select(float4(0.0f), clamp(dl, -65504.0f, 65504.0f), isfinite(dl)));
                } else {
                    *reinterpret_cast<threadgroup half4*>(sm.as_t + r * 36u + k4) = half4(0.0f);
                }
                *reinterpret_cast<threadgroup half4*>(sm.bs_t + r * 36u + k4) =
                    load_h4(b_op + b_base + ulong(kb + r) * 256u + (col0 + k4));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 a0, a1, b0, b1;
                simdgroup_load(a0, sm.as_t + (sg_r + 0u) * 36u + kk, 36u);
                simdgroup_load(a1, sm.as_t + (sg_r + 8u) * 36u + kk, 36u);
                simdgroup_load(b0, sm.bs_t + kk * 36u + (sg_c + 0u), 36u);
                simdgroup_load(b1, sm.bs_t + kk * 36u + (sg_c + 8u), 36u);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc00, sm.cs_t + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);
        simdgroup_store(acc01, sm.cs_t + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);
        simdgroup_store(acc10, sm.cs_t + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);
        simdgroup_store(acc11, sm.cs_t + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e4 = tid; e4 < 256u; e4 += 128u) {
            uint r = e4 >> 3;
            uint col4 = (e4 & 7u) << 2;
            uint p_idx = p0 + r;
            if (p_idx < load) {
                *reinterpret_cast<device float4*>(r_act_tgt + ulong(first + p_idx) * 256u + (col0 + col4)) =
                    *reinterpret_cast<threadgroup float4*>(sm.cs_t + (e4 << 2));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void boep_rpull_dir(
    device const float* delta [[buffer(0)]],
    device const float* b_op [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device const uint* r_tok [[buffer(4)]],
    device const half* r_wt [[buffer(5)]],
    device float* r_act_tgt [[buffer(6)]],
    constant GemmArg& arg [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 ntg [[threadgroups_per_grid]]
) {
    (void)arg;
    threadgroup RpullSm sm;
    rpull_dir(delta, b_op, r_off, r_load, r_tok, r_wt, r_act_tgt, sm, tid, sg, gid, ntg);
}

kernel void boep_rpull_dir_h16(
    device const half* delta [[buffer(0)]],
    device const half* b_op [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device const uint* r_tok [[buffer(4)]],
    device const half* r_wt [[buffer(5)]],
    device float* r_act_tgt [[buffer(6)]],
    constant GemmArg& arg [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 ntg [[threadgroups_per_grid]]
) {
    (void)arg;
    threadgroup RpullSm sm;
    rpull_dir(delta, b_op, r_off, r_load, r_tok, r_wt, r_act_tgt, sm, tid, sg, gid, ntg);
}

// Coalesced 16-channel conditional 4x4 quantile-cell Bayesian SwiGLU inversion per routed expert
// (BayesOp.cell_id, cell_unblind; 0 FD, 0 derivatives, 0 atomics, 0 B spills).
// Launch: 256 threads = 16 contiguous channels (tx) x 16 cells/rows (ty), grid = (256/16, 64).
struct RcellSm {
    float ta[16][16];
    float tb[16][16];
    float tz[16][16];
    float inv_a_sm[16];
    float inv_b_sm[16];
    float beta_a[16][16];
    float beta_b[16][16];
};

template <typename PreT, typename OutT>
METAL_FUNC void rcell_invert(
    device const PreT* r_pre_gu,
    device const half* r_act,
    device const float* r_act_tgt,
    device const uint* r_off,
    device const uint* r_load,
    device OutT* r_gu_tgt,
    constant GemmArg& arg,
    threadgroup RcellSm& sm,
    uint tid,
    uint2 gid
) {
    const uint c_base = gid.x * 16u;
    const uint exp_id = gid.y;
    if (c_base >= 256u) return;
    const uint load = r_load[exp_id];
    if (load == 0u) return;
    const uint first = r_off[exp_id];
    const uint tx = tid & 15u;
    const uint ty = tid >> 4u;
    const uint chan = c_base + tx;

    float sq_a = 0.0f;
    float sq_b = 0.0f;
    for (uint i = ty; i < load; i += 16u) {
        const ulong p = ulong(first + i);
        const float av = float(r_pre_gu[p * 512u + chan]);
        const float bv = float(r_pre_gu[p * 512u + 256u + chan]);
        sq_a = fma(av, av, sq_a);
        sq_b = fma(bv, bv, sq_b);
    }
    sm.ta[ty][tx] = sq_a;
    sm.tb[ty][tx] = sq_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u) {
        float sa = 0.0f, sb = 0.0f;
        for (uint r = 0u; r < 16u; ++r) {
            sa += sm.ta[r][tx];
            sb += sm.tb[r][tx];
        }
        sm.inv_a_sm[tx] = 1.0f / max(sqrt(sa / float(max(load, 1u))), 1.0e-4f);
        sm.inv_b_sm[tx] = 1.0f / max(sqrt(sb / float(max(load, 1u))), 1.0e-4f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_a = sm.inv_a_sm[tx];
    const float inv_b = sm.inv_b_sm[tx];

    float cnt = 0.0f, sa = 0.0f, sb = 0.0f, sz = 0.0f;
    float saa = 0.0f, sab = 0.0f, sbb = 0.0f, saz = 0.0f, sbz = 0.0f;
    for (uint base = 0u; base < load; base += 16u) {
        const uint gi = base + ty;
        if (gi < load) {
            const ulong p = ulong(first + gi);
            sm.ta[ty][tx] = float(r_pre_gu[p * 512u + chan]);
            sm.tb[ty][tx] = float(r_pre_gu[p * 512u + 256u + chan]);
            sm.tz[ty][tx] = float(r_act[p * 256u + chan]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tile_n = min(16u, load - base);
        for (uint r = 0u; r < tile_n; ++r) {
            const float av = sm.ta[r][tx];
            const float bv = sm.tb[r][tx];
            const int ba = clamp(int(floor(av * inv_a + 2.0f)), 0, 3);
            const int bb = clamp(int(floor(bv * inv_b + 2.0f)), 0, 3);
            if (uint(ba * 4 + bb) == ty) {
                const float zv = sm.tz[r][tx];
                cnt += 1.0f;
                sa += av;
                sb += bv;
                sz += zv;
                saa = fma(av, av, saa);
                sab = fma(av, bv, sab);
                sbb = fma(bv, bv, sbb);
                saz = fma(av, zv, saz);
                sbz = fma(bv, zv, sbz);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float ba_val = 0.0f;
    float bb_val = 0.0f;
    if (cnt >= 3.0f) {
        const float inv_c = 1.0f / cnt;
        const float ma = sa * inv_c;
        const float mb = sb * inv_c;
        const float mz = sz * inv_c;
        const float reg = max(arg.scale, 1.0e-5f) * cnt;
        const float vaa = max(saa - cnt * ma * ma, 0.0f) + reg / (inv_a * inv_a);
        const float vab = sab - cnt * ma * mb;
        const float vbb = max(sbb - cnt * mb * mb, 0.0f) + reg / (inv_b * inv_b);
        const float vaz = saz - cnt * ma * mz;
        const float vbz = sbz - cnt * mb * mz;
        const float det = vaa * vbb - vab * vab;
        if (det > 1.0e-18f) {
            ba_val = clamp((vbb * vaz - vab * vbz) / det, -8.0f, 8.0f);
            bb_val = clamp((-vab * vaz + vaa * vbz) / det, -8.0f, 8.0f);
        }
    }
    sm.beta_a[ty][tx] = ba_val;
    sm.beta_b[ty][tx] = bb_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = ty; i < load; i += 16u) {
        const ulong p = ulong(first + i);
        const float av = float(r_pre_gu[p * 512u + chan]);
        const float bv = float(r_pre_gu[p * 512u + 256u + chan]);
        const int ba = clamp(int(floor(av * inv_a + 2.0f)), 0, 3);
        const int bb = clamp(int(floor(bv * inv_b + 2.0f)), 0, 3);
        const uint c_id = uint(ba * 4 + bb);
        const float rz = r_act_tgt[p * 256u + chan];
        const float ga = rz * sm.beta_a[c_id][tx];
        const float gb = rz * sm.beta_b[c_id][tx];
        r_gu_tgt[p * 512u + chan] = OutT(isfinite(ga) ? clamp(ga, -65504.0f, 65504.0f) : 0.0f);
        r_gu_tgt[p * 512u + 256u + chan] = OutT(isfinite(gb) ? clamp(gb, -65504.0f, 65504.0f) : 0.0f);
    }
}

kernel void boep_rcell(
    device const float* r_pre_gu [[buffer(0)]],
    device const half* r_act [[buffer(1)]],
    device const float* r_act_tgt [[buffer(2)]],
    device const uint* r_off [[buffer(3)]],
    device const uint* r_load [[buffer(4)]],
    device float* r_gu_tgt [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup RcellSm sm;
    rcell_invert(r_pre_gu, r_act, r_act_tgt, r_off, r_load, r_gu_tgt, arg, sm, tid, gid);
}

kernel void boep_rcell_hf(
    device const half* r_pre_gu [[buffer(0)]],
    device const half* r_act [[buffer(1)]],
    device const float* r_act_tgt [[buffer(2)]],
    device const uint* r_off [[buffer(3)]],
    device const uint* r_load [[buffer(4)]],
    device float* r_gu_tgt [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup RcellSm sm;
    rcell_invert(r_pre_gu, r_act, r_act_tgt, r_off, r_load, r_gu_tgt, arg, sm, tid, gid);
}

kernel void boep_rcell_h16(
    device const half* r_pre_gu [[buffer(0)]],
    device const half* r_act [[buffer(1)]],
    device const float* r_act_tgt [[buffer(2)]],
    device const uint* r_off [[buffer(3)]],
    device const uint* r_load [[buffer(4)]],
    device half* r_gu_tgt [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]]
) {
    threadgroup RcellSm sm;
    rcell_invert(r_pre_gu, r_act, r_act_tgt, r_off, r_load, r_gu_tgt, arg, sm, tid, gid);
}

// Routed MoE expert_gate_up descent gradient across all 64 routed experts:
// out_grad[e, 512, 512] (+)= scale * sum_{p in e} X_moe[r_tok[p]]^T @ r_gu_tgt[p].
struct RguSm {
    half as_t[32 * 36];
    half bs_t[32 * 36];
    float cs_t[32 * 32];
    uint tg_tok[32];
};

template <typename TgtT>
METAL_FUNC void rgu_grad(
    device const half* x_moe,
    device const TgtT* r_gu_tgt,
    device const uint* r_off,
    device const uint* r_load,
    device const uint* r_tok,
    device float* out_grad,
    constant GemmArg& arg,
    threadgroup RguSm& sm,
    uint tid,
    uint sg,
    uint3 gid
) {
    uint exp_id = gid.z;
    uint load = r_load[exp_id];
    uint first = r_off[exp_id];
    uint row0 = gid.y * 32u;
    uint col0 = gid.x * 32u;
    ulong dst_base = ulong(exp_id) * 512u * 512u;
    if (load == 0u) {
        if (arg.accum == 0u) {
            for (uint e4 = tid; e4 < 256u; e4 += 128u) {
                uint r = e4 >> 3;
                uint col4 = (e4 & 7u) << 2;
                *reinterpret_cast<device float4*>(out_grad + dst_base + ulong(row0 + r) * 512u + (col0 + col4)) = float4(0.0f);
            }
        }
        return;
    }

    uint sg_r = (sg >> 1) * 16u;
    uint sg_c = (sg & 1u) * 16u;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint pb = 0u; pb < load; pb += 32u) {
        if (tid < 32u) {
            uint p_idx = pb + tid;
            sm.tg_tok[tid] = (p_idx < load) ? r_tok[first + p_idx] : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e4 = tid; e4 < 256u; e4 += 128u) {
            uint k = e4 >> 3;
            uint c4 = (e4 & 7u) << 2;
            uint p_idx = pb + k;
            if (p_idx < load) {
                *reinterpret_cast<threadgroup half4*>(sm.as_t + k * 36u + c4) =
                    *reinterpret_cast<device const half4*>(x_moe + ulong(sm.tg_tok[k]) * 512u + (row0 + c4));
                *reinterpret_cast<threadgroup half4*>(sm.bs_t + k * 36u + c4) =
                    load_h4(r_gu_tgt + ulong(first + p_idx) * 512u + (col0 + c4));
            } else {
                *reinterpret_cast<threadgroup half4*>(sm.as_t + k * 36u + c4) = half4(0.0f);
                *reinterpret_cast<threadgroup half4*>(sm.bs_t + k * 36u + c4) = half4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sm.as_t + kk * 36u + (sg_r + 0u), 36u, ulong2(0, 0), true);
            simdgroup_load(a1, sm.as_t + kk * 36u + (sg_r + 8u), 36u, ulong2(0, 0), true);
            simdgroup_load(b0, sm.bs_t + kk * 36u + (sg_c + 0u), 36u);
            simdgroup_load(b1, sm.bs_t + kk * 36u + (sg_c + 8u), 36u);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, sm.cs_t + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);
    simdgroup_store(acc01, sm.cs_t + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);
    simdgroup_store(acc10, sm.cs_t + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);
    simdgroup_store(acc11, sm.cs_t + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e4 = tid; e4 < 256u; e4 += 128u) {
        uint r = e4 >> 3;
        uint col4 = (e4 & 7u) << 2;
        device float4* dst = reinterpret_cast<device float4*>(out_grad + dst_base + ulong(row0 + r) * 512u + (col0 + col4));
        float4 val = (*reinterpret_cast<threadgroup float4*>(sm.cs_t + (e4 << 2))) * arg.scale;
        *dst = (arg.accum != 0u) ? (*dst + val) : val;
    }
}

kernel void boep_rgu_grad_h16(
    device const half* x_moe [[buffer(0)]],
    device const half* r_gu_tgt [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device const uint* r_tok [[buffer(4)]],
    device float* out_grad [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    threadgroup RguSm sm;
    rgu_grad(x_moe, r_gu_tgt, r_off, r_load, r_tok, out_grad, arg, sm, tid, sg, gid);
}

kernel void boep_rgu_grad(
    device const half* x_moe [[buffer(0)]],
    device const float* r_gu_tgt [[buffer(1)]],
    device const uint* r_off [[buffer(2)]],
    device const uint* r_load [[buffer(3)]],
    device const uint* r_tok [[buffer(4)]],
    device float* out_grad [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    threadgroup RguSm sm;
    rgu_grad(x_moe, r_gu_tgt, r_off, r_load, r_tok, out_grad, arg, sm, tid, sg, gid);
}
