//! Metal 4 FlashAttention, block-sparse GQA attention, and pullback emitters.

use alloc::format;
use alloc::string::{String, ToString};

use super::super::uop::{AttnMask, Dim, KernelSpec, Pattern, Shape};
use super::emit::{NEG, buf, fill, flash_tops, signature};

/// GQA + block-sparse online-softmax attention (`4K` -> `1M` hierarchical PISA)
/// using MLX/`cutile-rs` `log2`-domain `fast::exp2` and mask block skipping.
pub(super) fn sparse_attn(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::BlockSparseAttn {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        mask,
        canvas0,
        q_buf,
        k_buf,
        v_buf,
        sel_buf,
        cnt_buf,
        out_buf,
        scale_param,
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let nsg = (t / 32).max(1);
    let per = match head_dim {
        Dim::Lit(d) => d.div_ceil(t).clamp(1, 4),
        Dim::Sym(_) | Dim::Var(_) => 2,
    };
    let scale_expr = scale_param.map_or_else(
        || String::from("metal::precise::rsqrt(float(D))"),
        |i| format!("float(arg.{})", spec.scalars[i].name),
    );
    let j_lim = if mask.masked() {
        "((int(i) + int(SK) - int(SQ) + 1) <= 0 ? 0u : min(SK, uint(int(i) + int(SK) - int(SQ) + 1)))"
    } else {
        "SK"
    };
    let mut s = signature(
        spec,
        &[
            "uint2 tg [[threadgroup_position_in_grid]]",
            "uint2 tv [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    s.push_str("    uint tid = tv.x;\n");
    if flash_tops(spec) {
        s.push_str(&format!(
            "#define FLASH_SPARSE_TOPS 1\n#define Q_TY {}\n#define CAUSAL {}\n",
            super::emit::metal_ty(spec.bufs[*q_buf].dtype),
            u8::from(mask.masked()),
        ));
    }
    if spec.bufs.len() > 6 {
        s.push_str(&format!("#define SPARSE_LSE_BUF {}\n", buf(spec, 6)));
    }
    let canvas_s = u8::from(*mask == AttnMask::Canvas).to_string();
    s.push_str(&fill(
        crate::shaders::FLASH_SPARSE,
        &[
            ("@NSG@", &nsg.to_string()),
            ("@T@", &t.to_string()),
            ("@PER@", &per.to_string()),
            ("@CH@", &(t * per).to_string()),
            ("@D@", &head_dim.expr_in(&spec.dims)),
            ("@SQ@", &seq_q.expr_in(&spec.dims)),
            ("@SK@", &seq_kv.expr_in(&spec.dims)),
            ("@H@", &heads.expr_in(&spec.dims)),
            ("@KVH@", &kv_heads.expr_in(&spec.dims)),
            ("@BS@", &block_size.expr_in(&spec.dims)),
            ("@SELK@", &sel_k.expr_in(&spec.dims)),
            ("@JLIM@", j_lim),
            ("@CANVAS@", &canvas_s),
            ("@C0@", &canvas0.expr_in(&spec.dims)),
            ("@SCALE@", &scale_expr),
            ("@NEG@", NEG),
            ("@Q@", &buf(spec, *q_buf)),
            ("@K@", &buf(spec, *k_buf)),
            ("@V@", &buf(spec, *v_buf)),
            ("@SEL@", &buf(spec, *sel_buf)),
            ("@CNT@", &buf(spec, *cnt_buf)),
            ("@OUT@", &buf(spec, *out_buf)),
            ("@OTY@", super::emit::metal_ty(spec.bufs[*out_buf].dtype)),
        ],
    ));
    s
}

struct PullMeta {
    t: u32,
    nsg: u32,
    per: u32,
    scale_expr: String,
    j_lim: &'static str,
    qi_start: &'static str,
    canvas_u8: u8,
    c0_expr: String,
}

fn pull_dense(spec: &KernelSpec, p: &Pattern, m: &PullMeta) -> String {
    let Pattern::SparseAttnPull {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        mask,
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        dq_buf,
        dk_buf,
        dv_buf,
        ..
    } = p
    else {
        return String::new();
    };
    let pull_mode = if flash_tops(spec) {
        "#define FLASH_PULL_DENSE_TOPS 1\n"
    } else {
        "#define FLASH_PULL_DENSE 1\n"
    };
    format!(
        "{pull_mode}\
         #define NSG {}\n\
         #define T_THREADS {}u\n\
         #define PER {}\n\
         #define CH {}u\n\
         #define D_DIM {}\n\
         #define SQ_DIM {}\n\
         #define SK_DIM {}\n\
         #define H_DIM {}\n\
         #define KVH_DIM {}\n\
         #define CAUSAL {}\n\
         #define CANVAS {}\n\
         #define C0_DIM {}\n\
         #define JLIM ({})\n\
         #define QISTART ({})\n\
         #define SCALE_EXPR ({})\n\
         #define Q_BUF {}\n\
         #define K_BUF {}\n\
         #define V_BUF {}\n\
         #define DO_BUF {}\n\
         #define LSE_BUF {}\n\
         #define DDOT_BUF {}\n\
         #define DQ_BUF {}\n\
         #define DK_BUF {}\n\
         #define DV_BUF {}\n\
         #define Q_TY {}\n\
         #define DQ_TY {}\n\
         #define DK_TY {}\n\
         #define DV_TY {}\n\
         {}",
        m.nsg,
        m.t,
        m.per,
        m.t * m.per,
        head_dim.expr_in(&spec.dims),
        seq_q.expr_in(&spec.dims),
        seq_kv.expr_in(&spec.dims),
        heads.expr_in(&spec.dims),
        kv_heads.expr_in(&spec.dims),
        u8::from(mask.masked()),
        m.canvas_u8,
        m.c0_expr,
        m.j_lim,
        m.qi_start,
        m.scale_expr,
        buf(spec, *q_buf),
        buf(spec, *k_buf),
        buf(spec, *v_buf),
        buf(spec, *do_buf),
        buf(spec, 8),
        buf(spec, 9),
        buf(spec, *dq_buf),
        buf(spec, *dk_buf),
        buf(spec, *dv_buf),
        super::emit::metal_ty(spec.bufs[*q_buf].dtype),
        super::emit::metal_ty(spec.bufs[*dq_buf].dtype),
        super::emit::metal_ty(spec.bufs[*dk_buf].dtype),
        super::emit::metal_ty(spec.bufs[*dv_buf].dtype),
        crate::shaders::FLASH,
    )
}

fn pull_split(spec: &KernelSpec, p: &Pattern, m: &PullMeta) -> String {
    let Pattern::SparseAttnPull {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        mask,
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        dq_buf,
        dk_buf,
        dv_buf,
        ..
    } = p
    else {
        return String::new();
    };
    let split_h = match spec.bufs[*dk_buf].shape {
        Shape::BatchedMat(d0, _, _) => {
            d0.same_in(*heads, &spec.dims) && !heads.same_in(*kv_heads, &spec.dims)
        }
        _ => false,
    };
    let tops_def = if flash_tops(spec) {
        format!(
            "#define FLASH_SPULL_TOPS 1\n#define Q_TY {}\n#define CAUSAL {}\n",
            super::emit::metal_ty(spec.bufs[*q_buf].dtype),
            u8::from(mask.masked()),
        )
    } else {
        String::new()
    };
    let rev_def = if spec.bufs.len() >= 13 {
        let dk_dim = match spec.bufs[*dk_buf].shape {
            Shape::BatchedMat(d0, _, _) => d0.expr_in(&spec.dims),
            _ => String::from("1u"),
        };
        format!(
            "#define REV_MODE 1\n#define REV_OFF_BUF {}\n#define REV_Q_BUF {}\n#define DKH_DIM {}\n",
            buf(spec, 11),
            buf(spec, 12),
            dk_dim,
        )
    } else {
        String::from("#define REV_MODE 0\n#define DKH_DIM 1u\n")
    };
    format!(
        "{tops_def}{rev_def}#define SPLIT_H {}\n\
         #define NSG {}\n\
         #define T_THREADS {}u\n\
         #define PER {}\n\
         #define CH {}u\n\
         #define D_DIM {}\n\
         #define SQ_DIM {}\n\
         #define SK_DIM {}\n\
         #define H_DIM {}\n\
         #define KVH_DIM {}\n\
         #define BS_DIM {}\n\
         #define SELK_DIM {}\n\
         #define CANVAS {}\n\
         #define C0_DIM {}\n\
         #define JLIM ({})\n\
         #define QISTART ({})\n\
         #define SCALE_EXPR ({})\n\
         #define Q_BUF {}\n\
         #define K_BUF {}\n\
         #define V_BUF {}\n\
         #define DO_BUF {}\n\
         #define SEL_BUF {}\n\
         #define CNT_BUF {}\n\
         #define LSE_BUF {}\n\
         #define DDOT_BUF {}\n\
         #define DQ_BUF {}\n\
         #define DK_BUF {}\n\
         #define DV_BUF {}\n\
         #define DQ_TY {}\n\
         #define DK_TY {}\n\
         #define DV_TY {}\n\
         {}",
        u8::from(split_h),
        m.nsg,
        m.t,
        m.per,
        m.t * m.per,
        head_dim.expr_in(&spec.dims),
        seq_q.expr_in(&spec.dims),
        seq_kv.expr_in(&spec.dims),
        heads.expr_in(&spec.dims),
        kv_heads.expr_in(&spec.dims),
        block_size.expr_in(&spec.dims),
        sel_k.expr_in(&spec.dims),
        m.canvas_u8,
        m.c0_expr,
        m.j_lim,
        m.qi_start,
        m.scale_expr,
        buf(spec, *q_buf),
        buf(spec, *k_buf),
        buf(spec, *v_buf),
        buf(spec, *do_buf),
        buf(spec, *sel_buf),
        buf(spec, *cnt_buf),
        buf(spec, 9),
        buf(spec, 10),
        buf(spec, *dq_buf),
        buf(spec, *dk_buf),
        buf(spec, *dv_buf),
        super::emit::metal_ty(spec.bufs[*dq_buf].dtype),
        super::emit::metal_ty(spec.bufs[*dk_buf].dtype),
        super::emit::metal_ty(spec.bufs[*dv_buf].dtype),
        crate::shaders::FLASH_SPULL,
    )
}

const PULL_TPL: &str = "    threadgroup float sm[@NSG@];
    threadgroup float ps[@T@];
    uint D = @D@; uint SQ = @SQ@; uint SK = @SK@;
    uint H = @H@; uint KVH = max(1u, @KVH@);
    uint BS = max(1u, @BS@); uint SELK = @SELK@;
    float scale = @SCALE@;
    float scale_log2 = scale * 1.44269504f;
    if (tg.y == 0u) {
        uint idx_q = tg.x;
        if (idx_q >= H * SQ) return;
        uint h = idx_q / SQ;
        uint qi = idx_q - h * SQ;
        uint kvh = (h * KVH) / max(1u, H);
        uint q_blk = qi / BS;
        uint cnt_b = min(@CNT@[q_blk], SELK);
        uint j_lim = @JLIM@;
        ulong qb = (ulong(h) * SQ + qi) * D;
        ulong kv = ulong(kvh) * SK * D;
        float m_i = @NEG@; float l_i = 0.0f; float d_num = 0.0f;
        for (uint sb = 0u; sb < cnt_b; ++sb) {
            uint blk = @SEL@[ulong(q_blk) * SELK + sb];
            uint b_start = blk * BS;
            if (b_start >= j_lim) continue;
            uint b_end = min(b_start + BS, j_lim);
            for (uint j0 = b_start; j0 < b_end; j0 += @T@u) {
                uint j = j0 + tid;
                bool ok = j < b_end;
                if (@CANVAS@ != 0u) { int qa = int(qi) + int(SK) - int(SQ); ok = ok && (qa < int(@C0@) ? (j <= uint(qa)) : ((j < (@C0@)) || (j == uint(qa)))); }
                float s = @NEG@; float dp = 0.0f;
                if (ok) {
                    float dot = 0.0f;
                    ulong kb = kv + ulong(j) * D;
                    for (uint d = 0u; d < D; ++d) {
                        dot = fma(float(@Q@[qb + d]), float(@K@[kb + d]), dot);
                        dp = fma(float(@DO@[qb + d]), float(@V@[kb + d]), dp);
                    }
                    s = dot * scale_log2;
                }
                float tm = simd_max(s);
                if (lane == 0u) sm[sg] = tm;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tm = sm[0];
                for (uint x = 1u; x < @NSG@u; ++x) tm = max(tm, sm[x]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float m_new = max(m_i, tm);
                float p = ok ? exp2(s - m_new) : 0.0f;
                float ts = simd_sum(p);
                if (lane == 0u) sm[sg] = ts;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ts = sm[0];
                for (uint x = 1u; x < @NSG@u; ++x) ts += sm[x];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float td = simd_sum(p * dp);
                if (lane == 0u) sm[sg] = td;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                td = sm[0];
                for (uint x = 1u; x < @NSG@u; ++x) td += sm[x];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float alpha = (m_i == @NEG@) ? 0.0f : exp2(m_i - m_new);
                l_i = l_i * alpha + ts;
                d_num = d_num * alpha + td;
                m_i = m_new;
            }
        }
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float d_i = d_num * inv_l;
        for (uint d0 = 0u; d0 < D; d0 += @CH@u) {
            float acc[@PER@];
            #pragma unroll
            for (uint x = 0u; x < @PER@u; ++x) acc[x] = 0.0f;
            if (l_i > 0.0f) {
                for (uint sb = 0u; sb < cnt_b; ++sb) {
                    uint blk = @SEL@[ulong(q_blk) * SELK + sb];
                    uint b_start = blk * BS;
                    if (b_start >= j_lim) continue;
                    uint b_end = min(b_start + BS, j_lim);
                    for (uint j0 = b_start; j0 < b_end; j0 += @T@u) {
                        uint j = j0 + tid;
                        bool ok = j < b_end;
                        if (@CANVAS@ != 0u) { int qa = int(qi) + int(SK) - int(SQ); ok = ok && (qa < int(@C0@) ? (j <= uint(qa)) : ((j < (@C0@)) || (j == uint(qa)))); }
                        float ds = 0.0f;
                        if (ok) {
                            float dot = 0.0f; float dp = 0.0f;
                            ulong kb = kv + ulong(j) * D;
                            for (uint d = 0u; d < D; ++d) {
                                dot = fma(float(@Q@[qb + d]), float(@K@[kb + d]), dot);
                                dp = fma(float(@DO@[qb + d]), float(@V@[kb + d]), dp);
                            }
                            float p = exp2(dot * scale_log2 - m_i) * inv_l;
                            ds = p * (dp - d_i);
                        }
                        ps[tid] = ds;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        uint cnt_t = min(@T@u, b_end - j0);
                        #pragma unroll
                        for (uint x = 0u; x < @PER@u; ++x) {
                            uint d = d0 + tid + x * @T@u;
                            if (d < D) {
                                float a = acc[x];
                                for (uint jj = 0u; jj < cnt_t; ++jj)
                                    a = fma(ps[jj], float(@K@[kv + ulong(j0 + jj) * D + d]), a);
                                acc[x] = a;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            #pragma unroll
            for (uint x = 0u; x < @PER@u; ++x) {
                uint d = d0 + tid + x * @T@u;
                if (d < D) @DQ@[qb + d] = @DQTY@(acc[x] * scale);
            }
        }
    } else {
        uint idx_kv = tg.x;
        if (idx_kv >= KVH * SK) return;
        uint kvh = idx_kv / SK;
        uint kj = idx_kv - kvh * SK;
        uint kv_blk = kj / BS;
        ulong kv = ulong(kvh) * SK * D;
        ulong kv_off = kv + ulong(kj) * D;
        uint h_lo = (kvh * H + KVH - 1u) / KVH;
        uint h_hi = min(H, ((kvh + 1u) * H + KVH - 1u) / KVH);
        uint qi_start = @QISTART@;
        uint n_qblk = (SQ + BS - 1u) / BS;
        for (uint d0 = 0u; d0 < D; d0 += @CH@u) {
            float dk[@PER@];
            float dv[@PER@];
            #pragma unroll
            for (uint x = 0u; x < @PER@u; ++x) { dk[x] = 0.0f; dv[x] = 0.0f; }
            for (uint q_blk = qi_start / BS; q_blk < n_qblk; ++q_blk) {
                uint cnt_b = min(@CNT@[q_blk], SELK);
                uint mult = 0u;
                for (uint sb = 0u; sb < cnt_b; ++sb) {
                    if (@SEL@[ulong(q_blk) * SELK + sb] == kv_blk) mult += 1u;
                }
                if (mult == 0u) continue;
                uint qi0 = max(q_blk * BS, qi_start);
                uint qi1 = min((q_blk + 1u) * BS, SQ);
                for (uint h = h_lo; h < h_hi; ++h) {
                    for (uint qi = qi0; qi < qi1; ++qi) {
                        ulong qb = (ulong(h) * SQ + qi) * D;
                        uint j_lim = @JLIM@;
                        float p_qk = 0.0f; float p_ov = 0.0f;
                        for (uint d = tid; d < D; d += @T@u) {
                            p_qk = fma(float(@Q@[qb + d]), float(@K@[kv_off + d]), p_qk);
                            p_ov = fma(float(@DO@[qb + d]), float(@V@[kv_off + d]), p_ov);
                        }
                        p_qk = simd_sum(p_qk);
                        if (lane == 0u) sm[sg] = p_qk;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float s_tgt = sm[0];
                        for (uint x = 1u; x < @NSG@u; ++x) s_tgt += sm[x];
                        s_tgt *= scale_log2;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        p_ov = simd_sum(p_ov);
                        if (lane == 0u) sm[sg] = p_ov;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float dp_tgt = sm[0];
                        for (uint x = 1u; x < @NSG@u; ++x) dp_tgt += sm[x];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float m_i = @NEG@; float l_i = 0.0f; float d_num = 0.0f;
                        for (uint sb = 0u; sb < cnt_b; ++sb) {
                            uint blk = @SEL@[ulong(q_blk) * SELK + sb];
                            uint b_start = blk * BS;
                            if (b_start >= j_lim) continue;
                            uint b_end = min(b_start + BS, j_lim);
                            for (uint j0 = b_start; j0 < b_end; j0 += @T@u) {
                                uint j = j0 + tid;
                                bool ok = j < b_end;
                                if (@CANVAS@ != 0u) { int qa = int(qi) + int(SK) - int(SQ); ok = ok && (qa < int(@C0@) ? (j <= uint(qa)) : ((j < (@C0@)) || (j == uint(qa)))); }
                                float s = @NEG@; float dp = 0.0f;
                                if (ok) {
                                    float dot = 0.0f;
                                    ulong kb = kv + ulong(j) * D;
                                    for (uint d = 0u; d < D; ++d) {
                                        dot = fma(float(@Q@[qb + d]), float(@K@[kb + d]), dot);
                                        dp = fma(float(@DO@[qb + d]), float(@V@[kb + d]), dp);
                                    }
                                    s = dot * scale_log2;
                                }
                                float tm = simd_max(s); if (lane == 0u) sm[sg] = tm;
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                tm = sm[0]; for (uint x = 1u; x < @NSG@u; ++x) tm = max(tm, sm[x]);
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                float m_new = max(m_i, tm);
                                float p = ok ? exp2(s - m_new) : 0.0f;
                                float ts = simd_sum(p); if (lane == 0u) sm[sg] = ts;
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                ts = sm[0]; for (uint x = 1u; x < @NSG@u; ++x) ts += sm[x];
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                float td = simd_sum(p * dp); if (lane == 0u) sm[sg] = td;
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                td = sm[0]; for (uint x = 1u; x < @NSG@u; ++x) td += sm[x];
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                                float alpha = (m_i == @NEG@) ? 0.0f : exp2(m_i - m_new);
                                l_i = l_i * alpha + ts; d_num = d_num * alpha + td; m_i = m_new;
                            }
                        }
                        if (l_i > 0.0f) {
                            float inv_l = 1.0f / l_i;
                            float d_i = d_num * inv_l;
                            float p_t = exp2(s_tgt - m_i) * inv_l;
                            float w_v = float(mult) * p_t;
                            float w_k = w_v * (dp_tgt - d_i);
                            if (@CANVAS@ != 0u && kj >= (@C0@) && int(qi) != int(kj) + int(SQ) - int(SK)) { w_v = 0.0f; w_k = 0.0f; }
                            #pragma unroll
                            for (uint x = 0u; x < @PER@u; ++x) {
                                uint d = d0 + tid + x * @T@u;
                                if (d < D) {
                                    dk[x] = fma(w_k, float(@Q@[qb + d]), dk[x]);
                                    dv[x] = fma(w_v, float(@DO@[qb + d]), dv[x]);
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (uint x = 0u; x < @PER@u; ++x) {
                uint d = d0 + tid + x * @T@u;
                if (d < D) {
                    @DK@[kv_off + d] = @DKTY@(dk[x] * scale);
                    @DV@[kv_off + d] = @DVTY@(dv[x]);
                }
            }
        }
    }
}
";

fn pull_fallback(spec: &KernelSpec, p: &Pattern, m: &PullMeta) -> String {
    let Pattern::SparseAttnPull {
        seq_q,
        seq_kv,
        heads,
        kv_heads,
        head_dim,
        block_size,
        sel_k,
        q_buf,
        k_buf,
        v_buf,
        do_buf,
        sel_buf,
        cnt_buf,
        dq_buf,
        dk_buf,
        dv_buf,
        ..
    } = p
    else {
        return String::new();
    };
    fill(
        PULL_TPL,
        &[
            ("@NSG@", &m.nsg.to_string()),
            ("@T@", &m.t.to_string()),
            ("@PER@", &m.per.to_string()),
            ("@CH@", &(m.t * m.per).to_string()),
            ("@D@", &head_dim.expr_in(&spec.dims)),
            ("@SQ@", &seq_q.expr_in(&spec.dims)),
            ("@SK@", &seq_kv.expr_in(&spec.dims)),
            ("@H@", &heads.expr_in(&spec.dims)),
            ("@KVH@", &kv_heads.expr_in(&spec.dims)),
            ("@BS@", &block_size.expr_in(&spec.dims)),
            ("@SELK@", &sel_k.expr_in(&spec.dims)),
            ("@JLIM@", m.j_lim),
            ("@CANVAS@", &m.canvas_u8.to_string()),
            ("@C0@", &m.c0_expr),
            ("@QISTART@", m.qi_start),
            ("@SCALE@", &m.scale_expr),
            ("@NEG@", NEG),
            ("@Q@", &buf(spec, *q_buf)),
            ("@K@", &buf(spec, *k_buf)),
            ("@V@", &buf(spec, *v_buf)),
            ("@DO@", &buf(spec, *do_buf)),
            ("@SEL@", &buf(spec, *sel_buf)),
            ("@CNT@", &buf(spec, *cnt_buf)),
            ("@DQ@", &buf(spec, *dq_buf)),
            ("@DK@", &buf(spec, *dk_buf)),
            ("@DV@", &buf(spec, *dv_buf)),
            ("@DQTY@", super::emit::metal_ty(spec.bufs[*dq_buf].dtype)),
            ("@DKTY@", super::emit::metal_ty(spec.bufs[*dk_buf].dtype)),
            ("@DVTY@", super::emit::metal_ty(spec.bufs[*dv_buf].dtype)),
        ],
    )
}

/// Zero-atomic GQA block-sparse EM attention pullback (`tg.y == 0` -> `dQ`,
/// `tg.y == 1` -> `dK`/`dV`, `0` FP atomics, `0 B` spills).
pub(super) fn sparse_pull(spec: &KernelSpec, p: &Pattern) -> String {
    let Pattern::SparseAttnPull {
        head_dim,
        mask,
        canvas0,
        sel_buf,
        cnt_buf,
        scale_param,
        ..
    } = p
    else {
        return String::new();
    };
    let t = spec.schedule.threads;
    let meta = PullMeta {
        t,
        nsg: (t / 32).max(1),
        per: match head_dim {
            Dim::Lit(d) => d.div_ceil(t).clamp(1, 2),
            Dim::Sym(_) | Dim::Var(_) => 2,
        },
        scale_expr: scale_param.map_or_else(
            || String::from("metal::precise::rsqrt(float(D))"),
            |i| format!("float(arg.{})", spec.scalars[i].name),
        ),
        j_lim: if mask.masked() {
            "((int(qi) + int(SK) - int(SQ) + 1) <= 0 ? 0u : min(SK, uint(int(qi) + int(SK) - int(SQ) + 1)))"
        } else {
            "SK"
        },
        qi_start: if mask.masked() {
            "((int(kj) + int(SQ) - int(SK)) > 0 ? uint(int(kj) + int(SQ) - int(SK)) : 0u)"
        } else {
            "0u"
        },
        canvas_u8: u8::from(*mask == AttnMask::Canvas),
        c0_expr: canvas0.expr_in(&spec.dims),
    };
    let mut s = signature(
        spec,
        &[
            "uint2 tg [[threadgroup_position_in_grid]]",
            "uint2 tv [[thread_position_in_threadgroup]]",
            "uint lane [[thread_index_in_simdgroup]]",
            "uint sg [[simdgroup_index_in_threadgroup]]",
        ],
    );
    s.push_str("    uint tid = tv.x;\n");
    let body = if *sel_buf == *cnt_buf && spec.bufs.len() >= 10 {
        pull_dense(spec, p, &meta)
    } else if *sel_buf != *cnt_buf && spec.bufs.len() >= 11 {
        pull_split(spec, p, &meta)
    } else {
        pull_fallback(spec, p, &meta)
    };
    s.push_str(&body);
    s
}
