// Shared ABI (GemmArg + static_asserts) and headers injected by state::boep_tops_source().

#ifndef RO_RELAX
#define RO_RELAX 0
#endif
#ifndef RO_P_H16
#define RO_P_H16 0
#endif
#if RO_P_H16 != 0
typedef half ro_p_t;
typedef half4 ro_p4_t;
#else
typedef bfloat ro_p_t;
typedef bfloat4 ro_p4_t;
#endif
#ifndef RO_LOG_BM
#define RO_LOG_BM 64u
#endif
#ifndef RO_LOG_BN
#define RO_LOG_BN 128u
#endif
#ifndef RO_LOG_SG
#define RO_LOG_SG 8
#endif
#ifndef RO_DEL_BM
#define RO_DEL_BM 32u
#endif
#ifndef RO_DEL_BN
#define RO_DEL_BN 128u
#endif
#ifndef RO_DEL_SG
#define RO_DEL_SG 4
#endif
#ifndef RO_GRD_BM
#define RO_GRD_BM 64u
#endif
#ifndef RO_GRD_BN
#define RO_GRD_BN 64u
#endif
#ifndef RO_GRD_SG
#define RO_GRD_SG 4
#endif

// Vectorized half4 exact sign flip (dst = -src) so boep_ro_grad_bf16 computes
// (-X_ro)^T @ (-P) = +X_ro^T @ P directly with 0 B TGEM and 0 B spills.
kernel void boep_neg_h16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint base = gid * 4u;
    if (base >= count) return;
    if (base + 4u <= count && ((ulong(src) | ulong(dst)) & 7ul) == 0ul) {
        reinterpret_cast<device half4*>(dst)[gid] = -reinterpret_cast<device const half4*>(src)[gid];
        return;
    }
    const uint lim = min(base + 4u, count);
    for (uint idx = base; idx < lim; ++idx) {
        dst[idx] = -src[idx];
    }
}

template <matmul2d_descriptor::mode Mode>
METAL_FUNC void ro_delta(
    device ro_p_t* p_bf16,
    device half* weights,
    device float* delta,
    constant GemmArg& arg,
    uint2 tile
) {
    constexpr auto desc = matmul2d_descriptor(
        RO_DEL_BM, RO_DEL_BN, static_cast<int>(dynamic_extent), false, true, (RO_RELAX != 0), Mode);
    matmul2d<desc, execution_simdgroups<RO_DEL_SG>> op;
    const uint row0 = tile.y * RO_DEL_BM;
    const uint col0 = tile.x * RO_DEL_BN;
    if (row0 >= arg.m_dim || col0 >= arg.n_dim) return;
    auto a = tensor(p_bf16, dextents<int32_t, 2>{int32_t(arg.k_dim), int32_t(arg.m_dim)});
    auto b = tensor(
        weights + ulong(arg.offset),
        dextents<int32_t, 2>{int32_t(arg.k_dim), int32_t(arg.n_dim)},
        array<int32_t, 2>{1, int32_t(arg.aux)});
    auto c = tensor(delta, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.m_dim)});
    if (row0 + RO_DEL_BM <= arg.m_dim && col0 + RO_DEL_BN <= arg.n_dim) {
        auto a_tile = a.slice<dynamic_extent, RO_DEL_BM>(0, int32_t(row0));
        auto b_tile = b.slice<dynamic_extent, RO_DEL_BN>(0, int32_t(col0));
        auto c_tile = c.slice<RO_DEL_BN, RO_DEL_BM>(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    } else {
        auto a_tile = a.slice(0, int32_t(row0));
        auto b_tile = b.slice(0, int32_t(col0));
        auto c_tile = c.slice(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    }
}

// Direct hardware TensorOps ro_p_t x FP16 -> FP32 readout expectation (overwrite):
// delta[T, 512] = P_neg[T, B_v] @ E_ro_h16^T[B_v, 512] (0 B TGEM, 0 B spill).
kernel void boep_ro_delta_bf16(
    device ro_p_t* p_bf16 [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device float* delta [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    ro_delta<matmul2d_descriptor::mode::multiply>(p_bf16, weights, delta, arg, tile);
}

// Direct hardware TensorOps ro_p_t x FP16 -> FP32 readout expectation (accumulate):
// delta[T, 512] += P_neg[T, B_v] @ E_ro_h16^T[B_v, 512] (0 B TGEM, 0 B spill).
kernel void boep_ro_delta_bf16_acc(
    device ro_p_t* p_bf16 [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device float* delta [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    ro_delta<matmul2d_descriptor::mode::multiply_accumulate>(p_bf16, weights, delta, arg, tile);
}

template <matmul2d_descriptor::mode Mode>
METAL_FUNC void ro_grad(
    device half* x_ro,
    device ro_p_t* p_bf16,
    device float* g_ro,
    constant GemmArg& arg,
    uint2 tile
) {
    constexpr auto desc = matmul2d_descriptor(
        RO_GRD_BM, RO_GRD_BN, static_cast<int>(dynamic_extent), true, false, (RO_RELAX != 0), Mode);
    matmul2d<desc, execution_simdgroups<RO_GRD_SG>> op;
    const uint row0 = tile.y * RO_GRD_BM;
    const uint col0 = tile.x * RO_GRD_BN;
    if (row0 >= arg.m_dim || col0 >= arg.n_dim) return;
    auto a = tensor(x_ro, dextents<int32_t, 2>{int32_t(arg.m_dim), int32_t(arg.rows)});
    auto b = tensor(p_bf16, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.rows)});
    auto c = tensor(
        g_ro + ulong(arg.offset),
        dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.m_dim)},
        array<int32_t, 2>{1, int32_t(arg.aux)});
    if (row0 + RO_GRD_BM <= arg.m_dim && col0 + RO_GRD_BN <= arg.n_dim) {
        auto a_tile = a.slice<RO_GRD_BM, dynamic_extent>(int32_t(row0), 0);
        auto b_tile = b.slice<RO_GRD_BN, dynamic_extent>(int32_t(col0), 0);
        auto c_tile = c.slice<RO_GRD_BN, RO_GRD_BM>(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    } else {
        auto a_tile = a.slice(int32_t(row0), 0);
        auto b_tile = b.slice(int32_t(col0), 0);
        auto c_tile = c.slice(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    }
}

// Direct hardware TensorOps FP16 x ro_p_t -> FP32 readout gradient (overwrite, 0 B TGEM, 0 B spill).
kernel void boep_ro_grad_bf16(
    device half* x_ro [[buffer(0)]],
    device ro_p_t* p_bf16 [[buffer(1)]],
    device float* g_ro [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    ro_grad<matmul2d_descriptor::mode::multiply>(x_ro, p_bf16, g_ro, arg, tile);
}

// Direct hardware TensorOps FP16 x ro_p_t -> FP32 readout gradient (accumulate, 0 B TGEM, 0 B spill).
kernel void boep_ro_grad_bf16_acc(
    device half* x_ro [[buffer(0)]],
    device ro_p_t* p_bf16 [[buffer(1)]],
    device float* g_ro [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    ro_grad<matmul2d_descriptor::mode::multiply_accumulate>(x_ro, p_bf16, g_ro, arg, tile);
}

// Metal 4 TensorOps exact full-vocab tile logits (kept for corpus reference path):
kernel void boep_ro_logits(
    device half* x_ro [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(128, 64, 512, false, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint row0 = tile.y * 128u;
    const uint col0 = tile.x * 64u;
    auto a = tensor(x_ro, dextents<int32_t, 2>{512, int32_t(arg.m_dim)});
    auto b = tensor(
        weights + ulong(arg.offset),
        dextents<int32_t, 2>{int32_t(arg.n_dim), 512},
        array<int32_t, 2>{1, int32_t(arg.aux)});
    auto c = tensor(logits, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.m_dim)});
    if (row0 + 128u <= arg.m_dim && col0 + 64u <= arg.n_dim) {
        auto a_tile = a.slice<512, 128>(0, int32_t(row0));
        auto b_tile = b.slice<64, 512>(int32_t(col0), 0);
        auto c_tile = c.slice<64, 128>(int32_t(col0), int32_t(row0));
        auto res = op.template get_destination_cooperative_tensor<
            decltype(a_tile), decltype(b_tile), float>();
        op.run(a_tile, b_tile, res);
        res.store(c_tile);
    } else {
        auto a_tile = a.slice(0, int32_t(row0));
        auto b_tile = b.slice(int32_t(col0), 0);
        auto c_tile = c.slice(int32_t(col0), int32_t(row0));
        auto res = op.template get_destination_cooperative_tensor<
            decltype(a_tile), decltype(b_tile), float>();
        op.run(a_tile, b_tile, res);
        res.store(c_tile);
    }
}

// Metal 4 TensorOps native FP16->FP32 exact probability-weighted embedding sum:
kernel void boep_ro_delta(
    device half* p_eq [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device float* delta_tmp [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint row0 = tile.y * 128u;
    const uint col0 = tile.x * 64u;
    auto a = tensor(p_eq, dextents<int32_t, 2>{int32_t(arg.k_dim), int32_t(arg.m_dim)});
    auto b = tensor(
        weights + ulong(arg.offset),
        dextents<int32_t, 2>{int32_t(arg.k_dim), int32_t(arg.n_dim)},
        array<int32_t, 2>{1, int32_t(arg.aux)});
    auto c = tensor(delta_tmp, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.m_dim)});
    if (row0 + 128u <= arg.m_dim && col0 + 64u <= arg.n_dim) {
        auto a_tile = a.slice<dynamic_extent, 128>(0, int32_t(row0));
        auto b_tile = b.slice<dynamic_extent, 64>(0, int32_t(col0));
        auto c_tile = c.slice<64, 128>(int32_t(col0), int32_t(row0));
        auto res = op.template get_destination_cooperative_tensor<
            decltype(a_tile), decltype(b_tile), float>();
        op.run(a_tile, b_tile, res);
        res.store(c_tile);
    } else {
        auto a_tile = a.slice(0, int32_t(row0));
        auto b_tile = b.slice(0, int32_t(col0));
        auto c_tile = c.slice(int32_t(col0), int32_t(row0));
        auto res = op.template get_destination_cooperative_tensor<
            decltype(a_tile), decltype(b_tile), float>();
        op.run(a_tile, b_tile, res);
        res.store(c_tile);
    }
}

// Metal 4 TensorOps transposed-left cross-covariance / Gram on forward FP16 activations:
// C_f32[M, N] (+)= scale * A_h16^T[M, T] @ B_h16[T, N] (0 B stack spill).
kernel void boep_tcross_hh(
    device half* a_buf [[buffer(0)]],
    device half* b_buf [[buffer(1)]],
    device float* c_buf [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint stride = 68u;
    threadgroup float tmp[64u * stride];
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), true, false, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint row0 = tile.y * 64u;
    const uint col0 = tile.x * 64u;
    const uint rows = min(64u, arg.m_dim - row0);
    const uint cols = min(64u, arg.n_dim - col0);
    auto a = tensor(a_buf, dextents<int32_t, 2>{int32_t(arg.m_dim), int32_t(arg.rows)});
    auto b = tensor(b_buf, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.rows)});
    auto t = tensor(
        tmp,
        dextents<int32_t, 2>{int32_t(cols), int32_t(rows)},
        array<int32_t, 2>{1, int32_t(stride)});
    if (rows == 64u && cols == 64u) {
        auto a_tile = a.slice<64, dynamic_extent>(int32_t(row0), 0);
        auto b_tile = b.slice<64, dynamic_extent>(int32_t(col0), 0);
        auto t_tile = t.slice<64, 64>(0, 0);
        op.run(a_tile, b_tile, t_tile);
    } else {
        auto a_tile = a.slice(int32_t(row0), 0);
        auto b_tile = b.slice(int32_t(col0), 0);
        op.run(a_tile, b_tile, t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = arg.scale;
    const uint tot = rows * cols;
    for (uint idx = tid; idx < tot; idx += 128u) {
        const uint r = idx / cols;
        const uint col = idx - r * cols;
        const ulong off = ulong(row0 + r) * ulong(arg.n_dim) + ulong(col0 + col);
        const float v = tmp[r * stride + col] * sc;
        c_buf[off] = (arg.accum != 0u) ? (c_buf[off] + v) : v;
    }
}

// Metal 4 TensorOps row-wise Gram matrix on forward FP16 activations:
// G_f32[T, T] = A_h16[T, D] @ A_h16^T[D, T] (64x64 direct store, zero spills).
kernel void boep_tgram_xx(
    device half* a_buf [[buffer(0)]],
    device float* g_buf [[buffer(1)]],
    constant GemmArg& arg [[buffer(2)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint row0 = tile.y * 64u;
    const uint col0 = tile.x * 64u;
    auto a = tensor(a_buf, dextents<int32_t, 2>{int32_t(arg.k_dim), int32_t(arg.m_dim)});
    auto b = tensor(a_buf, dextents<int32_t, 2>{int32_t(arg.k_dim), int32_t(arg.n_dim)});
    auto c = tensor(g_buf, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.m_dim)});
    if (row0 + 64u <= arg.m_dim && col0 + 64u <= arg.n_dim) {
        auto a_tile = a.slice<dynamic_extent, 64>(0, int32_t(row0));
        auto b_tile = b.slice<dynamic_extent, 64>(0, int32_t(col0));
        auto c_tile = c.slice<64, 64>(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    } else {
        auto a_tile = a.slice(0, int32_t(row0));
        auto b_tile = b.slice(0, int32_t(col0));
        auto c_tile = c.slice(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    }
}

// Pure 0B-TGEM Metal 4 TensorOps FP16 readout logits (tunable RO_LOG_BM x RO_LOG_BN x RO_LOG_SG).
kernel void boep_ro_logits_h16(
    device half* x_ro [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device half* logits_out [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        RO_LOG_BM, RO_LOG_BN, 512, false, false, (RO_RELAX != 0));
    matmul2d<desc, execution_simdgroups<RO_LOG_SG>> op;
    const uint row0 = tile.y * RO_LOG_BM;
    const uint col0 = tile.x * RO_LOG_BN;
    if (row0 >= arg.m_dim || col0 >= arg.n_dim) return;
    auto a = tensor(x_ro, dextents<int32_t, 2>{512, int32_t(arg.m_dim)});
    auto b = tensor(
        weights + ulong(arg.offset),
        dextents<int32_t, 2>{int32_t(arg.n_dim), 512},
        array<int32_t, 2>{1, int32_t(arg.aux)});
    auto c = tensor(logits_out, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.m_dim)});
    if (row0 + RO_LOG_BM <= arg.m_dim && col0 + RO_LOG_BN <= arg.n_dim) {
        auto a_tile = a.slice<512, RO_LOG_BM>(0, int32_t(row0));
        auto b_tile = b.slice<RO_LOG_BN, 512>(int32_t(col0), 0);
        auto c_tile = c.slice<RO_LOG_BN, RO_LOG_BM>(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    } else {
        auto a_tile = a.slice(0, int32_t(row0));
        auto b_tile = b.slice(int32_t(col0), 0);
        auto c_tile = c.slice(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    }
}

// Coalesced half4 exact FP32 log1p-tail LSE & loss directly from FP16 logits_out (1 TG/row, 256 threads).
kernel void boep_ro_lse_vec(
    device const half* logits [[buffer(0)]],
    device const uint* labels [[buffer(1)]],
    device float* lse_out [[buffer(2)]],
    device float* loss_out [[buffer(3)]],
    constant GemmArg& arg [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= arg.m_dim) return;
    const uint n = arg.n_dim;
    const bool vec4 = (n & 3u) == 0u;
    const uint n4 = vec4 ? (n >> 2u) : 0u;
    const device half* z_row = logits + ulong(row) * ulong(n);
    const device half4* z4 = reinterpret_cast<const device half4*>(z_row);
    float lmax = -INFINITY;
    if (vec4) {
        for (uint i = tid; i < n4; i += 256u) {
            const float4 v = float4(z4[i]);
            lmax = max(lmax, max(max(v.x, v.y), max(v.z, v.w)));
        }
    } else {
        for (uint c = tid; c < n; c += 256u) {
            lmax = max(lmax, float(z_row[c]));
        }
    }
    threadgroup float sm_m[8];
    threadgroup float sm_s[8];
    threadgroup uint sm_e[8];
    float wm = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sm_m[0];
        for (uint k = 1u; k < 8u; ++k) m = max(m, sm_m[k]);
        sm_m[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = sm_m[0];
    float ltail = 0.0f;
    uint leq = 0u;
    if (vec4) {
        for (uint i = tid; i < n4; i += 256u) {
            const float4 v = float4(z4[i]);
            const float4 e = select(float4(0.0f), exp(v - rmax), v < rmax);
            ltail += (e.x + e.y) + (e.z + e.w);
            leq += uint(v.x == rmax) + uint(v.y == rmax) + uint(v.z == rmax) + uint(v.w == rmax);
        }
    } else {
        for (uint c = tid; c < n; c += 256u) {
            const float v = float(z_row[c]);
            ltail += (v < rmax) ? exp(v - rmax) : 0.0f;
            leq += uint(v == rmax);
        }
    }
    float ws = simd_sum(ltail);
    uint we = simd_sum(leq);
    if (lane == 0u) {
        sm_s[sg] = ws;
        sm_e[sg] = we;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tail = 0.0f;
        uint eq = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            tail += sm_s[k];
            eq += sm_e[k];
        }
        const float tot = tail + float(max(eq, 1u) - 1u);
        const float lp = (tot <= 1.0e-4f)
            ? (tot - 0.5f * tot * tot + (1.0f / 3.0f) * tot * tot * tot)
            : log(1.0f + tot);
        const float lse = isfinite(rmax) ? (rmax + lp) : rmax;
        const uint y = labels[row];
        const float zy = float(z_row[ulong(y)]);
        lse_out[row] = lse;
        loss_out[row] = (isfinite(lse) && isfinite(zy)) ? max(lse - zy, 0.0f) : NAN;
    }
}

// Fused vectorized half4 softmax probability tile + Polya-Gamma readout precision:
// writes p_out[mb, vtile] AND accumulates prec_ro[v0 + col] += sum_r p*(1-p) / total_tokens
// in ONE pass (128 cols/TG, 256 threads = 8 simdgroups x 32 half4 cols, 4 KB TGEM).
// arg.m_dim = mb_rows, arg.n_dim = vtile, arg.offset = v0, arg.aux = VOCAB,
// arg.accum = accum_prec, arg.k_dim = total_tokens, arg.scale = -p_scale.
kernel void boep_ro_exp_pg(
    device const half* logits [[buffer(0)]],
    device const float* lse [[buffer(1)]],
    device ro_p_t* p_out [[buffer(2)]],
    device float* prec_ro [[buffer(3)]],
    constant GemmArg& arg [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c4_local = tid & 31u;
    const uint row_lane = tid >> 5u;
    const uint col = (gid * 32u + c4_local) * 4u;
    const uint mb = arg.m_dim;
    const uint vt = arg.n_dim;
    const uint v_tot = arg.aux;
    const float sc = (arg.scale == 0.0f) ? 1.0f : arg.scale;
    float4 acc = float4(0.0f);
    const bool vec4 = (col + 4u <= vt) && ((v_tot | arg.offset | vt) & 3u) == 0u;
    if (vec4) {
        const ulong v_glob = ulong(arg.offset + col);
        for (uint r = row_lane; r < mb; r += 8u) {
            const half4 z = *reinterpret_cast<const device half4*>(
                logits + ulong(r) * ulong(v_tot) + v_glob);
            const float4 p = exp(float4(z) - lse[r]);
            *reinterpret_cast<device ro_p4_t*>(
                p_out + ulong(r) * ulong(vt) + ulong(col)) = ro_p4_t(sc * p);
            acc = fma(p, float4(1.0f) - p, acc);
        }
    } else if (col < vt) {
        const uint lim = min(4u, vt - col);
        for (uint r = row_lane; r < mb; r += 8u) {
            const float l = lse[r];
            for (uint k = 0u; k < lim; ++k) {
                const float z = float(logits[ulong(r) * ulong(v_tot) + ulong(arg.offset + col + k)]);
                const float p = exp(z - l);
                p_out[ulong(r) * ulong(vt) + ulong(col + k)] = ro_p_t(sc * p);
                acc[k] = fma(p, 1.0f - p, acc[k]);
            }
        }
    }
    threadgroup float4 sm[256];
    sm[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_lane == 0u && col < vt) {
        float4 sum = sm[c4_local];
        for (uint k = 1u; k < 8u; ++k) {
            sum += sm[k * 32u + c4_local];
        }
        const float4 scaled = sum / float(max(arg.k_dim, 1u));
        const ulong idx = ulong(arg.offset + col);
        if (vec4) {
            device float4* dst = reinterpret_cast<device float4*>(prec_ro + idx);
            *dst = (arg.accum != 0u) ? (*dst + scaled) : scaled;
        } else {
            const uint lim = min(4u, vt - col);
            for (uint k = 0u; k < lim; ++k) {
                prec_ro[idx + k] = (arg.accum != 0u) ? (prec_ro[idx + k] + scaled[k]) : scaled[k];
            }
        }
    }
}

METAL_FUNC uint gumbel_hash24(uint rsc, uint k) {
    uint x = rsc ^ (k * 0xc2b2ae35u);
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x >> 8u;
}

// Exact clz upper-bound pruned Gumbel-max update: for every 23-bit h23 in [0, 2^23 - 1],
// u = (h23 + 0.5) * 2^-23 is exact in FP32 and strictly in (0, 1), never rounding to 1.0f,
// and -log(-log(u)) < -log(1 - u) <= (clz(2^23 - h23) - 6) * ln(2).
METAL_FUNC void gumbel_try(uint rsc, uint col, uint k, float z, thread float& bv, thread uint& bi) {
    const uint h23 = gumbel_hash24(rsc, k) >> 1u;
    const float g_ub = z + float(clz((1u << 23u) - h23) - 6u) * 0.6931472f;
    if (g_ub > bv) {
        const float u = (float(h23) + 0.5f) * (1.0f / 8388608.0f);
        const float g = z - log(-log(u));
        if (g > bv) {
            bv = g;
            bi = col;
        }
    }
}

// Single-pass in-register K-draw (K <= 8) Gumbel-max argmax sampler directly from
// FP16 logits (1 TG/row, 256 threads = 8 simdgroups, 512 B TGEM, 0 B spills, 0 FP atomics).
// arg.m_dim = mb_rows, arg.n_dim = VOCAB, arg.k_dim = K (1..=8), arg.offset = rng_seed.
kernel void boep_ro_gumbel_sample(
    device const half* logits [[buffer(0)]],
    device uint* samples_out [[buffer(1)]],
    constant GemmArg& arg [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= arg.m_dim) return;
    const uint n = arg.n_dim;
    const uint n4 = n >> 2u;
    const uint ks = clamp(arg.k_dim, 1u, 8u);
    const uint rs = arg.offset ^ (row * 0x9e3779b9u);
    const device half* z_row = logits + ulong(row) * ulong(n);
    const device half4* z4 = reinterpret_cast<const device half4*>(z_row);

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    float bv4 = -INFINITY, bv5 = -INFINITY, bv6 = -INFINITY, bv7 = -INFINITY;
    uint bi0 = 0u, bi1 = 0u, bi2 = 0u, bi3 = 0u;
    uint bi4 = 0u, bi5 = 0u, bi6 = 0u, bi7 = 0u;

    #define TRY_COL(COL, ZVAL) do { \
        const uint rsc = rs ^ ((COL) * 0x85ebca6bu); \
        gumbel_try(rsc, (COL), 0u, (ZVAL), bv0, bi0); \
        if (ks > 1u) gumbel_try(rsc, (COL), 1u, (ZVAL), bv1, bi1); \
        if (ks > 2u) gumbel_try(rsc, (COL), 2u, (ZVAL), bv2, bi2); \
        if (ks > 3u) gumbel_try(rsc, (COL), 3u, (ZVAL), bv3, bi3); \
        if (ks > 4u) gumbel_try(rsc, (COL), 4u, (ZVAL), bv4, bi4); \
        if (ks > 5u) gumbel_try(rsc, (COL), 5u, (ZVAL), bv5, bi5); \
        if (ks > 6u) gumbel_try(rsc, (COL), 6u, (ZVAL), bv6, bi6); \
        if (ks > 7u) gumbel_try(rsc, (COL), 7u, (ZVAL), bv7, bi7); \
    } while (false)

    if ((n & 3u) == 0u) {
        for (uint i = tid; i < n4; i += 256u) {
            const float4 zv = float4(z4[i]);
            const uint c0 = i << 2u;
            TRY_COL(c0 + 0u, zv.x);
            TRY_COL(c0 + 1u, zv.y);
            TRY_COL(c0 + 2u, zv.z);
            TRY_COL(c0 + 3u, zv.w);
        }
    } else {
        for (uint c = tid; c < n; c += 256u) {
            TRY_COL(c, float(z_row[c]));
        }
    }

    threadgroup float sm_v[8][8];
    threadgroup uint sm_i[8][8];

    #define REDUCE_GUMBEL_SLOT(IDX, BV, BI) \
        if (IDX < ks) { \
            for (uint off = 16u; off > 0u; off >>= 1u) { \
                const float ov = simd_shuffle_down(BV, off); \
                const uint oi = simd_shuffle_down(BI, off); \
                if (ov > BV) { BV = ov; BI = oi; } \
            } \
            if (lane == 0u) { \
                sm_v[sg][IDX] = BV; \
                sm_i[sg][IDX] = BI; \
            } \
        }

    REDUCE_GUMBEL_SLOT(0u, bv0, bi0);
    REDUCE_GUMBEL_SLOT(1u, bv1, bi1);
    REDUCE_GUMBEL_SLOT(2u, bv2, bi2);
    REDUCE_GUMBEL_SLOT(3u, bv3, bi3);
    REDUCE_GUMBEL_SLOT(4u, bv4, bi4);
    REDUCE_GUMBEL_SLOT(5u, bv5, bi5);
    REDUCE_GUMBEL_SLOT(6u, bv6, bi6);
    REDUCE_GUMBEL_SLOT(7u, bv7, bi7);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ks) {
        float mv = sm_v[0][tid];
        uint mi = sm_i[0][tid];
        for (uint s = 1u; s < 8u; ++s) {
            const float sv = sm_v[s][tid];
            if (sv > mv) {
                mv = sv;
                mi = sm_i[s][tid];
            }
        }
        samples_out[ulong(row) * ulong(ks) + ulong(tid)] = mi;
    }
}

// Fused V-tiled Flash-Gumbel-Readout: computes exact online FP32 LSE + loss AND exact
// clz-pruned K-draw Gumbel-max samples across SLC-resident vocab tiles in ONE half4 pass.
// arg.m_dim = mb_rows, arg.n_dim = vtile, arg.k_dim = K (1..=8), arg.offset = v0,
// arg.aux = rng_seed, arg.accum = (v0 > 0), arg.rows = is_last_tile.
kernel void boep_ro_lse_gumbel_tile(
    device const half* logits [[buffer(0)]],
    device const uint* labels [[buffer(1)]],
    device float4* lse_state [[buffer(2)]],
    device float* g_vals [[buffer(3)]],
    device uint* samples_out [[buffer(4)]],
    device float* lse_out [[buffer(5)]],
    device float* loss_out [[buffer(6)]],
    constant GemmArg& arg [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= arg.m_dim) return;
    const uint n = arg.n_dim;
    const uint n4 = n >> 2u;
    const uint ks = clamp(arg.k_dim, 1u, 8u);
    const uint v0 = arg.offset;
    const uint rs = arg.aux ^ (row * 0x9e3779b9u);
    const device half* z_row = logits + ulong(row) * ulong(n);
    const device half4* z4 = reinterpret_cast<const device half4*>(z_row);

    float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY, bv3 = -INFINITY;
    float bv4 = -INFINITY, bv5 = -INFINITY, bv6 = -INFINITY, bv7 = -INFINITY;
    uint bi0 = 0u, bi1 = 0u, bi2 = 0u, bi3 = 0u;
    uint bi4 = 0u, bi5 = 0u, bi6 = 0u, bi7 = 0u;

    const ulong gv_base = ulong(row) * 8u;
    const ulong si_base = ulong(row) * ulong(ks);
    if (arg.accum != 0u) {
        bv0 = g_vals[gv_base + 0u]; bi0 = samples_out[si_base + 0u];
        if (ks > 1u) { bv1 = g_vals[gv_base + 1u]; bi1 = samples_out[si_base + 1u]; }
        if (ks > 2u) { bv2 = g_vals[gv_base + 2u]; bi2 = samples_out[si_base + 2u]; }
        if (ks > 3u) { bv3 = g_vals[gv_base + 3u]; bi3 = samples_out[si_base + 3u]; }
        if (ks > 4u) { bv4 = g_vals[gv_base + 4u]; bi4 = samples_out[si_base + 4u]; }
        if (ks > 5u) { bv5 = g_vals[gv_base + 5u]; bi5 = samples_out[si_base + 5u]; }
        if (ks > 6u) { bv6 = g_vals[gv_base + 6u]; bi6 = samples_out[si_base + 6u]; }
        if (ks > 7u) { bv7 = g_vals[gv_base + 7u]; bi7 = samples_out[si_base + 7u]; }
    }

    float lmax = -INFINITY;
    float lsum = 0.0f;
    if ((n & 3u) == 0u) {
        for (uint i = tid; i < n4; i += 256u) {
            const float4 zv = float4(z4[i]);
            const float vmax = max(max(zv.x, zv.y), max(zv.z, zv.w));
            if (vmax > lmax) {
                lsum = (lmax > -INFINITY) ? (lsum * exp(lmax - vmax)) : 0.0f;
                lmax = vmax;
            }
            const float4 e = exp(zv - lmax);
            lsum += (e.x + e.y) + (e.z + e.w);

            const uint c0 = v0 + (i << 2u);
            TRY_COL(c0 + 0u, zv.x);
            TRY_COL(c0 + 1u, zv.y);
            TRY_COL(c0 + 2u, zv.z);
            TRY_COL(c0 + 3u, zv.w);
        }
    } else {
        for (uint c = tid; c < n; c += 256u) {
            const float z = float(z_row[c]);
            if (z > lmax) {
                lsum = (lmax > -INFINITY) ? (lsum * exp(lmax - z)) : 0.0f;
                lmax = z;
            }
            lsum += exp(z - lmax);
            TRY_COL(v0 + c, z);
        }
    }

    threadgroup float sm_m[8];
    threadgroup float sm_s[8];
    threadgroup float sm_v[8][8];
    threadgroup uint sm_i[8][8];

    const float wm = simd_max(lmax);
    const float ws = simd_sum((lmax > -INFINITY) ? (lsum * exp(lmax - wm)) : 0.0f);
    if (lane == 0u) {
        sm_m[sg] = wm;
        sm_s[sg] = ws;
    }

    REDUCE_GUMBEL_SLOT(0u, bv0, bi0);
    REDUCE_GUMBEL_SLOT(1u, bv1, bi1);
    REDUCE_GUMBEL_SLOT(2u, bv2, bi2);
    REDUCE_GUMBEL_SLOT(3u, bv3, bi3);
    REDUCE_GUMBEL_SLOT(4u, bv4, bi4);
    REDUCE_GUMBEL_SLOT(5u, bv5, bi5);
    REDUCE_GUMBEL_SLOT(6u, bv6, bi6);
    REDUCE_GUMBEL_SLOT(7u, bv7, bi7);

    #undef TRY_COL
    #undef REDUCE_GUMBEL_SLOT

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ks) {
        float mv = sm_v[0][tid];
        uint mi = sm_i[0][tid];
        for (uint s = 1u; s < 8u; ++s) {
            const float sv = sm_v[s][tid];
            if (sv > mv) {
                mv = sv;
                mi = sm_i[s][tid];
            }
        }
        g_vals[gv_base + ulong(tid)] = mv;
        samples_out[si_base + ulong(tid)] = mi;
    }
    if (tid == 0u) {
        float tm = sm_m[0];
        for (uint s = 1u; s < 8u; ++s) tm = max(tm, sm_m[s]);
        float ts = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_m[s] > -INFINITY) ts += sm_s[s] * exp(sm_m[s] - tm);
        }
        float4 st = (arg.accum != 0u) ? lse_state[row] : float4(-INFINITY, 0.0f, 0.0f, 0.0f);
        const uint y = labels[row];
        if (y >= v0 && y < v0 + n) {
            st.z = float(z_row[y - v0]);
        }
        if (tm > st.x) {
            st.y = (st.x > -INFINITY) ? fma(st.y, exp(st.x - tm), ts) : ts;
            st.x = tm;
        } else if (tm > -INFINITY) {
            st.y = fma(ts, exp(tm - st.x), st.y);
        }
        lse_state[row] = st;
        if (arg.rows != 0u) {
            const float lse = isfinite(st.x) ? (st.x + log(max(st.y, 1.0e-30f))) : st.x;
            lse_out[row] = lse;
            loss_out[row] = (isfinite(lse) && isfinite(st.z)) ? max(lse - st.z, 0.0f) : NAN;
        }
    }
}

// Single-pass K-draw Gumbel-max embedding gather (bypasses full-vocab delta/grad GEMMs):
// delta[row, r] = (scale / K) * sum_{k=0}^{K-1} E[r, samples[row, k]]
// (1 TG/row, 256 threads, 32 B TGEM, 0 B spills, 0 FP atomics).
// arg.m_dim = mb_rows, arg.n_dim = WIDTH, arg.k_dim = K, arg.offset = ro_start,
// arg.aux = VOCAB, arg.scale = -p_scale.
kernel void boep_ro_gumbel_delta(
    device const uint* samples [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device float* delta [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= arg.m_dim) return;
    const uint ks = clamp(arg.k_dim, 1u, 8u);
    threadgroup uint s_toks[8];
    if (tid < ks) {
        s_toks[tid] = samples[ulong(row) * ulong(ks) + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = arg.scale / float(ks);
    const ulong dst_row = ulong(row) * ulong(arg.n_dim);
    for (uint r = tid; r < arg.n_dim; r += 256u) {
        const ulong base_r = ulong(arg.offset) + ulong(r) * ulong(arg.aux);
        float acc = 0.0f;
        for (uint k = 0u; k < ks; ++k) {
            acc += float(weights[base_r + ulong(s_toks[k])]);
        }
        delta[dst_row + ulong(r)] = sc * acc;
    }
}

// Metal 4 TensorOps mixed FP16^T x FP32 -> FP32 cross-covariance / gradient:
// C_f32[M, N] (+)= scale * A_h16^T[M, T] @ B_f32[T, N] (32x64 tile, 0 B spills, 0 FP atomics).
kernel void boep_tcross_hf(
    device half* a_buf [[buffer(0)]],
    device float* b_buf [[buffer(1)]],
    device float* c_buf [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint stride = 68u;
    threadgroup float tmp[32u * stride];
    constexpr auto desc = matmul2d_descriptor(
        32, 64, static_cast<int>(dynamic_extent), true, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint row0 = tile.y * 32u;
    const uint col0 = tile.x * 64u;
    if (row0 >= arg.m_dim || col0 >= arg.n_dim) return;
    const uint rows = min(32u, arg.m_dim - row0);
    const uint cols = min(64u, arg.n_dim - col0);
    auto a = tensor(a_buf, dextents<int32_t, 2>{int32_t(arg.m_dim), int32_t(arg.rows)});
    auto b = tensor(b_buf, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.rows)});
    auto t = tensor(
        tmp,
        dextents<int32_t, 2>{int32_t(cols), int32_t(rows)},
        array<int32_t, 2>{1, int32_t(stride)});
    if (rows == 32u && cols == 64u) {
        auto a_tile = a.slice<32, dynamic_extent>(int32_t(row0), 0);
        auto b_tile = b.slice<64, dynamic_extent>(int32_t(col0), 0);
        auto t_tile = t.slice<64, 32>(0, 0);
        op.run(a_tile, b_tile, t_tile);
    } else {
        auto a_tile = a.slice(int32_t(row0), 0);
        auto b_tile = b.slice(int32_t(col0), 0);
        op.run(a_tile, b_tile, t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = arg.scale;
    const uint tot = rows * cols;
    for (uint idx = tid; idx < tot; idx += 128u) {
        const uint r = idx / cols;
        const uint col = idx - r * cols;
        const ulong off = ulong(row0 + r) * ulong(arg.n_dim) + ulong(col0 + col);
        const float v = tmp[r * stride + col] * sc;
        c_buf[off] = (arg.accum != 0u) ? (c_buf[off] + v) : v;
    }
}

// Metal 4 TensorOps FP32 x FP32 -> FP32 GEMM (32x64 tile, 0 B TGEM, 0 B spills, 0 FP atomics):
// C_f32[M, N] = A_f32[M, K] @ B_f32[K, N].
kernel void boep_tgemm_ff(
    device float* a_buf [[buffer(0)]],
    device float* b_buf [[buffer(1)]],
    device float* c_buf [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        32, 64, static_cast<int>(dynamic_extent), false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint row0 = tile.y * 32u;
    const uint col0 = tile.x * 64u;
    if (row0 >= arg.m_dim || col0 >= arg.n_dim) return;
    auto a = tensor(a_buf, dextents<int32_t, 2>{int32_t(arg.k_dim), int32_t(arg.m_dim)});
    auto b = tensor(b_buf, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.k_dim)});
    auto c = tensor(c_buf, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.m_dim)});
    if (row0 + 32u <= arg.m_dim && col0 + 64u <= arg.n_dim) {
        auto a_tile = a.slice<dynamic_extent, 32>(0, int32_t(row0));
        auto b_tile = b.slice<64, dynamic_extent>(int32_t(col0), 0);
        auto c_tile = c.slice<64, 32>(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    } else {
        auto a_tile = a.slice(0, int32_t(row0));
        auto b_tile = b.slice(int32_t(col0), 0);
        auto c_tile = c.slice(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    }
}

// Metal 4 TensorOps BF16 x BF16 -> FP32 GEMM (64x64 tile, 0 B TGEM, 0 B spills, 2.2x throughput):
// C_f32[M, N] = A_bf16[M, K] @ B_bf16[K, N].
kernel void boep_tgemm_bf16(
    device bfloat* a_buf [[buffer(0)]],
    device bfloat* b_buf [[buffer(1)]],
    device float* c_buf [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint row0 = tile.y * 64u;
    const uint col0 = tile.x * 64u;
    if (row0 >= arg.m_dim || col0 >= arg.n_dim) return;
    auto a = tensor(a_buf, dextents<int32_t, 2>{int32_t(arg.k_dim), int32_t(arg.m_dim)});
    auto b = tensor(b_buf, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.k_dim)});
    auto c = tensor(c_buf, dextents<int32_t, 2>{int32_t(arg.n_dim), int32_t(arg.m_dim)});
    if (row0 + 64u <= arg.m_dim && col0 + 64u <= arg.n_dim) {
        auto a_tile = a.slice<dynamic_extent, 64>(0, int32_t(row0));
        auto b_tile = b.slice<64, dynamic_extent>(int32_t(col0), 0);
        auto c_tile = c.slice<64, 64>(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    } else {
        auto a_tile = a.slice(0, int32_t(row0));
        auto b_tile = b.slice(int32_t(col0), 0);
        auto c_tile = c.slice(int32_t(col0), int32_t(row0));
        op.run(a_tile, b_tile, c_tile);
    }
}

// Race-free row-major sparse Polya-Gamma readout update over sorted active_toks:
// 256 threads/TG process 256 adjacent sorted tokens in lockstep over r = 0..512 (DRAM page coalesced!).
kernel void boep_polya_sparse(
    device half* weights [[buffer(0)]],
    device float* master [[buffer(1)]],
    device float* msg [[buffer(2)]],
    device float* grad [[buffer(3)]],
    device float* batch_prec [[buffer(4)]],
    device float* prec_ema [[buffer(5)]],
    device const uint* active_toks [[buffer(6)]],
    device uint* last_step [[buffer(7)]],
    constant BeliefArg& arg [[buffer(8)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= arg.m_dim) return;
    const uint tok = active_toks[slot];
    const ulong v_stride = ulong(arg.n_dim);
    const uint prev = last_step[tok];
    const uint cur = arg.k_dim; // step + 1 (>= 1)
    const uint dt = (prev > 0u && cur > prev) ? (cur - prev) : 1u;
    const float bp = isfinite(batch_prec[tok]) ? batch_prec[tok] : 0.0f;
    // Visit-count curvature EMA keeps rare tail token precision well-conditioned across sparse visits.
    const float pe_new = (prev == 0u) ? bp : fma(arg.beta, prec_ema[tok], (1.0f - arg.beta) * bp);
    prec_ema[tok] = isfinite(pe_new) ? pe_new : prec_ema[tok];
    batch_prec[tok] = 0.0f;
    last_step[tok] = cur;
    const float inv_denom = 1.0f / (arg.ridge + max(prec_ema[tok], 0.0f));
    const float dec_pow = (dt == 1u)
        ? (1.0f - arg.rate * arg.decay)
        : pow(max(1.0f - arg.rate * arg.decay, 0.0f), float(dt));
    // Visit-count momentum EMA matches visit-count prec_ema: preserves
    // scale invariance (beta + (1-beta) = 1) while damping IS tail variance.
    const float omb = 1.0f - arg.beta;
    const ulong w_base = ulong(arg.offset) + ulong(tok);
    for (uint r = 0u; r < 512u; ++r) {
        const ulong idx = ulong(r) * v_stride + ulong(tok);
        const float raw_g = grad[idx];
        grad[idx] = 0.0f;
        if (!isfinite(raw_g)) continue;
        const float g = arg.scale * raw_g;
        const float m_new = (prev == 0u) ? g : fma(arg.beta, msg[idx], omb * g);
        if (!isfinite(m_new)) continue;
        msg[idx] = m_new;
        const float raw_s = m_new * inv_denom;
        const float step = raw_s * rsqrt(fma(raw_s, raw_s * (1.0f / 16.0f), 1.0f));
        const float w_new = fma(master[idx], dec_pow, -arg.rate * step);
        if (!isfinite(w_new) || fabs(w_new) > 65000.0f) continue;
        master[idx] = w_new;
        weights[w_base + ulong(r) * v_stride] = half(w_new);
    }
}

// Metal 4 TensorOps batched Direct Multi-Hop operator solve for all 64 routed experts:
// B_e[512, 256] = P_ro[512, 512] @ C_e[512, 256] (two 32x64 tiles/TG, 0 B TGEM, 0 B spills).
kernel void boep_rb_solve(
    device float* inv_ro [[buffer(0)]],
    device float* ema_xz [[buffer(1)]],
    device float* b_out [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(32, 64, 512, false, false, true);
    matmul2d<desc, execution_simdgroups<4>> op;
    const uint exp_id = gid.z;
    const uint row0 = gid.y * 64u;
    const uint col0 = gid.x * 64u;
    if (row0 >= arg.m_dim || col0 >= arg.n_dim) return;
    const ulong e_base = ulong(exp_id) * 512u * 256u;
    auto a = tensor(inv_ro, dextents<int32_t, 2>{512, 512});
    auto b = tensor(ema_xz + e_base, dextents<int32_t, 2>{256, 512});
    auto c = tensor(b_out + e_base, dextents<int32_t, 2>{256, 512});
    auto bt = b.slice<64, 512>(int32_t(col0), 0);
    auto at0 = a.slice<512, 32>(0, int32_t(row0));
    auto ct0 = c.slice<64, 32>(int32_t(col0), int32_t(row0));
    op.run(at0, bt, ct0);
    auto at1 = a.slice<512, 32>(0, int32_t(row0 + 32u));
    auto ct1 = c.slice<64, 32>(int32_t(col0), int32_t(row0 + 32u));
    op.run(at1, bt, ct1);
}

// Defensive Importance-Sampled Softmax (Bengio & Senecal 2008; Jean et al. 2015; Owen & Zhou 2000):
// 1) Gather W_sub[512, M_pad] (FP16) from E_ro[512, VOCAB] for unique candidates cand_ids[0..n_uniq].
// Launch: GridKind::Tile2D { bx: 256, by: 1 } -> 256 threads/TG across adjacent sorted candidates per row r.
kernel void boep_ro_gather_sub(
    device const half* weights [[buffer(0)]],
    device const uint* cand_ids [[buffer(1)]],
    device half* w_sub [[buffer(2)]],
    constant GemmArg& arg [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint j = tg.x * 256u + tid;
    const uint r = tg.y;
    if (j >= arg.n_dim || r >= arg.m_dim) return;
    const half v = (j < arg.k_dim)
        ? weights[ulong(arg.offset) + ulong(r) * ulong(arg.aux) + ulong(cand_ids[j])]
        : half(0.0f);
    w_sub[ulong(r) * ulong(arg.n_dim) + ulong(j)] = v;
}

// 2) Zero-weights-gather stratified importance-corrected softmax over unified cand_ids:
// z_pos is already in z_sub[row, lbl_slots[row]]! Writes p_sub[row, j_y] = +p_scale*(1-p_pos)
// and p_sub[row, j!=j_y] = -p_scale*p_j so t_rodel & t_rogrd handle BOTH pos & neg in one GEMM!
kernel void boep_ro_sampled_soft(
    device const half* z_sub [[buffer(0)]],
    device const uint* lbl_slots [[buffer(1)]],
    device const float* cand_bias [[buffer(2)]],
    device ro_p_t* p_sub [[buffer(3)]],
    device float* lse_out [[buffer(4)]],
    device float* loss_out [[buffer(5)]],
    constant GemmArg& arg [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    if (row >= arg.m_dim) return;
    const uint m_pad = arg.n_dim;
    const uint j_y = lbl_slots[row];
    const device half* z_row = z_sub + ulong(row) * ulong(m_pad);
    if (j_y >= m_pad) {
        device ro_p_t* p_row = p_sub + ulong(row) * ulong(m_pad);
        for (uint j = tid; j < m_pad; j += 256u) p_row[j] = ro_p_t(0.0f);
        if (tid == 0u) {
            lse_out[row] = NAN;
            loss_out[row] = NAN;
        }
        return;
    }
    const float z_pos = float(z_row[j_y]);

    threadgroup float sm_m[8];
    threadgroup float sm_s[8];

    const uint m4 = m_pad >> 2u;
    const device half4* z4 = reinterpret_cast<const device half4*>(z_row);
    const device float4* cb4 = reinterpret_cast<const device float4*>(cand_bias);

    float lmax = z_pos;
    for (uint i = tid; i < m4; i += 256u) {
        const uint j0 = i << 2u;
        const float4 zv = float4(z4[i]);
        const float4 bv = cb4[i];
        if (j0 + 0u != j_y && bv.x > -1.0e20f) lmax = max(lmax, zv.x + bv.x);
        if (j0 + 1u != j_y && bv.y > -1.0e20f) lmax = max(lmax, zv.y + bv.y);
        if (j0 + 2u != j_y && bv.z > -1.0e20f) lmax = max(lmax, zv.z + bv.z);
        if (j0 + 3u != j_y && bv.w > -1.0e20f) lmax = max(lmax, zv.w + bv.w);
    }
    float wm = simd_max(lmax);
    if (lane == 0u) sm_m[sg] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sm_m[0];
        for (uint s = 1u; s < 8u; ++s) m = max(m, sm_m[s]);
        sm_m[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = sm_m[0];

    float lsum = 0.0f;
    for (uint i = tid; i < m4; i += 256u) {
        const uint j0 = i << 2u;
        const float4 zv = float4(z4[i]);
        const float4 bv = cb4[i];
        if (j0 + 0u != j_y && bv.x > -1.0e20f) lsum += exp((zv.x + bv.x) - rmax);
        if (j0 + 1u != j_y && bv.y > -1.0e20f) lsum += exp((zv.y + bv.y) - rmax);
        if (j0 + 2u != j_y && bv.z > -1.0e20f) lsum += exp((zv.z + bv.z) - rmax);
        if (j0 + 3u != j_y && bv.w > -1.0e20f) lsum += exp((zv.w + bv.w) - rmax);
    }
    float ws = simd_sum(lsum);
    if (lane == 0u) sm_s[sg] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s_tot = exp(z_pos - rmax);
        for (uint s = 0u; s < 8u; ++s) s_tot += sm_s[s];
        const float lse = isfinite(rmax) ? (rmax + log(max(s_tot, 1.0e-30f))) : rmax;
        sm_s[0] = lse;
        lse_out[row] = lse;
        loss_out[row] = (isfinite(lse) && isfinite(z_pos)) ? max(lse - z_pos, 0.0f) : NAN;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float lse = sm_s[0];
    const float sc = (arg.scale == 0.0f) ? -1.0f : arg.scale;
    const float pos_val = (-sc) * max(1.0f - exp(z_pos - lse), 0.0f);
    device ro_p_t* p_row = p_sub + ulong(row) * ulong(m_pad);
    for (uint i = tid; i < m4; i += 256u) {
        const uint j0 = i << 2u;
        const float4 zv = float4(z4[i]);
        const float4 bv = cb4[i];
        float p0 = (j0 + 0u == j_y) ? pos_val : ((bv.x > -1.0e20f) ? (sc * exp((zv.x + bv.x) - lse)) : 0.0f);
        float p1 = (j0 + 1u == j_y) ? pos_val : ((bv.y > -1.0e20f) ? (sc * exp((zv.y + bv.y) - lse)) : 0.0f);
        float p2 = (j0 + 2u == j_y) ? pos_val : ((bv.z > -1.0e20f) ? (sc * exp((zv.z + bv.z) - lse)) : 0.0f);
        float p3 = (j0 + 3u == j_y) ? pos_val : ((bv.w > -1.0e20f) ? (sc * exp((zv.w + bv.w) - lse)) : 0.0f);
        p_row[j0 + 0u] = ro_p_t(p0);
        p_row[j0 + 1u] = ro_p_t(p1);
        p_row[j0 + 2u] = ro_p_t(p2);
        p_row[j0 + 3u] = ro_p_t(p3);
    }
}

// 3) Row-major lockstep zero-atomic scatter of unique candidate gradients g_sub[512, M_pad]
// & precision prec_sub[M_pad] into g_ro[512, VOCAB] & batch_prec_ro[VOCAB].
kernel void boep_ro_scatter_sub(
    device const float* g_sub [[buffer(0)]],
    device const float* prec_sub [[buffer(1)]],
    device const uint* cand_ids [[buffer(2)]],
    device float* g_ro [[buffer(3)]],
    device float* prec_ro [[buffer(4)]],
    constant GemmArg& arg [[buffer(5)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= arg.k_dim) return;
    const uint tok = cand_ids[slot];
    const ulong v_stride = ulong(arg.aux);
    const ulong m_stride = ulong(arg.n_dim);
    if (arg.accum != 0u) {
        for (uint r = 0u; r < arg.m_dim; ++r) {
            g_ro[ulong(r) * v_stride + ulong(tok)] += g_sub[ulong(r) * m_stride + ulong(slot)];
        }
        prec_ro[tok] += prec_sub[slot];
    } else {
        for (uint r = 0u; r < arg.m_dim; ++r) {
            g_ro[ulong(r) * v_stride + ulong(tok)] = g_sub[ulong(r) * m_stride + ulong(slot)];
        }
        prec_ro[tok] = prec_sub[slot];
    }
}

// 4) Zero-weights-read tangent sphere projection for Sampled Softmax:
// delta[row] = proj_perp(delta[row] * p_inv, x_ro[row]) (0 B spills, 0 strided DRAM reads).
kernel void boep_ro_sampled_projp(
    device float* delta_buf [[buffer(0)]],
    device const half* x_ro [[buffer(1)]],
    constant GemmArg& arg [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= arg.rows) return;
    threadgroup float red_dh[256];
    threadgroup float red_hh[256];
    const ulong base = ulong(row) * 512u;
    const float sc = (arg.scale == 0.0f) ? 1.0f : arg.scale;
    const float d0 = delta_buf[base + tid] * sc;
    const float d1 = delta_buf[base + tid + 256u] * sc;
    const float h0 = float(x_ro[base + tid]);
    const float h1 = float(x_ro[base + tid + 256u]);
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
    const float proj = (arg.accum == 0u && red_hh[0] > 1.0e-7f) ? (red_dh[0] / red_hh[0]) : 0.0f;
    delta_buf[base + tid] = d0 - proj * h0;
    delta_buf[base + tid + 256u] = d1 - proj * h1;
}
