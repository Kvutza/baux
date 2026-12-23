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

