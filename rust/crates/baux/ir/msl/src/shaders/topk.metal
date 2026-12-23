    if (row >= arg.rows) return;
#define TOPK_BETTER(va, ia, vb, ib) \
    ((!isnan(va) && isnan(vb)) || (isnan(va) && isnan(vb) && (ia) < (ib)) || \
     ((va) @CMP@ (vb)) || ((va) == (vb) && (ia) < (ib)))
    threadgroup float sm_v[@NSG@];
    threadgroup uint sm_i[@NSG@];
    threadgroup uint sm_t[@NSG@];
    if (arg.k <= 8u) {
        float tv[8];
        uint ti[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            tv[j] = 0.0f;
            ti[j] = 0xffffffffu;
        }
        ulong row_base = ulong(row) * arg.cols;
        for (uint c = tid; c < arg.cols; c += @T@u) {
            float cv = float(@SRC@[row_base + c]);
            uint ci = c;
            if (ti[7] == 0xffffffffu || TOPK_BETTER(cv, ci, tv[7], ti[7])) {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    bool sw = (ti[j] == 0xffffffffu) || TOPK_BETTER(cv, ci, tv[j], ti[j]);
                    float nv = sw ? cv : tv[j];
                    uint ni = sw ? ci : ti[j];
                    cv = sw ? tv[j] : cv;
                    ci = sw ? ti[j] : ci;
                    tv[j] = nv;
                    ti[j] = ni;
                }
            }
        }
        for (uint rank = 0u; rank < arg.k; ++rank) {
            float bestv = tv[0];
            uint besti = ti[0];
            uint bestt = tid;
            for (ushort off = 16u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(bestv, off);
                uint oi = simd_shuffle_down(besti, off);
                uint ot = simd_shuffle_down(bestt, off);
                if (oi != 0xffffffffu && (besti == 0xffffffffu || TOPK_BETTER(ov, oi, bestv, besti))) {
                    bestv = ov;
                    besti = oi;
                    bestt = ot;
                }
            }
            if (lane == 0u) {
                sm_v[sg] = bestv;
                sm_i[sg] = besti;
                sm_t[sg] = bestt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float rv = sm_v[0];
                uint ri = sm_i[0];
                uint rt = sm_t[0];
                for (uint s = 1u; s < @NSG@u; ++s) {
                    float sv = sm_v[s];
                    uint si = sm_i[s];
                    uint st = sm_t[s];
                    if (si != 0xffffffffu && (ri == 0xffffffffu || TOPK_BETTER(sv, si, rv, ri))) {
                        rv = sv;
                        ri = si;
                        rt = st;
                    }
                }
                @DST@[ulong(row) * arg.k + rank] = @DTY@(rv);
                @IDX@[ulong(row) * arg.k + rank] = @IDY@(ri);
                sm_t[0] = rt;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == sm_t[0]) {
                #pragma unroll
                for (uint j = 0u; j < 7u; ++j) {
                    tv[j] = tv[j + 1u];
                    ti[j] = ti[j + 1u];
                }
                tv[7] = 0.0f;
                ti[7] = 0xffffffffu;
            }
        }
        return;
    }
    for (uint rank = 0u; rank < arg.k; ++rank) {
        float bestv = 0.0f;
        uint besti = 0xffffffffu;
        for (uint c = tid; c < arg.cols; c += @T@u) {
            bool used = false;
            for (uint j = 0u; j < rank; ++j) {
                if (@IDX@[ulong(row) * arg.k + j] == c) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            float v = float(@SRC@[ulong(row) * arg.cols + c]);
            if (besti == 0xffffffffu || TOPK_BETTER(v, c, bestv, besti)) {
                bestv = v;
                besti = c;
            }
        }
        for (ushort off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(bestv, off);
            uint oi = simd_shuffle_down(besti, off);
            if (oi != 0xffffffffu && (besti == 0xffffffffu || TOPK_BETTER(ov, oi, bestv, besti))) {
                bestv = ov;
                besti = oi;
            }
        }
        if (lane == 0u) {
            sm_v[sg] = bestv;
            sm_i[sg] = besti;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float rv = sm_v[0];
            uint ri = sm_i[0];
            for (uint s = 1u; s < @NSG@u; ++s) {
                float sv = sm_v[s];
                uint si = sm_i[s];
                if (si != 0xffffffffu && (ri == 0xffffffffu || TOPK_BETTER(sv, si, rv, ri))) {
                    rv = sv;
                    ri = si;
                }
            }
            @DST@[ulong(row) * arg.k + rank] = @DTY@(rv);
            @IDX@[ulong(row) * arg.k + rank] = @IDY@(ri);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
#undef TOPK_BETTER
}
