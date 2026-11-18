    constexpr auto desc = matmul2d_descriptor(
        @BM@, @BN@, static_cast<int>(dynamic_extent), false, true, @RELAX@,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<@NSG@>> op;
    const uint S = arg.splits;
    const uint M = arg.m;
    const uint N = arg.n;
    const uint K = arg.k;
    const uint nx = (N + @BN@u - 1u) / @BN@u;
    const uint ny = (M + @BM@u - 1u) / @BM@u;
    const uint2 rc = planar_snake(tg.y * nx + tg.x, ny, nx, @MINOR_M@, @SW_LIM@u);
    const uint m0 = rc.x * @BM@u;
    const uint n0 = rc.y * @BN@u;
    if (m0 >= M || n0 >= N || tg.z >= S) return;
    const uint n_blk = (K + 63u) >> 6u;
    const uint k0 = min(((tg.z * n_blk) / S) << 6u, K);
    const uint k1 = min((((tg.z + 1u) * n_blk) / S) << 6u, K);
    const uint kl = k1 - k0;
    const ulong c_off = ulong(tg.z) * M * N;
    if (kl == 0u) {
        const uint m_end = min(m0 + @BM@u, M);
        const uint n_end = min(n0 + @BN@u, N);
        const uint cols = n_end - n0;
        const uint elems = (m_end - m0) * cols;
        for (uint e = tid; e < elems; e += @T@u) {
            const uint lr = e / cols;
            const uint lc = e - lr * cols;
            @CB@[c_off + ulong(m0 + lr) * N + (n0 + lc)] = 0.0f;
        }
        return;
    }
    auto a = tensor<device @ATY@, dextents<int32_t, 2>, tensor_inline>(
        @AB@ + k0,
        dextents<int32_t, 2>{int32_t(kl), int32_t(M)},
        array<int32_t, 2>{1, int32_t(K)});
    auto b = tensor<device @BTY@, dextents<int32_t, 2>, tensor_inline>(
        @BB@ + k0,
        dextents<int32_t, 2>{int32_t(kl), int32_t(N)},
        array<int32_t, 2>{1, int32_t(K)});
    auto c = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        @CB@ + c_off,
        dextents<int32_t, 2>{int32_t(N), int32_t(M)});
    if (m0 + @BM@u <= M && n0 + @BN@u <= N) {
        auto a_tile = a.slice<dynamic_extent, @BM@>(0, int32_t(m0));
        auto b_tile = b.slice<dynamic_extent, @BN@>(0, int32_t(n0));
        auto c_tile = c.slice<@BN@, @BM@>(int32_t(n0), int32_t(m0));
        op.run(a_tile, b_tile, c_tile);
    } else {
        auto a_tile = a.slice(0, int32_t(m0));
        auto b_tile = b.slice(0, int32_t(n0));
        auto c_tile = c.slice(int32_t(n0), int32_t(m0));
        op.run(a_tile, b_tile, c_tile);
    }
}
