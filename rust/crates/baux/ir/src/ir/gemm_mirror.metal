// The lower tile owns both writes. Partial grids retain normal slice bounds.
const bool mirror = M == N && M % MIRROR_SIDE == 0u;
if (mirror && m0 < n0)
    return;
op.run(a_tile, b_tile, c_tile);
if (mirror && m0 > n0) {
    threadgroup_barrier(mem_flags::mem_device);
    for (uint i = tid; i < MIRROR_SIDE * MIRROR_SIDE; i += MIRROR_THREADS) {
        const uint x = i % MIRROR_SIDE;
        const uint y = i / MIRROR_SIDE;
        MIRROR_OUT[c_off + ulong(n0 + y) * N + m0 + x] =
            MIRROR_OUT[c_off + ulong(m0 + x) * N + n0 + y];
    }
}
