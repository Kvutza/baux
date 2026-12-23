    threadgroup @OUTTY@ tile[32][33];
    uint M = arg.m;
    uint N = arg.n;
    uint lx = tid & 31u;
    uint ly0 = tid >> 5;
    for (uint k = 0u; k < 32u; k += 8u) {
        uint ly = ly0 + k;
        uint r = tg.y * 32u + ly;
        uint c = tg.x * 32u + lx;
        if (r < M && c < N) {
            tile[ly][lx] = @OUTTY@(@SRC@[ulong(r) * N + c]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < 32u; k += 8u) {
        uint ly = ly0 + k;
        uint r = tg.x * 32u + ly;
        uint c = tg.y * 32u + lx;
        if (r < N && c < M) {
            @DST@[ulong(r) * M + c] = tile[lx][ly];
        }
    }
}
