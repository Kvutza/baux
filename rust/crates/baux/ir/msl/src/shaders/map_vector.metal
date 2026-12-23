    uint cols = @COLS@;
    uint total = @ROWS@ * cols;
    uint base = gid * @VW@u;
    if (base >= total) return;
    if (base + @VW@u <= total) {
        #pragma unroll
        for (uint v = 0u; v < @VW@u; ++v) {
            uint idx = base + v;
@RC@@BODY@        }
    } else {
        for (uint idx = base; idx < total; ++idx) {
@RC@@BODY@        }
    }
}
