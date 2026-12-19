    uint steps = @STEPS@;
    uint lane = @LANE@;
    for (uint l = tid; l < lane; l += @T@u) {
        float h = float(@HBUF@[ulong(row) * lane + l]);
        for (uint t = 0u; t < steps; ++t) {
            ulong at = (ulong(row) * steps + t) * lane + l;
            h = fma(float(@ABUF@[at]), h, float(@BBUF@[at]));
            @OBUF@[at] = @OTY@(h);
        }
    }
}
