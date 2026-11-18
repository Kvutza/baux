    const uint total = arg.m * arg.n;
    const uint base = gid * 4u;
    if (base >= total) return;
    if (base + 4u <= total) {
        reinterpret_cast<device @OUTTY@4*>(@DST@)[gid] =
            @OUTTY@4(reinterpret_cast<device const float4*>(@SRC@)[gid]);
        return;
    }
    for (uint i = base; i < total; ++i) {
        @DST@[i] = @OUTTY@(@SRC@[i]);
    }
}
