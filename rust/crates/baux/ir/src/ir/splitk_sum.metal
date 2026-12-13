    const uint inner = arg.inner;
    const uint splits = arg.splits;
    const uint base = gid * 4u;
    if (base >= inner) return;
    if (((inner & 3u) == 0u) && (base + 4u <= inner)) {
        float4 acc = float4(0.0f);
        const uint inner4 = inner >> 2u;
        const device float4* p4 = reinterpret_cast<device const float4*>(@PART@);
        for (uint s = 0u; s < splits; ++s) {
            acc += p4[ulong(s) * inner4 + gid];
        }
        reinterpret_cast<device float4*>(@OUT@)[gid] = acc;
        return;
    }
    const uint lim = min(base + 4u, inner);
    for (uint i = base; i < lim; ++i) {
        float acc = 0.0f;
        for (uint s = 0u; s < splits; ++s) {
            acc += @PART@[ulong(s) * inner + i];
        }
        @OUT@[i] = acc;
    }
}
