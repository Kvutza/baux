    ulong inner = max(1ul, ulong(arg.inner));
    ulong red_n = ulong(arg.reduce);
    ulong total = ulong(arg.outer) * inner;
    ulong oi = ulong(gid);
    if (oi >= total) return;
    ulong o = oi / inner;
    ulong j = oi - o * inner;
    float acc_k = 0.0f;
    float acc_v = 0.0f;
    for (ulong r = 0ul; r < red_n; ++r) {
        ulong idx = (o * red_n + r) * inner + j;
        acc_k += float(@DK_IN@[idx]);
        acc_v += float(@DV_IN@[idx]);
    }
    @DK_OUT@[oi] = @DK_TY@(acc_k);
    @DV_OUT@[oi] = @DV_TY@(acc_v);
}
