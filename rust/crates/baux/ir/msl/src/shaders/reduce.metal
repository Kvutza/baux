    threadgroup float sm[@NSG@];
    uint cols = @COLS@;
    float acc = @ID@;
    for (uint col = tid; col < cols; col += @T@u) {
        uint idx = row * cols + col;
@MAP_STMTS@        acc = @JOIN_ACC@;
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        acc = @JOIN_SHUFFLE@;
    }
    if (lane == 0) sm[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float red = sm[0];
        for (uint s = 1; s < @NSG@u; ++s) {
            red = @JOIN_RED@;
        }
@OUT_STORE@@ROW_POST@@COL_PRE@    }
@COL_BLOCK@}
