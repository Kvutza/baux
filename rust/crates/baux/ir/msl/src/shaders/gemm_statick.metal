    constexpr auto desc = matmul2d_descriptor(@BM@, @BN@, @BK@, @TA@, @TB@, @RELAX@, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(@BM@, @BN@, @BK@, @TA@, @TB@, @RELAX@, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_tail = matmul2d_descriptor(@BM@, @BN@, static_cast<int>(dynamic_extent), @TA@, @TB@, @RELAX@, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_slow = matmul2d_descriptor(@BM@, @BN@, static_cast<int>(dynamic_extent), @TA@, @TB@, @RELAX@, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<@NSG@>> op;
    matmul2d<desc_acc, execution_simdgroups<@NSG@>> op_acc;
    matmul2d<desc_tail, execution_simdgroups<@NSG@>> op_tail;
    matmul2d<desc_slow, execution_simdgroups<@NSG@>> op_slow;
    if (m0 + @BM@u <= M && n0 + @BN@u <= N) {
@C_FAST@        if (K >= @BK@u) {
            auto a0 = @A0@;
            auto b0 = @B0@;
            auto res = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
            op.run(a0, b0, res);
            uint k0 = @BK@u;
            for (; k0 + @BK@u <= K; k0 += @BK@u) {
                auto ak = @AK@;
                auto bk_t = @BK_T@;
                op_acc.run(ak, bk_t, res);
            }
            if (k0 < K) {
                auto at = @AT@;
                auto bt = @BT@;
                op_tail.run(at, bt, res);
            }
@STORE_FAST@        } else {
            auto a_tile = @A_FAST@;
            auto b_tile = @B_FAST@;
            auto res = op_slow.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
            op_slow.run(a_tile, b_tile, res);
@STORE_TAIL@        }
    } else {
        auto a_tile = @A_SLOW@;
        auto b_tile = @B_SLOW@;
@C_SLOW@        auto res = op_slow.template get_destination_cooperative_tensor<decltype(a_tile), decltype(b_tile), float>();
        op_slow.run(a_tile, b_tile, res);
@STORE_TAIL@    }
