#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>

using namespace metal;
using namespace mpp::tensor_ops;

#ifndef UNROLL_GATE
#define UNROLL_GATE
#endif

#ifdef INT8_MOE_GATE
typedef int8_t moe_gate_weight;
#else
typedef half moe_gate_weight;
#endif

#ifndef RELAXED_MOE_TENSOROPS
#define RELAXED_MOE_TENSOROPS
#endif

#ifdef RELAXED_MOE_TENSOROPS
#define RELAXED_MOE true
#else
#define RELAXED_MOE false
#endif

#ifndef FAST_MOE_ACTIVATION
#define FAST_MOE_ACTIVATION
#endif

METAL_FUNC float activation_exp(float value) {
#ifdef FAST_MOE_ACTIVATION
    return fast::exp(value);
#else
    return exp(value);
#endif
}

#ifndef HALF_MOE_ACTIVATION
#define HALF_MOE_ACTIVATION
#endif

METAL_FUNC half moe_swiglu(half gate_value, half up_value) {
    const float value = float(gate_value);
    const float e = activation_exp(-abs(value));
    const float sigmoid = value >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
    const float prod = value * sigmoid * float(up_value);
    return half(isfinite(prod) ? clamp(prod, -65504.0f, 65504.0f) : 0.0f);
}

struct Top3RouteShape {
    uint rows;
    uint width;
    uint experts;
    uint top_k;
    uint block_tokens;
    uint blocks;
};

struct RoutedTile {
    uint expert;
    uint first_row;
    uint valid_rows;
    uint reserved;
};

// Project all router logits with the neural-accelerator path. Dynamic tensor
// extents make the last token tile exact instead of imposing a padded routing
// capacity. The production dimensions are width 512 and 128 routed experts.
kernel void fbt_moe_router_logits(
    device half* input [[buffer(0)]],
    device half* router [[buffer(1)]],
    device half* scores [[buffer(2)]],
    constant Top3RouteShape& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto descriptor = matmul2d_descriptor(128, 64, 512, false, false, RELAXED_MOE);
    matmul2d<descriptor, execution_simdgroups<4>> op;

    const uint first_row = tgid.y * 128;
    const uint first_expert = tgid.x * 64;
    const uint valid_rows = min(128u, p.rows - first_row);
    const uint valid_experts = min(64u, p.experts - first_expert);
    auto a = tensor(
        input + ulong(first_row) * p.width,
        dextents<int32_t, 2>{int32_t(p.width), int32_t(valid_rows)});
    auto b = tensor(
        router + first_expert,
        dextents<int32_t, 2>{int32_t(valid_experts), int32_t(p.width)},
        array<int32_t, 2>{1, int32_t(p.experts)});
    auto c = tensor(
        scores + ulong(first_row) * p.experts + first_expert,
        dextents<int32_t, 2>{int32_t(valid_experts), int32_t(valid_rows)},
        array<int32_t, 2>{1, int32_t(p.experts)});
    op.run(a, b, c);
}

METAL_FUNC void routed_tile(
    device const RoutedTile* routed_tiles,
    uint tile_index,
    thread uint& expert,
    thread uint& first_row,
    thread uint& valid_rows) {
    const RoutedTile tile = routed_tiles[tile_index];
    expert = tile.expert;
    first_row = tile.first_row;
    valid_rows = tile.valid_rows;
}

template <uint M, uint N, uint Simdgroups, uint ColumnStep>
METAL_FUNC void routed_gate(
    device half* packed_input,
    device moe_gate_weight* weights,
    device const RoutedTile* routed_tiles,
    device half* activation,
    uint3 tgid) {
    uint expert;
    uint first_row;
    uint valid_rows;
    routed_tile(routed_tiles, tgid.y, expert, first_row, valid_rows);

    constexpr auto descriptor = matmul2d_descriptor(M, N, 512, false, false, RELAXED_MOE);
    matmul2d<descriptor, execution_simdgroups<Simdgroups>> op;
    const uint first_column = tgid.x * ColumnStep;
    const ulong expert_base = ulong(expert + 1) * 512 * 512;
    auto gate_b = tensor(
        weights + expert_base + first_column,
        extents<int32_t, N, 512>{},
        array<int32_t, 2>{1, 512});
    auto up_b = tensor(
        weights + expert_base + 256 + first_column,
        extents<int32_t, N, 512>{},
        array<int32_t, 2>{1, 512});
    auto a_static = tensor(
        packed_input + ulong(first_row) * 512,
        extents<int32_t, 512, M>{});
    auto gate = op.template get_destination_cooperative_tensor<decltype(a_static), decltype(gate_b), half>();
    auto up = op.template get_destination_cooperative_tensor<decltype(a_static), decltype(up_b), half>();
    if (valid_rows == M) {
        op.run(a_static, gate_b, gate);
        op.run(a_static, up_b, up);
    } else {
        auto a = tensor(
            packed_input + ulong(first_row) * 512,
            dextents<int32_t, 2>{512, int32_t(valid_rows)});
        op.run(a, gate_b, gate);
        op.run(a, up_b, up);
    }
#ifdef UNROLL_GATE
    #pragma unroll
#endif
    for (uint index = 0; index < gate.get_capacity(); ++index) {
        if (gate.is_valid_element(index)) {
#ifdef INT8_MOE_GATE
            gate[index] = moe_swiglu(half(gate[index] * 0x1.0p-13f), half(up[index] * 0x1.0p-13f));
#else
            gate[index] = moe_swiglu(gate[index], up[index]);
#endif
        }
    }
    if (valid_rows == M) {
        auto c = tensor(
            activation + ulong(first_row) * 256 + first_column,
            extents<int32_t, N, M>{},
            array<int32_t, 2>{1, 256});
        gate.store(c);
    } else {
        auto c = tensor(
            activation + ulong(first_row) * 256 + first_column,
            dextents<int32_t, 2>{N, int32_t(valid_rows)},
            array<int32_t, 2>{1, 256});
        gate.store(c);
    }
}

kernel void fbt_moe_routed_gate_fused_columns(
    device half* packed_input [[buffer(0)]],
    device moe_gate_weight* weights [[buffer(1)]],
    device const RoutedTile* routed_tiles [[buffer(2)]],
    device half* activation [[buffer(3)]],
    constant Top3RouteShape& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint first_tile = tgid.x * 2;
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 2; ++step) {
        routed_gate<64, 64, 4, 64>(
            packed_input, weights, routed_tiles, activation, uint3(first_tile + step, tgid.y, tgid.z));
    }
}

kernel void fbt_moe_routed_gate_capture(
    device half* packed_input [[buffer(0)]],
    device moe_gate_weight* weights [[buffer(1)]],
    device const RoutedTile* routed_tiles [[buffer(2)]],
    device half* activation [[buffer(3)]],
    device half* pre_gu [[buffer(4)]],
    constant Top3RouteShape& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint first_tile = tgid.x * 2;
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 2; ++step) {
        uint expert;
        uint first_row;
        uint valid_rows;
        routed_tile(routed_tiles, tgid.y, expert, first_row, valid_rows);
        constexpr auto descriptor = matmul2d_descriptor(64, 64, 512, false, false, RELAXED_MOE);
        matmul2d<descriptor, execution_simdgroups<4>> op;
        const uint first_column = (first_tile + step) * 64;
        const ulong expert_base = ulong(expert + 1) * 512 * 512;
        auto gate_b = tensor(weights + expert_base + first_column, extents<int32_t, 64, 512>{}, array<int32_t, 2>{1, 512});
        auto up_b = tensor(weights + expert_base + 256 + first_column, extents<int32_t, 64, 512>{}, array<int32_t, 2>{1, 512});
        auto a_static = tensor(packed_input + ulong(first_row) * 512, extents<int32_t, 512, 64>{});
        auto gate = op.template get_destination_cooperative_tensor<decltype(a_static), decltype(gate_b), half>();
        auto up = op.template get_destination_cooperative_tensor<decltype(a_static), decltype(up_b), half>();
        if (valid_rows == 64) {
            op.run(a_static, gate_b, gate);
            op.run(a_static, up_b, up);
        } else {
            auto a = tensor(packed_input + ulong(first_row) * 512, dextents<int32_t, 2>{512, int32_t(valid_rows)});
            op.run(a, gate_b, gate);
            op.run(a, up_b, up);
        }
#ifdef INT8_MOE_GATE
        for (uint index = 0; index < gate.get_capacity(); ++index) {
            if (gate.is_valid_element(index)) {
                gate[index] = half(gate[index] * 0x1.0p-13f);
                up[index] = half(up[index] * 0x1.0p-13f);
            }
        }
#endif
        if (valid_rows == 64) {
            auto pg = tensor(pre_gu + ulong(first_row) * 512 + first_column, extents<int32_t, 64, 64>{}, array<int32_t, 2>{1, 512});
            auto pu = tensor(pre_gu + ulong(first_row) * 512 + 256 + first_column, extents<int32_t, 64, 64>{}, array<int32_t, 2>{1, 512});
            gate.store(pg);
            up.store(pu);
        } else {
            auto pg = tensor(pre_gu + ulong(first_row) * 512 + first_column, dextents<int32_t, 2>{64, int32_t(valid_rows)}, array<int32_t, 2>{1, 512});
            auto pu = tensor(pre_gu + ulong(first_row) * 512 + 256 + first_column, dextents<int32_t, 2>{64, int32_t(valid_rows)}, array<int32_t, 2>{1, 512});
            gate.store(pg);
            up.store(pu);
        }
        for (uint index = 0; index < gate.get_capacity(); ++index) {
            if (gate.is_valid_element(index)) {
                gate[index] = moe_swiglu(gate[index], up[index]);
            }
        }
        if (valid_rows == 64) {
            auto c = tensor(activation + ulong(first_row) * 256 + first_column, extents<int32_t, 64, 64>{}, array<int32_t, 2>{1, 256});
            gate.store(c);
        } else {
            auto c = tensor(activation + ulong(first_row) * 256 + first_column, dextents<int32_t, 2>{64, int32_t(valid_rows)}, array<int32_t, 2>{1, 256});
            gate.store(c);
        }
    }
}

// Backward replay retains both linear branches. The indirect dispatch keeps
// the forward ABI; only x=0 performs work because one launch covers all 512
// columns for the routed tile.
kernel void fbt_moe_routed_gate_projection(
    device half* packed_input [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device const RoutedTile* routed_tiles [[buffer(2)]],
    device half* projection [[buffer(3)]],
    constant Top3RouteShape& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    if (tgid.x != 0) return;
    const RoutedTile tile = routed_tiles[tgid.y];
    constexpr auto descriptor = matmul2d_descriptor(16, 512, 512, false, false, false);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    auto b = tensor(weights + ulong(tile.expert + 1) * 512 * 512,
        extents<int32_t, 512, 512>{});
    // The packed tile can contain 64 rows; each operation covers at most 16.
    for (uint offset = 0; offset < tile.valid_rows; offset += 16) {
        const uint first_row = tile.first_row + offset;
        const uint rows = min(16u, tile.valid_rows - offset);
        auto a = tensor(packed_input + ulong(first_row) * 512,
            dextents<int32_t, 2>{512, int32_t(rows)});
        auto c = tensor(projection + ulong(first_row) * 512,
            dextents<int32_t, 2>{512, int32_t(rows)});
        op.run(a, b, c);
    }
}

template <uint M, uint N, uint Simdgroups>
METAL_FUNC void routed_down(
    device half* activation,
    device half* weights,
    device const RoutedTile* routed_tiles,
    device half* output,
    constant Top3RouteShape& p,
    uint3 tgid) {
    uint expert;
    uint first_row;
    uint valid_rows;
    routed_tile(routed_tiles, tgid.y, expert, first_row, valid_rows);

    constexpr auto padded_descriptor = matmul2d_descriptor(M, N, 256, false, false, RELAXED_MOE);
    matmul2d<padded_descriptor, execution_simdgroups<Simdgroups>> padded_op;
    const uint first_column = tgid.x * N;
    const ulong expert_base = ulong(expert + 1) * 256 * 512;
    if (valid_rows == M) {
        auto a = tensor(
            activation + ulong(first_row) * 256,
            extents<int32_t, 256, M>{});
        auto b = tensor(
            weights + expert_base + first_column,
            extents<int32_t, N, 256>{},
            array<int32_t, 2>{1, 512});
        auto c = tensor(
            output + ulong(first_row) * 512 + first_column,
            extents<int32_t, N, M>{},
            array<int32_t, 2>{1, 512});
        padded_op.run(a, b, c);
        return;
    }
    auto a = tensor(
        activation + ulong(first_row) * 256,
        dextents<int32_t, 2>{256, int32_t(valid_rows)},
        array<int32_t, 2>{1, 256});
    auto b = tensor(
        weights + expert_base + first_column,
        dextents<int32_t, 2>{N, 256},
        array<int32_t, 2>{1, 512});
    auto c = tensor(
        output + ulong(first_row) * 512 + first_column,
        dextents<int32_t, 2>{N, int32_t(valid_rows)},
        array<int32_t, 2>{1, 512});
    padded_op.run(a, b, c);
}

kernel void fbt_moe_routed_down_fused_columns(
    device half* activation [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device const RoutedTile* routed_tiles [[buffer(2)]],
    device half* output [[buffer(3)]],
    constant Top3RouteShape& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint first_tile = tgid.x * 2;
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 2; ++step) {
        routed_down<64, 64, 4>(
            activation,
            weights,
            routed_tiles,
            output,
            p,
            uint3(first_tile + step, tgid.y, tgid.z));
    }
}

template <uint N>
METAL_FUNC void shared_gate(
    device half* input,
    device moe_gate_weight* weights,
    device half* activation,
    constant Top3RouteShape& p,
    uint3 tgid) {
    constexpr auto descriptor = matmul2d_descriptor(128, N, 512, false, false, RELAXED_MOE);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    const uint first_row = tgid.y * 128;
    const uint valid_rows = min(128u, p.rows - first_row);
    const uint first_column = tgid.x * 64;
    auto gate_b = tensor(
        weights + first_column,
        extents<int32_t, N, 512>{},
        array<int32_t, 2>{1, 512});
    auto up_b = tensor(
        weights + 256 + first_column,
        extents<int32_t, N, 512>{},
        array<int32_t, 2>{1, 512});
    auto a_static = tensor(
        input + ulong(first_row) * 512,
        extents<int32_t, 512, 128>{});
    auto gate = op.template get_destination_cooperative_tensor<decltype(a_static), decltype(gate_b), half>();
    auto up = op.template get_destination_cooperative_tensor<decltype(a_static), decltype(up_b), half>();
    if (valid_rows == 128) {
        op.run(a_static, gate_b, gate);
        op.run(a_static, up_b, up);
    } else {
        auto a = tensor(
            input + ulong(first_row) * 512,
            dextents<int32_t, 2>{512, int32_t(valid_rows)});
        op.run(a, gate_b, gate);
        op.run(a, up_b, up);
    }
    #pragma unroll
    for (uint index = 0; index < gate.get_capacity(); ++index) {
        if (gate.is_valid_element(index)) {
#ifdef INT8_MOE_GATE
            gate[index] = moe_swiglu(half(gate[index] * 0x1.0p-13f), half(up[index] * 0x1.0p-13f));
#else
            gate[index] = moe_swiglu(gate[index], up[index]);
#endif
        }
    }
    if (valid_rows == 128) {
        auto c = tensor(
            activation + ulong(first_row) * 256 + first_column,
            extents<int32_t, N, 128>{},
            array<int32_t, 2>{1, 256});
        gate.store(c);
    } else {
        auto c = tensor(
            activation + ulong(first_row) * 256 + first_column,
            dextents<int32_t, 2>{N, int32_t(valid_rows)},
            array<int32_t, 2>{1, 256});
        gate.store(c);
    }
}

kernel void fbt_moe_shared_gate_fused_columns(
    device half* input [[buffer(0)]],
    device moe_gate_weight* weights [[buffer(1)]],
    device half* activation [[buffer(2)]],
    constant Top3RouteShape& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint first_tile = tgid.x * 2;
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 2; ++step) {
        shared_gate<64>(input, weights, activation, p, uint3(first_tile + step, tgid.y, tgid.z));
    }
}

kernel void fbt_moe_shared_gate_capture(
    device half* input [[buffer(0)]],
    device moe_gate_weight* weights [[buffer(1)]],
    device half* activation [[buffer(2)]],
    device half* pre_gu [[buffer(3)]],
    constant Top3RouteShape& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint first_tile = tgid.x * 2;
    const uint first_row = tgid.y * 128;
    const uint valid_rows = min(128u, p.rows - first_row);
    constexpr auto descriptor = matmul2d_descriptor(128, 64, 512, false, false, RELAXED_MOE);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 2; ++step) {
        const uint first_column = (first_tile + step) * 64;
        auto gate_b = tensor(weights + first_column, extents<int32_t, 64, 512>{}, array<int32_t, 2>{1, 512});
        auto up_b = tensor(weights + 256 + first_column, extents<int32_t, 64, 512>{}, array<int32_t, 2>{1, 512});
        auto a_static = tensor(input + ulong(first_row) * 512, extents<int32_t, 512, 128>{});
        auto gate = op.template get_destination_cooperative_tensor<decltype(a_static), decltype(gate_b), half>();
        auto up = op.template get_destination_cooperative_tensor<decltype(a_static), decltype(up_b), half>();
        if (valid_rows == 128) {
            op.run(a_static, gate_b, gate);
            op.run(a_static, up_b, up);
        } else {
            auto a = tensor(input + ulong(first_row) * 512, dextents<int32_t, 2>{512, int32_t(valid_rows)});
            op.run(a, gate_b, gate);
            op.run(a, up_b, up);
        }
#ifdef INT8_MOE_GATE
        #pragma unroll
        for (uint index = 0; index < gate.get_capacity(); ++index) {
            if (gate.is_valid_element(index)) {
                gate[index] = half(gate[index] * 0x1.0p-13f);
                up[index] = half(up[index] * 0x1.0p-13f);
            }
        }
#endif
        if (valid_rows == 128) {
            auto pg = tensor(pre_gu + ulong(first_row) * 512 + first_column, extents<int32_t, 64, 128>{}, array<int32_t, 2>{1, 512});
            auto pu = tensor(pre_gu + ulong(first_row) * 512 + 256 + first_column, extents<int32_t, 64, 128>{}, array<int32_t, 2>{1, 512});
            gate.store(pg);
            up.store(pu);
        } else {
            auto pg = tensor(pre_gu + ulong(first_row) * 512 + first_column, dextents<int32_t, 2>{64, int32_t(valid_rows)}, array<int32_t, 2>{1, 512});
            auto pu = tensor(pre_gu + ulong(first_row) * 512 + 256 + first_column, dextents<int32_t, 2>{64, int32_t(valid_rows)}, array<int32_t, 2>{1, 512});
            gate.store(pg);
            up.store(pu);
        }
        #pragma unroll
        for (uint index = 0; index < gate.get_capacity(); ++index) {
            if (gate.is_valid_element(index)) {
                gate[index] = moe_swiglu(gate[index], up[index]);
            }
        }
        if (valid_rows == 128) {
            auto c = tensor(activation + ulong(first_row) * 256 + first_column, extents<int32_t, 64, 128>{}, array<int32_t, 2>{1, 256});
            gate.store(c);
        } else {
            auto c = tensor(activation + ulong(first_row) * 256 + first_column, dextents<int32_t, 2>{64, int32_t(valid_rows)}, array<int32_t, 2>{1, 256});
            gate.store(c);
        }
    }
}

kernel void fbt_moe_shared_gate_projection(
    device half* input [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device half* projection [[buffer(2)]],
    constant Top3RouteShape& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint first_row = tgid.y * 16;
    const uint valid_rows = min(16u, p.rows - first_row);
    constexpr auto descriptor = matmul2d_descriptor(16, 512, 512, false, false, false);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    auto a = tensor(input + ulong(first_row) * 512,
        dextents<int32_t, 2>{512, int32_t(valid_rows)});
    auto b = tensor(weights, extents<int32_t, 512, 512>{});
    auto c = tensor(projection + ulong(first_row) * 512,
        dextents<int32_t, 2>{512, int32_t(valid_rows)});
    op.run(a, b, c);
}

METAL_FUNC void shared_down(
    device half* activation,
    device half* weights,
    device half* output,
    constant Top3RouteShape& p,
    uint3 tgid) {
    constexpr auto descriptor = matmul2d_descriptor(128, 64, 256, false, false, RELAXED_MOE);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    const uint first_row = tgid.y * 128;
    const uint valid_rows = min(128u, p.rows - first_row);
    const uint first_column = tgid.x * 64;
    if (valid_rows == 128) {
        auto a = tensor(
            activation + ulong(first_row) * 256,
            extents<int32_t, 256, 128>{});
        auto b = tensor(
            weights + first_column,
            extents<int32_t, 64, 256>{},
            array<int32_t, 2>{1, 512});
        auto c = tensor(
            output + ulong(first_row) * 512 + first_column,
            extents<int32_t, 64, 128>{},
            array<int32_t, 2>{1, 512});
        op.run(a, b, c);
        return;
    }
    auto a = tensor(
        activation + ulong(first_row) * 256,
        dextents<int32_t, 2>{256, int32_t(valid_rows)});
    auto b = tensor(
        weights + first_column,
        dextents<int32_t, 2>{64, 256},
        array<int32_t, 2>{1, 512});
    auto c = tensor(
        output + ulong(first_row) * 512 + first_column,
        dextents<int32_t, 2>{64, int32_t(valid_rows)},
        array<int32_t, 2>{1, 512});
    op.run(a, b, c);
}

kernel void fbt_moe_shared_down_fused_columns(
    device half* activation [[buffer(0)]],
    device half* weights [[buffer(1)]],
    device half* output [[buffer(2)]],
    constant Top3RouteShape& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint first_tile = tgid.x * 2;
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 2; ++step) {
        shared_down(activation, weights, output, p, uint3(first_tile + step, tgid.y, tgid.z));
    }
}
