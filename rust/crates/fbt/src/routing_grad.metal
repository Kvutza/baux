#include <metal_stdlib>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Top3RouteShape {
    uint rows;
    uint width;
    uint experts;
    uint top_k;
    uint block_tokens;
    uint blocks;
};

constant uint kExpertWidth = 256;
constant uint kGateWidth = 512;
constant uint kActivationStride = 256;
constant float kGradScale = 64.0f;
constant float kInvGradScale = 1.0f / 64.0f;

kernel void moe_grad_to_half(
    device const float* source [[buffer(0)]],
    device half* target [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < count) target[gid] = half(source[gid] * kGradScale);
}

inline void grad_add(device atomic_uint* address, float value) {
    uint expected = atomic_load_explicit(address, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        address, &expected, as_type<uint>(as_type<float>(expected) + value),
        memory_order_relaxed, memory_order_relaxed)) {}
}

inline float sigmoid_stable(float value) {
    const float e = exp(-abs(value));
    return value >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

// Reverse the shared-plus-top-3 gather. Each packed row belongs to exactly one
// assignment, so routed gradients do not require atomic accumulation.
kernel void moe_combine_grad(
    device const half* route_weights [[buffer(0)]],
    device const uint* packed_rows [[buffer(1)]],
    device const half* routed_output [[buffer(2)]],
    device const float* branch_grad [[buffer(3)]],
    device float* routed_grad [[buffer(4)]],
    device float* shared_grad [[buffer(5)]],
    device float* route_grad [[buffer(6)]],
    constant Top3RouteShape& p [[buffer(7)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    if (token >= p.rows) return;
    threadgroup uint packed[3];
    threadgroup float weight[3];
    threadgroup float partial[3][4];
    if (tid < p.top_k) {
        const ulong assignment = ulong(token) * p.top_k + tid;
        packed[tid] = packed_rows[assignment];
        weight[tid] = float(route_weights[assignment]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local[3] = {0.0f, 0.0f, 0.0f};
    for (uint column = tid; column < p.width; column += 128) {
        const ulong output = ulong(token) * p.width + column;
        const float dy = branch_grad[output];
        shared_grad[output] = dy;
        for (uint route = 0; route < p.top_k; ++route) {
            const ulong source = ulong(packed[route]) * p.width + column;
            routed_grad[source] = weight[route] * dy;
            local[route] = fma(dy, float(routed_output[source]), local[route]);
        }
    }
    for (uint route = 0; route < p.top_k; ++route) {
        const float value = simd_sum(local[route]);
        if (lane == 0) partial[route][simd] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        for (uint route = 0; route < p.top_k; ++route) {
            const float value = simd_sum(lane < 4 ? partial[route][lane] : 0.0f);
            if (lane == 0)
                route_grad[ulong(token) * p.top_k + route] = value;
        }
    }
}

kernel void moe_routed_down_input_grad(
    device half* weights [[buffer(0)]],
    device half* output_grad [[buffer(1)]],
    device const uint* expert_offsets [[buffer(2)]],
    device const uint* expert_loads [[buffer(3)]],
    device float* activation_grad [[buffer(4)]],
    constant Top3RouteShape& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint dt = group.x;
    const uint expert = group.y;
    const uint load = expert_loads[expert];
    if (load == 0) return;
    const uint first = expert_offsets[expert];
    constexpr auto desc = matmul2d_descriptor(64, 64, 512, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto b = tensor(
        weights + ulong(expert + 1) * kExpertWidth * p.width + ulong(dt) * 64 * p.width,
        extents<int32_t, 512, 64>{});
    for (uint off = 0; off < load; off += 64) {
        const uint k = min(64u, load - off);
        auto a = tensor(
            output_grad + ulong(first + off) * p.width,
            dextents<int32_t, 2>{512, int32_t(k)});
        auto c = tensor(
            activation_grad + ulong(first + off) * kActivationStride + dt * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(kActivationStride)});
        auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
        op.run(a, b, acc);
        #pragma unroll
        for (uint i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] *= kInvGradScale;
        }
        acc.store(c);
    }
}

kernel void moe_shared_down_input_grad(
    device half* weights [[buffer(0)]],
    device half* output_grad [[buffer(1)]],
    device float* activation_grad [[buffer(2)]],
    constant Top3RouteShape& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint dt = group.x;
    const uint first_row = group.y * 64;
    if (first_row >= p.rows) return;
    const uint valid = min(64u, p.rows - first_row);
    constexpr auto desc = matmul2d_descriptor(64, 64, 512, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a = tensor(
        output_grad + ulong(first_row) * p.width,
        dextents<int32_t, 2>{512, int32_t(valid)});
    auto b = tensor(
        weights + ulong(dt) * 64 * p.width,
        extents<int32_t, 512, 64>{});
    auto c = tensor(
        activation_grad + ulong(first_row) * kActivationStride + dt * 64,
        dextents<int32_t, 2>{64, int32_t(valid)},
        array<int32_t, 2>{1, int32_t(kActivationStride)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, acc);
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kInvGradScale;
    }
    acc.store(c);
}

kernel void moe_routed_down_weight_grad(
    device half* activation [[buffer(0)]],
    device half* output_grad [[buffer(1)]],
    device const uint* expert_offsets [[buffer(2)]],
    device const uint* expert_loads [[buffer(3)]],
    device float* weight_grad [[buffer(4)]],
    constant Top3RouteShape& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]]) {
    const uint ct = group.x;
    const uint rt = group.y;
    const uint expert = group.z;
    const uint load = expert_loads[expert];
    if (load == 0) return;
    const uint first = expert_offsets[expert];
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto dst = tensor(
        weight_grad + ulong(expert + 1) * kExpertWidth * p.width + ulong(rt) * 64 * p.width + ct * 64,
        dextents<int32_t, 2>{64, 64},
        array<int32_t, 2>{1, int32_t(p.width)});
    auto a0 = tensor(
        activation + ulong(first) * kActivationStride + rt * 64,
        dextents<int32_t, 2>{64, 1},
        array<int32_t, 2>{1, int32_t(kActivationStride)});
    auto b0 = tensor(
        output_grad + ulong(first) * p.width + ct * 64,
        dextents<int32_t, 2>{64, 1},
        array<int32_t, 2>{1, int32_t(p.width)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    acc.load(dst);
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kGradScale;
    }
    for (uint off = 0; off < load; off += 64) {
        const uint k = min(64u, load - off);
        auto a = tensor(
            activation + ulong(first + off) * kActivationStride + rt * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(kActivationStride)});
        auto b = tensor(
            output_grad + ulong(first + off) * p.width + ct * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(p.width)});
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kInvGradScale;
    }
    acc.store(dst);
}

kernel void moe_shared_down_weight_grad(
    device half* activation [[buffer(0)]],
    device half* output_grad [[buffer(1)]],
    device float* weight_grad [[buffer(2)]],
    constant Top3RouteShape& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint ct = group.x;
    const uint rt = group.y;
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto dst = tensor(
        weight_grad + ulong(rt) * 64 * p.width + ct * 64,
        dextents<int32_t, 2>{64, 64},
        array<int32_t, 2>{1, int32_t(p.width)});
    auto a0 = tensor(
        activation + rt * 64,
        dextents<int32_t, 2>{64, 1},
        array<int32_t, 2>{1, int32_t(kActivationStride)});
    auto b0 = tensor(
        output_grad + ct * 64,
        dextents<int32_t, 2>{64, 1},
        array<int32_t, 2>{1, int32_t(p.width)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    acc.load(dst);
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kGradScale;
    }
    for (uint off = 0; off < p.rows; off += 64) {
        const uint k = min(64u, p.rows - off);
        auto a = tensor(
            activation + ulong(off) * kActivationStride + rt * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(kActivationStride)});
        auto b = tensor(
            output_grad + ulong(off) * p.width + ct * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(p.width)});
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kInvGradScale;
    }
    acc.store(dst);
}

kernel void moe_swiglu_grad(
    device const half* projected [[buffer(0)]],
    device const float* activation_grad [[buffer(1)]],
    device float* projection_grad [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= rows * kExpertWidth) return;
    const uint row = gid / kExpertWidth;
    const uint column = gid % kExpertWidth;
    const ulong base = ulong(row) * kGateWidth;
    const float gate = float(projected[base + column]);
    const float up = float(projected[base + kExpertWidth + column]);
    const float sigmoid = sigmoid_stable(gate);
    const float dy = activation_grad[ulong(row) * kActivationStride + column];
    projection_grad[base + column] = dy * up *
        (sigmoid + gate * sigmoid * (1.0f - sigmoid));
    projection_grad[base + kExpertWidth + column] = dy * gate * sigmoid;
}

kernel void moe_routed_gate_input_grad(
    device half* weights [[buffer(0)]],
    device half* projection_grad [[buffer(1)]],
    device const uint* expert_offsets [[buffer(2)]],
    device const uint* expert_loads [[buffer(3)]],
    device float* packed_input_grad [[buffer(4)]],
    constant Top3RouteShape& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint dt = group.x;
    const uint expert = group.y;
    const uint load = expert_loads[expert];
    if (load == 0) return;
    const uint first = expert_offsets[expert];
    constexpr auto desc = matmul2d_descriptor(64, 64, 512, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto b = tensor(
        weights + ulong(expert + 1) * p.width * kGateWidth + ulong(dt) * 64 * kGateWidth,
        extents<int32_t, 512, 64>{});
    for (uint off = 0; off < load; off += 64) {
        const uint k = min(64u, load - off);
        auto a = tensor(
            projection_grad + ulong(first + off) * kGateWidth,
            dextents<int32_t, 2>{512, int32_t(k)});
        auto c = tensor(
            packed_input_grad + ulong(first + off) * p.width + dt * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(p.width)});
        auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
        op.run(a, b, acc);
        #pragma unroll
        for (uint i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] *= kInvGradScale;
        }
        acc.store(c);
    }
}

kernel void moe_shared_gate_input_grad(
    device half* weights [[buffer(0)]],
    device half* projection_grad [[buffer(1)]],
    device float* input_grad [[buffer(2)]],
    constant Top3RouteShape& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint dt = group.x;
    const uint first_row = group.y * 64;
    if (first_row >= p.rows) return;
    const uint valid = min(64u, p.rows - first_row);
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 512, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto a = tensor(
        projection_grad + ulong(first_row) * kGateWidth,
        dextents<int32_t, 2>{512, int32_t(valid)});
    auto b = tensor(
        weights + ulong(dt) * 64 * kGateWidth,
        extents<int32_t, 512, 64>{});
    auto c = tensor(
        input_grad + ulong(first_row) * p.width + dt * 64,
        dextents<int32_t, 2>{64, int32_t(valid)},
        array<int32_t, 2>{1, int32_t(p.width)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    acc.load(c);
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kGradScale;
    }
    op.run(a, b, acc);
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kInvGradScale;
    }
    acc.store(c);
}

kernel void moe_routed_gate_weight_grad(
    device half* packed_input [[buffer(0)]],
    device half* projection_grad [[buffer(1)]],
    device const uint* expert_offsets [[buffer(2)]],
    device const uint* expert_loads [[buffer(3)]],
    device float* weight_grad [[buffer(4)]],
    constant Top3RouteShape& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]]) {
    const uint ct = group.x;
    const uint rt = group.y;
    const uint expert = group.z;
    const uint load = expert_loads[expert];
    if (load == 0) return;
    const uint first = expert_offsets[expert];
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto dst = tensor(
        weight_grad + ulong(expert + 1) * p.width * kGateWidth + ulong(rt) * 64 * kGateWidth + ct * 64,
        dextents<int32_t, 2>{64, 64},
        array<int32_t, 2>{1, int32_t(kGateWidth)});
    auto a0 = tensor(
        packed_input + ulong(first) * p.width + rt * 64,
        dextents<int32_t, 2>{64, 1},
        array<int32_t, 2>{1, int32_t(p.width)});
    auto b0 = tensor(
        projection_grad + ulong(first) * kGateWidth + ct * 64,
        dextents<int32_t, 2>{64, 1},
        array<int32_t, 2>{1, int32_t(kGateWidth)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    acc.load(dst);
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kGradScale;
    }
    for (uint off = 0; off < load; off += 64) {
        const uint k = min(64u, load - off);
        auto a = tensor(
            packed_input + ulong(first + off) * p.width + rt * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(p.width)});
        auto b = tensor(
            projection_grad + ulong(first + off) * kGateWidth + ct * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(kGateWidth)});
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kInvGradScale;
    }
    acc.store(dst);
}

kernel void moe_shared_gate_weight_grad(
    device half* input [[buffer(0)]],
    device half* projection_grad [[buffer(1)]],
    device float* weight_grad [[buffer(2)]],
    constant Top3RouteShape& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint ct = group.x;
    const uint rt = group.y;
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), true, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto dst = tensor(
        weight_grad + ulong(rt) * 64 * kGateWidth + ct * 64,
        dextents<int32_t, 2>{64, 64},
        array<int32_t, 2>{1, int32_t(kGateWidth)});
    auto a0 = tensor(
        input + rt * 64,
        dextents<int32_t, 2>{64, 1},
        array<int32_t, 2>{1, int32_t(p.width)});
    auto b0 = tensor(
        projection_grad + ct * 64,
        dextents<int32_t, 2>{64, 1},
        array<int32_t, 2>{1, int32_t(kGateWidth)});
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    acc.load(dst);
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kGradScale;
    }
    for (uint off = 0; off < p.rows; off += 64) {
        const uint k = min(64u, p.rows - off);
        auto a = tensor(
            input + ulong(off) * p.width + rt * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(p.width)});
        auto b = tensor(
            projection_grad + ulong(off) * kGateWidth + ct * 64,
            dextents<int32_t, 2>{64, int32_t(k)},
            array<int32_t, 2>{1, int32_t(kGateWidth)});
        op.run(a, b, acc);
    }
    #pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] *= kInvGradScale;
    }
    acc.store(dst);
}

// The selected expert set is held fixed. Differentiate normalized sigmoid
// weights and retain three selected-logit adjoints per token.
kernel void moe_router_score_grad(
    device const half* scores [[buffer(0)]],
    device const uint* route_experts [[buffer(1)]],
    device const float* route_grad [[buffer(2)]],
    device float* score_grad [[buffer(3)]],
    constant Top3RouteShape& p [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (token >= p.rows || tid != 0) return;
    // Differentiate at the saved half logits, before the probability cast.
    // Rounded route weights do not retain the normalization denominator.
    float sigmoid[3];
    float probability[3];
    float denominator = 0.0f;
    for (uint route = 0; route < p.top_k; ++route) {
        const ulong assignment = ulong(token) * p.top_k + route;
        const uint expert = route_experts[assignment];
        sigmoid[route] = sigmoid_stable(float(scores[ulong(token) * p.experts + expert]));
        probability[route] = max(sigmoid[route], 1.0e-20f);
        denominator += probability[route];
    }
    float center = 0.0f;
    for (uint route = 0; route < p.top_k; ++route) {
        const ulong assignment = ulong(token) * p.top_k + route;
        center += route_grad[assignment] * probability[route] / denominator;
    }
    for (uint route = 0; route < p.top_k; ++route) {
        const ulong assignment = ulong(token) * p.top_k + route;
        const float derivative = sigmoid[route] > 1.0e-20f
            ? sigmoid[route] * (1.0f - sigmoid[route]) : 0.0f;
        score_grad[assignment] = (route_grad[assignment] - center) * derivative / denominator;
    }
}

kernel void moe_router_project_grad(
    device const half* input [[buffer(0)]],
    device const half* router [[buffer(1)]],
    device const uint* route_experts [[buffer(2)]],
    device const float* score_grad [[buffer(3)]],
    device const float* packed_input_grad [[buffer(4)]],
    device const uint* packed_rows [[buffer(5)]],
    device atomic_uint* input_grad [[buffer(6)]],
    device atomic_uint* router_grad [[buffer(7)]],
    constant Top3RouteShape& p [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.rows * p.width) return;
    const uint token = gid / p.width;
    const uint column = gid % p.width;
    float dx = 0.0f;
    for (uint route = 0; route < p.top_k; ++route) {
        const ulong assignment = ulong(token) * p.top_k + route;
        const uint expert = route_experts[assignment];
        const float dlogit = score_grad[assignment];
        dx = fma(dlogit, float(router[ulong(column) * p.experts + expert]), dx);
        grad_add(router_grad + ulong(column) * p.experts + expert,
                     dlogit * float(input[ulong(token) * p.width + column]));
        const uint packed = packed_rows[assignment];
        dx += packed_input_grad[ulong(packed) * p.width + column];
    }
    grad_add(input_grad + gid, dx);
}
