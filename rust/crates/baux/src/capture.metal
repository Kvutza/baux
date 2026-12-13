#include <metal_stdlib>
using namespace metal;

constant bool enabled [[function_constant(0)]];

kernel void capture_probe(device uint* x [[buffer(0)]]) {
    x[0] = enabled ? 7u : 11u;
}
