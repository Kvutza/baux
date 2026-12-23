#include <metal_stdlib>
using namespace metal;

kernel void first(device uint* out [[buffer(0)]], constant uint& x [[buffer(1)]]) {
    out[0] = x + 1u;
}

kernel void second(device uint* out [[buffer(0)]], constant uint& x [[buffer(1)]]) {
    out[0] = x + 2u;
}
