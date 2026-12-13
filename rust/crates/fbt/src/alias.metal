#include <metal_stdlib>
using namespace metal;

kernel void k(device const uint* a [[buffer(0)]], device uint* b [[buffer(1)]]) {
    b[0] = a[0];
}
