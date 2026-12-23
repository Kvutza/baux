#include <metal_stdlib>
using namespace metal;

// Cache-scrub kernel for autotuner timing: touches `x` densely so the next
// timed dispatch starts from evicted L2/SLC (production operand streams are
// cold; unscrubbed benches measure warm-cache artifacts).
kernel void baux_scrub(device float* x [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    x[gid] += 1.0f;
}
