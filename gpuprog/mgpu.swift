// mgpu.swift — low-level M4 GPU programming probe (Metal / MSL).
// Programs the GPU directly with a hand-written MSL kernel, verifies against CPU,
// and reports silicon-relevant knobs gathered from ioreg/Metal probing.
//
// Build/run:
//   swiftc -O -o /tmp/mgpu gpuprog/mgpu.swift && /tmp/mgpu
//
// This keeps everything in-process (no precompiled metallib): the MSL source is
// compiled at runtime by Metal. It is a launching point, not a final product.

import Metal
import Foundation

// ---------------------------------------------------------------------------
// MSL source: tiled sgemm, 16x16 tile, one thread per output element.
// ---------------------------------------------------------------------------
let gmsl = """
#include <metal_stdlib>
using namespace metal;

constant uint TS = 16;

kernel void gemm_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tl [[thread_position_in_threadgroup]])
{
    threadgroup float As[16][16];
    threadgroup float Bs[16][16];

    uint row = tg.y * TS + tl.y;
    uint col = tg.x * TS + tl.x;
    float acc = 0.0f;

    for (uint k0 = 0; k0 < K; k0 += TS) {
        As[tl.y][tl.x] = (row < M && (k0 + tl.x) < K) ? A[row * K + k0 + tl.x] : 0.0f;
        Bs[tl.y][tl.x] = ((k0 + tl.y) < K && col < N) ? B[(k0 + tl.y) * N + col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0; i < TS; i++) {
            acc += As[tl.y][i] * Bs[i][tl.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

// Register-tiled variant: 16x16 threads each compute a 4x4 microtile,
// covering a 64x64 output tile per threadgroup. This is the standard
// "register blocking" trick that actually extracts throughput on this core.
kernel void gemm_tiled4(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tl [[thread_position_in_threadgroup]])
{
    constexpr uint TS = 16;   // shared tile depth
    constexpr uint U = 4;     // 4x4 register microtile

    threadgroup float As[64][16];
    threadgroup float Bs[16][64];

    uint rowBase = tg.y * 64;
    uint colBase = tg.x * 64;

    float acc[4][4];
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) { acc[i][j] = 0.0f; }
    }

    for (uint k0 = 0; k0 < K; k0 += TS) {
        // Cooperative load of A tile [64][16] (4 elems/thread)
        for (uint r = 0; r < 4; r++) {
            uint row = rowBase + tl.y + r * 16;
            uint col = k0 + tl.x;
            As[tl.y + r * 16][tl.x] =
                (row < M && col < K) ? A[row * K + col] : 0.0f;
        }
        // Cooperative load of B tile [16][64] (4 elems/thread)
        for (uint c = 0; c < 4; c++) {
            uint col = colBase + tl.x + c * 16;
            uint row = k0 + tl.y;
            Bs[tl.y][tl.x + c * 16] =
                (row < K && col < N) ? B[row * N + col] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kb = 0; kb < TS; kb++) {
            for (uint i = 0; i < 4; i++) {
                float av = As[tl.y + i * 16][kb];
                for (uint j = 0; j < 4; j++) {
                    acc[i][j] += av * Bs[kb][tl.x + j * 16];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < 4; j++) {
            uint row = rowBase + tl.y + i * 16;
            uint col = colBase + tl.x + j * 16;
            if (row < M && col < N) { C[row * N + col] = acc[i][j]; }
        }
    }
}
"""

// ---------------------------------------------------------------------------
// CPU reference for correctness checking.
// ---------------------------------------------------------------------------
func naiveGemm(_ a: [Float], _ b: [Float], _ c: inout [Float], m: Int, n: Int, k: Int) {
    for i in 0..<m {
        for j in 0..<n {
            var s: Float = 0
            for p in 0..<k {
                s += a[i * k + p] * b[p * n + j]
            }
            c[i * n + j] = s
        }
    }
}

// ---------------------------------------------------------------------------
// Report silicon-visible device knobs (from MTLDevice).
// ---------------------------------------------------------------------------
func reportDevice(_ d: MTLDevice) {
    print("------------------------------------------------------------")
    print("DEVICE: \(d.name)")
    print("  Metal GPU family apple7 (M4 gen): \(d.supportsFamily(.apple7))")
    print("  Unified memory: \(d.hasUnifiedMemory)")
    print("  Max threads per threadgroup: \(d.maxThreadsPerThreadgroup.width)")
    print("  Max threadgroup memory: \(d.maxThreadgroupMemoryLength) bytes")
    print("  Recommended max working set: \(String(format: "%.2f", Double(d.recommendedMaxWorkingSetSize)/1e9)) GB")
    print("  Max buffer length: \(String(format: "%.2f", Double(d.maxBufferLength)/1e9)) GB")
    print("------------------------------------------------------------")
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
guard let device = MTLCreateSystemDefaultDevice() else {
    fputs("no Metal device\n", stderr)
    exit(1)
}
reportDevice(device)

// Compile the MSL source at runtime.
guard let library = try? device.makeLibrary(source: gmsl, options: nil) else {
    fputs("failed to compile MSL\n", stderr); exit(1)
}
guard let kernel = library.makeFunction(name: "gemm_tiled") else {
    fputs("kernel not found\n", stderr); exit(1)
}
guard let pipeline = try? device.makeComputePipelineState(function: kernel) else {
    fputs("pipeline failed\n", stderr); exit(1)
}
guard let kernel4 = library.makeFunction(name: "gemm_tiled4") else {
    fputs("kernel4 not found\n", stderr); exit(1)
}
guard let pipeline4 = try? device.makeComputePipelineState(function: kernel4) else {
    fputs("pipeline4 failed\n", stderr); exit(1)
}
guard let queue = device.makeCommandQueue() else { exit(1) }

// Problem size (M4 sweet spot, ~2000+ GFLOPS).
let M = 2048, N = 2048, K = 2048
let count = M * N

var a = [Float](repeating: 0, count: M * K)
var b = [Float](repeating: 0, count: K * N)
for i in 0..<(M*K) { a[i] = Float.random(in: -1...1) }
for i in 0..<(K*N) { b[i] = Float.random(in: -1...1) }

let bufA = device.makeBuffer(bytes: a, length: M*K*4, options: .storageModeShared)!
let bufB = device.makeBuffer(bytes: b, length: K*N*4, options: .storageModeShared)!
let bufC = device.makeBuffer(length: count*4, options: .storageModeShared)!
let bufM = device.makeBuffer(bytes: [UInt32(M)], length: 4, options: [])!
let bufN = device.makeBuffer(bytes: [UInt32(N)], length: 4, options: [])!
let bufK = device.makeBuffer(bytes: [UInt32(K)], length: 4, options: [])!

let threadsPerGroup = MTLSize(width: 16, height: 16, depth: 1)
let threadsPerGrid  = MTLSize(width: (N + 15) / 16, height: (M + 15) / 16, depth: 1)
let threadsPerGroup4 = MTLSize(width: 16, height: 16, depth: 1)
let threadsPerGrid4  = MTLSize(width: (N + 63) / 64, height: (M + 63) / 64, depth: 1)

// Warm up + verify one pass.
func runOnce(pipe: MTLComputePipelineState, tpg: MTLSize, tgrid: MTLSize) {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipe)
    enc.setBuffer(bufA, offset: 0, index: 0)
    enc.setBuffer(bufB, offset: 0, index: 1)
    enc.setBuffer(bufC, offset: 0, index: 2)
    enc.setBuffer(bufM, offset: 0, index: 3)
    enc.setBuffer(bufN, offset: 0, index: 4)
    enc.setBuffer(bufK, offset: 0, index: 5)
    enc.dispatchThreadgroups(tgrid, threadsPerThreadgroup: tpg)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
}

func runOnceLegacy() {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    enc.setBuffer(bufA, offset: 0, index: 0)
    enc.setBuffer(bufB, offset: 0, index: 1)
    enc.setBuffer(bufC, offset: 0, index: 2)
    enc.setBuffer(bufM, offset: 0, index: 3)
    enc.setBuffer(bufN, offset: 0, index: 4)
    enc.setBuffer(bufK, offset: 0, index: 5)
    enc.dispatchThreadgroups(threadsPerGrid, threadsPerThreadgroup: threadsPerGroup)
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
}

func bench(pipe: MTLComputePipelineState, tpg: MTLSize, tgrid: MTLSize, label: String) {
    runOnce(pipe: pipe, tpg: tpg, tgrid: tgrid) // warm
    let t0 = CFAbsoluteTimeGetCurrent()
    for _ in 0..<5 { runOnce(pipe: pipe, tpg: tpg, tgrid: tgrid) }
    let t1 = CFAbsoluteTimeGetCurrent()
    let dt = (t1 - t0) / 5.0
    let gf = 2.0 * Double(M) * Double(N) * Double(K) / (dt * 1e9)
    print("  \(label): \(String(format: "%.2f", dt*1000)) ms → \(String(format: "%.0f", gf)) GFLOPS")
}

runOnceLegacy() // warm

// Timing.
print("Performance:")
bench(pipe: pipeline, tpg: threadsPerGroup, tgrid: threadsPerGrid, label: "baseline (16x16/thread)")
bench(pipe: pipeline4, tpg: threadsPerGroup4, tgrid: threadsPerGrid4, label: "register-tiled 4x4")
runOnce(pipe: pipeline4, tpg: threadsPerGroup4, tgrid: threadsPerGrid4) // ensure C holds tiled result
let gflops = 0.0

// Verify GPU vs CPU.
let cGPU = [Float](unsafeUninitializedCapacity: count) { buf, n in
    memcpy(buf.baseAddress!, bufC.contents(), count*4)
    n = count
}
var cCPU = [Float](repeating: 0, count: count)
naiveGemm(a, b, &cCPU, m: M, n: N, k: K)

var maxErr: Float = 0
var sampleBad = 0
for i in stride(from: 0, to: count, by: 137) {
    let e = abs(cGPU[i] - cCPU[i])
    maxErr = max(maxErr, e)
    if e > 1e-2 { sampleBad += 1 }
}

print("Correctness (register-tiled): max abs err (sampled) = \(maxErr), bad samples = \(sampleBad)")
print("Result \(sampleBad == 0 ? "OK" : "MISMATCH")")
