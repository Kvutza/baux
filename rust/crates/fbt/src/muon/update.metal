#include <metal_stdlib>
using namespace metal;

struct Shape { uint rows, cols, batch; };
struct Step { float rate, momentum, decay, epsilon, beta2, bias1, bias2, scale; };

// Bank-conflict-free 16x16 tiled transpose + normalize when rows > cols.
kernel void muon_norm_tall(
    device const float* gradient [[buffer(0)]],
    device const float* norm [[buffer(1)]],
    device half* x [[buffer(2)]],
    constant Shape& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[16][17];
    const uint batch = tgid.z;
    const ulong mat_base = ulong(batch) * ulong(p.rows) * ulong(p.cols);
    const float scale = norm[batch];
    const uint row = tgid.y * 16 + lid.y;
    const uint col = tgid.x * 16 + lid.x;
    tile[lid.y][lid.x] =
        (row < p.rows && col < p.cols) ? gradient[mat_base + ulong(row) * p.cols + col] * scale : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_row = tgid.x * 16 + lid.y;
    const uint out_col = tgid.y * 16 + lid.x;
    if (out_row < p.cols && out_col < p.rows) {
        x[mat_base + ulong(out_row) * p.rows + out_col] = half(tile[lid.x][lid.y]);
    }
}

// Bank-conflict-free 16x16 tiled transpose + weight update when rows > cols.
kernel void muon_upd_tall(
    device const half* direction [[buffer(0)]],
    device float* master [[buffer(1)]],
    device half* weights [[buffer(2)]],
    constant Shape& p [[buffer(3)]],
    constant Step& s [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half tile[16][17];
    const uint batch = tgid.z;
    const ulong mat_base = ulong(batch) * ulong(p.rows) * ulong(p.cols);
    const uint dir_row = tgid.x * 16 + lid.y;
    const uint dir_col = tgid.y * 16 + lid.x;
    tile[lid.y][lid.x] =
        (dir_row < p.cols && dir_col < p.rows)
            ? direction[mat_base + ulong(dir_row) * p.rows + dir_col]
            : half(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tgid.y * 16 + lid.y;
    const uint col = tgid.x * 16 + lid.x;
    if (row < p.rows && col < p.cols) {
        const float decay = fma(-s.rate, s.decay, 1.0f);
        const float step_scale = -s.rate * s.scale;
        const ulong idx = mat_base + ulong(row) * p.cols + col;
        const float val = fma(step_scale, float(tile[lid.x][lid.y]), decay * master[idx]);
        master[idx] = val;
        weights[idx] = half(val);
    }
}

// MeqMuon column RMS on wide Polar output X (coalesced across columns).
kernel void meq_col_rms(
    device const half* x [[buffer(0)]],
    device float* col_rms [[buffer(1)]],
    constant Shape& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint col = tgid.x * 256 + tid;
    if (col >= p.cols) return;
    const uint batch = tgid.y;
    const ulong mat_base = ulong(batch) * ulong(p.rows) * ulong(p.cols);
    float acc = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        const float v = float(x[mat_base + ulong(r) * p.cols + col]);
        acc = fma(v, v, acc);
    }
    col_rms[ulong(batch) * p.cols + col] = sqrt(acc / float(p.rows));
}

// Bank-conflict-free 16x17 tiled transpose + equilibrated weight update when
// rows > cols. Wide coordinates are (wide_row = col, wide_col = row).
kernel void muon_vs_upd_tall(
    device const half* direction [[buffer(0)]],
    device const float* row_inv [[buffer(1)]],
    device const float* col_inv [[buffer(2)]],
    device const uint* axis_flags [[buffer(3)]],
    device float* master [[buffer(4)]],
    device half* weights [[buffer(5)]],
    constant Shape& p [[buffer(6)]],
    constant Step& s [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    threadgroup half tile[16][17];
    const uint batch = tgid.z;
    const ulong mat_base = ulong(batch) * ulong(p.rows) * ulong(p.cols);
    const uint dir_row = tgid.x * 16 + lid.y;
    const uint dir_col = tgid.y * 16 + lid.x;
    tile[lid.y][lid.x] =
        (dir_row < p.cols && dir_col < p.rows)
            ? direction[mat_base + ulong(dir_row) * p.rows + dir_col]
            : half(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tgid.y * 16 + lid.y;
    const uint col = tgid.x * 16 + lid.x;
    if (row < p.rows && col < p.cols) {
        const float inv = (axis_flags[batch] != 0u)
            ? row_inv[ulong(batch) * p.cols + col]
            : col_inv[ulong(batch) * p.rows + row];
        const float decay = fma(-s.rate, s.decay, 1.0f);
        const float step_scale = -s.rate * s.scale;
        const ulong idx = mat_base + ulong(row) * p.cols + col;
        const float val = fma(step_scale, float(tile[lid.x][lid.y]) * inv, decay * master[idx]);
        master[idx] = val;
        weights[idx] = half(val);
    }
}

// MeqMuon two-sided normalization for non-hidden 2D matrices stored in
// [rows, cols] ([WIDTH, VOCAB] for readout): column RMS first, then row RMS.
kernel void meq_aux_col_rms(
    device const float* gradient [[buffer(0)]],
    device float* momentum [[buffer(1)]],
    device float* col_inv [[buffer(2)]],
    constant Shape& p [[buffer(3)]],
    constant Step& s [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint col = tgid * 256 + tid;
    if (col >= p.cols) return;
    const float beta = s.momentum;
    float acc = 0.0f;
    for (uint r = 0; r < p.rows; ++r) {
        const ulong idx = ulong(r) * p.cols + col;
        const float b = fma(beta, momentum[idx], gradient[idx]);
        momentum[idx] = b;
        acc = fma(b, b, acc);
    }
    const float rms = sqrt(acc / float(p.rows));
    col_inv[col] = (rms > 1.0e-7f) ? (1.0f / rms) : 0.0f;
}
