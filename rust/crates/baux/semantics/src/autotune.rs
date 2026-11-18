//! Contextual schedule spaces and dependent ATF Chain-of-Trees decoders
//! (`#![no_std]`, Aeneas-extractable).
//!
//! Grounds `(N, D)` scaling dispatch across CPU, Metal 4, and CUDA in:
//! - Contextual Bayesian optimization (Krause & Ong, NeurIPS 2011)
//! - Interdependent Chain-of-Trees spaces (Rasch et al., ACM TACO 2021; CC
//!   2025)
//! - Analytical roofline, occupancy, and wave-quantization modeling
//! - Guarded monotone commit (`BauxResearch.Optimization.EnnCommit`)

#[path = "autotune/roofline.rs"]
pub mod roofline;
pub use roofline::{
    LaunchShape, OpDtype, OpWorkload, model_ns, occ_blocks, rank_launches, roofline_eff,
    roofline_ns, wave_count, wave_factor,
};
#[path = "autotune/implpool.rs"]
pub mod implpool;
pub use implpool::{ImplEntry, ImplPool};

/// Hardware execution target profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HardwareProfile {
    CpuNeon,
    CpuAvx512,
    Metal4,
    CudaSm80,
    CudaSm90a,
    CudaSm100a,
}

/// Static memory-hierarchy, compute-unit, and throughput limits for one device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardwareCaps {
    pub compute_units: u32,
    pub l1_bytes: u32,
    pub l2_bytes: u32,
    pub smem_bytes: u32,
    pub regs_per_cu: u32,
    pub max_tg_per_cu: u32,
    pub warp_size: u32,
    pub max_threads: u32,
    pub bw_gbs: u32,
    pub peak_gflops: u32,
    pub tf32_gflops: u32,
}

impl HardwareCaps {
    /// Device-queried Apple M4-family (G16) Metal 4 hardware capabilities
    /// (FP32-accumulated TensorOps ceiling `~360 GFLOPS/core`).
    pub const fn apple_gpu(cores: u32, bw_gbs: u32, smem_bytes: u32) -> Self {
        let cu = if cores == 0 { 10 } else { cores };
        let f16 = cu.saturating_mul(360);
        Self {
            compute_units: cu,
            l1_bytes: 32_768,
            l2_bytes: 16_777_216,
            smem_bytes,
            regs_per_cu: 53_248,
            max_tg_per_cu: 8,
            warp_size: 32,
            max_threads: 1024,
            bw_gbs,
            peak_gflops: f16,
            tf32_gflops: f16,
        }
    }

    /// Device-queried NVIDIA CUDA hardware capabilities.
    pub const fn cuda_device(
        sms: u32,
        smem_bytes: u32,
        regs_per_sm: u32,
        bw_gbs: u32,
        peak_gflops: u32,
        tf32_gflops: u32,
    ) -> Self {
        Self {
            compute_units: sms,
            l1_bytes: smem_bytes,
            l2_bytes: 52_428_800,
            smem_bytes,
            regs_per_cu: regs_per_sm,
            max_tg_per_cu: 32,
            warp_size: 32,
            max_threads: 1024,
            bw_gbs,
            peak_gflops,
            tf32_gflops,
        }
    }
}

impl HardwareProfile {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::CpuNeon => "cpu-neon",
            Self::CpuAvx512 => "cpu-avx512",
            Self::Metal4 => "metal4",
            Self::CudaSm80 => "cuda-sm80",
            Self::CudaSm90a => "cuda-sm90a",
            Self::CudaSm100a => "cuda-sm100a",
        }
    }

    pub const fn caps(self) -> HardwareCaps {
        match self {
            Self::CpuNeon => HardwareCaps {
                compute_units: 10,
                l1_bytes: 131_072,
                l2_bytes: 16_777_216,
                smem_bytes: 65_536,
                regs_per_cu: 1024,
                max_tg_per_cu: 4,
                warp_size: 4,
                max_threads: 16,
                bw_gbs: 120,
                peak_gflops: 3_000,
                tf32_gflops: 1_500,
            },
            Self::CpuAvx512 => HardwareCaps {
                compute_units: 16,
                l1_bytes: 49_152,
                l2_bytes: 2_097_152,
                smem_bytes: 49_152,
                regs_per_cu: 2048,
                max_tg_per_cu: 4,
                warp_size: 16,
                max_threads: 64,
                bw_gbs: 200,
                peak_gflops: 10_000,
                tf32_gflops: 5_000,
            },
            Self::Metal4 => HardwareCaps::apple_gpu(10, 120, 32_768),
            Self::CudaSm80 => HardwareCaps {
                compute_units: 108,
                l1_bytes: 196_608,
                l2_bytes: 41_943_040,
                smem_bytes: 163_840,
                regs_per_cu: 65_536,
                max_tg_per_cu: 32,
                warp_size: 32,
                max_threads: 1024,
                bw_gbs: 2039,
                peak_gflops: 312_000,
                tf32_gflops: 156_000,
            },
            Self::CudaSm90a => HardwareCaps {
                compute_units: 132,
                l1_bytes: 262_144,
                l2_bytes: 52_428_800,
                smem_bytes: 232_448,
                regs_per_cu: 65_536,
                max_tg_per_cu: 32,
                warp_size: 32,
                max_threads: 1024,
                bw_gbs: 4800,
                peak_gflops: 989_000,
                tf32_gflops: 495_000,
            },
            Self::CudaSm100a => HardwareCaps {
                compute_units: 148,
                l1_bytes: 262_144,
                l2_bytes: 132_120_576,
                smem_bytes: 232_448,
                regs_per_cu: 65_536,
                max_tg_per_cu: 32,
                warp_size: 32,
                max_threads: 1024,
                bw_gbs: 8000,
                peak_gflops: 2_250_000,
                tf32_gflops: 1_125_000,
            },
        }
    }

    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::CpuNeon | Self::CpuAvx512)
    }

    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::CudaSm80 | Self::CudaSm90a | Self::CudaSm100a)
    }
}

/// Seven parametric operator and data-structure families covering the repo.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpFamily {
    Neighbor,
    Gemm,
    Readout,
    Attention,
    Update,
    Elementwise,
    Scan,
}

impl OpFamily {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Neighbor => "neighbor",
            Self::Gemm => "gemm",
            Self::Readout => "readout",
            Self::Attention => "attention",
            Self::Update => "update",
            Self::Elementwise => "elementwise",
            Self::Scan => "scan",
        }
    }
}

/// Live `(N, D, batch, k)` scaling context passed to Contextual ENN.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ShapeContext {
    pub n: u64,
    pub d: u64,
    pub batch: u64,
    pub k: u64,
}

/// Floor base-2 logarithm (`0` for `0`), matching `Nat.log2`.
#[inline(always)]
pub const fn log_bucket(v: u64) -> u8 {
    if v == 0 {
        0
    } else {
        (63 - v.leading_zeros()) as u8
    }
}

impl ShapeContext {
    pub const fn new(n: u64, d: u64, batch: u64, k: u64) -> Self {
        Self { n, d, batch, k }
    }

    pub const fn bucket_key(self) -> [u8; 4] {
        [
            log_bucket(self.n),
            log_bucket(self.d),
            log_bucket(self.batch),
            log_bucket(self.k),
        ]
    }

    /// Normalized `[0, 1]^6` context vector combining `(N, D, batch, k)` and
    /// hardware bandwidth / fast-memory caps for Contextual ENN generalization.
    pub fn context_vec(self, hw: HardwareProfile) -> [f64; 6] {
        let caps = hw.caps();
        [
            clamp_unit(f64::from(log_bucket(self.n)) / 32.0),
            clamp_unit(f64::from(log_bucket(self.d)) / 20.0),
            clamp_unit(f64::from(log_bucket(self.batch)) / 20.0),
            clamp_unit(f64::from(log_bucket(self.k)) / 16.0),
            clamp_unit(f64::from(log_bucket(u64::from(caps.bw_gbs))) / 14.0),
            clamp_unit(f64::from(log_bucket(u64::from(caps.smem_bytes))) / 20.0),
        ]
    }
}

/// Clamp any scalar (including `NaN`) into `[0.0, 1.0]`.
#[inline(always)]
pub fn clamp_unit(u: f64) -> f64 {
    if !u.is_finite() || u <= 0.0 {
        0.0
    } else if u >= 1.0 {
        1.0
    } else {
        u
    }
}

/// Select an index in `0..len` from a `[0, 1]` coordinate.
#[inline(always)]
pub fn pick_index(u: f64, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let idx = (clamp_unit(u) * (len as f64)) as usize;
    if idx >= len { len - 1 } else { idx }
}

/// Map `u` in `[0, 1]` into an inclusive integer interval `[lo, hi]`.
#[inline(always)]
pub fn pick_range(u: f64, lo: u32, hi: u32) -> u32 {
    if hi <= lo {
        return lo;
    }
    let span = (hi - lo) as u64 + 1;
    let off = (clamp_unit(u) * (span as f64)) as u64;
    let clamped = if off >= span { span - 1 } else { off };
    lo + clamped as u32
}

/// Ceiling division (`(n + tile - 1) / tile`) without overflow on `u32`.
#[inline(always)]
pub const fn tile_grid(n: u32, tile: u32) -> u32 {
    if tile == 0 || n == 0 {
        0
    } else {
        n.div_ceil(tile)
    }
}

/// Dependent ATF tile schedule for dense GEMM / TensorOp kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GemmTile {
    pub bm: u32,
    pub bn: u32,
    pub bk: u32,
    pub stages: u32,
    pub warps: u32,
    pub swizzle: u32,
}

/// Shared-memory / L1 footprint of one double/multi-buffered GEMM tile.
#[inline(always)]
pub const fn gemm_smem(tile: GemmTile, elem_bytes: u32) -> u64 {
    let ab = (tile.bm as u64) * (tile.bk as u64) + (tile.bk as u64) * (tile.bn as u64);
    ab * (tile.stages as u64) * (elem_bytes as u64)
}

/// Static soundness check matching `BauxResearch.Semantics.Autotune`.
pub const fn gemm_valid(tile: GemmTile, hw: HardwareProfile, elem_bytes: u32) -> bool {
    let caps = hw.caps();
    tile.bm > 0
        && tile.bn > 0
        && tile.bk > 0
        && tile.stages >= 1
        && tile.warps >= 1
        && tile.bm.is_multiple_of(16)
        && tile.bn.is_multiple_of(8)
        && tile.bk.is_multiple_of(16)
        && tile.warps * caps.warp_size <= caps.max_threads
        && gemm_smem(tile, elem_bytes) <= caps.smem_bytes as u64
}

/// Constructively legal ATF Chain-of-Trees decoder for [`GemmTile`].
pub fn decode_gemm(u: [f64; 5], hw: HardwareProfile, elem_bytes: u32) -> GemmTile {
    let caps = hw.caps();
    let eb = elem_bytes.max(1) as u64;
    let cap = caps.smem_bytes as u64;
    const BMS: [u32; 4] = [16, 32, 64, 128];
    const BNS: [u32; 5] = [8, 16, 32, 64, 128];
    const BKS: [u32; 3] = [16, 32, 64];
    const WARPS: [u32; 4] = [1, 2, 4, 8];

    let bm_lim = BMS
        .iter()
        .filter(|&&m| ((m as u64) * 16 + 16 * 8) * eb <= cap)
        .count()
        .max(1);
    let bm = BMS[pick_index(u[0], bm_lim)];

    let bn_lim = BNS
        .iter()
        .filter(|&&n| ((bm as u64) * 16 + 16 * (n as u64)) * eb <= cap)
        .count()
        .max(1);
    let bn = BNS[pick_index(u[1], bn_lim)];

    let bk_lim = BKS
        .iter()
        .filter(|&&k| ((bm as u64) * (k as u64) + (k as u64) * (bn as u64)) * eb <= cap)
        .count()
        .max(1);
    let bk = BKS[pick_index(u[2], bk_lim)];

    let stage_bytes = ((bm as u64) * (bk as u64) + (bk as u64) * (bn as u64)) * eb;
    let max_stages = ((cap / stage_bytes.max(1)) as u32).clamp(1, 4);
    let stages = pick_range(u[3], 1, max_stages);

    let max_warps = (caps.max_threads / caps.warp_size.max(1)).max(1);
    let warp_lim = WARPS.iter().filter(|&&w| w <= max_warps).count().max(1);
    let warps = WARPS[pick_index(u[4], warp_lim)];
    let swizzle = if bk >= 32 { 8 } else { 0 };

    GemmTile {
        bm,
        bn,
        bk,
        stages,
        warps,
        swizzle,
    }
}

/// Execution strategy for Family 1 (Neighbor Index & KNN across
/// CPU/Metal/CUDA).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NeighborRoute {
    CpuSingle,
    CpuMulti,
    MetalSplit,
    MetalFused,
    MetalTree,
    MetalTiled,
    MetalSimd,
    MetalGram,
    CudaKnn,
}

impl NeighborRoute {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::CpuSingle => "cpu-1t",
            Self::CpuMulti => "cpu-mt",
            Self::MetalSplit => "metal-split",
            Self::MetalFused => "metal-fused",
            Self::MetalTree => "metal-tree",
            Self::MetalTiled => "metal-tiled",
            Self::MetalSimd => "metal-simd",
            Self::MetalGram => "metal-gram",
            Self::CudaKnn => "cuda-knn",
        }
    }
}

/// Dependent schedule for Family 1 (KNN routing + tiled CPU + BPANN
/// thresholds).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NeighborSpec {
    pub route: NeighborRoute,
    pub batch_tile: u32,
    pub chunk_rows: u32,
    pub index_max: u32,
    pub exhaustive_cap: u32,
    pub skip_cap: u32,
    pub soft_rows: u32,
    pub hard_rows: u32,
}

/// Constructively legal decoder for [`NeighborSpec`] at `(ctx, hw)`.
pub fn decode_neighbor(u: [f64; 7], ctx: ShapeContext, hw: HardwareProfile) -> NeighborSpec {
    const CPU_ROUTES: [NeighborRoute; 2] = [NeighborRoute::CpuSingle, NeighborRoute::CpuMulti];
    const METAL_ROUTES: [NeighborRoute; 8] = [
        NeighborRoute::CpuSingle,
        NeighborRoute::CpuMulti,
        NeighborRoute::MetalSplit,
        NeighborRoute::MetalFused,
        NeighborRoute::MetalTree,
        NeighborRoute::MetalTiled,
        NeighborRoute::MetalSimd,
        NeighborRoute::MetalGram,
    ];
    const CUDA_ROUTES: [NeighborRoute; 3] = [
        NeighborRoute::CpuSingle,
        NeighborRoute::CpuMulti,
        NeighborRoute::CudaKnn,
    ];
    const TILES: [u32; 5] = [16, 32, 64, 128, 256];
    const CHUNKS: [u32; 4] = [256, 512, 1024, 2048];

    let route = match hw {
        HardwareProfile::Metal4 => METAL_ROUTES[pick_index(u[0], METAL_ROUTES.len())],
        p if p.is_cuda() => CUDA_ROUTES[pick_index(u[0], CUDA_ROUTES.len())],
        _ => CPU_ROUTES[pick_index(u[0], CPU_ROUTES.len())],
    };
    let max_tile = (ctx.batch.max(16) as u32).min(256);
    let tile_lim = TILES.iter().filter(|&&t| t <= max_tile).count().max(1);
    let batch_tile = TILES[pick_index(u[1], tile_lim)];
    let chunk_rows = CHUNKS[pick_index(u[2], CHUNKS.len())];
    let index_max = pick_range(u[3], 3, 64);
    let n_hi = (ctx.n.clamp(512, 500_000)) as u32;
    let exhaustive_cap = pick_range(u[4], 256, n_hi.min(32_768).max(256));
    let skip_cap = pick_range(u[5], exhaustive_cap, n_hi.max(exhaustive_cap));
    let soft_rows = pick_range(u[6], 64, 2048);
    let hard_rows = soft_rows.saturating_mul(4);

    NeighborSpec {
        route,
        batch_tile,
        chunk_rows,
        index_max,
        exhaustive_cap,
        skip_cap,
        soft_rows,
        hard_rows,
    }
}

/// Static legality predicate for [`NeighborSpec`].
pub const fn neighbor_valid(spec: NeighborSpec) -> bool {
    spec.batch_tile > 0
        && spec.chunk_rows > 0
        && spec.index_max >= 3
        && spec.exhaustive_cap > 0
        && spec.exhaustive_cap <= spec.skip_cap
        && spec.soft_rows > 0
        && spec.soft_rows <= spec.hard_rows
}

/// Dependent schedule for Family 3 (Flash-Readout / Softmax / Cross-Entropy).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReadoutSpec {
    pub micro_batch: u32,
    pub tile_m: u32,
    pub tile_n: u32,
    pub unroll: u32,
}

/// Constructively legal decoder for [`ReadoutSpec`] bounded by `ctx.n` and
/// SRAM.
pub fn decode_readout(u: [f64; 4], ctx: ShapeContext, hw: HardwareProfile) -> ReadoutSpec {
    const MBS: [u32; 5] = [128, 256, 512, 1024, 2048];
    const TMS: [u32; 3] = [16, 32, 64];
    const TNS: [u32; 4] = [32, 64, 128, 256];
    const UNROLLS: [u32; 3] = [1, 2, 4];

    let max_mb = (ctx.n.max(128) as u32).min(2048);
    let mb_lim = MBS.iter().filter(|&&m| m <= max_mb).count().max(1);
    let micro_batch = MBS[pick_index(u[0], mb_lim)];
    let tile_m = TMS[pick_index(u[1], TMS.len())];
    let smem = hw.caps().smem_bytes;
    let tn_lim = TNS
        .iter()
        .filter(|&&tn| tile_m * tn * 2 <= smem)
        .count()
        .max(1);
    let tile_n = TNS[pick_index(u[2], tn_lim)];
    let unroll = UNROLLS[pick_index(u[3], UNROLLS.len())];

    ReadoutSpec {
        micro_batch,
        tile_m,
        tile_n,
        unroll,
    }
}

/// Dependent schedule for Family 5 (Muon / Adam / Newton-Schulz Update).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UpdateSpec {
    pub vec_width: u32,
    pub chunk_mb: u32,
    pub batch_cap: u32,
}

/// Constructively legal decoder for [`UpdateSpec`].
pub fn decode_update(u: [f64; 3]) -> UpdateSpec {
    const VECS: [u32; 3] = [1, 2, 4];
    const CHUNKS: [u32; 4] = [4, 8, 16, 32];
    const BATCHES: [u32; 4] = [4, 8, 16, 32];
    UpdateSpec {
        vec_width: VECS[pick_index(u[0], VECS.len())],
        chunk_mb: CHUNKS[pick_index(u[1], CHUNKS.len())],
        batch_cap: BATCHES[pick_index(u[2], BATCHES.len())],
    }
}

/// Tail-aware latency objective (`p50 + tail_weight * max(p99 - p50, 0)`).
#[inline(always)]
pub fn latency_score(p50_ns: f64, p99_ns: f64, tail_weight: f64) -> f64 {
    let w = if tail_weight.is_finite() && tail_weight > 0.0 {
        tail_weight
    } else {
        0.0
    };
    let tail = (p99_ns - p50_ns).max(0.0);
    p50_ns + w * tail
}

/// Guarded monotone commit matching `BauxResearch.Optimization.EnnCommit`.
///
/// Accepts `cand_score` strictly below `base_score - margin` under non-negative
/// `margin`, ensuring accepted promotions never regress measured latency.
#[inline(always)]
pub fn commit_accept(base_score: f64, cand_score: f64, margin: f64) -> bool {
    margin.is_finite()
        && margin >= 0.0
        && base_score.is_finite()
        && cand_score.is_finite()
        && (base_score - cand_score) > margin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoders_legal() {
        let profiles = [
            HardwareProfile::CpuNeon,
            HardwareProfile::CpuAvx512,
            HardwareProfile::Metal4,
            HardwareProfile::CudaSm80,
            HardwareProfile::CudaSm90a,
            HardwareProfile::CudaSm100a,
        ];
        let ctxs = [
            ShapeContext::new(256, 8, 16, 16),
            ShapeContext::new(4096, 512, 64, 16),
            ShapeContext::new(262_144, 1024, 128, 32),
        ];
        let grid = [0.0, 0.25, 0.5, 0.75, 1.0, -0.5, 1.5, f64::NAN];
        for hw in profiles {
            for &a in &grid {
                for &b in &grid {
                    let g = decode_gemm([a, b, a, b, a], hw, 2);
                    assert!(gemm_valid(g, hw, 2), "invalid gemm {g:?} on {hw:?}");
                    assert!(tile_grid(4096, g.bm) * g.bm >= 4096);
                }
            }
            for ctx in ctxs {
                let cv = ctx.context_vec(hw);
                assert!(cv.iter().all(|&x| (0.0..=1.0).contains(&x)));
                for &a in &grid {
                    let ns = decode_neighbor([a, a, a, a, a, a, a], ctx, hw);
                    assert!(neighbor_valid(ns));
                    let ro = decode_readout([a, a, a, a], ctx, hw);
                    assert!(
                        ro.micro_batch > 0 && ro.tile_m * ro.tile_n * 2 <= hw.caps().smem_bytes
                    );
                }
            }
        }
        assert!(commit_accept(100.0, 90.0, 5.0));
        assert!(!commit_accept(100.0, 95.0, 5.0));
        assert!(!commit_accept(100.0, 90.0, -1.0));
        assert!(log_bucket(256) <= log_bucket(4096));
    }
}
