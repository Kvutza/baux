//! Hardware GEMM tile-schedule selection and low-precision eligibility rules.

use ::uop::uop::{DType, TileSchedule};

/// Returns `Some(dt)` when a `(m, n, k)` GEMM qualifies for low-precision
/// (`F16`/`Bf16`) Tensor-Core / `matmul2d` execution with `F32` accumulation.
pub fn low_gemm(gemm_dt: Option<DType>, m: u32, n: u32, k: u32, alpha: f32) -> Option<DType> {
    let dt = gemm_dt?;
    let vol = u64::from(m) * u64::from(n) * u64::from(k);
    let large = m >= 32 && n >= 32 && k >= 32 && vol >= 32 * 32 * 64;
    let aligned_thin = m >= 16
        && n >= 16
        && k >= 16
        && m.is_multiple_of(16)
        && n.is_multiple_of(16)
        && k.is_multiple_of(16)
        && vol >= 16 * 64 * 64;
    let big_thin = m >= 16 && n >= 16 && k >= 16 && vol >= 4_000_000;
    if matches!(dt, DType::F16 | DType::Bf16) && alpha == 1.0 && (large || aligned_thin || big_thin)
    {
        Some(dt)
    } else {
        None
    }
}

fn dim_tile(v: u32) -> u32 {
    if v <= 16 {
        16
    } else if v <= 32 {
        32
    } else {
        64
    }
}

fn k_tile(k: u32) -> u32 {
    if k >= 256 { 64 } else { 32 }
}

fn adapt_tops(
    sched: TileSchedule,
    m: u32,
    n: u32,
    k: u32,
    trans_a: bool,
    trans_b: bool,
) -> TileSchedule {
    // Measured at production shapes (`test_gemmsweep`, bit-identical outputs):
    // dynamic-K (bk=0) beats bk=32 at both 512^3 and routed 288x512 tiles;
    // 64x128/sg8 wins at m>=512, 32x64/sg4 wins at routed m<512 shapes.
    // `tn` (trans_a only) keeps bk=32: unmeasured, preserve prior behavior.
    let (bm, bn, sg, swz, minor, bk) = if sched.hint == ::uop::uop::OpHint::Symmetric {
        (64, 64, 8, 2, false, 0)
    } else if m >= 512 && n >= 128 {
        let bk = if trans_a && !trans_b { 32 } else { 0 };
        if n >= m {
            (64, 128, 8, 2, n > m, bk)
        } else {
            (128, 64, 8, 2, false, bk)
        }
    } else if m >= 128 && n >= 128 {
        (
            32,
            64,
            4,
            2,
            false,
            if trans_a && !trans_b { 32 } else { 0 },
        )
    } else if m >= 64 && n >= 64 {
        (
            64,
            64,
            if k >= 1024 { 8 } else { 4 },
            1,
            n > m,
            if trans_b { 0 } else { 32 },
        )
    } else {
        (32, 32, 4, 0, n > m, if trans_b { 0 } else { 32 })
    };
    TileSchedule {
        bm,
        bn,
        bk,
        sg,
        threads: sg * 32,
        swizzle_log: swz,
        minor_m: minor,
        ..sched
    }
}

pub(super) fn adapt_gemm(
    sched: TileSchedule,
    batch: u32,
    m: u32,
    n: u32,
    k: u32,
    trans_a: bool,
    trans_b: bool,
) -> TileSchedule {
    if sched.use_tensorops {
        return adapt_tops(sched, m, n, k, trans_a, trans_b);
    }
    let b64 = u64::from(batch.max(1));
    let ctas_64 = b64
        .saturating_mul(u64::from(m.div_ceil(64)))
        .saturating_mul(u64::from(n.div_ceil(128)));
    let ctas_128 = b64
        .saturating_mul(u64::from(m.div_ceil(128)))
        .saturating_mul(u64::from(n.div_ceil(128)));
    let (bm, bn, bk, swz, lat) = if m <= 32 || n <= 32 {
        (dim_tile(m), dim_tile(n), dim_tile(k), 0, 2)
    } else if m <= 64 && n <= 64 {
        (64, 64, k_tile(k), 0, 2)
    } else if ctas_64 < 132 {
        (64, 64, k_tile(k), 1, 2)
    } else if m < 128 || n < 128 || ctas_128 < 256 || k < 64 {
        (
            64,
            if n < 128 { 64 } else { sched.bn.clamp(64, 128) },
            k_tile(k),
            sched.swizzle_log.min(1),
            2,
        )
    } else {
        (
            sched.bm.max(64),
            sched.bn.max(64),
            sched.bk.max(32),
            sched.swizzle_log,
            sched.load_latency,
        )
    };
    TileSchedule {
        bm: bm.min(sched.bm.max(64)),
        bn: bn.min(sched.bn.max(64)),
        bk: bk.min(sched.bk.max(64)),
        swizzle_log: swz,
        load_latency: lat,
        minor_m: n > m,
        ..sched
    }
}

pub fn f32_sched(sched: TileSchedule, m: u32, n: u32, k: u32) -> TileSchedule {
    if sched.use_tensorops {
        let bm = if m <= 16 {
            16
        } else if m <= 32 {
            32
        } else {
            sched.bm.min(64)
        };
        let bn = if n <= 16 {
            16
        } else if n <= 32 {
            32
        } else if n <= 64 || bm <= 16 {
            64
        } else {
            sched.bn.min(128)
        };
        let area = bm.saturating_mul(bn);
        let sg = if area <= 512 {
            2
        } else if area <= 2048 {
            4
        } else {
            8
        };
        return TileSchedule {
            bm,
            bn,
            bk: 0,
            sg,
            threads: sg * 32,
            swizzle_log: if bm <= 32 || bn <= 32 {
                0
            } else {
                sched.swizzle_log
            },
            ..sched
        };
    }
    let bm = if m <= 16 {
        16
    } else if m <= 32 {
        32
    } else {
        sched.bm.min(64)
    };
    let bn = if n <= 16 {
        16
    } else if n <= 32 {
        32
    } else if n <= 64 {
        64
    } else {
        sched.bn.min(128)
    };
    let bk = if k <= 16 {
        16
    } else if k <= 32 {
        32
    } else if bm <= 32 && bn <= 32 {
        64
    } else {
        sched.bk.min(32)
    };
    TileSchedule {
        bm,
        bn,
        bk,
        swizzle_log: if bm <= 32 || bn <= 32 {
            0
        } else {
            sched.swizzle_log
        },
        ..sched
    }
}
