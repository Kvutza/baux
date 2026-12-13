//! Pure `#![no_std]` hardware schedule space and analytical roofline prior
//! ranker for ANY `baux::ir::KernelSpec` (driven by BAUX `ContextTuner`).
//!
//! Maps a compact 16D `[0, 1]^16` vector onto legal hardware `TileSchedule`
//! configurations covering Apple Metal 4 (`matmul2d` + `simdgroup` +
//! `Line<T,W>`) and NVIDIA CUDA (`mma.sync` / CUDA Tile IR), with analytical
//! warm-start ranking via `baux_semantics::autotune::roofline`.

mod decode;
mod prior;
mod work;

pub use decode::{ACTION_DIM, ctx_decode, decode_ctx, decode_sched, decode_schedule, encode_ctx};
pub use prior::{legal_sched, op_family, roofline_priors, schedule_tag, tile_target};
pub use work::workload;

#[cfg(test)]
mod tests {
    use super::super::ops;
    use super::super::uop::TileSchedule;
    use super::*;
    use baux_semantics::autotune::HardwareProfile;

    #[test]
    fn test_encode() {
        let env = [("batch", 64), ("m", 512), ("n", 512), ("k", 512)];
        let gemm = ops::bgemm_bf16(
            false,
            false,
            false,
            TileSchedule::metal4_tops(64, 128, 8, false),
        );
        let mut sched = TileSchedule::metal4_tops(64, 128, 8, false);
        sched.bk = 32;
        sched.swizzle_log = 2;
        let action = encode_ctx(&gemm, sched, HardwareProfile::Metal4, &env).unwrap();
        let decoded = decode_ctx(&gemm, &action, HardwareProfile::Metal4, &env);
        assert_eq!(schedule_tag(decoded), schedule_tag(sched));
        assert_eq!((decoded.bm, decoded.bn, decoded.bk), (64, 128, 32));
    }

    #[test]
    fn mosaic_decode() {
        let env = [("batch", 1), ("m", 2048), ("n", 2048), ("k", 2048)];
        let gemm = ops::bgemm_bf16(false, true, false, TileSchedule::default());
        let bw = HardwareProfile::CudaSm100a;
        let hi = decode_ctx(&gemm, &[1.0; ACTION_DIM], bw, &env);
        assert_eq!((hi.bm, hi.bn, hi.bk, hi.collective), (256, 256, 128, 2));
        assert!(hi.dynamic_grid && hi.sched_barrier && hi.minor_m);
        assert!(hi.epi_m > 0 && hi.bm.is_multiple_of(hi.epi_m));
        assert!(hi.epi_n > 0 && hi.bn.is_multiple_of(hi.epi_n));
        // 256x256x128x4 stages overflows 227 KB SRAM -> caught in microseconds!
        assert!(legal_sched(&gemm, hi, bw).is_err());

        for hw in [HardwareProfile::Metal4, HardwareProfile::CudaSm100a] {
            let priors = roofline_priors(&gemm, &env, hw, hw.caps());
            assert!(!priors.is_empty());
            for p in &priors {
                assert_eq!(p.len(), ACTION_DIM);
                let sc = decode_ctx(&gemm, p, hw, &env);
                assert!(legal_sched(&gemm, sc, hw).is_ok());
            }
        }

        // Metal 4 attention autotuning is now active (no longer hardcoded off).
        let attn = ops::flash_attn(true, TileSchedule::default());
        let a_env = [
            ("heads", 4),
            ("seq_q", 4096),
            ("seq_kv", 4096),
            ("head_dim", 64),
        ];
        let m4_ok = decode_ctx(&attn, &[0.5; ACTION_DIM], HardwareProfile::Metal4, &a_env);
        assert!(m4_ok.use_tensorops);
        assert_eq!((m4_ok.bm, m4_ok.bn), (32, 32));
        assert!(legal_sched(&attn, m4_ok, HardwareProfile::Metal4).is_ok());
    }
}
