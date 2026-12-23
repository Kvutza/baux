//! Pure `#![no_std]` hardware schedule space and analytical roofline prior
//! ranker for ANY `baux::ir::KernelSpec` (driven by BAUX `ContextTuner`).
//!
//! Maps a compact 16D `[0, 1]^16` vector onto legal hardware `TileSchedule`
//! configurations covering Apple Metal 4 (`matmul2d` + `simdgroup` +
//! `Line<T,W>`) and NVIDIA CUDA (`mma.sync` / CUDA Tile IR), with analytical
//! warm-start ranking via `semantics::autotune::roofline`.

mod csp;
mod decode;
mod embed;
mod prior;
mod work;

pub use csp::csp_schedules;
pub use decode::{
    ACTION_DIM, ctx_decode, decode_ctx, decode_sched, decode_schedule, encode_ctx, encode_sched,
};
pub use embed::{embed_sched, model_sched};
pub use prior::{legal_sched, op_family, roofline_priors, schedule_tag, tile_target};
pub use work::workload;

#[cfg(test)]
mod tests {
    use super::super::ops;
    use super::super::uop::TileSchedule;
    use super::*;
    use semantics::autotune::HardwareProfile;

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

    #[test]
    fn test_cspspace() {
        use super::super::uop::PrecisionContract;
        let env = [("batch", 4), ("m", 512), ("n", 512), ("k", 512)];
        let gemm = ops::bgemm_bf16(
            false,
            false,
            false,
            TileSchedule::metal4_tops(64, 128, 8, false),
        );
        for hw in [HardwareProfile::Metal4, HardwareProfile::CudaSm100a] {
            let space = csp_schedules(&gemm, &env, hw, PrecisionContract::EXACT);
            assert!(space.len() >= 32, "hw={hw:?} space={}", space.len());
            for &sc in &space {
                assert!(legal_sched(&gemm, sc, hw).is_ok());
                let u = encode_sched(&gemm, sc, hw, &env, PrecisionContract::EXACT)
                    .expect("every CSP schedule must round-trip encode_sched");
                let dec = ctx_decode(&gemm, &u, hw, &env, PrecisionContract::EXACT);
                assert_eq!(schedule_tag(dec), schedule_tag(sc));
                let pred = model_sched(&gemm, sc, &env, hw, hw.caps());
                assert!(pred.is_some_and(|ns| ns > 0.0));
            }
        }
        let topk = ops::knn_dist();
        let tk_env = [("rows", 64), ("cols", 1024), ("k", 8)];
        let tk_space = csp_schedules(
            &topk,
            &tk_env,
            HardwareProfile::Metal4,
            PrecisionContract::EXACT,
        );
        assert_eq!(tk_space.len(), 4);
        let map = ops::axpby();
        let mp_space = csp_schedules(
            &map,
            &[("rows", 64), ("cols", 256)],
            HardwareProfile::Metal4,
            PrecisionContract::EXACT,
        );
        assert_eq!(mp_space.len(), 12);
    }

    #[test]
    fn test_embed() {
        use super::super::uop::PrecisionContract;
        use alloc::collections::BTreeSet;
        let env = [("batch", 1), ("m", 1024), ("n", 1024), ("k", 1024)];
        let gemm = ops::bgemm_bf16(
            false,
            true,
            false,
            TileSchedule::metal4_tops(64, 64, 8, false),
        );
        for hw in [HardwareProfile::Metal4, HardwareProfile::CudaSm100a] {
            let space = csp_schedules(&gemm, &env, hw, PrecisionContract::EXACT);
            let dim = embed_sched(&gemm, space[0], hw, PrecisionContract::EXACT).len();
            assert!(dim < ACTION_DIM, "active dim {dim} must prune dead axes");
            let mut uniq = BTreeSet::new();
            for &sc in &space {
                let phi = embed_sched(&gemm, sc, hw, PrecisionContract::EXACT);
                assert_eq!(phi.len(), dim);
                assert!(phi.iter().all(|&x| (0.0..=1.0).contains(&x)));
                let bits: Vec<u64> = phi.iter().map(|x| x.to_bits()).collect();
                assert!(
                    uniq.insert(bits),
                    "duplicate embedding for {}",
                    schedule_tag(sc)
                );
            }
        }
        let attn = ops::flash_attn(true, TileSchedule::default());
        let a_env = [
            ("heads", 4),
            ("seq_q", 1024),
            ("seq_kv", 1024),
            ("head_dim", 64),
        ];
        let a_space = csp_schedules(
            &attn,
            &a_env,
            HardwareProfile::Metal4,
            PrecisionContract::EXACT,
        );
        assert!(a_space.len() >= 6, "flash space={}", a_space.len());
        let a_dim = embed_sched(
            &attn,
            a_space[0],
            HardwareProfile::Metal4,
            PrecisionContract::EXACT,
        )
        .len();
        let mut a_uniq = BTreeSet::new();
        for &sc in &a_space {
            assert!(legal_sched(&attn, sc, HardwareProfile::Metal4).is_ok());
            let u = encode_sched(
                &attn,
                sc,
                HardwareProfile::Metal4,
                &a_env,
                PrecisionContract::EXACT,
            )
            .expect("every FlashAttn CSP schedule must round-trip encode_sched");
            let dec = ctx_decode(
                &attn,
                &u,
                HardwareProfile::Metal4,
                &a_env,
                PrecisionContract::EXACT,
            );
            assert_eq!(schedule_tag(dec), schedule_tag(sc));
            let phi = embed_sched(&attn, sc, HardwareProfile::Metal4, PrecisionContract::EXACT);
            assert_eq!(phi.len(), a_dim);
            let bits: Vec<u64> = phi.iter().map(|x| x.to_bits()).collect();
            assert!(
                a_uniq.insert(bits),
                "duplicate flash embedding for {}",
                schedule_tag(sc)
            );
        }
    }
}
