//! Subsecond sequence modeling, generation, and pretraining execution on Apple
//! Silicon Metal.
//!
//! # Architecture & External Prior Art
//! This crate integrates several distinct model architectures and testbeds.
//! Note that the following core sequence-modeling and routing designs represent
//! external prior art:
//! - **Forward-Backward Transformer (FBT)**: Legacy two-pass bidirectional
//!   recurrence.
//! - **PISA**: Log-linear pyramid block-sparse attention (Bohao Tang, Zhen Qin,
//!   Yuqi Pan, Zheng Li, and Pengfei Liu, *"Block Sparse Attention with
//!   Log-Linear Complexity"*, arXiv:2609.31093, 2026).
//! - **mHC-4**: Manifold-constrained hyper-connections with doubly-stochastic
//!   Sinkhorn-Knopp residual transport (Xie et al., DeepSeek-AI, *"mHC:
//!   Manifold-Constrained Hyper-Connections"*, arXiv:2512.24880, 2025; Zhu et
//!   al., *"Hyper-Connections"*, ICLR 2025, arXiv:2409.19606).
//! - **H-Net**: Dynamic chunking for hierarchical multi-stage sequence modeling
//!   (Sukjun Hwang, Brandon Wang, and Albert Gu, *"Dynamic Chunking for
//!   End-to-End Hierarchical Sequence Modeling"*, arXiv:2507.07955, 2025).
//! - **DeepSeekMoE**: Shared and routed expert specialization with fine-grained
//!   isolation (Damai Dai et al., *"DeepSeekMoE: Towards Ultimate Expert
//!   Specialization in Mixture-of-Experts Language Models"*, ACL 2024,
//!   arXiv:2401.06066).

#[cfg(test)]
pub(crate) use baux::TRLengthConfig;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) use baux::apple_gpu;
#[cfg(any(
    test,
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub(crate) use baux::artifact::pretrain as pretrain_data;
pub use baux::semantics::context;
#[cfg(any(
    test,
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub(crate) use baux::{
    ProposalDistribution, config, forward_program, hash, objective_observation,
    response_observation, tensor_store, traits, trust_region,
};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub(crate) use metalopt::{self, search};

#[cfg(any(
    test,
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub(crate) use base_policy::BasePolicyManifest;
pub use fbtcore::base_policy;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use moe::bayes_op;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use moe::serve;
pub mod muon;
pub use fbtcore::recon_ref;
pub use recon_ref as reconstruction;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod hnet_metal;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod mps;
pub use fbtcore::text;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use mps as fbt_mps;

#[cfg(any(
    test,
    all(any(target_os = "macos", target_os = "ios"), feature = "metal")
))]
pub(crate) use fbtcore::code_overlap;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod context_metal;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod micro;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod moe;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use moe as fbt_moe;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod nn;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod pisa;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use pisa as fbt_pisa;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub mod tensor;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use context_metal::ContextCache;
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use micro::{MicroMetrics, benchmark_micro};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use moe::experiment::{moe_dataset, moe_probe, run_pretrain};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use moe::generation::{context_loop, run_generated, run_generation};
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use moe::{ActualBoResult, GroupedMoeProbe};

/// Default embedded Metal shader sources for full-loop kernel experiments.
pub fn kernel_source(operator: &str) -> Result<&'static str, String> {
    match operator {
        "pisa" => Ok(include_str!("pisa.metal")),
        "moe" => Ok(include_str!("routing_tensorops.metal")),
        "decode" => Ok(include_str!("decode.metal")),
        "readout" => Ok(include_str!("moe.metal")),
        "perturb" => Ok(include_str!("denoise.metal")),
        "mhc" => Ok(include_str!("moe.metal")),
        _ => Err(format!(
            "unsupported kernel operator {operator:?}; use pisa, moe, decode, readout, \
             perturb, or mhc"
        )),
    }
}

#[cfg(all(test, any(target_os = "macos", target_os = "ios"), feature = "metal"))]
mod shader_archive_tests {
    use baux::apple_gpu::{Runtime, archive_metrics};

    #[test]
    fn shader_archives() {
        let Ok(runtime) = Runtime::shared() else {
            return;
        };
        let directory = tempfile::tempdir().unwrap();
        let pisa_source = include_str!("pisa.metal");
        runtime
            .compile_at(
                pisa_source,
                "pisa1",
                "fbt_pisa1_select_attention_q4",
                false,
                None,
                &[],
                Some(directory.path()),
            )
            .unwrap();
        let moe_source = include_str!("moe.metal");
        for entry in [
            "fbt_mhc_mix_rms",
            "fbt_mhc_mean_rms",
            "fbt_moe_residual_rms",
            "fbt_moe_ungroup_residual_rms",
            "fbt_moe_feedback_fuse_rms",
        ] {
            runtime
                .compile_at(
                    moe_source,
                    "moe",
                    entry,
                    false,
                    None,
                    &[],
                    Some(directory.path()),
                )
                .unwrap();
        }
        let boep_tops = crate::moe::bayes_op::state::tops_src();
        for entry in [
            "boep_ro_logits_h16",
            "boep_ro_lse_vec",
            "boep_ro_exp_pg",
            "boep_ro_delta_bf16",
            "boep_ro_grad_bf16",
            "boep_tcross_hh",
            "boep_tgram_xx",
        ] {
            runtime
                .compile_at(
                    &boep_tops,
                    "boep_tops",
                    entry,
                    true,
                    Some(4 << 16),
                    &[],
                    Some(directory.path()),
                )
                .unwrap();
        }
        let records = baux::artifact::gpu::records(directory.path()).unwrap();
        assert_eq!(records.len(), 13);
        let mut spilled = Vec::new();
        for (_, record) in records {
            let blob = record.output.expect("native binary output present");
            let bytes = std::fs::read(
                directory
                    .path()
                    .join("blobs")
                    .join(format!("{}.bin", blob.sha256)),
            )
            .unwrap();
            let metrics = archive_metrics(&bytes).expect("valid Apple GPU archive metrics");
            println!(
                "  kernel {:<22} text={:6}B spill={:4}B",
                record.recipe.entry, metrics.text_bytes, metrics.spill_bytes
            );
            assert!(
                metrics.text_bytes > 0,
                "{} has empty machine code",
                record.recipe.entry
            );
            if metrics.spill_bytes != 0 {
                spilled.push((record.recipe.entry, metrics.spill_bytes));
            }
        }
        assert!(spilled.is_empty(), "spilled kernels: {spilled:?}");
    }
}
