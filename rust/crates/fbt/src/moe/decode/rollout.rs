//! Rollout diagnostics and token score summaries for resident decoding.

use super::super::diffusion;
use crate::moe::routing;
use deser::Serialize;

#[derive(Clone, Debug)]
pub(crate) struct TokenScores {
    pub logprobs: Vec<f32>,
    pub top_ids: Vec<u32>,
    pub top_logprobs: Vec<f32>,
}

#[derive(Clone, Serialize)]
pub(crate) struct RouteSample {
    /// Routed experts used by any MoE site in one GPU submission.
    pub active_experts: usize,
    /// Top-k row assignments in that same final layer.
    pub routed_rows: usize,
    /// Physical expert tiles dispatched for that same final layer.
    pub routed_tiles: usize,
    /// Exact routed-expert support across every MoE site in this submission.
    pub expert_mask: [u64; routing::ROUTE_WORDS],
}

pub(crate) fn route_union(rollouts: &[Rollout]) -> [u64; routing::ROUTE_WORDS] {
    let mut union = [0; routing::ROUTE_WORDS];
    for sample in rollouts.iter().flat_map(|rollout| &rollout.route_samples) {
        for (word, mask) in union.iter_mut().zip(sample.expert_mask) {
            *word |= mask;
        }
    }
    union
}

/// Localized target-loss and realized token outcomes from one free-running
/// trajectory. These values reuse losses produced by verification; collecting
/// them does not execute another model forward pass.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct TargetQuality {
    /// Number of reference continuation tokens scored under their true causal
    /// prefixes. This is the complete episode output, not generated-prefix
    /// overlap after the model diverges.
    pub scored_tokens: usize,
    /// Sum of per-token negative log likelihoods, expressed in bits. This is
    /// the ideal lossless codelength assigned to the episode continuation.
    pub codelength_bits: f64,
    /// Episode codelength normalized by the number of scored tokens.
    pub bits_per_token: f32,
    pub mean_nll: f32,
    /// Sampling variance of the mean NLL over scored target positions.
    pub mean_nll_variance: f32,
    pub maximum_nll: f32,
    pub worst_window_nll: f32,
    pub window_tokens: usize,
    pub positional_accuracy: f32,
    pub positional_mismatches: usize,
    #[deser(skip_serializing_if = Option::is_none)]
    pub first_positional_mismatch: Option<usize>,
    #[deser(skip_serializing_if = Option::is_none)]
    pub mismatch_target_nll: Option<f32>,
    /// Mean incumbent-minus-candidate token loss for an aligned paired
    /// evaluation. Positive values improve negative log likelihood.
    #[deser(skip_serializing_if = Option::is_none)]
    pub paired_improvement: Option<f32>,
    /// Sampling variance of the paired mean, computed from aligned per-token
    /// loss differences so candidate/incumbent covariance is retained.
    #[deser(skip_serializing_if = Option::is_none)]
    pub paired_improvement_variance: Option<f32>,
    /// Mean conditional NLL in eight equal-width regions of each patch.
    /// This is diagnostic evidence about the fixed restriction boundary and
    /// does not participate in the optimization objective.
    #[deser(skip_serializing_if = Option::is_none)]
    pub patch_nll_octiles: Option<[f32; 8]>,
}

#[derive(Clone, Serialize)]
pub(crate) struct Rollout {
    #[deser(skip_serializing_if = Option::is_none)]
    pub draft: Option<diffusion::DiffusionMetrics>,
    #[deser(skip_serializing)]
    pub tokens: Vec<u32>,
    /// Published truth label retained when the token payload is omitted.
    pub token_count: usize,
    pub finish_reason: &'static str,
    pub wall_seconds: f64,
    pub gpu_seconds: f64,
    pub evaluated_positions: usize,
    /// Exact output tokens committed through EOS or the configured limit.
    pub committed_tokens: usize,
    /// Whole- or remaining-sequence verification submissions.
    pub broad_passes: usize,
    /// Fixed-point correction waves after broad verification stops.
    pub correction_waves: usize,
    /// Metal submissions containing one or more fixed-point correction waves.
    pub repair_batches: usize,
    /// Model positions recomputed by fixed-point correction waves.
    pub repaired_tokens: usize,
    /// Draft tokens accepted before mismatches, summed across submissions.
    pub accepted_tokens: usize,
    /// Zero-based generated-token position in the incoming draft.
    #[deser(skip_serializing_if = Option::is_none)]
    pub first_mismatch: Option<usize>,
    /// Per verification submission, in dispatch order.
    pub evaluated_lengths: Vec<usize>,
    /// Draft-matching prefix lengths, excluding each corrective token.
    pub accepted_lengths: Vec<usize>,
    /// Exact output lengths committed, including each corrective token.
    pub committed_lengths: Vec<usize>,
    /// Final-layer routing samples, one per verifier GPU submission.
    pub route_samples: Vec<RouteSample>,
    #[deser(skip_serializing_if = Option::is_none)]
    pub conditional_target_nll: Option<f32>,
    #[deser(skip_serializing_if = Option::is_none)]
    pub target_quality: Option<TargetQuality>,
    /// Aligned incumbent-minus-candidate losses for every causal patch.
    ///
    /// This is optimizer evidence, not a reporting metric.  Keep it out of
    /// serialized rollouts so a million-token evaluation does not inflate the
    /// experiment journal with a 16K-element transient response field.
    #[deser(skip_serializing)]
    pub paired_patch_improvements: Vec<f32>,
}
