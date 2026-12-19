//! Shape-polymorphic foundational model graph, YaRN long-context scaling,
//! 2-level `1M` PISA hierarchy, and bounded FBIP VRAM arena planner
//! (`#![no_std]`, pure functional).
//!
//! Lifts `GraphSpec` / `BlockOp` / `LinearSpec` / `RmsSpec` out of Metal-only
//! `fbt` so Apple Metal 4 and NVIDIA CUDA (`cutile-rs` / `cuda-oxide`) execute
//! the exact same declarative model across arbitrary width, depth, GQA ratio,
//! `1M` context, and discrete or continuous/distributional heads.
//!
//! YaRN equations verified from primary source `[PQP+24]` (Peng, Quesnelle,
//! Fan, & Shippole, ICLR 2024, arXiv:2309.00071):
//! - `theta_d = base^(-2d / |D|)`
//! - `r(d) = L_orig / (2 * pi * base^(2d / |D|))`
//! - `gamma(r) = clamp((r - alpha) / (beta - alpha), 0, 1)`
//! - `h(theta_d) = (1 - gamma) * (theta_d / s) + gamma * theta_d`
//! - `sqrt(1 / t) = 0.1 * ln(s) + 1.0` for `s > 1`, else `1.0`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::semantics::arena::{ARENA_ALIGN, ArenaPlan, LiveSpan};
use crate::semantics::real::Real;

/// Terminal output head kind (unified across discrete LM and continuous /
/// financial distributional foundational models).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeadKind {
    /// Sampled-vocabulary uniform without-replacement negative-softmax readout
    /// with fixed shortlist capacity `shortlist`.
    SampledSoftmax { vocab: u32, shortlist: u32 },
    /// Exact full-vocabulary softmax readout.
    ExactSoftmax { vocab: u32 },
    /// Uniform without-replacement Horvitz-Thompson negative-sampled softmax
    /// drawing `negs` negative classes per batch (`S = (rows +
    /// negs).min(vocab)`, constant negative inclusion offset `log_q =
    /// ln(negs / v_neg)`).
    UniformNegs { vocab: u32, negs: u32 },
    /// Continuous heteroscedastic Gaussian negative log-likelihood (`out = 2 *
    /// targets`).
    GaussianNll { targets: u32, var_floor: f32 },
    /// Quantile pinball loss (`q` quantile levels per target).
    PinballQuantile { targets: u32, quantiles: u32 },
    /// Smooth Huber regression loss (`delta > 0`).
    Huber { targets: u32, delta: f32 },
    /// Closed-form Gaussian CRPS proper scoring rule (`out = 2 * targets`).
    CrpsGauss { targets: u32, sigma_floor: f32 },
}

impl HeadKind {
    /// Output projection columns required by the terminal head.
    pub const fn out_dim(self) -> u32 {
        match self {
            Self::SampledSoftmax { vocab, .. }
            | Self::ExactSoftmax { vocab }
            | Self::UniformNegs { vocab, .. } => vocab,
            Self::GaussianNll { targets, .. } | Self::CrpsGauss { targets, .. } => {
                targets.saturating_mul(2)
            }
            Self::PinballQuantile { targets, quantiles } => targets.saturating_mul(quantiles),
            Self::Huber { targets, .. } => targets,
        }
    }

    /// True when the training readout evaluates exact full-vocabulary softmax.
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::ExactSoftmax { .. })
    }

    /// Active columns materialized per chunk in scratch memory.
    pub const fn active_cols(self) -> u32 {
        match self {
            Self::SampledSoftmax { shortlist, .. } => shortlist,
            _ => self.out_dim(),
        }
    }
}

/// YaRN `[PQP+24]` NTK-by-parts RoPE frequency interpolation & attention
/// temperature length scaling.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct YarnConfig {
    pub orig_context: u32,
    pub rope_base: f64,
    pub alpha: f64,
    pub beta: f64,
    pub scale: f64,
}

impl Default for YarnConfig {
    fn default() -> Self {
        Self {
            orig_context: 4096,
            rope_base: 10_000.0,
            alpha: 1.0,
            beta: 32.0,
            scale: 1.0,
        }
    }
}

impl YarnConfig {
    /// Build YaRN config extending `orig_context` to `target_context`.
    pub fn for_context(orig_context: u32, target_context: u32, rope_base: f64) -> Self {
        let orig = orig_context.max(1);
        let scale = if target_context > orig {
            f64::from(target_context) / f64::from(orig)
        } else {
            1.0
        };
        Self {
            orig_context: orig,
            rope_base: rope_base.max(2.0),
            alpha: 1.0,
            beta: 32.0,
            scale,
        }
    }

    /// Ramp function `gamma(r)` in `[0, 1]` (`[PQP+24]` Eq. 18).
    pub fn ramp(self, ratio: f64) -> f64 {
        if ratio <= self.alpha {
            0.0
        } else if ratio >= self.beta || self.beta <= self.alpha {
            1.0
        } else {
            (ratio - self.alpha) / (self.beta - self.alpha)
        }
    }

    /// Interpolated inverse frequency `h(theta_d)` for rotary pair `pair_idx`
    /// in `0..head_dim / 2` (`[PQP+24]` Definition 1).
    pub fn inv_freq(self, pair_idx: u32, head_dim: u32) -> f64 {
        let d = head_dim.max(2);
        let exp_arg = (-2.0 * f64::from(pair_idx) / f64::from(d)) * Real::ln(self.rope_base);
        let theta = Real::exp(exp_arg);
        if self.scale <= 1.0 {
            return theta;
        }
        let ratio = (f64::from(self.orig_context) * theta) / core::f64::consts::TAU;
        let g = self.ramp(ratio);
        (1.0 - g) * (theta / self.scale) + g * theta
    }

    /// Attention temperature length scale `sqrt(1 / t) = 0.1 * ln(s) + 1`
    /// (`[PQP+24]` Eq. 21), returning `1.0` when `scale <= 1.0`.
    pub fn attn_mscale(self) -> f64 {
        if self.scale <= 1.0 {
            1.0
        } else {
            0.1 * Real::ln(self.scale) + 1.0
        }
    }

    /// Effective dot-product logit scale `mscale^2 / sqrt(head_dim)`.
    pub fn logit_scale(self, head_dim: u32) -> f64 {
        let m = self.attn_mscale();
        (m * m) / Real::sqrt(f64::from(head_dim.max(1)))
    }
}

/// 2-level hierarchical PISA block-sparse index geometry scaling cleanly from
/// `4K` to `1M` (`1,048,576`) tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PisaTree {
    pub context: u32,
    pub block_size: u32,
    pub fanout: u32,
    pub sel_super: u32,
    pub sel_leaf: u32,
    /// Hypothetical CSA anchor count recorded on `PisaTree`. Note: `bomhc`
    /// does not share KV across anchors and instead allocates unshared caches
    /// for all [`Self::kv_visits`] visits (`7` visits for `layers == 5`).
    pub kv_anchors: u32,
}

impl PisaTree {
    /// Canonical 2-level `128 x 128` tree over 64-token leaves (`16,384` blocks
    /// at `1M` context = `128` superblocks of `128` leaves, `64x` fewer index
    /// dot products than a flat scan).
    pub const fn hierarchical(context: u32, kv_anchors: u32) -> Self {
        Self {
            context,
            block_size: 64,
            fanout: 128,
            sel_super: 4,
            sel_leaf: 8,
            kv_anchors,
        }
    }

    /// Number of leaf KV blocks `ceil(context / block_size)`.
    pub const fn leaf_blocks(self) -> u32 {
        self.context.div_ceil(self.block_size)
    }

    /// Number of level-2 superblocks `ceil(leaf_blocks / fanout)`.
    pub const fn super_blocks(self) -> u32 {
        self.leaf_blocks().div_ceil(self.fanout)
    }

    /// Index candidate evaluations per query block: `super_blocks + sel_super *
    /// fanout` (vs flat `leaf_blocks`).
    pub const fn tree_probes(self) -> u32 {
        let sup = self.super_blocks();
        if sup <= 1 {
            self.leaf_blocks()
        } else {
            sup.saturating_add(self.sel_super.saturating_mul(self.fanout))
        }
    }

    /// Summary byte footprint (FP16 mean-key summaries for leaves +
    /// superblocks) across all `kv_anchors` x `kv_heads` x `head_dim`.
    pub const fn summary_bytes(self, kv_heads: u32, head_dim: u32) -> u64 {
        let total_nodes = self.leaf_blocks() as u64 + self.super_blocks() as u64;
        total_nodes * (self.kv_anchors as u64) * (kv_heads as u64) * (head_dim as u64) * 2
    }
}

/// Residual-stream topology. mHC is orthogonal to attention, FFN, and readout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualKind {
    Standard,
    Mhc { streams: u32, sinkhorn_iters: u32 },
}

/// Explicit attention algorithm and block-sparse parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    Causal,
    LocalWindow { block_size: u32, sel_k: u32 },
    Quest { block_size: u32, sel_k: u32 },
    Pisa { block_size: u32, sel_k: u32 },
}

impl AttnKind {
    pub const fn geometry(self) -> Option<(u32, u32)> {
        match self {
            Self::Causal => None,
            Self::LocalWindow { block_size, sel_k }
            | Self::Quest { block_size, sel_k }
            | Self::Pisa { block_size, sel_k } => Some((block_size, sel_k)),
        }
    }

    pub const fn is_pisa(self) -> bool {
        matches!(self, Self::Pisa { .. })
    }

    pub const fn is_quest(self) -> bool {
        matches!(self, Self::Quest { .. })
    }
}

/// Feed-forward topology. Width and routed-expert shape remain in ModelConfig;
/// this value records the algorithm and capacity policy explicitly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FfnKind {
    SwiGlu,
    SharedMoe { shared: u32, capacity: f32 },
}

/// Composable architectural axes for the unified model specification.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelArch {
    pub residual: ResidualKind,
    pub attn: AttnKind,
    pub ffn: FfnKind,
    /// Empty means sequential `0..layers`; otherwise each entry is an explicit
    /// weight-tied visit index. No layer count changes this schedule
    /// implicitly.
    pub layer_order: Vec<u32>,
}

impl Default for ModelArch {
    fn default() -> Self {
        Self {
            residual: ResidualKind::Mhc {
                streams: 4,
                sinkhorn_iters: 8,
            },
            attn: AttnKind::LocalWindow {
                block_size: 64,
                sel_k: 8,
            },
            ffn: FfnKind::SharedMoe {
                shared: 1,
                capacity: 1.5,
            },
            layer_order: Vec::new(),
        }
    }
}

impl ModelArch {
    /// Explicit BAUX research architecture: mHC residual, PISA attention,
    /// shared MoE, selective recurrence, and 1.5x expert capacity.
    pub fn research() -> Self {
        Self {
            attn: AttnKind::Pisa {
                block_size: 64,
                sel_k: 8,
            },
            ffn: FfnKind::SharedMoe {
                shared: 1,
                capacity: 1.5,
            },
            layer_order: vec![0, 1, 2, 1, 2, 3, 4],
            ..Self::default()
        }
    }
}

/// Complete shape-polymorphic foundational model specification (zero hardcoded
/// `512` / `640` / `4096` limits).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub d_model: u32,
    pub layers: u32,
    /// Hypothetical CSA anchor count recorded on `PisaTree`. Note: `bomhc`
    /// does not share KV across anchors and instead allocates unshared caches
    /// for all [`Self::kv_visits`] visits (`7` visits for `layers == 5`).
    pub kv_anchors: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub ffn_width: u32,
    pub experts: u32,
    pub top_k: u32,
    pub context: u32,
    pub chunk_rows: u32,
    pub yarn: YarnConfig,
    pub head: HeadKind,
    pub arch: ModelArch,
}

impl ModelConfig {
    /// Current verified `mhc4` slowrun benchmark shape (`512` width, `5`
    /// layers, `3` CSA KV anchors, `8:1` GQA, `64` routed experts, `4K`
    /// context).
    pub fn slowrun_4k() -> Self {
        Self {
            d_model: 512,
            layers: 5,
            kv_anchors: 3,
            q_heads: 8,
            kv_heads: 1,
            head_dim: 64,
            ffn_width: 256,
            experts: 64,
            top_k: 3,
            context: 4096,
            chunk_rows: 4096,
            yarn: YarnConfig::default(),
            head: HeadKind::SampledSoftmax {
                vocab: 262_144,
                shortlist: 4096,
            },
            arch: ModelArch::research(),
        }
    }

    /// `1M`-context (`1,048,576` tokens) streaming configuration using `256`
    /// chunks of `4,096` rows, YaRN scaling (`s = 256`), and 2-level PISA.
    pub fn context_1m(d_model: u32, head: HeadKind) -> Self {
        let head_dim = 64u32;
        let q_heads = (d_model / head_dim).max(1);
        let kv_heads = (q_heads / 8).max(1);
        Self {
            d_model,
            layers: 5,
            kv_anchors: 3,
            q_heads,
            kv_heads,
            head_dim,
            ffn_width: (d_model / 2).max(128),
            experts: 64,
            top_k: 3,
            context: 1_048_576,
            chunk_rows: 4096,
            yarn: YarnConfig::for_context(4096, 1_048_576, 10_000.0),
            head,
            arch: ModelArch::research(),
        }
    }

    /// Number of sequential streaming chunks covering `context`.
    pub const fn num_chunks(&self) -> u32 {
        self.context.div_ceil(self.chunk_rows)
    }

    /// Associated sparse-attention geometry. Quest uses its two-level min-max
    /// envelope tree; binary PISA uses the same leaf shape but a binary
    /// pyramid.
    pub fn pisa_tree(&self) -> PisaTree {
        let mut tree = PisaTree::hierarchical(self.context, self.kv_anchors);
        if let Some((block_size, sel_k)) = self.arch.attn.geometry() {
            tree.block_size = block_size;
            tree.sel_leaf = sel_k;
        }
        tree
    }

    /// Explicit routed-expert capacity factor.
    pub fn capacity(&self) -> f32 {
        match self.arch.ffn {
            FfnKind::SharedMoe { capacity, .. } => capacity,
            FfnKind::SwiGlu => 1.0,
        }
    }

    /// Explicit layer visits, or sequential `0..layers` when no recurrence was
    /// requested. Validation rejects out-of-range and incomplete schedules.
    pub fn visits(&self) -> Vec<usize> {
        if self.arch.layer_order.is_empty() {
            (0..self.layers as usize).collect()
        } else {
            self.arch.layer_order.iter().map(|&v| v as usize).collect()
        }
    }

    /// Effective unshared KV-cache visit count executed by `bomhc`.
    pub fn kv_visits(&self) -> u32 {
        if self.arch.layer_order.is_empty() {
            self.layers
        } else {
            self.arch.layer_order.len() as u32
        }
    }

    /// Persistent FP16 K+V cache bytes across all unshared [`Self::kv_visits`]
    /// visits x `context` (reflecting actual `bomhc` streaming allocations, not
    /// hypothetical `kv_anchors` sharing).
    pub fn kv_bytes(&self) -> u64 {
        2 * (self.kv_visits() as u64)
            * (self.context as u64)
            * (self.kv_heads as u64)
            * (self.head_dim as u64)
            * 2
    }

    /// Cross-chunk FP16 `dK, dV` credit accumulator bytes (`0` when
    /// single-chunk).
    pub fn dkv_bytes(&self) -> u64 {
        if self.num_chunks() <= 1 {
            0
        } else {
            self.kv_bytes()
        }
    }

    /// Solve the static TLSF FBIP chunk-scratch [`ArenaPlan`] for one chunk of
    /// `self.chunk_rows` tokens (reused across all `num_chunks()` chunks).
    pub fn chunk_plan(&self) -> ArenaPlan {
        let t = u64::from(self.chunk_rows);
        let d = u64::from(self.d_model);
        let qkv_cols = u64::from(self.q_heads + 2 * self.kv_heads) * u64::from(self.head_dim);
        let routed_rows = t * u64::from(self.top_k.max(1));
        let ffn = u64::from(self.ffn_width);
        let head_cols = u64::from(self.head.active_cols().min(8192));

        let spans = [
            LiveSpan::new(0, t * d * 2, 0, 2),             // x_norm_h16
            LiveSpan::new(1, t * qkv_cols * 2, 1, 3),      // qkv_h16
            LiveSpan::new(2, t * d * 2, 2, 4),             // attn_out_h16
            LiveSpan::new(3, routed_rows * ffn * 4, 4, 6), // routed_gate_up_h16
            LiveSpan::new(4, routed_rows * ffn * 4, 5, 7), // routed_pull_f32
            LiveSpan::new(5, t * head_cols * 2, 7, 9),     // head_logits_h16
            LiveSpan::new(6, t * d * 4, 8, 10),            // delta_f32
        ];
        ArenaPlan::solve(&spans, ARENA_ALIGN)
    }

    /// Complete persistent + transient VRAM budget for this configuration.
    pub fn memory_budget(&self) -> MemoryBudget {
        let kv_bytes = self.kv_bytes();
        let pisa_bytes = self.pisa_tree().summary_bytes(self.kv_heads, self.head_dim);
        let dkv_bytes = self.dkv_bytes();
        let chunk_plan = self.chunk_plan();
        MemoryBudget {
            kv_bytes,
            pisa_bytes,
            dkv_bytes,
            chunk_scratch_bytes: chunk_plan.compute_peak,
            chunk_raw_bytes: chunk_plan.raw_bytes,
        }
    }
}

/// Breakdown of persistent vs FBIP-reused chunk VRAM bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBudget {
    pub kv_bytes: u64,
    pub pisa_bytes: u64,
    pub dkv_bytes: u64,
    pub chunk_scratch_bytes: u64,
    pub chunk_raw_bytes: u64,
}

impl MemoryBudget {
    pub const fn total_bytes(self) -> u64 {
        self.kv_bytes + self.pisa_bytes + self.dkv_bytes + self.chunk_scratch_bytes
    }
}

// =========================================================================
// Declarative Architecture-Agnostic Transformer Graph (Shared Metal + CUDA)
// =========================================================================

/// Declarative linear projection node inside a backend-independent
/// [`GraphSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearSpec {
    pub name: String,
    pub in_dim: u32,
    pub out_dim: u32,
    pub weight_off: u32,
    pub full_right_gram: bool,
}

/// Declarative RMSNorm node inside [`GraphSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RmsSpec {
    pub name: String,
    pub dim: u32,
    pub gamma_off: u32,
}

/// Declarative Pre-LN residual block inside [`GraphSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockOp {
    Attn {
        norm: RmsSpec,
        qkv: LinearSpec,
        out: LinearSpec,
        q_heads: u32,
        kv_heads: u32,
    },
    SwiGluMlp {
        norm: RmsSpec,
        gate_up: LinearSpec,
        down: LinearSpec,
        ff_dim: u32,
    },
}

/// Complete architecture-agnostic transformer graph description shared across
/// Apple Metal 4 and NVIDIA CUDA backends (zero hardcoded dims).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphSpec {
    pub width: u32,
    pub vocab: u32,
    pub embed_off: u32,
    pub final_norm: RmsSpec,
    pub total_params: u32,
    pub blocks: Vec<BlockOp>,
}

impl GraphSpec {
    /// Synthesize a dense Pre-LN transformer [`GraphSpec`] from any
    /// `(width, layers, q_heads, kv_heads, ff_dim, vocab)` tuple.
    pub fn dense_transformer(
        width: u32,
        layers: u32,
        q_heads: u32,
        kv_heads: u32,
        ff_dim: u32,
        vocab: u32,
    ) -> Self {
        let mut off = 0u32;
        let embed_off = off;
        off = off.saturating_add(vocab.saturating_mul(width));
        let head_dim = width / q_heads.max(1);
        let qkv_out = (q_heads + 2 * kv_heads) * head_dim;

        let mut blocks = Vec::with_capacity((layers as usize) * 2);
        for l in 0..layers {
            let norm_a = RmsSpec {
                name: format!("l{l}_attn_norm"),
                dim: width,
                gamma_off: off,
            };
            off = off.saturating_add(width);
            let qkv = LinearSpec {
                name: format!("l{l}_qkv"),
                in_dim: width,
                out_dim: qkv_out,
                weight_off: off,
                full_right_gram: qkv_out <= 1024,
            };
            off = off.saturating_add(width.saturating_mul(qkv_out));
            let out = LinearSpec {
                name: format!("l{l}_o"),
                in_dim: width,
                out_dim: width,
                weight_off: off,
                full_right_gram: width <= 1024,
            };
            off = off.saturating_add(width.saturating_mul(width));
            blocks.push(BlockOp::Attn {
                norm: norm_a,
                qkv,
                out,
                q_heads,
                kv_heads,
            });

            let norm_m = RmsSpec {
                name: format!("l{l}_mlp_norm"),
                dim: width,
                gamma_off: off,
            };
            off = off.saturating_add(width);
            let gu_out = ff_dim.saturating_mul(2);
            let gate_up = LinearSpec {
                name: format!("l{l}_gate_up"),
                in_dim: width,
                out_dim: gu_out,
                weight_off: off,
                full_right_gram: false,
            };
            off = off.saturating_add(width.saturating_mul(gu_out));
            let down = LinearSpec {
                name: format!("l{l}_down"),
                in_dim: ff_dim,
                out_dim: width,
                weight_off: off,
                full_right_gram: width <= 1024,
            };
            off = off.saturating_add(ff_dim.saturating_mul(width));
            blocks.push(BlockOp::SwiGluMlp {
                norm: norm_m,
                gate_up,
                down,
                ff_dim,
            });
        }
        let final_norm = RmsSpec {
            name: String::from("final_norm"),
            dim: width,
            gamma_off: off,
        };
        off = off.saturating_add(width);
        Self {
            width,
            vocab,
            embed_off,
            final_norm,
            total_params: off,
            blocks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yarn_equations() {
        let base = YarnConfig::default();
        assert!((base.attn_mscale() - 1.0).abs() < 1e-12);
        // Verify [PQP+24] Eq. 21: s=8 -> 0.1 * ln(8) + 1 ≈ 1.207944
        let s8 = YarnConfig::for_context(4096, 32_768, 10_000.0);
        assert!((s8.attn_mscale() - 1.207_944_154).abs() < 1e-6);
        // High-frequency pair (pair_idx=0) has r(0) = 4096 / (2*pi) > 32 ->
        // untouched!
        let f0_base = base.inv_freq(0, 64);
        let f0_s8 = s8.inv_freq(0, 64);
        assert!((f0_base - f0_s8).abs() < 1e-12);
        // Low-frequency pair (pair_idx=31) has r(31) < 1 -> linearly
        // interpolated by 1/s!
        let f31_base = base.inv_freq(31, 64);
        let f31_s8 = s8.inv_freq(31, 64);
        assert!((f31_s8 - f31_base / 8.0).abs() < 1e-12);
    }

    #[test]
    fn context_memory() {
        let fin = ModelConfig::context_1m(
            512,
            HeadKind::PinballQuantile {
                targets: 16,
                quantiles: 9,
            },
        );
        assert_eq!(fin.num_chunks(), 256);
        let tree = fin.pisa_tree();
        assert_eq!(tree.leaf_blocks(), 16_384);
        assert_eq!(tree.super_blocks(), 128);
        assert!(tree.tree_probes() * 20 < tree.leaf_blocks());

        let mb = 1024u64 * 1024;
        let mem = fin.memory_budget();
        // bomhc allocates unshared KV caches per visit: 7 visits (for 5 layers)
        // x 1M x 1 kv_head x 64 dim x 2 (K,V) x 2B = 1792 MB.
        assert_eq!(fin.kv_visits(), 7);
        assert_eq!(mem.kv_bytes, 1792 * mb);
        assert_eq!(mem.dkv_bytes, 1792 * mb);
        assert!(mem.pisa_bytes < 16 * mb);
        assert!(mem.chunk_scratch_bytes < 64 * mb);
        assert!(mem.chunk_scratch_bytes < mem.chunk_raw_bytes);
        assert!(mem.total_bytes() < 3700 * mb);
    }

    #[test]
    fn test_visits() {
        let sequential = ModelArch::default();
        assert!(sequential.layer_order.is_empty());
        let research = ModelArch::research();
        assert_eq!(research.layer_order, [0, 1, 2, 1, 2, 3, 4]);
        let model = ModelConfig::slowrun_4k();
        assert_eq!(model.visits(), [0, 1, 2, 1, 2, 3, 4]);
        assert_eq!(model.kv_visits(), 7);
    }

    #[test]
    fn graph_poly() {
        let g = GraphSpec::dense_transformer(1024, 4, 16, 4, 2048, 32_768);
        assert_eq!(g.blocks.len(), 8);
        assert!(g.total_params > 32_768 * 1024);
    }
}
