//! Pure functional (`no_std`-compatible) BO-EP training protocol shared across
//! Apple Metal (`baux-fbt`) and NVIDIA CUDA (`baux-cuda` / `cuda-oxide`).
//!
//! Centralizes hyperparameters, cosine schedule, BPB conversion, deterministic
//! token-CSR grouping, shuffled-context evaluation ordering, and telemetry
//! records so neither GPU backend duplicates experiment semantics.

use alloc::vec;
use alloc::vec::Vec;

use super::super::key::{AffineKey, Key};
use super::ChartSpec;

/// Default BO-EP context window (tokens per forward chunk).
pub const DEFAULT_SEQLEN: u32 = 4096;

/// Parameters for Chained Single-Hop Bayesian Operator SLR transport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainedSpec {
    pub slr_ridge: f32,
    pub routed_ridge: f32,
    pub routed_pullback: bool,
    pub precond_interval: u32,
    /// When `true`, replaces iterative Block Kaczmarz and histogram SwiGLU
    /// cells with `baux::ir::belief` Gauss--Hermite (`Gh3`) AMP nonlinear
    /// messages and exact `M_W^T` factor-graph linear routing (`0` FD, `0`
    /// derivatives).
    pub belief_amp: bool,
}

impl ChainedSpec {
    /// Full single-hop chain including batched routed expert SLR and
    /// normalized-sigmoid router pullback.
    #[must_use]
    pub const fn full() -> Self {
        Self {
            slr_ridge: 1.0e-3,
            routed_ridge: 1.0e-2,
            routed_pullback: true,
            precond_interval: 20,
            belief_amp: false,
        }
    }

    /// Zero-derivative `baux::ir::belief` Gauss--Hermite (`Gh3`) AMP with
    /// exact `M_W^T` factor-graph linear routing and full 64-expert routed
    /// pullback (amortized `SpikeWhitener` every `precond_interval` rounds).
    #[must_use]
    pub const fn belief() -> Self {
        Self {
            slr_ridge: 1.0e-3,
            routed_ridge: 1.0e-2,
            routed_pullback: true,
            precond_interval: 20,
            belief_amp: true,
        }
    }
}

impl Default for ChainedSpec {
    fn default() -> Self {
        Self {
            slr_ridge: 1.0e-3,
            routed_ridge: 1.0e-2,
            routed_pullback: false,
            precond_interval: 20,
            belief_amp: false,
        }
    }
}

/// Hidden-state transport operator used by BO-EP.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Transport {
    #[default]
    GlobalRidge,
    EnnCharts(ChartSpec),
    Chained(ChainedSpec),
}

/// Minimal, uniform BO-EP pretraining configuration shared across Metal and
/// CUDA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoepConfig {
    pub model_seed: u64,
    pub sample_seed: u64,
    pub rounds: u32,
    pub seq_len: u32,
    pub lr: f32,
    pub lr_embed: f32,
    pub momentum: f32,
    pub ridge: f32,
    pub decay: f32,
    pub profile_stages: bool,
    pub transport: Transport,
    pub lr_schedule: LrSchedule,
    /// Curl-safe restarted Step-K Nesterov Outer Optimizer (`SNOO`, `[KRNS25]`
    /// + `[OAP25]` + `[HV25]`) interval (`0` disables outer lookahead).
    pub snoo_k: u32,
    /// Constant outer Nesterov momentum `mu in (0, 1)` (keeps friction strictly
    /// bounded away from zero against non-conservative curl).
    pub snoo_mu: f32,
    /// Outer Nesterov step size `eta_out` on `mu * b_t + s_t`.
    pub snoo_eta: f32,
    /// Full-rank 5-step Polar Express (`arXiv:2505.16932`) spectral-norm trust
    /// region with inner Nesterov lookahead and `[VVA+26]` zero-token expert
    /// freeze on 2D `BO-EP` credit matrices (`0 FD, 0 derivatives, 0 W^T`).
    pub polar: bool,
}

impl BoepConfig {
    /// Derives independent `(model_seed, sample_seed)` by linearly consuming an
    /// [`AffineKey`] (`key.split()`), eliminating hardcoded magic seeds.
    #[must_use]
    pub const fn from_key(key: AffineKey) -> Self {
        let (k_model, k_sample) = key.split();
        Self {
            model_seed: k_model.as_key().seed(),
            sample_seed: k_sample.as_key().seed(),
            rounds: 128,
            seq_len: DEFAULT_SEQLEN,
            lr: 0.0020,
            lr_embed: 0.0015,
            momentum: 0.90,
            ridge: 0.40,
            decay: 0.0,
            profile_stages: false,
            transport: Transport::GlobalRidge,
            lr_schedule: LrSchedule::Cosine,
            snoo_k: 0,
            snoo_mu: 0.70,
            snoo_eta: 0.60,
            polar: false,
        }
    }

    /// Reproducible configuration derived from an explicit root `seed`.
    #[must_use]
    pub const fn seeded(seed: u64) -> Self {
        Self::from_key(AffineKey::new(seed))
    }

    /// Fresh OS-entropy configuration (logs its derived seeds in the banner).
    #[must_use]
    pub fn entropy() -> Self {
        Self::from_key(AffineKey::entropy())
    }
}

impl Default for BoepConfig {
    fn default() -> Self {
        Self::entropy()
    }
}

/// Measured per-stage GPU timing breakdown (ms) captured on round 2.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StageTimings {
    pub fwd_ms: f64,
    pub readout_ms: f64,
    pub op_inv_ms: f64,
    pub attn_ms: f64,
    pub shared_ms: f64,
    pub routed_ms: f64,
    pub update_ms: f64,
}

/// Summary metrics from a BO-EP pretraining run.
#[derive(Clone, Debug, PartialEq)]
pub struct RunReport {
    pub initial_val: f64,
    pub final_val: f64,
    pub final_bpb: f64,
    pub final_four: f64,
    pub final_shuf: f64,
    pub ctx_gain: f64,
    pub attn_ko: f64,
    pub moe_ko: f64,
    pub elapsed_secs: f64,
    pub avg_step_wall_ms: f64,
    pub stages: Option<StageTimings>,
}

/// Pure CSR grouping of repeated token IDs within a chunk for conflict-free
/// parallel embedding / label accumulation on both Metal and CUDA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenCsr {
    pub uniq: Vec<u32>,
    pub off: Vec<u32>,
    pub cnt: Vec<u32>,
    pub rows: Vec<u32>,
}

/// Learning-rate schedule family shared across CPU, Metal 4, and CUDA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LrSchedule {
    /// Legacy cosine annealing from `1.0` to `0.10`.
    Cosine,
    /// Horizon-free WSqD (Ma & Chen, 2026, arXiv:2607.10959): linear warmup,
    /// shifted inverse-square-root base `sqrt(t0 / (t + t0))`, and linear
    /// cooldown to `0.0` over the terminal `decay_frac` of `rounds`.
    WsdSqrt {
        warmup: u32,
        t0: f32,
        decay_frac: f32,
    },
    /// Constant-plateau WSD with `(1 - sqrt)` cooldown to `0.0` (`[HBK+24]`,
    /// Hägele et al., NeurIPS 2024, `f(n, N, N_decay) = 1 - sqrt((n - (N -
    /// N_decay)) / N_decay)`).
    Wsd { warmup_frac: f32, decay_frac: f32 },
}

impl LrSchedule {
    /// Horizon-free WSqD preset (`32`-round warmup, `T_0 = 512`, `15%`
    /// cooldown).
    pub const fn wsqd() -> Self {
        Self::WsdSqrt {
            warmup: 32,
            t0: 512.0,
            decay_frac: 0.15,
        }
    }

    /// Constant-plateau WSD preset (`3%` linear warmup, `20%` `1 - sqrt`
    /// cooldown).
    pub const fn wsd() -> Self {
        Self::Wsd {
            warmup_frac: 0.03,
            decay_frac: 0.20,
        }
    }
}

/// Evaluates normalized learning-rate multiplier `eta ∈ [0, 1]` for `schedule`.
#[must_use]
pub fn schedule_eta(schedule: LrSchedule, round: u32, rounds: u32) -> f32 {
    use super::super::Real;
    let total = rounds.max(1);
    let r = round.clamp(1, total);
    match schedule {
        LrSchedule::Cosine => {
            let prog = ((round.saturating_sub(1) as f32) / (total as f32)).clamp(0.0, 1.0);
            0.10f32 + 0.90f32 * 0.5f32 * (1.0f32 + Real::cos(core::f32::consts::PI * prog))
        }
        LrSchedule::WsdSqrt {
            warmup,
            t0,
            decay_frac,
        } => {
            let alpha = decay_frac.clamp(0.0, 0.5);
            let t_cut = ((1.0f32 - alpha) * (total as f32)).max(1.0f32);
            let shift = t0.max(1.0f32);
            let warm = if warmup > 0 && r <= warmup {
                (r as f32) / (warmup as f32)
            } else {
                1.0f32
            };
            let t = r as f32;
            if t <= t_cut {
                warm * Real::sqrt(shift / (t + shift))
            } else {
                let anchor = Real::sqrt(shift / (t_cut + shift));
                let span = ((total as f32) - t_cut).max(1.0f32);
                let rem = ((total as f32) - t).max(0.0f32);
                warm * anchor * (rem / span)
            }
        }
        LrSchedule::Wsd {
            warmup_frac,
            decay_frac,
        } => {
            let n = total as f32;
            let warm_n = (warmup_frac.clamp(0.0, 0.25) * n).max(1.0);
            let dec_n = (decay_frac.clamp(0.0, 0.5) * n).max(1.0);
            let t = r as f32;
            if t <= warm_n {
                t / warm_n
            } else if t <= n - dec_n {
                1.0f32
            } else {
                let p = ((t - (n - dec_n)) / dec_n).clamp(0.0, 1.0);
                (1.0f32 - Real::sqrt(p)).max(0.0f32)
            }
        }
    }
}

/// Cosine learning-rate schedule decaying from `1.0` to `0.10` over `rounds`.
#[must_use]
pub fn step_eta(round: u32, rounds: u32) -> f32 {
    schedule_eta(LrSchedule::Cosine, round, rounds)
}

/// Converts natural-log token NLL into bits-per-byte given `bytes_per_token`.
#[must_use]
pub fn to_bpb(nll: f64, bpt: f64) -> f64 {
    nll / (core::f64::consts::LN_2 * bpt.max(1.0e-6))
}

/// Builds a deterministic CSR index over `tokens` (all IDs `< vocab`) without
/// mutating external scratch state.
#[must_use]
pub fn token_csr(tokens: &[u32], vocab: usize) -> TokenCsr {
    let n = tokens.len();
    let mut slot = vec![u32::MAX; vocab];
    let mut row_slot = vec![0u32; n];
    let mut uniq = Vec::with_capacity(n);
    let mut cnt = Vec::with_capacity(n);
    for (t, &tok) in tokens.iter().enumerate() {
        let s = slot[tok as usize];
        let idx = if s == u32::MAX {
            let i = uniq.len() as u32;
            slot[tok as usize] = i;
            uniq.push(tok);
            cnt.push(1u32);
            i
        } else {
            cnt[s as usize] += 1;
            s
        };
        row_slot[t] = idx;
    }
    let m = uniq.len();
    let mut off = vec![0u32; m];
    let mut cursor = 0u32;
    for s in 0..m {
        off[s] = cursor;
        cursor += cnt[s];
        cnt[s] = 0;
    }
    let mut rows = vec![0u32; n];
    for (t, &sl) in row_slot.iter().enumerate() {
        let s = sl as usize;
        let dst = (off[s] + cnt[s]) as usize;
        rows[dst] = t as u32;
        cnt[s] += 1;
    }
    TokenCsr {
        uniq,
        off,
        cnt,
        rows,
    }
}

/// Deterministic [`Key`]-folded Fisher-Yates permutation used for
/// shuffled-context evaluation (`ctx_gain = NLL_shuffled - NLL_ordered`) across
/// all GPU backends without hardcoded magic seeds.
#[must_use]
pub fn shuffle_tokens(src: &[u32], key: Key) -> Vec<u32> {
    let mut out = src.to_vec();
    for i in (1..out.len()).rev() {
        let j = key.fold(i as u64).bounded_idx(i + 1);
        out.swap(i, j);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_invariants() {
        assert!((step_eta(1, 128) - 1.0).abs() < 1.0e-6);
        assert!((step_eta(129, 128) - 0.10).abs() < 1.0e-6);
        let w = LrSchedule::wsqd();
        assert!((schedule_eta(w, 500, 2442) - schedule_eta(w, 500, 24416)).abs() < 1.0e-7);
        assert!(schedule_eta(w, 2442, 2442).abs() < 1.0e-6);
        assert!(schedule_eta(w, 1, 2442) < schedule_eta(w, 32, 2442));
        let d = LrSchedule::wsd();
        assert!((schedule_eta(d, 1, 1) - 1.0).abs() < 1.0e-6);
        assert!(schedule_eta(d, 1, 512) < schedule_eta(d, 16, 512));
        assert!((schedule_eta(d, 256, 512) - 1.0).abs() < 1.0e-6);
        assert!(schedule_eta(d, 460, 512) < 0.5 && schedule_eta(d, 460, 512) > 0.05);
        assert!(schedule_eta(d, 512, 512).abs() < 1.0e-6);
        assert!((to_bpb(core::f64::consts::LN_2 * 4.0, 4.0) - 1.0).abs() < 1.0e-12);
        let c1 = BoepConfig::seeded(7);
        let c2 = BoepConfig::seeded(7);
        assert_eq!(c1, c2);
        assert_ne!(c1.model_seed, c1.sample_seed);
        let toks = [5u32, 2, 5, 9, 2, 5];
        let csr = token_csr(&toks, 16);
        assert_eq!(csr.uniq, [5, 2, 9]);
        assert_eq!(csr.cnt, [3, 2, 1]);
        assert_eq!(csr.off, [0, 3, 5]);
        assert_eq!(csr.rows, [0, 2, 5, 1, 4, 3]);
        let shuf = shuffle_tokens(&[0, 1, 2, 3, 4, 5, 6, 7], Key::new(7));
        assert_eq!(shuf.len(), 8);
        assert_ne!(shuf, [0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
