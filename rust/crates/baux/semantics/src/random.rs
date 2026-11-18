//! Integer random-stream identity. Wrapping arithmetic is part of the contract.

#[path = "random/prng.rs"]
mod prng;
#[path = "random/sample.rs"]
mod sample;

pub use prng::Prng;
#[cfg(test)]
use sample::length_sum;
pub use sample::{
    CandidateRV, apply_shift, from_unit, gen_lhd, gen_raasp, gen_uniform, sobol_masked,
    sobol_shift, to_unit,
};

pub const SM64_OFFSET: u64 = 0xD2B74407B1CE6E93;

/// Prime constant for seed combination.
const SEED_PRIME: u64 = 1_000_003;

/// Reciprocal of 2^53, exactly representable in binary64.
const INV_2P53: f64 = f64::from_bits(0x3CA0_0000_0000_0000);

/// Minimum clip value to avoid log(0).
pub(super) const CLIP_MIN: f64 = 1e-12;

/// Maximum clip value (exclusive upper bound).
pub(super) const CLIP_MAX: f64 = 1.0 - 1e-12;

/// Convert u64 to f64 in [0, 1) using high 53 bits.
#[inline(always)]
pub fn u64_f53(x: u64) -> f64 {
    ((x >> 11) as f64) * INV_2P53
}

/// Box-Muller transform for standard normal variates.
///
/// Takes two uniform [0, 1) values and produces one standard normal.
#[inline(always)]
pub fn box_muller(u1: f64, u2: f64) -> f64 {
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[inline(always)]
pub fn normal_metric(seed_u64: u64, unique_idx: i64, metric: usize) -> f64 {
    let unique_u64 = unique_idx as u64;
    let base =
        (seed_u64.wrapping_mul(SEED_PRIME).wrapping_add(unique_u64)).wrapping_mul(SEED_PRIME);
    let metric_u64 = metric as u64;
    let combined1 = base.wrapping_add(metric_u64);
    let r1 = splitmix64(combined1);
    let combined2 = combined1 ^ SM64_OFFSET;
    let r2 = splitmix64(combined2);
    let mut u1 = u64_f53(r1);
    let u2 = u64_f53(r2);
    u1 = u1.clamp(CLIP_MIN, CLIP_MAX);
    box_muller(u1, u2)
}

#[inline(always)]
pub const fn splitmix64(value: u64) -> u64 {
    let value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// Upstream Sobol seed modulus (2^31).
pub const SOBOL_MOD: u64 = 1u64 << 31;

/// Upstream Sobol base reduction.
#[inline(always)]
pub fn sobol_base(seed_bytes: u64) -> u64 {
    seed_bytes % SOBOL_MOD
}

/// Upstream candidate state seed derivation with SplitMix64 finalizer.
#[inline(always)]
pub fn sobol_seed(base: u64, restart: usize, obs: usize, arms: usize) -> u64 {
    let mut x = base;
    x ^= (restart.wrapping_add(1) as u64).wrapping_mul(0xD134_2543_DE82_EF95);
    x ^= (obs as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= (arms as u64)
        .wrapping_add(1)
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    z & 0xFFFF_FFFF
}

/// Generate a fresh 64-bit seed from OS entropy when no explicit seed is
/// provided.
#[inline]
pub fn auto_seed() -> u64 {
    rand::random::<u64>()
}

/// Resolve an optional seed, generating one automatically from OS entropy when
/// `None`.
#[inline]
pub fn resolve_seed(seed: Option<u64>) -> u64 {
    seed.unwrap_or_else(auto_seed)
}

/// Derive a deterministic 62-bit experiment seed from `(experiment, domain,
/// rep, index)` using the canonical `baux-tune-seed-v2` FNV-1a + SplitMix64
/// schedule.
pub fn tune_seed(experiment: &str, domain: &str, rep: u32, index: u64) -> u64 {
    let mut state = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |bytes: &[u8]| {
        state ^= bytes.len() as u64;
        state = splitmix64(state);
        for byte in bytes {
            state ^= u64::from(*byte);
            state = state.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(b"baux-tune-seed-v2");
    mix(experiment.as_bytes());
    mix(domain.as_bytes());
    mix(&rep.to_le_bytes());
    mix(&index.to_le_bytes());
    splitmix64(state) & 0x3fff_ffff_ffff_ffff
}

/// Construct a deterministic PRNG from a 64-bit seed.
#[inline(always)]
pub fn prng(seed: u64) -> Prng {
    Prng::from_seed(seed)
}

/// Derive a domain-separated 64-bit seed via SplitMix64(`seed ^ domain`).
#[inline(always)]
pub fn domain_seed(seed: u64, domain: u64) -> u64 {
    splitmix64(seed ^ domain)
}

/// Derive a stream-indexed 64-bit seed via
/// SplitMix64(`seed.wrapping_add(stream)`).
#[inline(always)]
pub fn stream_seed(seed: u64, stream: u64) -> u64 {
    splitmix64(seed.wrapping_add(stream))
}

/// Construct a deterministic PRNG for a domain-separated seed (`seed ^
/// domain`).
#[inline(always)]
pub fn domain_prng(seed: u64, domain: u64) -> Prng {
    prng(domain_seed(seed, domain))
}

/// Construct a deterministic PRNG for an additive stream offset (`seed +
/// stream`).
#[inline(always)]
pub fn stream_prng(seed: u64, stream: u64) -> Prng {
    prng(stream_seed(seed, stream))
}

/// Convert a 64-bit value into a uniform `f32` in `(0, 1)` via SplitMix64 high
/// 23 bits.
#[inline(always)]
pub fn splitmix_f32(bits: u64) -> f32 {
    ((splitmix64(bits) >> 41) as f32 + 0.5) / 8_388_608.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduction_order() {
        let big = 9_007_199_254_740_992.0;
        let positive = [big, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(length_sum(&positive), big + 6.0);
        assert_eq!(positive.iter().sum::<f64>(), big);
        let cancellation = [big, 1.0, 0.0, 0.0, -big, 0.0, 0.0, 0.0];
        assert_eq!(length_sum(&cancellation), 1.0);
        assert_eq!(cancellation.iter().sum::<f64>(), 0.0);
        assert_eq!(length_sum(&[1.0, 2.0, 3.0]), 6.0);
    }

    #[test]
    fn test_samplers() {
        assert_eq!(sobol_seed(0, 0, 0, 1), 2701705554);
        assert_eq!(sobol_seed(42, 1, 10, 4), 168175535);
        assert_eq!(sobol_seed(123456789, 0, 50, 16), 3605740088);
        assert!(sobol_base(0x123456789abcdef0) < SOBOL_MOD);
        assert_eq!(sobol_base(0x123456789abcdef0), 448585456);

        let rng = Prng::from_seed(42);
        let (mat, rng) = gen_uniform(&[0.0, 0.0], &[1.0, 1.0], 2, rng);
        assert_eq!(mat.len(), 4);
        assert_ne!(rng.next_u64().1, 0);

        let rng = Prng::from_seed(42);
        let (shift, _) = sobol_shift(2, rng);
        assert_eq!(shift.len(), 2);
        let mut sample = [0.5, 0.5];
        apply_shift(&mut sample, &shift);
        assert!(sample.iter().all(|&s| (0.0..1.0).contains(&s)));

        let rng = Prng::from_seed(42);
        let (out, rng) = sobol_masked(
            &[0.5, 0.5],
            &[0.1, 0.2],
            &[0.9, 0.8],
            2,
            rng,
            &[0.0, 0.0, 0.5, 0.5],
            1,
        )
        .unwrap();
        assert_eq!(out.len(), 4);
        let (lhd, rng) = gen_lhd(4, 2, &[[0.0, 1.0], [0.0, 1.0]], rng);
        assert_eq!(lhd.len(), 8);
        let (raasp, _) = gen_raasp(
            &[0.5, 0.5],
            Some(&[1.0, 2.0]),
            &[0.0, 0.0],
            &[1.0, 1.0],
            3,
            rng,
            1,
        );
        assert_eq!(raasp.len(), 6);
    }
}
