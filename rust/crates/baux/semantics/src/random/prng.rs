//! Pure immutable deterministic PRNG value (`self -> (Self, T)` transitions).

use super::{CLIP_MAX, CLIP_MIN, box_muller};
use rand::SeedableRng;
use rand::distributions::Bernoulli;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, RngCore};

/// Pure immutable deterministic PRNG value (`self -> (Self, T)` transitions,
/// zero `&mut self` methods, bit-exact with upstream `StdRng` / `ChaCha12Rng`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prng(pub(super) StdRng);

impl Prng {
    /// Construct a deterministic PRNG from a 64-bit seed.
    #[inline(always)]
    pub fn from_seed(seed: u64) -> Self {
        Self(StdRng::seed_from_u64(seed))
    }

    /// Fork into `(advanced_parent, child)` matching `StdRng::from_rng`
    /// bit-for-bit.
    #[inline(always)]
    pub fn fork(mut self) -> (Self, Self) {
        let child = StdRng::from_rng(&mut self.0).expect("StdRng::from_rng is infallible");
        (self, Self(child))
    }

    /// Draw the next `u64` word.
    #[inline(always)]
    pub fn next_u64(mut self) -> (Self, u64) {
        let v = self.0.next_u64();
        (self, v)
    }

    /// Draw the next `u32` word.
    #[inline(always)]
    pub fn next_u32(mut self) -> (Self, u32) {
        let v = self.0.next_u32();
        (self, v)
    }

    /// Draw the next `usize` word via `Rng::gen::<usize>()`.
    #[inline(always)]
    pub fn next_usize(mut self) -> (Self, usize) {
        let v = self.0.r#gen::<usize>();
        (self, v)
    }

    /// Draw a uniform `f64` in `[0, 1)` matching `Rng::gen::<f64>()`.
    #[inline(always)]
    pub fn next_f64(mut self) -> (Self, f64) {
        let v = self.0.r#gen::<f64>();
        (self, v)
    }

    /// Draw a uniform `f32` in `[0, 1)` matching `Rng::gen::<f32>()`.
    #[inline(always)]
    pub fn next_f32(mut self) -> (Self, f32) {
        let v = self.0.r#gen::<f32>();
        (self, v)
    }

    /// Fill a fixed-size byte array via `RngCore::fill_bytes`.
    #[inline(always)]
    pub fn next_bytes<const N: usize>(mut self) -> (Self, [u8; N]) {
        let mut buf = [0u8; N];
        self.0.fill_bytes(&mut buf);
        (self, buf)
    }

    /// Draw a uniform `usize` in `lo..hi`.
    #[inline(always)]
    pub fn range_usize(mut self, lo: usize, hi: usize) -> (Self, usize) {
        let v = self.0.gen_range(lo..hi);
        (self, v)
    }

    /// Draw a uniform `usize` in inclusive `lo..=hi`.
    #[inline(always)]
    pub fn closed_usize(mut self, lo: usize, hi: usize) -> (Self, usize) {
        let v = self.0.gen_range(lo..=hi);
        (self, v)
    }

    /// Draw a uniform `u64` in `lo..hi`.
    #[inline(always)]
    pub fn range_u64(mut self, lo: u64, hi: u64) -> (Self, u64) {
        let v = self.0.gen_range(lo..hi);
        (self, v)
    }

    /// Draw a uniform `f64` in `lo..hi`.
    #[inline(always)]
    pub fn range_f64(mut self, lo: f64, hi: f64) -> (Self, f64) {
        let v = self.0.gen_range(lo..hi);
        (self, v)
    }

    /// Draw a uniform `f64` in inclusive `lo..=hi`.
    #[inline(always)]
    pub fn closed_f64(mut self, lo: f64, hi: f64) -> (Self, f64) {
        let v = self.0.gen_range(lo..=hi);
        (self, v)
    }

    /// Draw a uniform `f32` in `lo..hi`.
    #[inline(always)]
    pub fn range_f32(mut self, lo: f32, hi: f32) -> (Self, f32) {
        let v = self.0.gen_range(lo..hi);
        (self, v)
    }

    /// Draw a standard normal `N(0, 1)` variate via Box-Muller transform.
    #[inline(always)]
    pub fn standard_normal(mut self) -> (Self, f64) {
        let u1 = self.0.r#gen::<f64>().clamp(CLIP_MIN, CLIP_MAX);
        let u2 = self.0.r#gen::<f64>();
        (self, box_muller(u1, u2))
    }

    /// Count successes across `trials` independent Bernoulli(`prob`) draws.
    pub fn count_bernoulli(mut self, trials: usize, prob: f64) -> Result<(Self, usize), String> {
        let bern = Bernoulli::new(prob).map_err(|e| format!("binomial mask: {e}"))?;
        let count = (0..trials).filter(|_| self.0.sample(bern)).count();
        Ok((self, count))
    }

    /// Fisher-Yates shuffle returning the permuted vector and next PRNG state.
    pub fn shuffle<T>(mut self, mut items: Vec<T>) -> (Self, Vec<T>) {
        items.shuffle(&mut self.0);
        (self, items)
    }

    /// Sample `count` distinct indices from `0..len` without replacement.
    pub fn sample_indices(mut self, len: usize, count: usize) -> (Self, Vec<usize>) {
        let out = rand::seq::index::sample(&mut self.0, len, count)
            .into_iter()
            .collect();
        (self, out)
    }
}
