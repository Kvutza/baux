//! Block-diffusion decode orchestration over the FBIP IR (greedy).
//!
//! Two strategies share this pure host logic; the model itself is always
//! supplied by the caller as closures returning per-position argmaxes
//! (sampling, when wanted, lives inside the caller's target closure):
//!
//! - **Double-forward** (`decode_double`, P2): a cheap Markov draft head
//!   proposes a block autoregressively from the last committed token (ZAYA's
//!   `diffusion_markov_head`: `w1 [vocab, 256]` token rows into `w2 [256,
//!   vocab]`, i.e. `next = argmax(w2 @ w1[token])`), then ONE causal target
//!   forward over `committed ++ draft` verifies the block in parallel. The
//!   longest matching draft prefix is committed plus the target's correction
//!   (or bonus) token at the first mismatch.
//! - **Single-forward** (`decode_single`, P3): ONE canvas forward over
//!   `committed ++ [MASK; block]` under `AttnMask::Canvas` (committed rows
//!   causal, canvas rows see prefix + self only) predicts every canvas position
//!   at once; the whole block is committed.
//!
//! Both loops stop after committing `eos` (inclusive) or exhausting
//! `rounds`. `Stats.forwards` counts target forwards (`decode_double`
//! additionally runs the trivial Markov chain, which is not a forward).

use alloc::vec;
use alloc::vec::Vec;

/// Per-run decode counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Target-model forwards executed.
    pub forwards: usize,
    /// Draft tokens accepted across all rounds (double-forward only).
    pub accepted: usize,
    /// Blocks processed.
    pub blocks: usize,
}

/// Markov draft chain: `block` greedy tokens starting after `last`,
/// each the caller's `next` applied to the previous token.
pub fn markov_draft(last: u32, block: usize, next: &dyn Fn(u32) -> u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(block);
    let mut cur = last;
    for _ in 0..block {
        cur = next(cur);
        out.push(cur);
    }
    out
}

/// Greedy speculative verification. `target` holds the target model's
/// argmax at each draft position plus one bonus argmax after the last
/// draft position (`len == draft.len() + 1`). Returns the accepted
/// draft prefix plus the correction/bonus token.
pub fn verify_greedy(draft: &[u32], target: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(draft.len() + 1);
    for (d, t) in draft.iter().zip(target.iter()) {
        if d != t {
            break;
        }
        out.push(*d);
    }
    if let Some(t) = target.get(out.len()) {
        out.push(*t);
    }
    out
}

/// Accepted-prefix length of `draft` under `target` argmaxes.
pub fn accepted_len(draft: &[u32], target: &[u32]) -> usize {
    draft
        .iter()
        .zip(target.iter())
        .take_while(|(d, t)| d == t)
        .count()
}

/// Canvas token ids for a single-forward block: `block` copies of the
/// mask placeholder. The caller concatenates after the committed ids.
pub fn canvas_ids(block: usize, mask: u32) -> Vec<u32> {
    vec![mask; block]
}

/// Double-forward decode (P2). `target` receives `committed ++ draft`
/// and returns `block + 1` argmaxes: one at the last committed position
/// and at each draft position (the last predicts the bonus token).
/// Mutates `committed`; returns counters. No-op on empty `committed`
/// (the Markov chain needs a seed token) or zero `block`/`rounds`.
pub fn decode_double(
    committed: &mut Vec<u32>,
    block: usize,
    rounds: usize,
    eos: Option<u32>,
    draft_next: &dyn Fn(u32) -> u32,
    target: &dyn Fn(&[u32]) -> Vec<u32>,
) -> Stats {
    let mut stats = Stats::default();
    if block == 0 || committed.is_empty() {
        return stats;
    }
    for _ in 0..rounds {
        let last = *committed.last().expect("checked non-empty");
        let draft = markov_draft(last, block, draft_next);
        let mut seq = committed.clone();
        seq.extend_from_slice(&draft);
        let preds = target(&seq);
        stats.forwards += 1;
        stats.blocks += 1;
        stats.accepted += accepted_len(&draft, &preds);
        let fresh = verify_greedy(&draft, &preds);
        let hit_eos = eos.is_some_and(|e| fresh.contains(&e));
        committed.extend_from_slice(&fresh);
        if hit_eos {
            break;
        }
    }
    stats
}

/// Single-forward canvas decode (P3). `target` receives the full
/// canvas sequence (`committed ++ [mask; block]`) and the canvas start
/// (`canvas0`, the committed length, for `AttnMask::Canvas`), and
/// returns one argmax per canvas position. Mutates `committed`.
pub fn decode_single(
    committed: &mut Vec<u32>,
    block: usize,
    rounds: usize,
    eos: Option<u32>,
    mask: u32,
    target: &dyn Fn(&[u32], u32) -> Vec<u32>,
) -> Stats {
    let mut stats = Stats::default();
    if block == 0 {
        return stats;
    }
    for _ in 0..rounds {
        let canvas0 = committed.len() as u32;
        let mut seq = committed.clone();
        seq.extend_from_slice(&canvas_ids(block, mask));
        let preds = target(&seq, canvas0);
        stats.forwards += 1;
        stats.blocks += 1;
        let mut stop = false;
        for p in preds.iter().take(block) {
            committed.push(*p);
            if eos == Some(*p) {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain() {
        let d = markov_draft(7, 4, &|t| (t + 1) % 10);
        assert_eq!(d, [8, 9, 0, 1]);
        assert!(markov_draft(7, 0, &|t| t).is_empty());
    }

    #[test]
    fn verify() {
        // Full accept + bonus token.
        assert_eq!(verify_greedy(&[1, 2, 3], &[1, 2, 3, 4]), [1, 2, 3, 4]);
        // Correction at first mismatch.
        assert_eq!(verify_greedy(&[1, 2, 3], &[1, 9, 3, 4]), [1, 9]);
        // Immediate mismatch keeps only the target token.
        assert_eq!(verify_greedy(&[1, 2], &[7, 2, 8]), [7]);
        assert_eq!(accepted_len(&[1, 2, 3], &[1, 2, 3, 4]), 3);
        assert_eq!(accepted_len(&[1, 2, 3], &[1, 9]), 1);
    }

    #[test]
    fn doubleloop() {
        // Ideal stream increments by 1; the draft rule skips on odd
        // tokens, so each block accepts exactly its first draft token.
        let ideal: Vec<u32> = (10..18).collect();
        let draft_next = |t: u32| {
            if t % 2 == 0 { t + 1 } else { t + 2 }
        };
        let block = 3usize;
        let target = |seq: &[u32]| -> Vec<u32> {
            let base = seq.len() - block - 1;
            (0..=block).map(|i| ideal[base + i + 1]).collect()
        };
        let mut committed = vec![10u32];
        let stats = decode_double(&mut committed, block, 2, None, &draft_next, &target);
        assert_eq!(committed, [10, 11, 12, 13, 14]);
        assert_eq!(stats.forwards, 2);
        assert_eq!(stats.blocks, 2);
        assert_eq!(stats.accepted, 2);
    }

    #[test]
    fn doubleeos() {
        use core::cell::Cell;
        let round = Cell::new(0usize);
        let target = |_seq: &[u32]| {
            let r = round.get();
            round.set(r + 1);
            if r == 0 {
                vec![2u32, 3, 4]
            } else {
                vec![5u32, 99, 7]
            }
        };
        let mut committed = vec![1u32];
        let stats = decode_double(&mut committed, 2, 8, Some(99), &|t| t + 1, &target);
        // Round 1: draft [2,3] fully accepted + bonus 4.
        // Round 2: draft [5,6]; 5 accepted, correction 99 (EOS) stops.
        assert_eq!(committed, [1, 2, 3, 4, 5, 99]);
        assert_eq!(stats.forwards, 2);
        assert_eq!(stats.accepted, 3);
    }

    #[test]
    fn singlecanvas() {
        let ideal: Vec<u32> = (20..26).collect();
        let block = 3usize;
        let target = |seq: &[u32], canvas0: u32| -> Vec<u32> {
            assert_eq!(canvas0 as usize + block, seq.len());
            assert!(seq[canvas0 as usize..].iter().all(|&t| t == 4));
            (0..block).map(|i| ideal[canvas0 as usize + i]).collect()
        };
        let mut committed = vec![20u32];
        let stats = decode_single(&mut committed, block, 1, None, 4, &target);
        assert_eq!(committed, [20, 21, 22, 23]);
        assert_eq!(stats.forwards, 1);
        assert_eq!(stats.accepted, 0);
    }

    #[test]
    fn singleeos() {
        let target = |_seq: &[u32], _c0: u32| vec![7u32, 99, 8, 9];
        let mut committed = vec![1u32];
        let stats = decode_single(&mut committed, 4, 4, Some(99), 4, &target);
        assert_eq!(committed, [1, 7, 99]);
        assert_eq!(stats.forwards, 1);
        assert_eq!(stats.blocks, 1);
    }

    #[test]
    fn canvasids() {
        assert_eq!(canvas_ids(3, 4), [4, 4, 4]);
        assert!(canvas_ids(0, 4).is_empty());
    }
}
