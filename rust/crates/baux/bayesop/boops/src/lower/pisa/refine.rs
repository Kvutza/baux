//! Exact `arXiv:2609.31093` binary-pyramid PISA refinement.
//!
//! Queries use `[row, query_head, head_dim]` layout and keys use
//! `[token, kv_head, head_dim]` layout. Intermediate scores sum per-head
//! LogSumExp values over the two child summaries; leaf scores use raw keys.
//! Forced blocks are `[0, previous, current]` and ties select the lower node.

use alloc::vec;
use alloc::vec::Vec;
use semantics::real::Real;

use super::ops::{PisaBatch, pisa_rev};
use super::tail::{WinPisa, fill_win};

/// Shape and selection parameters for binary-tree PISA routing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PisaCfg {
    pub block_size: u32,
    pub sel_k: u32,
    pub q_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
}

fn summaries(keys: &[f32], leaves: usize, cfg: PisaCfg) -> Vec<Vec<f32>> {
    let (bs, kvh, hd) = (
        cfg.block_size as usize,
        cfg.kv_heads as usize,
        cfg.head_dim as usize,
    );
    let mut levels = vec![vec![0.0f32; leaves * kvh * hd]];
    for leaf in 0..leaves {
        for kh in 0..kvh {
            let dst = (leaf * kvh + kh) * hd;
            for off in 0..bs {
                let src = ((leaf * bs + off) * kvh + kh) * hd;
                for d in 0..hd {
                    levels[0][dst + d] += keys[src + d] / (bs as f32);
                }
            }
        }
    }
    let mut width = leaves;
    while width > 1 {
        let prev = levels.last().expect("PISA leaf level");
        let mut next = vec![0.0f32; (width / 2) * kvh * hd];
        for node in 0..width / 2 {
            for kh in 0..kvh {
                let left = ((2 * node) * kvh + kh) * hd;
                let right = ((2 * node + 1) * kvh + kh) * hd;
                let dst = (node * kvh + kh) * hd;
                for d in 0..hd {
                    next[dst + d] = 0.5 * (prev[left + d] + prev[right + d]);
                }
            }
        }
        levels.push(next);
        width /= 2;
    }
    levels
}

fn dot(query: &[f32], key: &[f32], scale: f32) -> f32 {
    query.iter().zip(key).map(|(&q, &k)| q * k).sum::<f32>() * scale
}

fn grouped_lse(logits: &[f32]) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, Real::max);
    max + logits.iter().map(|&v| Real::exp(v - max)).sum::<f32>().ln()
}

fn node_score(
    query: &[f32],
    keys: &[f32],
    levels: &[Vec<f32>],
    node: usize,
    level: usize,
    row: usize,
    cfg: PisaCfg,
    valid: usize,
) -> f32 {
    let (bs, qh, kvh, hd) = (
        cfg.block_size as usize,
        cfg.q_heads as usize,
        cfg.kv_heads as usize,
        cfg.head_dim as usize,
    );
    let scale = 1.0 / Real::sqrt(hd as f32);
    let group = qh / kvh;
    let mut score = 0.0f32;
    for h in 0..qh {
        let kh = h / group;
        let q = &query[(row * qh + h) * hd..(row * qh + h + 1) * hd];
        let logits = if level == 0 {
            let mut values = Vec::with_capacity(bs);
            let valid_bs = (valid * bs - node * bs).min(bs);
            for off in 0..valid_bs {
                let src = ((node * bs + off) * kvh + kh) * hd;
                values.push(dot(q, &keys[src..src + hd], scale));
            }
            values
        } else {
            let child_level = &levels[level - 1];
            let child_valid = if level == 1 { valid } else { valid.div_ceil(2) };
            let mut values = Vec::with_capacity(2);
            for child in 0..2 {
                if 2 * node + child < child_valid {
                    let src = ((2 * node + child) * kvh + kh) * hd;
                    values.push(dot(q, &child_level[src..src + hd], scale));
                }
            }
            values
        };
        score += grouped_lse(&logits);
    }
    score
}

fn forced(node: usize, level: usize, previous: usize, current: usize) -> bool {
    let begin = node << level;
    let end = begin + (1usize << level) - 1;
    [0, previous, current]
        .into_iter()
        .any(|leaf| leaf >= begin && leaf <= end)
}

fn check(cfg: PisaCfg, query: &[f32], keys: &[f32], currents: &[u32]) -> Result<usize, String> {
    let (qh, kvh, hd, bs) = (
        cfg.q_heads as usize,
        cfg.kv_heads as usize,
        cfg.head_dim as usize,
        cfg.block_size as usize,
    );
    if bs == 0 || cfg.sel_k == 0 || qh == 0 || kvh == 0 || hd == 0 || !qh.is_multiple_of(kvh) {
        return Err(format!("invalid PISA configuration {cfg:?}"));
    }
    if kvh == 0 || keys.len() % (kvh * hd) != 0 {
        return Err("PISA key storage does not match kv_heads * head_dim".into());
    }
    let context = keys.len() / (kvh * hd);
    let leaves = context / bs;
    if context == 0 || !context.is_multiple_of(bs) || !leaves.is_power_of_two() {
        return Err(format!(
            "PISA context {context} must contain a power-of-two number of full blocks of size {bs}"
        ));
    }
    if query.len() != currents.len() * qh * hd {
        return Err(format!(
            "PISA query storage {} does not match rows * q_heads * head_dim {}",
            query.len(),
            currents.len() * qh * hd
        ));
    }
    if currents.iter().any(|&current| current as usize >= leaves) {
        return Err("PISA current block exceeds the key context".into());
    }
    Ok(leaves)
}

fn route(
    cfg: PisaCfg,
    query: &[f32],
    keys: &[f32],
    currents: &[u32],
    valid: usize,
) -> Result<Vec<u32>, String> {
    let leaves = check(cfg, query, keys, currents)?;
    if valid == 0 || valid > leaves {
        return Err("PISA valid leaf count exceeds its padded pyramid".into());
    }
    let levels = summaries(keys, leaves, cfg);
    let sel_k = (cfg.sel_k as usize).min(valid);
    let top_depth = levels.len() - 1;
    let mut start_depth = top_depth;
    while start_depth > 0 && (leaves >> start_depth) < 2 * sel_k {
        start_depth -= 1;
    }
    let mut all = vec![u32::MAX; currents.len() * cfg.sel_k as usize];
    for (row, &current_u) in currents.iter().enumerate() {
        let current = current_u as usize;
        let previous = current.saturating_sub(1);
        let mut candidates: Vec<u32> = (0..(leaves >> start_depth) as u32).collect();
        for level in (0..=start_depth).rev() {
            let mut scored = Vec::with_capacity(candidates.len());
            for &node in &candidates {
                let n = node as usize;
                let begin = n << level;
                let end = begin + (1usize << level) - 1;
                let score = if begin >= valid {
                    f32::NEG_INFINITY
                } else if forced(n, level, previous, current) {
                    f32::INFINITY
                } else if end < current {
                    node_score(query, keys, &levels, n, level, row, cfg, valid)
                } else {
                    f32::NEG_INFINITY
                };
                scored.push((score, node));
            }
            scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let chosen: Vec<u32> = scored
                .iter()
                .filter(|(score, _)| *score > f32::NEG_INFINITY)
                .take(sel_k)
                .map(|&(_, node)| node)
                .collect();
            if level == 0 {
                let dst = &mut all[row * cfg.sel_k as usize..(row + 1) * cfg.sel_k as usize];
                for (slot, &node) in chosen.iter().enumerate() {
                    dst[slot] = node;
                }
            } else {
                candidates = chosen
                    .iter()
                    .flat_map(|&node| [2 * node, 2 * node + 1])
                    .collect();
            }
        }
    }
    Ok(all)
}

/// Selects up to `sel_k` blocks per token position using exact binary PISA.
/// Invalid slots are `u32::MAX`, and selected blocks remain in ranking order.
pub fn pisa_blocks(
    cfg: PisaCfg,
    query: &[f32],
    keys: &[f32],
    positions: &[u32],
) -> Result<Vec<u32>, String> {
    let currents: Vec<u32> = positions
        .iter()
        .map(|&pos| pos / cfg.block_size.max(1))
        .collect();
    let leaves =
        keys.len() / (cfg.kv_heads as usize * cfg.head_dim as usize * cfg.block_size as usize);
    route(cfg, query, keys, &currents, leaves)
}

fn native_means(cfg: PisaCfg, query: &[f32]) -> Result<(usize, Vec<f32>), String> {
    let (qh, hd, bs) = (
        cfg.q_heads as usize,
        cfg.head_dim as usize,
        cfg.block_size as usize,
    );
    if qh == 0 || hd == 0 || bs == 0 || query.len() % (qh * hd) != 0 {
        return Err("PISA native query layout is invalid".into());
    }
    let tokens = query.len() / (qh * hd);
    if tokens == 0 || !tokens.is_multiple_of(bs) {
        return Err("PISA native query blocks must be full".into());
    }
    let q_blocks = tokens / bs;
    let mut means = vec![0.0f32; q_blocks * qh * hd];
    for qb in 0..q_blocks {
        for h in 0..qh {
            for off in 0..bs {
                let src = (h * tokens + qb * bs + off) * hd;
                let dst = (qb * qh + h) * hd;
                for d in 0..hd {
                    means[dst + d] += query[src + d] / (bs as f32);
                }
            }
        }
    }
    Ok((q_blocks, means))
}

/// Builds block-granularity PISA tables directly from native unified-IR
/// head-major queries and token-major keys. Each query block uses its per-head
/// token mean; leaf routing still scores every raw key independently.
pub fn pisa_native(cfg: PisaCfg, query: &[f32], keys: &[f32]) -> Result<PisaBatch, String> {
    let (q_blocks, means) = native_means(cfg, query)?;
    let currents: Vec<u32> = (0..q_blocks as u32).collect();
    pisa_table(cfg, &means, keys, &currents)
}

/// Routes one streaming chunk with binary PISA and packs its selected past
/// blocks into the existing `O(chunk_rows)` KV window. If the union of selected
/// past blocks exceeds the window, blocks are retained by selection frequency,
/// best rank, then lower ID; this limitation is explicit rather than replaced
/// by Quest or local-window routing.
pub fn pisa_window(
    cfg: PisaCfg,
    query: &[f32],
    keys: &[f32],
    past_blocks: u32,
) -> Result<WinPisa, String> {
    let (q_blocks, means) = native_means(cfg, query)?;
    let past = past_blocks as usize;
    let (kvh, hd, bs) = (
        cfg.kv_heads as usize,
        cfg.head_dim as usize,
        cfg.block_size as usize,
    );
    if kvh == 0 || hd == 0 || bs == 0 || keys.len() % (kvh * hd * bs) != 0 {
        return Err("PISA streaming key layout is invalid".into());
    }
    let valid = keys.len() / (kvh * hd * bs);
    if valid != past + q_blocks {
        return Err(format!(
            "PISA streaming expected {} blocks, got {valid}",
            past + q_blocks
        ));
    }
    let padded = valid.next_power_of_two();
    let mut tree_keys = vec![0.0f32; padded * bs * kvh * hd];
    tree_keys[..keys.len()].copy_from_slice(keys);
    let currents: Vec<u32> = (past as u32..valid as u32).collect();
    let selected = route(cfg, &means, &tree_keys, &currents, valid)?;

    let mut frequency = vec![0u32; past];
    let mut best = vec![usize::MAX; past];
    for row in 0..q_blocks {
        for (slot, &node) in selected[row * cfg.sel_k as usize..(row + 1) * cfg.sel_k as usize]
            .iter()
            .enumerate()
        {
            let n = node as usize;
            if n < past {
                frequency[n] += 1;
                best[n] = best[n].min(slot);
            }
        }
    }
    let mut ranked: Vec<usize> = (0..past).collect();
    ranked.sort_unstable_by(|&a, &b| {
        frequency[b]
            .cmp(&frequency[a])
            .then_with(|| best[a].cmp(&best[b]))
            .then_with(|| a.cmp(&b))
    });
    let mut packed = Vec::with_capacity(q_blocks.min(past));
    if past > 0 {
        packed.push(0usize);
        if past > 1 && packed.len() < q_blocks {
            packed.push(past - 1);
        }
        for node in ranked {
            if packed.len() >= q_blocks {
                break;
            }
            if !packed.contains(&node) {
                packed.push(node);
            }
        }
        let mut trailing = past;
        while trailing > 0 && packed.len() < q_blocks {
            trailing -= 1;
            if !packed.contains(&trailing) {
                packed.push(trailing);
            }
        }
        packed.sort_unstable();
    }
    let packed_u: Vec<u32> = packed.iter().map(|&node| node as u32).collect();
    let (win_ids, win_cnt) = fill_win(&packed_u, (q_blocks * bs) as u32, bs as u32);
    let mut g2w = vec![u32::MAX; past];
    for (slot, &node) in packed.iter().enumerate() {
        g2w[node] = slot as u32;
    }
    let mut sel = vec![0u32; q_blocks * cfg.sel_k as usize];
    let mut cnt = Vec::with_capacity(q_blocks);
    for qb in 0..q_blocks {
        let mut chosen = Vec::with_capacity(cfg.sel_k as usize);
        for &node in &selected[qb * cfg.sel_k as usize..(qb + 1) * cfg.sel_k as usize] {
            let n = node as usize;
            if n < past {
                let mapped = g2w[n];
                if mapped != u32::MAX && !chosen.contains(&mapped) {
                    chosen.push(mapped);
                }
            } else if n < valid {
                let mapped = q_blocks as u32 + (n - past) as u32;
                if !chosen.contains(&mapped) {
                    chosen.push(mapped);
                }
            }
        }
        let current = q_blocks as u32 + qb as u32;
        let sink = if past == 0 { q_blocks as u32 } else { g2w[0] };
        let previous = if qb > 0 {
            current - 1
        } else if past > 0 {
            g2w[past - 1]
        } else {
            current
        };
        for forced in [sink, previous, current] {
            if forced != u32::MAX && !chosen.contains(&forced) {
                chosen.push(forced);
            }
        }
        chosen.truncate(cfg.sel_k as usize);
        chosen.sort_unstable();
        cnt.push(chosen.len() as u32);
        let dst = &mut sel[qb * cfg.sel_k as usize..(qb + 1) * cfg.sel_k as usize];
        dst[..chosen.len()].copy_from_slice(&chosen);
    }
    Ok(WinPisa {
        win_ids,
        win_cnt,
        sel,
        cnt,
    })
}

/// Builds block-granularity PISA tables for unified-IR sparse attention.
/// `currents[row]` is the causal block index for each query block.
pub fn pisa_table(
    cfg: PisaCfg,
    query: &[f32],
    keys: &[f32],
    currents: &[u32],
) -> Result<PisaBatch, String> {
    let leaves = (keys.len()
        / (cfg.kv_heads as usize * cfg.head_dim as usize)
        / cfg.block_size as usize) as u32;
    let selected = route(cfg, query, keys, currents, leaves as usize)?;
    let q_blocks = currents.len() as u32;
    let sel_k = cfg.sel_k;
    let mut cnt = vec![0u32; currents.len()];
    let mut sel = selected.clone();
    for (row, count) in cnt.iter_mut().enumerate() {
        let source = &selected[row * sel_k as usize..(row + 1) * sel_k as usize];
        *count = source.iter().filter(|&&node| node != u32::MAX).count() as u32;
        let dst = &mut sel[row * sel_k as usize..(row + 1) * sel_k as usize];
        dst.sort_unstable();
    }
    let (rev_off, rev_q) = pisa_rev(&sel, &cnt, q_blocks, leaves, sel_k);
    Ok(PisaBatch {
        block_size: cfg.block_size,
        sel_k,
        q_blocks,
        sel,
        cnt,
        rev_off,
        rev_q,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_tree(keys: &[f32], leaves: usize, bs: usize, hd: usize) -> Vec<Vec<f32>> {
        let mut tree = vec![vec![0.0; leaves * hd]];
        for leaf in 0..leaves {
            for off in 0..bs {
                for d in 0..hd {
                    tree[0][leaf * hd + d] += keys[(leaf * bs + off) * hd + d] / bs as f32;
                }
            }
        }
        while tree.last().expect("leaf").len() > hd {
            let prev = tree.last().expect("leaf");
            let nodes = prev.len() / hd;
            let mut next = vec![0.0; (nodes / 2) * hd];
            for node in 0..nodes / 2 {
                for d in 0..hd {
                    next[node * hd + d] =
                        0.5 * (prev[(2 * node) * hd + d] + prev[(2 * node + 1) * hd + d]);
                }
            }
            tree.push(next);
        }
        tree
    }

    fn ref_lse(values: &[f32]) -> f32 {
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        max + values.iter().map(|v| (v - max).exp()).sum::<f32>().ln()
    }

    fn ref_score(
        query: &[f32],
        keys: &[f32],
        tree: &[Vec<f32>],
        row: usize,
        node: usize,
        level: usize,
        heads: usize,
        bs: usize,
        hd: usize,
    ) -> f32 {
        let mut answer = 0.0;
        for h in 0..heads {
            let q = &query[(row * heads + h) * hd..(row * heads + h + 1) * hd];
            let scale = 1.0 / (hd as f32).sqrt();
            let mut logits = Vec::new();
            if level == 0 {
                for off in 0..bs {
                    let key = &keys[(node * bs + off) * hd..(node * bs + off + 1) * hd];
                    logits.push(q.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale);
                }
            } else {
                for child in 0..2 {
                    let summary = &tree[level - 1];
                    let key = &summary[(2 * node + child) * hd..(2 * node + child + 1) * hd];
                    logits.push(q.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale);
                }
            }
            answer += ref_lse(&logits);
        }
        answer
    }

    /// Independent transcription of `fbt/src/pisa/parity.rs::expected_blocks`.
    fn ref_blocks(cfg: PisaCfg, query: &[f32], keys: &[f32], positions: &[u32]) -> Vec<u32> {
        let (bs, hd, heads) = (
            cfg.block_size as usize,
            cfg.head_dim as usize,
            cfg.q_heads as usize,
        );
        assert_eq!(cfg.kv_heads, 1);
        let leaves = keys.len() / (bs * hd);
        let tree = ref_tree(keys, leaves, bs, hd);
        let mut depth = tree.len() - 1;
        while depth > 0 && leaves >> depth < 2 * cfg.sel_k as usize {
            depth -= 1;
        }
        let mut output = vec![u32::MAX; positions.len() * cfg.sel_k as usize];
        for (row, &position) in positions.iter().enumerate() {
            let current = position as usize / bs;
            let previous = current.saturating_sub(1);
            let mut candidates: Vec<u32> = (0..(leaves >> depth) as u32).collect();
            for level in (0..=depth).rev() {
                let mut scores = Vec::new();
                for &node in &candidates {
                    let begin = node as usize * (1 << level);
                    let end = begin + (1 << level) - 1;
                    let forced = [0, previous, current]
                        .into_iter()
                        .any(|leaf| (begin..=end).contains(&leaf));
                    let score = if forced {
                        f32::INFINITY
                    } else if end < current {
                        ref_score(query, keys, &tree, row, node as usize, level, heads, bs, hd)
                    } else {
                        f32::NEG_INFINITY
                    };
                    scores.push((score, node));
                }
                scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let chosen: Vec<u32> = scores
                    .iter()
                    .filter(|item| item.0 > f32::NEG_INFINITY)
                    .take(cfg.sel_k as usize)
                    .map(|item| item.1)
                    .collect();
                if level == 0 {
                    for (slot, node) in chosen.into_iter().enumerate() {
                        output[row * cfg.sel_k as usize + slot] = node;
                    }
                } else {
                    candidates = chosen
                        .into_iter()
                        .flat_map(|node| [2 * node, 2 * node + 1])
                        .collect();
                }
            }
        }
        output
    }

    fn fixture() -> (PisaCfg, Vec<f32>, Vec<f32>, Vec<u32>) {
        let cfg = PisaCfg {
            block_size: 2,
            sel_k: 2,
            q_heads: 2,
            kv_heads: 1,
            head_dim: 2,
        };
        let query: Vec<f32> = (0..5 * 2 * 2)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.2)
            .collect();
        let keys: Vec<f32> = (0..16 * 2 * 2)
            .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.125)
            .collect();
        (cfg, query, keys, vec![0, 3, 8, 15, 31])
    }

    #[test]
    fn test_oracle() {
        let (cfg, query, keys, positions) = fixture();
        let expected = ref_blocks(cfg, &query, &keys, &positions);
        let actual = pisa_blocks(cfg, &query, &keys, &positions).expect("PISA selection");
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_edges() {
        let (mut cfg, _, _, _) = fixture();
        cfg.sel_k = 4;
        let query = vec![0.0; 2 * 2 * 2];
        let keys = vec![0.0; 16 * 2 * 2];
        let positions = [0, 31];
        let actual = pisa_blocks(cfg, &query, &keys, &positions).expect("zero PISA");
        assert_eq!(actual, ref_blocks(cfg, &query, &keys, &positions));
        assert_eq!(&actual[..4], &[0, u32::MAX, u32::MAX, u32::MAX]);
        assert!(actual[4..].contains(&0));
        assert!(actual[4..].contains(&14));
        assert!(actual[4..].contains(&15));
        assert!(pisa_blocks(cfg, &query, &keys[..30], &positions).is_err());
    }

    #[test]
    fn test_distant() {
        let cfg = PisaCfg {
            block_size: 2,
            sel_k: 4,
            q_heads: 1,
            kv_heads: 1,
            head_dim: 2,
        };
        let mut keys = vec![0.0; 16 * 2 * 2];
        for token in 4..6 {
            keys[token * 2] = 8.0;
        }
        let query = vec![8.0, 0.0];
        let selected = pisa_blocks(cfg, &query, &keys, &[31]).expect("distant PISA");
        assert!(selected.contains(&2), "selected={selected:?}");
        let local = super::super::ops::local_window(32, 2, 4);
        assert!(!local.sel[15 * 4..16 * 4].contains(&2));
    }

    #[test]
    fn test_tables() {
        let (mut cfg, query, keys, _) = fixture();
        cfg.sel_k = 4;
        let currents = [0, 3, 7, 15];
        let query = query[..4 * 2 * 2].to_vec();
        let table = pisa_table(cfg, &query, &keys, &currents).expect("PISA table");
        assert_eq!(table.q_blocks, 4);
        assert_eq!(table.rev_off.len(), 17);
        for (row, &count) in table.cnt.iter().enumerate() {
            let selected = &table.sel[row * 4..(row + 1) * 4];
            assert!(selected[..count as usize].windows(2).all(|w| w[0] < w[1]));
            assert!(selected[..count as usize].contains(&currents[row]));
            if currents[row] > 0 {
                assert!(selected[..count as usize].contains(&(currents[row] - 1)));
            }
            assert!(selected[..count as usize].contains(&0));
        }
    }
}
