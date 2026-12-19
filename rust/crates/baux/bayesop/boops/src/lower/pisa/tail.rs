use alloc::vec;
use alloc::vec::Vec;

/// Per-chunk `O(chunk_rows)` PISA past-window token positions (`win_ids: [t]`,
/// `win_cnt: [t]`) and causal block-selection tables (`sel: [q_blocks, sel_k]`,
/// `cnt: [q_blocks]`) over the `[t, 2 * t]` KV window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WinPisa {
    pub win_ids: Vec<u32>,
    pub win_cnt: Vec<u32>,
    pub sel: Vec<u32>,
    pub cnt: Vec<u32>,
}

fn pick_past(past_total: u32, q_blocks: u32) -> Vec<u32> {
    let mut past_blks: Vec<u32> = Vec::with_capacity(q_blocks as usize);
    if past_total == 0 {
        return past_blks;
    }
    past_blks.push(0);
    if past_total > 1 && (past_blks.len() as u32) < q_blocks {
        past_blks.push(past_total - 1);
    }
    let want = q_blocks.min(past_total) as usize;
    if past_blks.len() < want {
        let stride = ((past_total as usize) / (want - past_blks.len() + 1)).max(1);
        let mut cursor = past_total as usize;
        while cursor > 0 && past_blks.len() < want {
            cursor = cursor.saturating_sub(stride);
            let cand = cursor as u32;
            if !past_blks.contains(&cand) {
                past_blks.push(cand);
            }
        }
        let mut b = past_total;
        while b > 0 && past_blks.len() < want {
            b -= 1;
            if !past_blks.contains(&b) {
                past_blks.push(b);
            }
        }
    }
    past_blks.sort_unstable();
    past_blks
}

pub(super) fn fill_win(past_blks: &[u32], chunk_rows: u32, bs: u32) -> (Vec<u32>, Vec<u32>) {
    let mut win_ids = vec![0u32; chunk_rows as usize];
    let mut win_cnt = vec![0u32; chunk_rows as usize];
    for (bi, &pblk) in past_blks.iter().enumerate() {
        let base_dst = (bi as u32) * bs;
        let base_pos = pblk * bs;
        for off in 0..bs {
            let at = (base_dst + off) as usize;
            if at < win_ids.len() {
                win_ids[at] = base_pos + off;
                win_cnt[at] = 1;
            }
        }
    }
    (win_ids, win_cnt)
}

fn stream_row(qb: u32, q_blocks: u32, valid_past: u32, past_quota: u32, sel_k: u32) -> Vec<u32> {
    let mut chosen: Vec<u32> = Vec::with_capacity(sel_k as usize);
    chosen.push(q_blocks + qb);
    if past_quota > 0 {
        chosen.push(0);
        let mut p = valid_past;
        while p > 0 && (chosen.len() as u32) < 1 + past_quota {
            p -= 1;
            if !chosen.contains(&p) {
                chosen.push(p);
            }
        }
    }
    let mut lb = qb;
    while lb > 0 && (chosen.len() as u32) < sel_k {
        lb -= 1;
        let wblk = q_blocks + lb;
        if !chosen.contains(&wblk) {
            chosen.push(wblk);
        }
    }
    let mut p = valid_past;
    while p > 0 && (chosen.len() as u32) < sel_k {
        p -= 1;
        if !chosen.contains(&p) {
            chosen.push(p);
        }
    }
    chosen.sort_unstable();
    chosen
}

/// Builds distinct past-chunk PISA anchor/landmark token indices in
/// `[0 .. chunk_idx * chunk_rows)` plus `[q_blocks, sel_k]` block tables over
/// the `2 * q_blocks` window (`0..q_blocks` = past PISA anchors,
/// `q_blocks..2*q_blocks` = current chunk).
#[must_use]
pub fn stream_pisa(chunk_idx: u32, chunk_rows: u32, bs: u32, sel_k: u32) -> WinPisa {
    let q_blocks = (chunk_rows / bs.max(1)).max(1);
    let past_blks = pick_past(chunk_idx.saturating_mul(q_blocks), q_blocks);
    let valid_past = past_blks.len() as u32;
    let (win_ids, win_cnt) = fill_win(&past_blks, chunk_rows, bs);

    let mut sel = vec![0u32; (q_blocks * sel_k) as usize];
    let mut cnt = Vec::with_capacity(q_blocks as usize);
    let past_quota = if valid_past > 0 && sel_k >= 2 {
        (sel_k / 2).max(1).min(valid_past)
    } else {
        0
    };
    for qb in 0..q_blocks {
        let chosen = stream_row(qb, q_blocks, valid_past, past_quota, sel_k);
        cnt.push(chosen.len() as u32);
        let row_off = (qb * sel_k) as usize;
        sel[row_off..row_off + chosen.len()].copy_from_slice(&chosen);
    }
    WinPisa {
        win_ids,
        win_cnt,
        sel,
        cnt,
    }
}
