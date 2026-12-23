use super::ops::build_boxes;
use super::pack::{QueryMeta, better_cand, score_shard};
use super::past::score_exact;
use super::tail::{WinPisa, fill_win, stream_pisa};
use alloc::vec;
use alloc::vec::Vec;

/// Maximum number of past KV blocks scored with exact brute-force block-mean
/// dot products under [`PisaRegime::Auto`] before switching to 2-level
/// hierarchical bounding-box pruning (`131,072` past tokens at `block_size =
/// 64`).
pub const PISA_EXACT: u32 = 2048;

/// Explicit scoring regime for PISA content routing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PisaRegime {
    /// Exact block-mean scan for `past_blocks <= PISA_EXACT`, switching to
    /// 2-level hierarchical bounding-box scoring above [`PISA_EXACT`].
    #[default]
    Auto,
    /// Always run exact brute-force block-mean scoring over all past blocks.
    Exact,
    /// Always run 2-level hierarchical bounding-box scoring (`build_boxes` +
    /// superblock pruning) regardless of `past_blocks`.
    Hier,
}

/// Resolves which scoring path [`PisaRegime::Auto`] executes for `past_blocks`.
#[must_use]
pub const fn pisa_regime(past_blocks: u32) -> PisaRegime {
    if past_blocks > PISA_EXACT {
        PisaRegime::Hier
    } else {
        PisaRegime::Exact
    }
}

#[derive(Clone, Copy)]
struct RouteCfg {
    qb_u: usize,
    past_u: usize,
    hd_u: usize,
    top_m: usize,
}

struct RowCtx<'a> {
    q_blocks: u32,
    sel_k: u32,
    valid_past: u32,
    past_quota: u32,
    local_span: u32,
    sink_win: u32,
    bnd_win: u32,
    g2w: &'a [u32],
}

fn cand_cmp(a: (f32, u32), b: (f32, u32)) -> core::cmp::Ordering {
    if better_cand(a.0, a.1, b.0, b.1) {
        core::cmp::Ordering::Less
    } else if better_cand(b.0, b.1, a.0, a.1) {
        core::cmp::Ordering::Greater
    } else {
        core::cmp::Ordering::Equal
    }
}

fn score_hier(
    q_blk: &[f32],
    k_blk: &[f32],
    cfg: RouteCfg,
    q_top: &mut [(f32, u32)],
    meta: &mut [QueryMeta],
) {
    #[cfg(not(target_arch = "wasm32"))]
    let nt = if cfg.qb_u >= 256 {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(4)
            .min(cfg.qb_u / 64)
            .max(1)
    } else {
        1
    };
    #[cfg(target_arch = "wasm32")]
    let nt = 1usize;

    let (sup_p, k_p, n_sup) = build_boxes(k_blk, cfg.past_u, cfg.hd_u, nt > 1);
    #[cfg(not(target_arch = "wasm32"))]
    if nt > 1 {
        let chunk_q = cfg.qb_u.div_ceil(nt);
        std::thread::scope(|sc| {
            let mut qt_rem = q_top;
            let mut mt_rem = meta;
            let mut q0 = 0usize;
            while q0 < cfg.qb_u {
                let take = chunk_q.min(cfg.qb_u - q0);
                let (qt_cur, qt_next) = qt_rem.split_at_mut(take * cfg.top_m);
                let (mt_cur, mt_next) = mt_rem.split_at_mut(take);
                qt_rem = qt_next;
                mt_rem = mt_next;
                let q_slice = &q_blk[q0 * cfg.hd_u..(q0 + take) * cfg.hd_u];
                let (sp, kp) = (&sup_p, &k_p);
                sc.spawn(move || {
                    score_shard(
                        q_slice, k_blk, sp, kp, n_sup, cfg.past_u, cfg.hd_u, cfg.top_m, qt_cur,
                        mt_cur,
                    );
                });
                q0 += take;
            }
        });
        return;
    }
    score_shard(
        q_blk, k_blk, &sup_p, &k_p, n_sup, cfg.past_u, cfg.hd_u, cfg.top_m, q_top, meta,
    );
}

fn run_scores(
    q_blk: &[f32],
    k_blk: &[f32],
    cfg: RouteCfg,
    regime: PisaRegime,
) -> (Vec<(f32, u32)>, Vec<QueryMeta>) {
    let mut q_top = vec![(f32::NEG_INFINITY, u32::MAX); cfg.qb_u * cfg.top_m];
    let mut meta = vec![QueryMeta::empty(); cfg.qb_u];
    let resolved = match regime {
        PisaRegime::Auto => pisa_regime(cfg.past_u as u32),
        explicit => explicit,
    };
    if matches!(resolved, PisaRegime::Hier) {
        score_hier(q_blk, k_blk, cfg, &mut q_top, &mut meta);
    } else {
        score_exact(
            q_blk, k_blk, cfg.qb_u, cfg.past_u, cfg.hd_u, cfg.top_m, &mut q_top, &mut meta,
        );
    }
    (q_top, meta)
}

fn sort_scores(
    q_top: &mut [(f32, u32)],
    meta: &[QueryMeta],
    cfg: RouteCfg,
) -> (Vec<usize>, Vec<f32>) {
    let mut q_len = vec![0usize; cfg.qb_u];
    let mut q_mean = vec![0.0f32; cfg.qb_u];
    for qb in 0..cfg.qb_u {
        let len = meta[qb].len;
        q_len[qb] = len;
        let row = &mut q_top[qb * cfg.top_m..qb * cfg.top_m + len];
        row.sort_unstable_by(|&a, &b| cand_cmp(a, b));
        q_mean[qb] = if meta[qb].eval > 0 {
            meta[qb].sum / (meta[qb].eval as f32)
        } else {
            0.0
        };
    }
    (q_len, q_mean)
}

fn rank_past(
    q_top: &[(f32, u32)],
    q_len: &[usize],
    q_mean: &[f32],
    cfg: RouteCfg,
) -> (Vec<u32>, Vec<u32>) {
    let mut best_r0 = vec![f32::NEG_INFINITY; cfg.past_u];
    let mut best_any = vec![f32::NEG_INFINITY; cfg.past_u];
    let mut r0_ids: Vec<u32> = Vec::with_capacity(cfg.qb_u);
    let mut any_ids: Vec<u32> = Vec::with_capacity(cfg.qb_u.saturating_mul(2).min(cfg.past_u));

    for qb in 0..cfg.qb_u {
        let row = &q_top[qb * cfg.top_m..qb * cfg.top_m + q_len[qb]];
        let mean = q_mean[qb];
        for (rank, &(sc, p)) in row.iter().enumerate() {
            let pi = p as usize;
            if rank == 0 {
                let margin = sc - mean;
                if best_r0[pi] == f32::NEG_INFINITY {
                    r0_ids.push(p);
                }
                if margin > best_r0[pi] {
                    best_r0[pi] = margin;
                }
            }
            if best_any[pi] == f32::NEG_INFINITY {
                any_ids.push(p);
            }
            if sc > best_any[pi] {
                best_any[pi] = sc;
            }
        }
    }

    r0_ids.sort_unstable_by(|&a, &b| {
        let (ma, mb) = (best_r0[a as usize], best_r0[b as usize]);
        if ma > mb {
            core::cmp::Ordering::Less
        } else if ma < mb {
            core::cmp::Ordering::Greater
        } else if better_cand(best_any[a as usize], a, best_any[b as usize], b) {
            core::cmp::Ordering::Less
        } else {
            core::cmp::Ordering::Greater
        }
    });
    any_ids
        .sort_unstable_by(|&a, &b| cand_cmp((best_any[a as usize], a), (best_any[b as usize], b)));
    (r0_ids, any_ids)
}

fn fill_ids(ids: &[u32], in_win: &mut [bool], past_blks: &mut Vec<u32>, want: usize) {
    for &p in ids {
        if past_blks.len() >= want {
            break;
        }
        if !in_win[p as usize] {
            in_win[p as usize] = true;
            past_blks.push(p);
        }
    }
}

fn pack_stride(past_u: usize, in_win: &mut [bool], past_blks: &mut Vec<u32>, want: usize) {
    if past_blks.len() >= want {
        return;
    }
    let stride = (past_u / (want - past_blks.len() + 1)).max(1);
    let mut cursor = past_u;
    while cursor > 0 && past_blks.len() < want {
        cursor = cursor.saturating_sub(stride);
        if !in_win[cursor] {
            in_win[cursor] = true;
            past_blks.push(cursor as u32);
        }
    }
    let mut b = past_u;
    while b > 0 && past_blks.len() < want {
        b -= 1;
        if !in_win[b] {
            in_win[b] = true;
            past_blks.push(b as u32);
        }
    }
}

fn pack_window(
    q_top: &[(f32, u32)],
    q_len: &[usize],
    q_mean: &[f32],
    cfg: RouteCfg,
    want: usize,
) -> Vec<u32> {
    let mut past_blks: Vec<u32> = Vec::with_capacity(want);
    if cfg.past_u <= want {
        past_blks.extend(0..cfg.past_u as u32);
        return past_blks;
    }
    let mut in_win = vec![false; cfg.past_u];
    past_blks.push(0);
    in_win[0] = true;
    if cfg.past_u > 1 && past_blks.len() < want {
        let last = (cfg.past_u - 1) as u32;
        past_blks.push(last);
        in_win[last as usize] = true;
    }
    let (r0_ids, any_ids) = rank_past(q_top, q_len, q_mean, cfg);
    fill_ids(&r0_ids, &mut in_win, &mut past_blks, want);
    if past_blks.len() < want {
        fill_ids(&any_ids, &mut in_win, &mut past_blks, want);
    }
    pack_stride(cfg.past_u, &mut in_win, &mut past_blks, want);
    past_blks.sort_unstable();
    past_blks
}

fn push_ranked(chosen: &mut Vec<u32>, row: &[(f32, u32)], g2w: &[u32], limit: u32) {
    for &(_, p) in row {
        if (chosen.len() as u32) >= limit {
            break;
        }
        let wi = g2w[p as usize];
        if wi != u32::MAX && !chosen.contains(&wi) {
            chosen.push(wi);
        }
    }
}

fn route_past(chosen: &mut Vec<u32>, qb: u32, row: &[(f32, u32)], rc: &RowCtx<'_>) {
    if (chosen.len() as u32) >= rc.sel_k || rc.past_quota == 0 {
        return;
    }
    if qb < rc.local_span {
        let before = chosen.len();
        push_ranked(chosen, row, rc.g2w, (before as u32) + 1);
        let added_top = chosen.len() > before;
        if (chosen.len() as u32) < rc.sel_k
            && rc.bnd_win != u32::MAX
            && !chosen.contains(&rc.bnd_win)
        {
            chosen.push(rc.bnd_win);
        }
        if added_top || (chosen.len() as u32) < rc.sel_k {
            push_ranked(chosen, row, rc.g2w, rc.sel_k);
        }
    } else {
        push_ranked(chosen, row, rc.g2w, rc.sel_k);
    }
}

fn route_row(chosen: &mut Vec<u32>, qb: u32, row: &[(f32, u32)], rc: &RowCtx<'_>) {
    chosen.clear();
    if rc.sel_k == 0 {
        return;
    }
    let n_local = (qb + 1).min(rc.local_span.max(1));
    let start_lb = qb + 1 - n_local;
    for lb in start_lb..=qb {
        chosen.push(rc.q_blocks + lb);
    }
    route_past(chosen, qb, row, rc);
    if (chosen.len() as u32) < rc.sel_k && rc.sink_win != u32::MAX && !chosen.contains(&rc.sink_win)
    {
        chosen.push(rc.sink_win);
    }
    if (chosen.len() as u32) < rc.sel_k && rc.bnd_win != u32::MAX && !chosen.contains(&rc.bnd_win) {
        chosen.push(rc.bnd_win);
    }
    let mut p = rc.valid_past;
    while p > 0 && (chosen.len() as u32) < rc.sel_k {
        p -= 1;
        if !chosen.contains(&p) {
            chosen.push(p);
        }
    }
    let mut lb = start_lb;
    while lb > 0 && (chosen.len() as u32) < rc.sel_k {
        lb -= 1;
        let wblk = rc.q_blocks + lb;
        if !chosen.contains(&wblk) {
            chosen.push(wblk);
        }
    }
    chosen.sort_unstable();
}

fn build_sel(
    q_top: &[(f32, u32)],
    q_len: &[usize],
    past_blks: &[u32],
    cfg: RouteCfg,
    q_blocks: u32,
    sel_k: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut g2w = vec![u32::MAX; cfg.past_u];
    for (bi, &pblk) in past_blks.iter().enumerate() {
        g2w[pblk as usize] = bi as u32;
    }
    let valid_past = past_blks.len() as u32;
    let past_quota = if valid_past > 0 && sel_k >= 2 {
        (sel_k / 4).max(2).min(sel_k / 2).min(valid_past)
    } else {
        0
    };
    let rc = RowCtx {
        q_blocks,
        sel_k,
        valid_past,
        past_quota,
        local_span: sel_k.saturating_sub(past_quota),
        sink_win: g2w[0],
        bnd_win: g2w[cfg.past_u - 1],
        g2w: &g2w,
    };

    let mut sel = vec![0u32; (q_blocks * sel_k) as usize];
    let mut cnt = Vec::with_capacity(cfg.qb_u);
    let mut chosen = Vec::with_capacity(sel_k as usize);
    for qb in 0..q_blocks {
        let qbu = qb as usize;
        let row = &q_top[qbu * cfg.top_m..qbu * cfg.top_m + q_len[qbu]];
        route_row(&mut chosen, qb, row, &rc);
        cnt.push(chosen.len() as u32);
        let row_off = (qb * sel_k) as usize;
        sel[row_off..row_off + chosen.len()].copy_from_slice(&chosen);
    }
    (sel, cnt)
}

/// Content-routed 2-level hierarchical PISA block selector producing exact
/// `O(chunk_rows)` past-window indices (`win_ids`, `win_cnt`) and causal
/// per-query-block tables (`sel: [q_blocks, sel_k]`, `cnt: [q_blocks]`).
///
/// - When `past_total == 0` (chunk 0): identical causal local selection.
/// - When `past_total > 0`: scores past blocks by `Q_blk[qb] . K_blk[p]` using
///   an exact tiled leaf scan for `past_total <= 2048` and a 2-level
///   hierarchical superblock pre-filter (`fanout = 128`, `sel_super = 4`, Quest
///   min-max admissible upper bound, Tang et al. ICML 2024 arXiv:2406.10774)
///   with superblock-grouped `4 x 16` FMA tiles for `past_total > 2048`.
/// - Preserves local causal context via `past_quota = (sel_k /
///   4).max(2).min(sel_k / 2).min(valid_past)`, always packs sink block `0` and
///   immediate boundary `past_total - 1` into `win_ids`, and guarantees
///   distinct active `win_ids` `< chunk_idx * chunk_rows`, causal deduplicated
///   `sel < 2 * q_blocks`, self-block inclusion `q_blocks + qb`, and `cnt[qb]
///   <= sel_k`.
/// CPU-side Quest (`[TZZ+24]`) min-max superblock routing on Visit-0 mean
/// summaries (distinct from per-token binary-tree PISA `[TQP+26]`).
#[must_use]
pub fn quest_route(
    q_blk: &[f32],
    k_blk: &[f32],
    chunk_idx: u32,
    chunk_rows: u32,
    bs: u32,
    sel_k: u32,
    hd: u32,
) -> WinPisa {
    content_regime(
        PisaRegime::Auto,
        q_blk,
        k_blk,
        chunk_idx,
        chunk_rows,
        bs,
        sel_k,
        hd,
    )
}

/// Content-routed PISA block selector with an explicit [`PisaRegime`]
/// (`Auto`, `Exact`, or `Hier`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn content_regime(
    regime: PisaRegime,
    q_blk: &[f32],
    k_blk: &[f32],
    chunk_idx: u32,
    chunk_rows: u32,
    bs: u32,
    sel_k: u32,
    hd: u32,
) -> WinPisa {
    let bs = bs.max(1);
    let q_blocks = (chunk_rows / bs).max(1);
    let (qb_u, hd_u) = (q_blocks as usize, hd as usize);
    let raw_past = chunk_idx.saturating_mul(q_blocks);
    if raw_past == 0 {
        return stream_pisa(0, chunk_rows, bs, sel_k);
    }
    if hd_u == 0 || q_blk.len() < qb_u.saturating_mul(hd_u) {
        return stream_pisa(chunk_idx, chunk_rows, bs, sel_k);
    }
    let past_total = raw_past.min((k_blk.len() / hd_u) as u32);
    if past_total == 0 {
        return stream_pisa(0, chunk_rows, bs, sel_k);
    }

    let want = q_blocks.min(past_total) as usize;
    let cfg = RouteCfg {
        qb_u,
        past_u: past_total as usize,
        hd_u,
        top_m: (sel_k as usize).min(want).max(1),
    };
    let (mut q_top, meta) = run_scores(q_blk, k_blk, cfg, regime);
    let (q_len, q_mean) = sort_scores(&mut q_top, &meta, cfg);
    let past_blks = pack_window(&q_top, &q_len, &q_mean, cfg, want);
    let (win_ids, win_cnt) = fill_win(&past_blks, chunk_rows, bs);
    let (sel, cnt) = build_sel(&q_top, &q_len, &past_blks, cfg, q_blocks, sel_k);
    WinPisa {
        win_ids,
        win_cnt,
        sel,
        cnt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pisaregime() {
        assert_eq!(pisa_regime(0), PisaRegime::Exact);
        assert_eq!(pisa_regime(PISA_EXACT), PisaRegime::Exact);
        assert_eq!(pisa_regime(PISA_EXACT + 1), PisaRegime::Hier);

        let (chunk_rows, bs, sel_k, hd) = (64u32, 16u32, 4u32, 8u32);
        let q_blocks = chunk_rows / bs;
        let past_blocks = 16u32;
        let q_blk: Vec<f32> = (0..(q_blocks * hd) as usize)
            .map(|i| ((i % 7) as f32) * 0.25 - 0.5)
            .collect();
        let k_blk: Vec<f32> = (0..(past_blocks * hd) as usize)
            .map(|i| (((i * 3 + 1) % 11) as f32) * 0.2 - 0.8)
            .collect();
        let auto = quest_route(&q_blk, &k_blk, 4, chunk_rows, bs, sel_k, hd);
        let exact = content_regime(
            PisaRegime::Exact,
            &q_blk,
            &k_blk,
            4,
            chunk_rows,
            bs,
            sel_k,
            hd,
        );
        let hier = content_regime(
            PisaRegime::Hier,
            &q_blk,
            &k_blk,
            4,
            chunk_rows,
            bs,
            sel_k,
            hd,
        );
        assert_eq!(auto, exact);
        assert_eq!(hier.win_ids.len(), exact.win_ids.len());
        assert_eq!(hier.cnt.len(), q_blocks as usize);
        for qb in 0..q_blocks as usize {
            assert!(hier.cnt[qb] > 0 && hier.cnt[qb] <= sel_k);
        }
    }
}
