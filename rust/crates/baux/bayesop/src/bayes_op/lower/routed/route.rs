//! Capacity-safe Top-K MoE expert routing and tile packing (`RouteBatch`,
//! `build_route`).

use alloc::vec;
use alloc::vec::Vec;

/// Packed Top-K MoE expert routing & capacity-aligned tile tables for one
/// chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteBatch {
    pub off: Vec<u32>,
    pub tok: Vec<u32>,
    pub weights: Vec<f32>,
    pub tok_slots: Vec<u32>,
    pub x_tidx: Vec<u32>,
    pub r_tidx: Vec<u32>,
    pub t_msk: Vec<f32>,
}

fn pick_expert(
    h_base: usize,
    m: usize,
    e_cnt: usize,
    cap_u: usize,
    picked: &[usize],
    exp_counts: &[usize],
) -> usize {
    let mut cand = (h_base.wrapping_add(m.wrapping_mul(7919))) % e_cnt;
    for step in 0..e_cnt {
        let probe = (cand + step) % e_cnt;
        if !picked.contains(&probe) && exp_counts[probe] < cap_u {
            cand = probe;
            break;
        }
    }
    if picked.contains(&cand) || exp_counts[cand] >= cap_u {
        let mut best = 0usize;
        let mut best_c = usize::MAX;
        for (e, &cnt) in exp_counts.iter().enumerate() {
            if !picked.contains(&e) && cnt < best_c {
                best = e;
                best_c = cnt;
            }
        }
        cand = best;
    }
    cand
}

fn assign_toks(
    tokens: &[u32],
    e_cnt: usize,
    k_cnt: usize,
    cap_u: usize,
    layer: u32,
) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let r_cnt = tokens.len() * k_cnt;
    let mut exp_counts = vec![0usize; e_cnt];
    let mut assign_exp = vec![0usize; r_cnt];
    let mut assign_w = vec![0.0f32; r_cnt];
    let mut picked = Vec::with_capacity(k_cnt);
    let mut raw_w = Vec::with_capacity(k_cnt);

    for (row, &tok_id) in tokens.iter().enumerate() {
        picked.clear();
        raw_w.clear();
        let mut w_sum = 0.0f32;
        let h_base = (tok_id as usize)
            .wrapping_mul(2654435761)
            .wrapping_add(row.wrapping_mul(40503))
            .wrapping_add((layer as usize).wrapping_mul(97));

        for m in 0..k_cnt {
            let cand = pick_expert(h_base, m, e_cnt, cap_u, &picked, &exp_counts);
            exp_counts[cand] += 1;
            picked.push(cand);
            let score = 1.0f32 / (1.0f32 + 0.35f32 * (m as f32));
            raw_w.push(score);
            w_sum += score;
        }

        let inv = 1.0f32 / w_sum.max(1.0e-6);
        for m in 0..k_cnt {
            assign_exp[row * k_cnt + m] = picked[m];
            assign_w[row * k_cnt + m] = raw_w[m] * inv;
        }
    }
    (exp_counts, assign_exp, assign_w)
}

fn pack_csr(
    t: usize,
    e_cnt: usize,
    k_cnt: usize,
    exp_counts: &[usize],
    assign_exp: &[usize],
    assign_w: &[f32],
) -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<u32>) {
    let r_cnt = t * k_cnt;
    let mut off = vec![0u32; e_cnt + 1];
    for e in 0..e_cnt {
        off[e + 1] = off[e] + (exp_counts[e] as u32);
    }

    let mut cur = off[..e_cnt].to_vec();
    let mut tok = vec![0u32; r_cnt];
    let mut weights = vec![0.0f32; r_cnt];
    let mut tok_slots = vec![0u32; r_cnt];

    for row in 0..t {
        for m in 0..k_cnt {
            let idx = row * k_cnt + m;
            let e = assign_exp[idx];
            let slot = cur[e] as usize;
            cur[e] += 1;
            tok[slot] = row as u32;
            weights[slot] = assign_w[idx];
            tok_slots[idx] = slot as u32;
        }
    }
    (off, tok, weights, tok_slots)
}

fn pack_tiles(
    e_cnt: usize,
    cap_u: usize,
    off: &[u32],
    tok: &[u32],
) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let ec = e_cnt * cap_u;
    let mut x_tidx = vec![0u32; ec];
    let mut r_tidx = vec![0u32; ec];
    let mut t_msk = vec![0.0f32; ec];
    for e in 0..e_cnt {
        let st = off[e] as usize;
        let en = off[e + 1] as usize;
        let cnt = (en - st).min(cap_u);
        for l in 0..cnt {
            let at = e * cap_u + l;
            let p = st + l;
            r_tidx[at] = p as u32;
            x_tidx[at] = tok[p];
            t_msk[at] = 1.0;
        }
    }
    (x_tidx, r_tidx, t_msk)
}

/// Computes capacity-safe Top-K expert assignments (`0` dropped tokens) and CSR
/// expert offsets for `Pattern::RaggedGemm` + `exp_tile` weight cross-moments.
#[must_use]
pub fn build_route(tokens: &[u32], experts: u32, top_k: u32, cap: u32, layer: u32) -> RouteBatch {
    let t = tokens.len();
    let e_cnt = experts.max(1) as usize;
    let k_cnt = (top_k.max(1) as usize).min(e_cnt);
    let r_cnt = t * k_cnt;
    let cap_u = (cap as usize).max(r_cnt.div_ceil(e_cnt));

    let (exp_counts, assign_exp, assign_w) = assign_toks(tokens, e_cnt, k_cnt, cap_u, layer);
    let (off, tok, weights, tok_slots) =
        pack_csr(t, e_cnt, k_cnt, &exp_counts, &assign_exp, &assign_w);
    let (x_tidx, r_tidx, t_msk) = pack_tiles(e_cnt, cap_u, &off, &tok);

    RouteBatch {
        off,
        tok,
        weights,
        tok_slots,
        x_tidx,
        r_tidx,
        t_msk,
    }
}

/// Expert capacity per tile `ceil(2 * routed_rows / E)` clamped to `[1, R]`,
/// keeping `E * cap = O(chunk_rows)` independent of total expert count `E`.
#[must_use]
pub(crate) const fn expert_cap(routed_rows: u32, experts: u32) -> u32 {
    let e = if experts == 0 { 1 } else { experts };
    let base = routed_rows.div_ceil(e).saturating_mul(2);
    if base > routed_rows {
        routed_rows
    } else if base == 0 {
        1
    } else {
        base
    }
}
