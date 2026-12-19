use super::ops::PAD_LOGQ;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use semantics::bayes_op::model::HeadKind;
use semantics::real::Real;

#[derive(Clone, Copy)]
pub struct SplitRng(pub u64);

impl SplitRng {
    #[must_use]
    pub fn step(self) -> (Self, u64) {
        let st = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (Self(st), z ^ (z >> 31))
    }

    #[must_use]
    pub fn unit(self) -> (Self, f64) {
        let (nxt, raw) = self.step();
        let bits = (raw >> 11) as f64;
        (nxt, (bits + 0.5) / 9_007_199_254_740_992.0)
    }

    #[must_use]
    pub fn normal(self, std: f32) -> (Self, f32) {
        let (s1, u1_raw) = self.unit();
        let (s2, u2) = s1.unit();
        let u1 = u1_raw.max(1.0e-12);
        let r = Real::sqrt(-2.0 * Real::ln(u1));
        let th = core::f64::consts::TAU * u2;
        (s2, (r * Real::cos(th)) as f32 * std)
    }

    #[must_use]
    pub fn normals(mut self, len: usize, std: f32) -> (Self, Vec<f32>) {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let (nxt, v) = self.normal(std);
            self = nxt;
            out.push(v);
        }
        (self, out)
    }
}

/// Active candidate shortlist, uniform without-replacement Horvitz-Thompson
/// log-inclusion offsets (`0.0` for targets, `ln(want_neg / v_neg)` for
/// negatives), local target indices, and padded CSR scatter tables for one
/// batch.
#[derive(Clone, Debug, PartialEq)]
pub struct ShortlistBatch {
    pub cand_ids: Vec<u32>,
    pub log_q: Vec<f32>,
    pub local_labels: Vec<u32>,
    pub csr_uniq: Vec<u32>,
    pub csr_off: Vec<u32>,
    pub csr_cnt: Vec<u32>,
    pub csr_rows: Vec<u32>,
}

fn exact_shortlist(vocab: usize, labels: &[u32]) -> Result<ShortlistBatch, String> {
    for &y in labels {
        if (y as usize) >= vocab {
            return Err(format!("label {y} >= vocab {vocab}"));
        }
    }
    let cand_ids: Vec<u32> = (0..vocab as u32).collect();
    let csr_off: Vec<u32> = (0..vocab as u32).collect();
    Ok(ShortlistBatch {
        csr_uniq: cand_ids.clone(),
        cand_ids,
        log_q: vec![0.0f32; vocab],
        local_labels: labels.to_vec(),
        csr_rows: csr_off.clone(),
        csr_off,
        csr_cnt: vec![1u32; vocab],
    })
}

type TargetBatch = (Vec<u32>, Vec<u32>, Vec<u32>);

fn collect_targets(vocab: usize, s_cap: usize, labels: &[u32]) -> Result<TargetBatch, String> {
    let mut pos_in_cand = vec![u32::MAX; vocab];
    let mut cand_ids = Vec::with_capacity(s_cap);
    let mut local_labels = Vec::with_capacity(labels.len());
    for &y in labels {
        let yi = y as usize;
        if yi >= vocab {
            return Err(format!("label {y} >= vocab {vocab}"));
        }
        let loc = if pos_in_cand[yi] != u32::MAX {
            pos_in_cand[yi]
        } else {
            if cand_ids.len() >= s_cap {
                return Err(format!(
                    "unique batch targets exceed shortlist capacity {s_cap}"
                ));
            }
            let idx = cand_ids.len() as u32;
            pos_in_cand[yi] = idx;
            cand_ids.push(y);
            idx
        };
        local_labels.push(loc);
    }
    Ok((pos_in_cand, cand_ids, local_labels))
}

fn sample_negs(
    vocab: usize,
    want_neg: usize,
    v_neg: usize,
    seed: u64,
    pos_in_cand: &mut [u32],
    cand_ids: &mut Vec<u32>,
    log_q: &mut Vec<f32>,
) {
    if want_neg == 0 {
        return;
    }
    if want_neg >= v_neg {
        for (v, slot) in pos_in_cand.iter_mut().enumerate().take(vocab) {
            if *slot == u32::MAX {
                *slot = cand_ids.len() as u32;
                cand_ids.push(v as u32);
                log_q.push(0.0);
            }
        }
        return;
    }
    let lq = Real::ln((want_neg as f64) / (v_neg as f64)) as f32;
    let mut rng = SplitRng(seed ^ 0x6a09_e667_f3bc_c908);
    if want_neg.saturating_mul(2) <= v_neg {
        let mut picked = 0usize;
        while picked < want_neg {
            let (nrng, raw) = rng.step();
            rng = nrng;
            let v = (raw % (vocab as u64)) as usize;
            if pos_in_cand[v] == u32::MAX {
                pos_in_cand[v] = cand_ids.len() as u32;
                cand_ids.push(v as u32);
                log_q.push(lq);
                picked += 1;
            }
        }
    } else {
        let mut rem: Vec<u32> = (0..vocab)
            .filter(|&v| pos_in_cand[v] == u32::MAX)
            .map(|v| v as u32)
            .collect();
        for i in 0..want_neg {
            let (nrng, raw) = rng.step();
            rng = nrng;
            let j = i + ((raw % ((rem.len() - i) as u64)) as usize);
            rem.swap(i, j);
            cand_ids.push(rem[i]);
            log_q.push(lq);
        }
    }
}

fn pad_shortlist(
    s_cap: usize,
    mut cand_ids: Vec<u32>,
    mut log_q: Vec<f32>,
    local_labels: Vec<u32>,
) -> ShortlistBatch {
    let active_s = cand_ids.len();
    let mut csr_uniq = Vec::with_capacity(s_cap);
    let mut csr_off = Vec::with_capacity(s_cap);
    let mut csr_cnt = Vec::with_capacity(s_cap);
    let mut csr_rows = Vec::with_capacity(s_cap);
    for (i, &cid) in cand_ids.iter().enumerate() {
        csr_uniq.push(cid);
        csr_off.push(i as u32);
        csr_cnt.push(1);
        csr_rows.push(i as u32);
    }
    cand_ids.resize(s_cap, 0);
    log_q.resize(s_cap, PAD_LOGQ);
    csr_uniq.resize(s_cap, 0);
    csr_off.resize(s_cap, 0);
    csr_cnt.resize(s_cap, 0);
    csr_rows.resize(s_cap, active_s.saturating_sub(1) as u32);
    ShortlistBatch {
        cand_ids,
        log_q,
        local_labels,
        csr_uniq,
        csr_off,
        csr_cnt,
        csr_rows,
    }
}

/// Samples a `shortlist`-column active candidate table (`cand_ids: [S]`,
/// `log_q: [S]`, `local_labels: [T]`, and fixed-`S` zero-atomic CSR buffers)
/// by including all unique batch targets (`log_q = 0.0`) and drawing `want_neg`
/// uniform without-replacement negative classes with exact constant inclusion
/// offset `log_q = ln(want_neg / v_neg)` (no Gumbel variates are drawn).
pub fn sample_shortlist(
    head: HeadKind,
    labels: &[u32],
    shortlist: u32,
    seed: u64,
) -> Result<ShortlistBatch, String> {
    let (vocab, s_cap) = (head.out_dim() as usize, shortlist as usize);
    if vocab < 2 || s_cap == 0 || s_cap > vocab || labels.is_empty() {
        return Err(format!(
            "invalid sample_shortlist args: vocab={vocab} shortlist={shortlist} t={}",
            labels.len()
        ));
    }
    if matches!(head, HeadKind::ExactSoftmax { .. }) && s_cap == vocab {
        return exact_shortlist(vocab, labels);
    }
    let (mut pos_in_cand, mut cand_ids, local_labels) = collect_targets(vocab, s_cap, labels)?;
    let n_pos = cand_ids.len();
    let v_neg = vocab.saturating_sub(n_pos);
    let want_neg = match head {
        HeadKind::UniformNegs { negs, .. } => (negs as usize).min(s_cap.saturating_sub(n_pos)),
        _ => s_cap.saturating_sub(n_pos),
    }
    .min(v_neg);
    let mut log_q = vec![0.0f32; n_pos];
    sample_negs(
        vocab,
        want_neg,
        v_neg,
        seed,
        &mut pos_in_cand,
        &mut cand_ids,
        &mut log_q,
    );
    Ok(pad_shortlist(s_cap, cand_ids, log_q, local_labels))
}
