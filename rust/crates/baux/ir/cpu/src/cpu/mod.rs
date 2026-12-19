//! Exact `#![no_std]` CPU reference evaluator, Rust emitter, and Lean 4
//! `TensorIr` exporter for `KernelSpec`.
//!
//! The evaluator is the semantic oracle for the other backends: sequential
//! `f32` accumulation in a fixed order, math through `Real` (no `std`).
//! `ToF16` is the identity here. Buffers are indexed by spec buffer position:
//! `bufs[i]` holds `F32` buffers, `u32_bufs[i]` holds `U32`/`I32` buffers; the
//! unused entry of each pair is empty.

mod attn;
mod dense;
mod eval;
mod gemm;
mod kernel;
mod lean;
mod mhc;
mod pull;
mod rust_emit;
mod rust_expr;
mod spd;
#[cfg(test)]
mod zaya_tests;

pub use kernel::eval_kernel;
pub use lean::emit_lean;
pub use rust_emit::emit_rust;

#[cfg(test)]
mod tests {
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;

    use super::super::ops;
    use super::super::uop::{Dim, KernelSpec, Pattern, ReduceOp, Shape, TileSchedule};
    use super::*;
    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-4 * (1.0 + b.abs())
    }

    fn run(
        spec: &KernelSpec,
        env: &[(&str, u32)],
        sc: &[f32],
        f: Vec<Vec<f32>>,
        u: Vec<Vec<u32>>,
    ) -> Vec<Vec<f32>> {
        let mut f = f;
        eval_kernel(spec, env, sc, &mut f, &u).unwrap();
        f
    }

    fn ramp(n: usize, a: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + 3) % 11) as f32 * a - 0.4)
            .collect()
    }

    fn none(n: usize) -> Vec<Vec<u32>> {
        vec![Vec::new(); n]
    }

    #[test]
    fn canonical_valid() {
        let ops = ops::canonical_ops();
        assert!(ops.len() >= 17);
        for k in &ops {
            k.validate().unwrap();
            let c = k.contract();
            assert_eq!(c.name, k.name);
            assert_eq!(c.slots.len(), k.bufs.len());
        }
    }

    #[test]
    fn axpby_matches() {
        let (m, n) = (3usize, 5usize);
        let (x, y) = (ramp(m * n, 0.3), ramp(m * n, 0.1));
        let out = run(
            &ops::axpby(),
            &[("m", 3), ("n", 5)],
            &[2.0, -0.5, 0.25],
            vec![x.clone(), y.clone(), vec![0.0; m * n]],
            none(3),
        );
        for r in 0..m {
            for c in 0..n {
                let i = r * n + c;
                let d = if r == c { 0.25 } else { 0.0 };
                assert!(close(out[2][i], 2.0 * x[i] - 0.5 * y[i] + d));
            }
        }
    }

    #[test]
    fn mixed_repr() {
        // Dim identity and resolution are by declared name: a spec whose
        // buffer shapes use Sym encoding against Var pattern dims (and a
        // reversed env) must evaluate identically to the canonical spec.
        let (m, n) = (3usize, 5usize);
        let (x, y) = (ramp(m * n, 0.3), ramp(m * n, 0.1));
        let env = [("n", n as u32), ("m", m as u32)];
        let want = run(
            &ops::axpby(),
            &env,
            &[2.0, -0.5, 0.25],
            vec![x.clone(), y.clone(), vec![0.0; m * n]],
            none(3),
        );
        let mut spec = ops::axpby();
        spec.bufs[0].shape = Shape::Mat(Dim::Sym("m"), Dim::Sym("n"));
        spec.bufs[2].shape = Shape::Mat(Dim::Sym("m"), Dim::Sym("n"));
        spec.validate().expect("mixed spec valid");
        let got = run(
            &spec,
            &env,
            &[2.0, -0.5, 0.25],
            vec![x, y, vec![0.0; m * n]],
            none(3),
        );
        for i in 0..m * n {
            assert!(close(got[2][i], want[2][i]), "mixed repr mismatch at {i}");
        }

        // RowReduce store path: Vec(Sym) output shape vs Var pattern dims
        // exercises slot()/is_col identity through the canonical name.
        let (ht, hd) = (3usize, 4usize);
        let (o, d) = (ramp(ht * hd, 0.2), ramp(ht * hd, 0.15));
        let env2 = [("hd", hd as u32), ("ht", ht as u32)];
        let base = run(
            &ops::flash_dot(),
            &env2,
            &[],
            vec![o.clone(), d.clone(), vec![0.0; ht]],
            none(3),
        );
        let mut spec = ops::flash_dot();
        spec.bufs[2].shape = Shape::Vec(Dim::Sym("ht"));
        spec.validate().expect("mixed flash_dot valid");
        let mixed = run(&spec, &env2, &[], vec![o, d, vec![0.0; ht]], none(3));
        for r in 0..ht {
            assert!(close(mixed[2][r], base[2][r]), "mixed dot mismatch at {r}");
        }
    }

    #[test]
    fn segment_ref() {
        let x = ramp(11, 0.3);
        let off = vec![0u32, 3, 3, 7, 11];
        let env = [
            ("segments", 4u32),
            ("segments_p1", 5u32),
            ("lane", 4u32),
            ("total", 11u32),
        ];
        let run_seg = |op: ReduceOp| {
            run(
                &ops::segment_reduce(op),
                &env,
                &[],
                vec![x.clone(), vec![], vec![0.0; 4]],
                vec![vec![], off.clone(), vec![]],
            )
        };
        let sums = run_seg(ReduceOp::Sum);
        let maxs = run_seg(ReduceOp::Max);
        for s in 0..4 {
            let (lo, hi) = (off[s] as usize, off[s + 1] as usize);
            let (mut want_sum, mut want_max) = (0.0f32, f32::NEG_INFINITY);
            for i in lo..hi {
                want_sum += x[i];
                want_max = want_max.max(x[i]);
            }
            assert!(close(sums[2][s], want_sum), "segment_sum {s}");
            if hi > lo {
                assert!(close(maxs[2][s], want_max), "segment_max {s}");
            } else {
                assert_eq!(maxs[2][s], f32::NEG_INFINITY, "empty segment_max {s}");
            }
        }
    }

    #[test]
    fn scan_ref() {
        let (nr, nt, nl) = (2usize, 5usize, 3usize);
        let env = [
            ("rows", nr as u32),
            ("steps", nt as u32),
            ("lane", nl as u32),
        ];
        let a = ramp(nr * nt * nl, 0.05);
        let b = ramp(nr * nt * nl, 0.11);
        let h0 = ramp(nr * nl, 0.07);
        let out = run(
            &ops::scan_lin(),
            &env,
            &[],
            vec![a.clone(), b.clone(), h0.clone(), vec![0.0; nr * nt * nl]],
            none(4),
        );
        for r in 0..nr {
            let mut h: Vec<f32> = (0..nl).map(|l| h0[r * nl + l]).collect();
            for t in 0..nt {
                let base = (r * nt + t) * nl;
                for l in 0..nl {
                    h[l] = a[base + l] * h[l] + b[base + l];
                    assert!(
                        close(out[3][base + l], h[l]),
                        "scan mismatch r={r} t={t} l={l}"
                    );
                }
            }
        }
        // a = 1 degenerates to cumulative sum from h0.
        let ones = vec![1.0f32; nr * nt * nl];
        let cum = run(
            &ops::scan_lin(),
            &env,
            &[],
            vec![ones, b.clone(), h0.clone(), vec![0.0; nr * nt * nl]],
            none(4),
        );
        for r in 0..nr {
            let mut h: Vec<f32> = (0..nl).map(|l| h0[r * nl + l]).collect();
            for t in 0..nt {
                let base = (r * nt + t) * nl;
                for l in 0..nl {
                    h[l] += b[base + l];
                    assert!(close(cum[3][base + l], h[l]), "cumsum mismatch");
                }
            }
        }
    }

    #[test]
    fn diffembed_ref() {
        let (rows, width, vocab) = (3usize, 8usize, 11usize);
        let env = [
            ("rows", rows as u32),
            ("width", width as u32),
            ("vocab", vocab as u32),
        ];
        let toks = vec![5u32, u32::MAX, 9];
        let alpha = vec![0.7f32, 0.0, 1.0];
        let wemb = ramp(vocab * width, 0.2);
        let mask = ramp(width, 0.13);
        let tmp = run(
            &ops::diff_blend(),
            &env,
            &[],
            vec![
                vec![],
                alpha.clone(),
                wemb.clone(),
                mask.clone(),
                vec![0.0; rows * width],
            ],
            vec![toks.clone(), vec![], vec![], vec![], vec![]],
        );
        let mut want_tmp = vec![0.0f32; rows * width];
        for r in 0..rows {
            for l in 0..width {
                let wv = if toks[r] == u32::MAX {
                    0.0
                } else {
                    wemb[(toks[r] as usize) * width + l]
                };
                want_tmp[r * width + l] = alpha[r] * wv + (1.0 - alpha[r]) * mask[l];
            }
        }
        for i in 0..rows * width {
            assert!(close(tmp[4][i], want_tmp[i]), "blend {i}");
        }
        let env2 = [("rows", rows as u32), ("width", width as u32)];
        let scaled = run(
            &ops::diff_scale(),
            &env2,
            &[],
            vec![want_tmp.clone(), alpha.clone(), vec![0.0; rows]],
            none(3),
        );
        let mut want_scale = vec![1.0f32; rows];
        for r in 0..rows {
            let ss: f32 = (0..width).map(|l| want_tmp[r * width + l].powi(2)).sum();
            if alpha[r] > 0.0 && alpha[r] < 1.0 {
                want_scale[r] = 0.02 / (ss / width as f32 + 1.0e-6).sqrt();
            }
        }
        for r in 0..rows {
            assert!(close(scaled[2][r], want_scale[r]), "scale {r}");
        }
        let fin = run(
            &ops::diff_apply(),
            &env2,
            &[],
            vec![
                want_tmp.clone(),
                want_scale.clone(),
                vec![0.0; rows * width],
            ],
            none(3),
        );
        for i in 0..rows * width {
            let r = i / width;
            assert!(close(fin[2][i], want_tmp[i] * want_scale[r]), "apply {i}");
        }
    }

    #[test]
    fn diffsample_ref() {
        use super::super::bo;
        let (rows, vocab) = (2usize, 16usize);
        let env = [("rows", rows as u32), ("vocab", vocab as u32)];
        let logits = ramp(rows * vocab, 0.19);
        let uniform = |row: usize, tok: usize, seed: u64| -> f32 {
            let mut hash = seed ^ ((3u64 + row as u64) << 32) ^ tok as u64;
            hash = (hash ^ (hash >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            hash ^= hash >> 31;
            ((hash >> 41) as f32 + 0.5) / 8388608.0
        };
        let noise: Vec<f32> = (0..rows * vocab)
            .map(|i| uniform(i / vocab, i % vocab, 4242))
            .collect();
        let gumbel = |u: f32| -(-u.ln()).ln();
        let maxb = run(
            &ops::diff_max(),
            &env,
            &[],
            vec![logits.clone(), vec![0.0; rows]],
            none(2),
        );
        for r in 0..rows {
            let want = (0..vocab)
                .map(|v| logits[r * vocab + v])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(close(maxb[1][r], want), "max {r}");
        }
        let temp = 0.7f32;
        let score = run(
            &ops::diff_score(),
            &env,
            &[temp],
            vec![
                logits.clone(),
                maxb[1].clone(),
                noise.clone(),
                vec![0.0; rows * vocab],
            ],
            none(4),
        );
        let mut picks = vec![0.0f32; rows];
        for r in 0..rows {
            let mut best = f32::NEG_INFINITY;
            let mut bi = 0usize;
            for v in 0..vocab {
                let s = (logits[r * vocab + v] - maxb[1][r]) / temp + gumbel(noise[r * vocab + v]);
                assert!(close(score[3][r * vocab + v], s), "score {r} {v}");
                if s > best || (s == best && v < bi) {
                    best = s;
                    bi = v;
                }
            }
            picks[r] = bi as f32;
        }
        let envk = [("rows", rows as u32), ("cols", vocab as u32), ("k", 1u32)];
        let picked = run(
            &bo::bo_topk(true),
            &envk,
            &[],
            vec![score[3].clone(), vec![0.0; rows], vec![0.0; rows]],
            none(3),
        );
        for r in 0..rows {
            assert_eq!(picked[2][r], picks[r], "pick {r}");
        }
        let total = run(
            &ops::diff_sum(),
            &env,
            &[temp],
            vec![logits.clone(), maxb[1].clone(), vec![0.0; rows]],
            none(3),
        );
        let prob = run(
            &ops::diff_prob(),
            &env,
            &[temp],
            vec![
                logits.clone(),
                maxb[1].clone(),
                total[2].clone(),
                picked[2].clone(),
                vec![0.0; rows],
            ],
            none(5),
        );
        for r in 0..rows {
            let mx = maxb[1][r];
            let want_total: f32 = (0..vocab)
                .map(|v| ((logits[r * vocab + v] - mx) / temp).exp())
                .sum();
            assert!(close(total[2][r], want_total), "total {r}");
            let ch = picks[r] as usize;
            let want_p = ((logits[r * vocab + ch] - mx) / temp).exp() / want_total;
            assert!(close(prob[4][r], want_p), "prob {r}");
        }
        let score0 = run(
            &ops::diff_score(),
            &env,
            &[0.0],
            vec![
                logits.clone(),
                maxb[1].clone(),
                noise.clone(),
                vec![0.0; rows * vocab],
            ],
            none(4),
        );
        for i in 0..rows * vocab {
            assert!(close(score0[3][i], logits[i]), "greedy score {i}");
        }
        let prob0 = run(
            &ops::diff_prob(),
            &env,
            &[0.0],
            vec![
                logits.clone(),
                maxb[1].clone(),
                total[2].clone(),
                picks.clone(),
                vec![0.0; rows],
            ],
            none(5),
        );
        for r in 0..rows {
            assert!(close(prob0[4][r], 1.0), "greedy prob {r}");
        }
    }

    #[test]
    fn diffproj_ref() {
        let (rows, hd, d) = (2usize, 16usize, 8usize);
        let env = [("rows", rows as u32), ("hd", hd as u32), ("d", d as u32)];
        let qkv = ramp(rows * hd, 0.17);
        let mut sel = vec![0.0f32; hd * d];
        for l in 0..d {
            for h in 0..hd / d {
                sel[(h * d + l) * d + l] = 1.0;
            }
        }
        let pooled = run(
            &ops::diff_pool(),
            &env,
            &[],
            vec![qkv.clone(), sel, vec![0.0; rows * d]],
            none(3),
        );
        let mut want_pool = vec![0.0f32; rows * d];
        for r in 0..rows {
            for l in 0..d {
                want_pool[r * d + l] = qkv[r * hd + l] + qkv[r * hd + d + l];
            }
        }
        for i in 0..rows * d {
            assert!(close(pooled[2][i], want_pool[i]), "pool {i}");
        }
        let env2 = [("rows", rows as u32), ("d", d as u32)];
        let w = ramp(d * d, 0.09);
        let val = run(
            &ops::diff_proj(),
            &env2,
            &[],
            vec![want_pool.clone(), w.clone(), vec![0.0; rows * d]],
            none(3),
        );
        let mut want_val = vec![0.0f32; rows * d];
        for r in 0..rows {
            for j in 0..d {
                let mut acc = 0.0f32;
                for i in 0..d {
                    acc += want_pool[r * d + i] * w[i * d + j];
                }
                want_val[r * d + j] = acc;
            }
        }
        for i in 0..rows * d {
            assert!(close(val[2][i], want_val[i]), "proj {i}");
        }
        let scat = run(
            &ops::diff_scatter(),
            &env,
            &[],
            vec![want_val.clone(), vec![0.0; rows * hd]],
            none(2),
        );
        for r in 0..rows {
            for c in 0..hd {
                let want = if c < d { want_val[r * d + c] } else { 0.0 };
                assert!(close(scat[1][r * hd + c], want), "scatter {r} {c}");
            }
        }
    }

    #[test]
    fn knn_ref() {
        use super::super::bo;
        let (q, n, d, k) = (2usize, 5usize, 4usize, 3usize);
        let qs = ramp(q * d, 0.21);
        let db = ramp(n * d, 0.3);
        let mut xs = vec![0.0f32; q * n * d];
        let mut qidx = vec![0u32; q * n];
        for qi in 0..q {
            for i in 0..n {
                qidx[qi * n + i] = qi as u32;
                for c in 0..d {
                    xs[(qi * n + i) * d + c] = db[i * d + c];
                }
            }
        }
        let env = [
            ("qk", (q * n) as u32),
            ("q", q as u32),
            ("n", n as u32),
            ("d", d as u32),
        ];
        let dist = run(
            &ops::knn_dist(),
            &env,
            &[],
            vec![xs, qs.clone(), vec![], vec![0.0; q * n]],
            vec![vec![], vec![], qidx, vec![]],
        );
        let mut want = vec![0.0f32; q * n];
        for qi in 0..q {
            for i in 0..n {
                let mut acc = 0.0f32;
                for c in 0..d {
                    let df = db[i * d + c] - qs[qi * d + c];
                    acc += df * df;
                }
                want[qi * n + i] = acc;
            }
        }
        for i in 0..q * n {
            assert!(close(dist[3][i], want[i]), "knn dist {i}");
        }
        let envk = [("rows", q as u32), ("cols", n as u32), ("k", k as u32)];
        let top = run(
            &bo::bo_topk(false),
            &envk,
            &[],
            vec![dist[3].clone(), vec![0.0; q * k], vec![0.0; q * k]],
            none(3),
        );
        for qi in 0..q {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                want[qi * n + a]
                    .partial_cmp(&want[qi * n + b])
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            for j in 0..k {
                assert_eq!(top[2][qi * k + j], order[j] as f32, "knn pick {qi} {j}");
            }
        }
    }

    #[test]
    fn muon_mom() {
        let g = ramp(6, 0.2);
        let mom = ramp(6, 0.05);
        let out = run(
            &ops::muon_mom(),
            &[("m", 2), ("n", 3)],
            &[0.9],
            vec![g.clone(), mom.clone(), vec![0.0; 6]],
            none(3),
        );
        for i in 0..6 {
            let next = 0.9 * mom[i] + g[i];
            assert!(close(out[1][i], next));
            assert!(close(out[2][i], g[i] + 0.9 * next));
        }
    }

    #[test]
    fn polya_matches() {
        let (m, n) = (2usize, 3usize);
        let (w, msg, g) = (ramp(6, 0.2), ramp(6, 0.1), ramp(6, 0.3));
        let prec = vec![0.5f32, 1.0, 2.0];
        let (scale, beta, ridge, rate, decay) = (0.7f32, 0.8f32, 0.1f32, 0.05f32, 0.01f32);
        let out = run(
            &ops::polya_step(),
            &[("m", 2), ("n", 3)],
            &[scale, beta, ridge, rate, decay],
            vec![
                w.clone(),
                msg.clone(),
                g.clone(),
                prec.clone(),
                vec![0.0; 6],
                vec![0.0; 6],
            ],
            none(6),
        );
        for r in 0..m {
            for c in 0..n {
                let i = r * n + c;
                let mo = beta * msg[i] + (1.0 - beta) * scale * g[i];
                let s0 = mo / (ridge + prec[c]);
                let s = s0 / (s0 * s0 / 16.0 + 1.0).sqrt();
                assert!(close(out[5][i], mo));
                assert!(close(out[4][i], w[i] * (1.0 - rate * decay) - rate * s));
            }
        }
    }

    #[test]
    fn lse_stable() {
        let (m, n) = (3usize, 4usize);
        let mut x = ramp(m * n, 0.5);
        x[0] = 1000.0;
        x[1] = 999.0;
        let env = [("m", 3), ("n", 4)];
        let mx = run(
            &ops::lse_max(),
            &env,
            &[],
            vec![x.clone(), vec![0.0; m]],
            none(2),
        );
        let out = run(
            &ops::lse_row(),
            &env,
            &[],
            vec![x.clone(), mx[1].clone(), vec![0.0; m], vec![0.0; m]],
            none(4),
        );
        for r in 0..m {
            let row = &x[r * n..(r + 1) * n];
            let hi = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let want = hi + row.iter().map(|v| (v - hi).exp()).sum::<f32>().ln();
            assert!(out[3][r].is_finite());
            assert!(close(out[3][r], want));
        }
    }

    #[test]
    fn rms_fro() {
        let (m, n) = (2usize, 5usize);
        let (x, w) = (ramp(m * n, 0.3), ramp(n, 0.2));
        let out = run(
            &ops::rms_norm(),
            &[("m", 2), ("n", 5)],
            &[0.2, 1e-6],
            vec![x.clone(), w.clone(), vec![0.0; m], vec![0.0; m * n]],
            none(4),
        );
        for r in 0..m {
            let ss: f32 = x[r * n..(r + 1) * n].iter().map(|v| v * v).sum();
            assert!(close(out[2][r], ss));
            let inv = 1.0 / (ss * 0.2 + 1e-6).sqrt();
            for c in 0..n {
                assert!(close(out[3][r * n + c], x[r * n + c] * inv * w[c]));
            }
        }
        let z = ramp(7, 0.4);
        let o = run(
            &ops::muon_norm(),
            &[("n", 7)],
            &[0.0],
            vec![z.clone(), vec![0.0], vec![0.0; 7]],
            none(3),
        );
        let ssq: f32 = z.iter().map(|v| v * v).sum();
        assert!(close(o[1][0], ssq));
        let norm: f32 = o[2].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(close(norm, 1.0));
    }

    fn gemm_ref(
        a: &[f32],
        b: &[f32],
        ta: bool,
        tb: bool,
        dims: (usize, usize, usize, usize),
    ) -> Vec<f32> {
        let (nb, m, n, k) = dims;
        let mut c = vec![0.0; nb * m * n];
        for bi in 0..nb {
            for i in 0..m {
                for j in 0..n {
                    for l in 0..k {
                        let x = if ta {
                            a[bi * k * m + l * m + i]
                        } else {
                            a[bi * m * k + i * k + l]
                        };
                        let y = if tb {
                            b[bi * n * k + j * k + l]
                        } else {
                            b[bi * k * n + l * n + j]
                        };
                        c[bi * m * n + i * n + j] += x * y;
                    }
                }
            }
        }
        c
    }

    #[test]
    fn bgemm_all() {
        let (nb, m, n, k) = (2usize, 3usize, 5usize, 4usize);
        let env = [("batch", 2), ("m", 3), ("n", 5), ("k", 4)];
        let (a, b) = (ramp(nb * m * k, 0.3), ramp(nb * k * n, 0.2));
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let want = gemm_ref(&a, &b, ta, tb, (nb, m, n, k));
            let spec = ops::bgemm(ta, tb, false, TileSchedule::default());
            let out = run(
                &spec,
                &env,
                &[1.0],
                vec![a.clone(), b.clone(), vec![9.0; nb * m * n]],
                none(3),
            );
            for (g, w) in out[2].iter().zip(&want) {
                assert!(close(*g, *w), "{ta} {tb}");
            }
            let acc = ops::bgemm(ta, tb, true, TileSchedule::default());
            let out = run(
                &acc,
                &env,
                &[2.0],
                vec![a.clone(), b.clone(), vec![1.0; nb * m * n]],
                none(3),
            );
            for (g, w) in out[2].iter().zip(&want) {
                assert!(close(*g, 1.0 + 2.0 * *w));
            }
        }
    }

    #[test]
    fn csr_scatter() {
        let env = [
            ("width", 3),
            ("vocab", 4),
            ("slots", 2),
            ("tokens", 3),
            ("pairs", 3),
        ];
        let src = ramp(9, 0.5);
        let uniq = vec![3u32, 1];
        let off = vec![0u32, 2];
        let cnt = vec![2u32, 1];
        let rows = vec![2u32, 0, 1];
        let u = vec![Vec::new(), uniq, Vec::new(), off, cnt, rows];
        let out = run(
            &ops::lbl_accum(),
            &env,
            &[0.5],
            vec![
                vec![1.0; 12],
                Vec::new(),
                src.clone(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ],
            u,
        );
        for r in 0..3 {
            let t3 = 1.0 + 0.5 * (src[2 * 3 + r] + src[r]);
            let t1 = 1.0 + 0.5 * src[3 + r];
            assert!(close(out[0][r * 4 + 3], t3));
            assert!(close(out[0][r * 4 + 1], t1));
            assert!(close(out[0][r * 4], 1.0));
            assert!(close(out[0][r * 4 + 2], 1.0));
        }
        let mut bad = vec![
            vec![1.0; 12],
            Vec::new(),
            src,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];
        let u = vec![
            Vec::new(),
            vec![9u32, 1],
            Vec::new(),
            vec![0u32, 2],
            vec![2u32, 1],
            vec![2u32, 0, 1],
        ];
        assert!(eval_kernel(&ops::lbl_accum(), &env, &[0.5], &mut bad, &u).is_err());
    }

    fn attn_ref(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        dims: (usize, usize, usize, usize),
        causal: bool,
        scale: f32,
    ) -> Vec<f32> {
        let (h, sq, sk, d) = dims;
        let mut out = vec![0.0; h * sq * d];
        for hh in 0..h {
            for i in 0..sq {
                let ok: Vec<usize> = (0..sk).filter(|j| !causal || j + sq <= i + sk).collect();
                let sc: Vec<f32> = ok
                    .iter()
                    .map(|&j| {
                        scale
                            * (0..d)
                                .map(|x| q[(hh * sq + i) * d + x] * k[(hh * sk + j) * d + x])
                                .sum::<f32>()
                    })
                    .collect();
                let hi = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let den: f32 = sc.iter().map(|s| (s - hi).exp()).sum();
                for (idx, &j) in ok.iter().enumerate() {
                    let w = (sc[idx] - hi).exp() / den;
                    for x in 0..d {
                        out[(hh * sq + i) * d + x] += w * v[(hh * sk + j) * d + x];
                    }
                }
            }
        }
        out
    }

    #[test]
    fn flash_ref() {
        let (h, sq, sk, d) = (2usize, 3usize, 5usize, 4usize);
        let env = [("heads", 2), ("seq_q", 3), ("seq_kv", 5), ("head_dim", 4)];
        let (q, k, v) = (
            ramp(h * sq * d, 0.4),
            ramp(h * sk * d, 0.3),
            ramp(h * sk * d, 0.2),
        );
        for causal in [false, true] {
            let spec = ops::flash_attn(causal, TileSchedule::default());
            let out = run(
                &spec,
                &env,
                &[0.5],
                vec![q.clone(), k.clone(), v.clone(), vec![0.0; h * sq * d]],
                none(4),
            );
            let want = attn_ref(&q, &k, &v, (h, sq, sk, d), causal, 0.5);
            for (g, w) in out[3].iter().zip(&want) {
                assert!(close(*g, *w), "causal={causal}");
            }
        }
    }

    #[test]
    fn eval_bad() {
        let spec = ops::axpby();
        let mut bufs = vec![vec![0.0; 2], vec![0.0; 2], vec![0.0; 2]];
        assert!(
            eval_kernel(
                &spec,
                &[("m", 3), ("n", 5)],
                &[1.0, 1.0, 0.0],
                &mut bufs,
                &none(3)
            )
            .is_err()
        );
        assert!(eval_kernel(&spec, &[("m", 1)], &[1.0, 1.0, 0.0], &mut bufs, &none(3)).is_err());
    }

    #[test]
    fn emitters_shape() {
        for k in ops::canonical_ops() {
            match emit_rust(&k) {
                Ok(rs) => {
                    assert!(rs.contains(&format!("pub fn {}(", k.name)), "{}", k.name);
                    assert_eq!(
                        rs.matches('{').count(),
                        rs.matches('}').count(),
                        "{}",
                        k.name
                    );
                    assert!(!rs.contains("std::"));
                }
                Err(_) => assert!(
                    matches!(
                        k.pattern,
                        Pattern::RaggedGemm { .. }
                            | Pattern::BlockSparseAttn { .. }
                            | Pattern::SparseAttnPull { .. }
                            | Pattern::TopK { .. }
                            | Pattern::SegmentReduce { .. }
                            | Pattern::Scan { .. }
                            | Pattern::SmallSpd { .. }
                            | Pattern::Sink4 { .. }
                            | Pattern::MhcUpd { .. }
                    ),
                    "{}: emit_rust unexpectedly unsupported",
                    k.name
                ),
            }
        }
        let sched = TileSchedule::default();
        for (spec, needle) in [
            (ops::axpby(), "Node.isDiag"),
            (ops::lse_max(), "Node.redRow RedOp.max"),
            (ops::lse_row(), "Node.un UnOp.exp"),
            (ops::rms_norm(), "Node.un UnOp.rsqrt"),
            (ops::muon_norm(), "Node.un UnOp.rsqrt"),
            (ops::muon_mom(), "def muon_momKernel"),
            (
                ops::polya_step(),
                "def polya_stepKernel (m n : Nat) : Kernel :=",
            ),
            (ops::bgemm(false, false, false, sched), "Node.matmul "),
            (ops::bgemm(false, true, false, sched), "Node.matmulT "),
            (ops::bgemm(true, false, false, sched), "Node.matmulTN "),
            (ops::bgemm(true, false, true, sched), "Node.matmulTN "),
        ] {
            let lean = emit_lean(&spec).expect(&spec.name);
            assert!(
                lean.contains(needle),
                "{}: missing {needle} in:\n{lean}",
                spec.name
            );
        }
        assert!(
            emit_lean(&ops::lse_row())
                .unwrap()
                .contains("Node.un UnOp.log")
        );
        assert!(emit_lean(&ops::lbl_accum()).is_err());
        assert!(emit_lean(&ops::bgemm(true, true, false, sched)).is_err());
    }

    #[test]
    fn sparse_ref() {
        let (h, kvh, sq, sk, d, bs, sel_k, qb) = (
            4usize, 2usize, 8usize, 12usize, 4usize, 4usize, 3usize, 2usize,
        );
        let env = [
            ("heads", h as u32),
            ("kv_heads", kvh as u32),
            ("seq_q", sq as u32),
            ("seq_kv", sk as u32),
            ("head_dim", d as u32),
            ("block_size", bs as u32),
            ("sel_k", sel_k as u32),
            ("q_blocks", qb as u32),
        ];
        let q = ramp(h * sq * d, 0.3);
        let k = ramp(kvh * sk * d, 0.25);
        let v = ramp(kvh * sk * d, 0.2);
        let do_in = ramp(h * sq * d, 0.35);
        let sel = vec![0u32, 1, 1, 0, 1, 2];
        let cnt = vec![3u32, 3];
        let sched = TileSchedule::default();
        for causal in [false, true] {
            let mut u_attn = none(6);
            u_attn[3] = sel.clone();
            u_attn[4] = cnt.clone();
            let o_ref = run(
                &ops::sparse_attn(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                ],
                u_attn,
            );
            let mut u_lse = none(7);
            u_lse[3] = sel.clone();
            u_lse[4] = cnt.clone();
            let o_lse = run(
                &ops::sparse_lse(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                    vec![0.0; h * sq],
                ],
                u_lse,
            );
            for (g, w) in o_lse[5].iter().zip(&o_ref[5]) {
                assert!(close(*g, *w), "sparse_lse out mismatch causal={causal}");
            }
            let dot = run(
                &ops::flash_dot(),
                &[("ht", (h * sq) as u32), ("hd", d as u32)],
                &[],
                vec![o_lse[5].clone(), do_in.clone(), vec![0.0; h * sq]],
                none(3),
            );
            let mut u_pull = none(9);
            u_pull[4] = sel.clone();
            u_pull[5] = cnt.clone();
            let p_ref = run(
                &ops::sparse_pull(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    do_in.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                    vec![0.0; kvh * sk * d],
                    vec![0.0; kvh * sk * d],
                ],
                u_pull,
            );
            let mut u_bwd = none(11);
            u_bwd[4] = sel.clone();
            u_bwd[5] = cnt.clone();
            let p_bwd = run(
                &ops::sparse_bwd(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    do_in.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                    vec![0.0; kvh * sk * d],
                    vec![0.0; kvh * sk * d],
                    o_lse[6].clone(),
                    dot[2].clone(),
                ],
                u_bwd,
            );
            for idx in [6usize, 7, 8] {
                for (g, w) in p_bwd[idx].iter().zip(&p_ref[idx]) {
                    assert!(
                        close(*g, *w),
                        "sparse_bwd buf {idx} causal={causal}: {g} vs {w}"
                    );
                }
            }
            let mut u_hbwd = none(11);
            u_hbwd[4] = sel.clone();
            u_hbwd[5] = cnt.clone();
            let p_hbwd = run(
                &ops::sparse_hbwd(causal, sched),
                &env,
                &[0.5],
                vec![
                    q.clone(),
                    k.clone(),
                    v.clone(),
                    do_in.clone(),
                    vec![],
                    vec![],
                    vec![0.0; h * sq * d],
                    vec![0.0; h * sk * d],
                    vec![0.0; h * sk * d],
                    o_lse[6].clone(),
                    dot[2].clone(),
                ],
                u_hbwd,
            );
            let p_sum = run(
                &ops::gqa_sum(),
                &[
                    ("outer", kvh as u32),
                    ("reduce", (h / kvh) as u32),
                    ("inner", (sk * d) as u32),
                ],
                &[],
                vec![
                    p_hbwd[7].clone(),
                    p_hbwd[8].clone(),
                    vec![0.0; kvh * sk * d],
                    vec![0.0; kvh * sk * d],
                ],
                none(4),
            );
            for (g, w) in p_hbwd[6].iter().zip(&p_ref[6]) {
                assert!(close(*g, *w), "sparse_hbwd dq causal={causal}: {g} vs {w}");
            }
            for (g, w) in p_sum[2].iter().zip(&p_ref[7]) {
                assert!(close(*g, *w), "sparse_hbwd dk causal={causal}: {g} vs {w}");
            }
            for (g, w) in p_sum[3].iter().zip(&p_ref[8]) {
                assert!(close(*g, *w), "sparse_hbwd dv causal={causal}: {g} vs {w}");
            }
        }
    }
}
