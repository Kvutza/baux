//! Unit tests for ZAYA1 CCA/MoE ops and AttnMask::Canvas forward/pullback.

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::super::super::ops;
    use super::super::super::uop::{KernelSpec, TileSchedule};
    use super::super::eval_kernel;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() <= 1e-4 * (1.0 + b.abs())
    }

    fn ramp(n: usize, a: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 7 + 3) % 11) as f32 * a - 0.4)
            .collect()
    }

    fn none(n: usize) -> Vec<Vec<u32>> {
        vec![Vec::new(); n]
    }

    fn run(
        spec: &KernelSpec,
        env: &[(&str, u32)],
        sc: &[f32],
        mut f: Vec<Vec<f32>>,
        u: Vec<Vec<u32>>,
    ) -> Vec<Vec<f32>> {
        eval_kernel(spec, env, sc, &mut f, &u).unwrap();
        f
    }

    #[test]
    fn cca_ref() {
        // ZAYA CCA qkv projection block vs direct reference math:
        // stacked proj -> depthwise conv -> grouped conv -> qk residuals
        // -> qk L2 norm (+key temperature) -> delayed-v assembly.
        let (tt, hh, qh, kvh, hd) = (4usize, 16usize, 4usize, 2usize, 8usize);
        let (qd, kvd, vh, vd) = (qh * hd, kvh * hd, hd / 2, kvh * hd / 2);
        let (chan, grp, t1) = ((qh + kvh) * hd, qh + kvh, tt + 1);
        let qkv = qd + kvd + 2 * vd;
        let x = ramp(tt * hh, 0.11);
        let w = ramp(hh * qkv, 0.07);
        let wdw = ramp(2 * chan, 0.05);
        let gw0 = ramp(grp * hd * hd, 0.01);
        let gw1 = ramp(grp * hd * hd, 0.013);
        let temp = vec![0.7f32, 1.3];
        let eps = 1e-6f32;
        // Reference: projections.
        let proj = |cols: std::ops::Range<usize>| -> Vec<f32> {
            let mut o = vec![0.0f32; tt * cols.len()];
            for t in 0..tt {
                for (j, c) in cols.clone().enumerate() {
                    let mut acc = 0.0f32;
                    for i in 0..hh {
                        acc += x[t * hh + i] * w[i * qkv + c];
                    }
                    o[t * cols.len() + j] = acc;
                }
            }
            o
        };
        let (qp, kp) = (proj(0..qd), proj(qd..qd + kvd));
        let (vc, vd_) = (proj(qd + kvd..qd + kvd + vd), proj(qd + kvd + vd..qkv));
        let mut qkvv_ref = vec![0.0f32; tt * qkv];
        for t in 0..tt {
            for c in 0..qkv {
                qkvv_ref[t * qkv + c] = if c < qd {
                    qp[t * qd + c]
                } else if c < qd + kvd {
                    kp[t * kvd + (c - qd)]
                } else if c < qd + kvd + vd {
                    vc[t * vd + (c - qd - kvd)]
                } else {
                    vd_[t * vd + (c - qd - kvd - vd)]
                };
            }
        }
        // Reference: depthwise conv over zero-prepended qk (2 history rows).
        let xp = |s: usize, c: usize| -> f32 {
            if s < 2 {
                0.0
            } else {
                qkvv_ref[(s - 2) * qkv + c]
            }
        };
        let dw: Vec<f32> = (0..t1 * chan)
            .map(|i| {
                let (s, c) = (i / chan, i % chan);
                wdw[c] * xp(s, c) + wdw[chan + c] * xp(s + 1, c)
            })
            .collect();
        // Reference: grouped conv (2 taps) -> [grp][hd][tt].
        let conv: Vec<f32> = (0..grp * hd * tt)
            .map(|i| {
                let (g, rem) = (i / (hd * tt), i % (hd * tt));
                let (j, t) = (rem / tt, rem % tt);
                let mut acc = 0.0f32;
                for c in 0..hd {
                    acc += gw0[(g * hd + j) * hd + c] * dw[t * chan + g * hd + c]
                        + gw1[(g * hd + j) * hd + c] * dw[(t + 1) * chan + g * hd + c];
                }
                acc
            })
            .collect();
        let cv_at = |g: usize, j: usize, t: usize| conv[(g * hd + j) * tt + t];
        // Reference: residuals.
        let mut qres = vec![0.0f32; tt * qd];
        let mut kres = vec![0.0f32; tt * kvd];
        for t in 0..tt {
            for h in 0..qh {
                for j in 0..hd {
                    qres[(t * qh + h) * hd + j] = cv_at(h, j, t)
                        + 0.5
                            * (qp[(t * qh + h) * hd + j] + kp[(t * kvh + h / (qh / kvh)) * hd + j]);
                }
            }
            for kv in 0..kvh {
                for j in 0..hd {
                    // HF: key residual = group-mean of the PRE-conv query
                    // residual 0.5*(q_proj + rep_kv(k_proj)) (oracle P1c).
                    let mean: f32 = (0..qh / kvh)
                        .map(|u| {
                            0.5 * (qp[(t * qh + kv * (qh / kvh) + u) * hd + j]
                                + kp[(t * kvh + kv) * hd + j])
                        })
                        .sum::<f32>()
                        / (qh / kvh) as f32;
                    kres[(t * kvh + kv) * hd + j] = cv_at(qh + kv, j, t) + mean;
                }
            }
        }
        // Reference: qk norms and delayed-v assembly.
        let qn_ref: Vec<f32> = qres
            .chunks(hd)
            .flat_map(|row| {
                let ss: f32 = row.iter().map(|v| v * v).sum();
                let sc = (hd as f32).sqrt() / (ss + eps).sqrt();
                row.iter().map(move |v| v * sc)
            })
            .collect();
        let kn_ref: Vec<f32> = kres
            .chunks(hd)
            .enumerate()
            .flat_map(|(r, row)| {
                let ss: f32 = row.iter().map(|v| v * v).sum();
                let sc = (hd as f32).sqrt() / (ss + eps).sqrt() * temp[r % kvh];
                row.iter().map(move |v| v * sc)
            })
            .collect();
        let mut v_ref = vec![0.0f32; tt * kvd];
        for t in 0..tt {
            for j in 0..hd {
                v_ref[t * kvd + j] = vc[t * vd + j];
                v_ref[t * kvd + hd + j] = if t == 0 { 0.0 } else { vd_[(t - 1) * vd + j] };
            }
        }
        // Builder pipeline.
        let p0 = run(
            &ops::cca_proj(),
            &[
                ("seq", tt as u32),
                ("hidden", hh as u32),
                ("qkv", qkv as u32),
            ],
            &[],
            vec![x.clone(), w.clone(), vec![0.0; tt * qkv]],
            none(3),
        );
        let qkvv = p0[2].clone();
        for (a, b) in qkvv.iter().zip(qkvv_ref.iter()) {
            assert!(close(*a, *b), "proj {a} vs {b}");
        }
        let mut qkpad = vec![0.0f32; (tt + 2) * chan];
        for t in 0..tt {
            qkpad[(t + 2) * chan..(t + 3) * chan].copy_from_slice(&qkvv[t * qkv..t * qkv + chan]);
        }
        let d0 = run(
            &ops::cca_dconv(),
            &[
                ("grow", (grp * hd) as u32),
                ("t1", t1 as u32),
                ("chan", chan as u32),
                ("hd", hd as u32),
                ("tp", (tt + 2) as u32),
            ],
            &[],
            vec![qkpad, wdw.clone(), vec![0.0; grp * t1 * hd]],
            none(3),
        );
        let dwb = d0[2].clone();
        for g in 0..grp {
            for s in 0..t1 {
                for j in 0..hd {
                    let got = dwb[(g * hd + j) * t1 + s];
                    let want = dw[s * chan + g * hd + j];
                    assert!(close(got, want), "dw g{g} s{s} j{j}: {got} vs {want}");
                }
            }
        }
        let genv = [("grp", grp as u32), ("hd", hd as u32), ("tout", tt as u32)];
        let pack_tap = |shift: usize| -> Vec<f32> {
            let mut o = vec![0.0f32; grp * hd * tt];
            for g in 0..grp {
                for c in 0..hd {
                    for t in 0..tt {
                        o[(g * hd + c) * tt + t] = dwb[(g * hd + c) * t1 + t + shift];
                    }
                }
            }
            o
        };
        let c0 = run(
            &ops::cca_gconv(false),
            &genv,
            &[],
            vec![gw0.clone(), pack_tap(0), vec![0.0; grp * hd * tt]],
            none(3),
        );
        let dwsh = pack_tap(1);
        let c1 = run(
            &ops::cca_gconv(true),
            &genv,
            &[],
            vec![gw1.clone(), dwsh, c0[2].clone()],
            none(3),
        );
        let cv = c1[2].clone();
        for (i, (a, b)) in cv.iter().zip(conv.iter()).enumerate() {
            assert!(close(*a, *b), "conv {i}: {a} vs {b}");
        }
        let qr = run(
            &ops::cca_qres(2),
            &[
                ("seq", tt as u32),
                ("qdim", qd as u32),
                ("hd", hd as u32),
                ("qkv", qkv as u32),
                ("cvlen", (grp * hd * tt) as u32),
            ],
            &[],
            vec![cv.clone(), qkvv.clone(), vec![0.0; tt * qd]],
            none(3),
        );
        for (i, (a, b)) in qr[2].iter().zip(qres.iter()).enumerate() {
            assert!(close(*a, *b), "qres {i}: {a} vs {b}");
        }
        let kr = run(
            &ops::cca_kres((qh / kvh) as u32),
            &[
                ("seq", tt as u32),
                ("kvdim", kvd as u32),
                ("hd", hd as u32),
                ("qdim", qd as u32),
                ("qkv", qkv as u32),
                ("cvlen", (grp * hd * tt) as u32),
            ],
            &[],
            vec![cv.clone(), qkvv.clone(), vec![0.0; tt * kvd]],
            none(3),
        );
        for (i, (a, b)) in kr[2].iter().zip(kres.iter()).enumerate() {
            assert!(close(*a, *b), "kres {i}: {a} vs {b}");
        }
        let qn = run(
            &ops::cca_qkn(),
            &[("rows", (tt * qh) as u32), ("hd", hd as u32)],
            &[eps],
            vec![qr[2].clone(), vec![0.0; tt * qh], vec![0.0; tt * qd]],
            none(3),
        );
        let kn = run(
            &ops::cca_knn(),
            &[
                ("rows", (tt * kvh) as u32),
                ("seq", tt as u32),
                ("hd", hd as u32),
                ("kvh", kvh as u32),
            ],
            &[eps],
            vec![
                kr[2].clone(),
                temp.clone(),
                vec![0.0; tt * kvh],
                vec![0.0; tt * kvd],
            ],
            none(4),
        );
        let mut vcur = vec![0.0f32; tt * vd];
        let mut vpad = vec![0.0f32; (tt + 1) * vd];
        for t in 0..tt {
            vcur[t * vd..(t + 1) * vd]
                .copy_from_slice(&qkvv[t * qkv + qd + kvd..t * qkv + qd + kvd + vd]);
            vpad[(t + 1) * vd..(t + 2) * vd]
                .copy_from_slice(&qkvv[t * qkv + qd + kvd + vd..t * qkv + qkv]);
        }
        let vv = run(
            &ops::cca_vdel(),
            &[
                ("seq", tt as u32),
                ("kvdim", kvd as u32),
                ("hd", hd as u32),
                ("vhalf", vh as u32),
                ("tp", (tt + 1) as u32),
                ("vdim", vd as u32),
            ],
            &[],
            vec![vcur, vpad, vec![0.0; tt * kvd]],
            none(3),
        );
        for (i, (a, b)) in qn[2].iter().zip(qn_ref.iter()).enumerate() {
            assert!(close(*a, *b), "qn {i}: {a} vs {b}");
        }
        for (i, (a, b)) in kn[3].iter().zip(kn_ref.iter()).enumerate() {
            assert!(close(*a, *b), "kn {i}: {a} vs {b}");
        }
        for (i, (a, b)) in vv[2].iter().zip(v_ref.iter()).enumerate() {
            assert!(close(*a, *b), "v {i}: {a} vs {b}");
        }
        // Rope (partial, rot=4 of hd=8) applied PER HEAD row (HF semantics;
        // oracle P1c caught the earlier flat-cols composition here).
        let rot = 4usize;
        let theta = 10000.0f32;
        let mk_tables = |heads: usize| -> (Vec<f32>, Vec<f32>) {
            let rows = tt * heads;
            let mut cos = vec![0.0f32; rows * hd];
            let mut sin = vec![0.0f32; rows * hd];
            for r in 0..rows {
                let t = r / heads;
                for j in 0..hd {
                    if j < rot {
                        let f = theta.powf(-2.0 * (j % (rot / 2)) as f32 / rot as f32);
                        let a = t as f32 * f;
                        cos[r * hd + j] = a.cos();
                        sin[r * hd + j] = a.sin();
                    } else {
                        cos[r * hd + j] = 1.0;
                    }
                }
            }
            (cos, sin)
        };
        let (cosq, sinq) = mk_tables(qh);
        let (cosk, sink) = mk_tables(kvh);
        let qr2 = run(
            &ops::cca_rope(rot as u32),
            &[("seq", (tt * qh) as u32), ("cols", hd as u32)],
            &[],
            vec![
                qn[2].clone(),
                cosq.clone(),
                sinq.clone(),
                vec![0.0; tt * qd],
            ],
            none(4),
        );
        let kr2 = run(
            &ops::cca_rope(rot as u32),
            &[("seq", (tt * kvh) as u32), ("cols", hd as u32)],
            &[],
            vec![
                kn[3].clone(),
                cosk.clone(),
                sink.clone(),
                vec![0.0; tt * kvd],
            ],
            none(4),
        );
        // Reference rope (per head-row) + attention (GQA repeat, causal).
        let rope_apply = |x: &[f32], rows: usize, cos: &[f32], sin: &[f32]| -> Vec<f32> {
            let mut o = vec![0.0f32; rows * hd];
            for r in 0..rows {
                for j in 0..hd {
                    let (pv, sg) = if j < rot / 2 {
                        (x[r * hd + j + rot / 2], -1.0f32)
                    } else if j < rot {
                        (x[r * hd + j - rot / 2], 1.0f32)
                    } else {
                        (x[r * hd + j], 0.0f32)
                    };
                    o[r * hd + j] = x[r * hd + j] * cos[r * hd + j] + pv * sg * sin[r * hd + j];
                }
            }
            o
        };
        let qr_ref = rope_apply(&qn_ref, tt * qh, &cosq, &sinq);
        let kr_ref = rope_apply(&kn_ref, tt * kvh, &cosk, &sink);
        for (i, (a, b)) in qr2[3].iter().zip(qr_ref.iter()).enumerate() {
            assert!(close(*a, *b), "qrope {i}: {a} vs {b}");
        }
        for (i, (a, b)) in kr2[3].iter().zip(kr_ref.iter()).enumerate() {
            assert!(close(*a, *b), "krope {i}: {a} vs {b}");
        }
        // Head-major layouts for FlashAttn (KV pre-repeated to q heads).
        let hmaj =
            |x: &[f32], cols: usize, heads: usize, kv_of: &dyn Fn(usize) -> usize| -> Vec<f32> {
                let src_heads = cols / hd;
                let mut o = vec![0.0f32; heads * tt * hd];
                for h in 0..heads {
                    for t in 0..tt {
                        for j in 0..hd {
                            o[(h * tt + t) * hd + j] = x[(t * src_heads + kv_of(h)) * hd + j];
                        }
                    }
                }
                o
            };
        let q_hm = hmaj(&qr2[3], qd, qh, &|h| h);
        let k_hm = hmaj(&kr2[3], kvd, qh, &|h| h / (qh / kvh));
        let v_hm = hmaj(&vv[2], kvd, qh, &|h| h / (qh / kvh));
        let scale = 1.0 / (hd as f32).sqrt();
        let att = run(
            &ops::flash_attn(true, TileSchedule::default()),
            &[
                ("heads", qh as u32),
                ("seq_q", tt as u32),
                ("seq_kv", tt as u32),
                ("head_dim", hd as u32),
            ],
            &[scale],
            vec![q_hm, k_hm, v_hm, vec![0.0; qh * tt * hd]],
            none(4),
        );
        let mut attn_ref = vec![0.0f32; qh * tt * hd];
        for h in 0..qh {
            for t in 0..tt {
                let kv = h / (qh / kvh);
                let mut den = 0.0f32;
                let mut acc = vec![0.0f32; hd];
                let mut mx = f32::NEG_INFINITY;
                for s in 0..=t {
                    let dot: f32 = (0..hd)
                        .map(|j| qr_ref[(t * qh + h) * hd + j] * kr_ref[(s * kvh + kv) * hd + j])
                        .sum();
                    let sc = dot * scale;
                    let next = mx.max(sc);
                    let corr = (mx - next).exp();
                    let wgt = (sc - next).exp();
                    den = den * corr + wgt;
                    for j in 0..hd {
                        acc[j] = acc[j] * corr + wgt * v_ref[(s * kvh + kv) * hd + j];
                    }
                    mx = next;
                }
                for j in 0..hd {
                    let want = acc[j] / den;
                    attn_ref[(h * tt + t) * hd + j] = want;
                    let got = att[3][(h * tt + t) * hd + j];
                    assert!(close(got, want), "attn h{h} t{t} j{j}: {got} vs {want}");
                }
            }
        }
        // o_proj (batched GEMM, batch=1) + residual scaling vs reference.
        let wo = ramp(qd * hh, 0.05);
        let mut attn_tm = vec![0.0f32; tt * qd];
        for h in 0..qh {
            for t in 0..tt {
                for j in 0..hd {
                    attn_tm[(t * qh + h) * hd + j] = attn_ref[(h * tt + t) * hd + j];
                }
            }
        }
        let op = run(
            &ops::bgemm(false, false, false, TileSchedule::default()),
            &[
                ("batch", 1),
                ("m", tt as u32),
                ("n", hh as u32),
                ("k", qd as u32),
            ],
            &[1.0],
            vec![attn_tm.clone(), wo.clone(), vec![0.0; tt * hh]],
            none(3),
        );
        let (shv, bhv, srv, brv) = (
            ramp(hh, 0.03),
            ramp(hh, 0.02),
            ramp(hh, 0.025),
            ramp(hh, 0.015),
        );
        let rs = run(
            &ops::cca_rscale(),
            &[("seq", tt as u32), ("hidden", hh as u32)],
            &[],
            vec![
                op[2].clone(),
                x.clone(),
                shv.clone(),
                bhv.clone(),
                srv.clone(),
                brv.clone(),
                vec![0.0; tt * hh],
            ],
            none(7),
        );
        for t in 0..tt {
            for i in 0..hh {
                let mut acc = 0.0f32;
                for j in 0..qd {
                    acc += attn_tm[t * qd + j] * wo[j * hh + i];
                }
                let want = (acc + bhv[i]) * shv[i] + (x[t * hh + i] + brv[i]) * srv[i];
                let got = rs[6][t * hh + i];
                assert!(close(got, want), "rscale t{t} i{i}: {got} vs {want}");
            }
        }
        // Post-attention norm + router + experts vs reference (full MoE block).
        let (rh, cls, iw) = (8usize, 3usize, 8usize);
        let nrm_w = ramp(hh, 0.02);
        let pn = run(
            &ops::rms_norm(),
            &[("m", tt as u32), ("n", hh as u32)],
            &[1.0 / hh as f32, 1e-5],
            vec![
                rs[6].clone(),
                nrm_w.clone(),
                vec![0.0; tt],
                vec![0.0; tt * hh],
            ],
            none(4),
        );
        let rms_ref = |x: &[f32], rows: usize, cols: usize, wgt: &[f32]| -> Vec<f32> {
            x.chunks(cols)
                .take(rows)
                .flat_map(|row| {
                    let ss: f32 = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
                    let sc = 1.0 / (ss + 1e-5).sqrt();
                    row.iter().zip(wgt.iter()).map(move |(&v, &w)| v * sc * w)
                })
                .collect()
        };
        let gelu = |y: f32| -> f32 {
            0.5 * y * (1.0 + (0.7978845608028654 * (y + 0.044715 * y * y * y)).tanh())
        };
        let post_ref = rms_ref(&rs[6], tt, hh, &nrm_w);
        for (i, (a, b)) in pn[3].iter().zip(post_ref.iter()).enumerate() {
            assert!(close(*a, *b), "postnorm {i}: {a} vs {b}");
        }
        let (wdn, bdn) = (ramp(hh * rh, 0.06), ramp(rh, 0.02));
        let (prev_r, esc) = (ramp(tt * rh, 0.04), ramp(rh, 0.02));
        let rdown = run(
            &ops::bgemm(false, false, false, TileSchedule::default()),
            &[
                ("batch", 1),
                ("m", tt as u32),
                ("n", rh as u32),
                ("k", hh as u32),
            ],
            &[1.0],
            vec![pn[3].clone(), wdn.clone(), vec![0.0; tt * rh]],
            none(3),
        );
        let rdown_b = run(
            &ops::add_bias(),
            &[("seq", tt as u32), ("cols", rh as u32)],
            &[],
            vec![rdown[2].clone(), bdn.clone(), vec![0.0; tt * rh]],
            none(3),
        );
        let eda = run(
            &ops::cca_eda(),
            &[("seq", tt as u32), ("cols", rh as u32)],
            &[],
            vec![
                rdown_b[2].clone(),
                prev_r.clone(),
                esc.clone(),
                vec![0.0; tt * rh],
            ],
            none(4),
        );
        let mut eda_ref = vec![0.0f32; tt * rh];
        for t in 0..tt {
            for i in 0..rh {
                let mut acc = bdn[i];
                for l in 0..hh {
                    acc += pn[3][t * hh + l] * wdn[l * rh + i];
                }
                eda_ref[t * rh + i] = acc + prev_r[t * rh + i] * esc[i];
            }
        }
        for (i, (a, b)) in eda[3].iter().zip(eda_ref.iter()).enumerate() {
            assert!(close(*a, *b), "eda {i}: {a} vs {b}");
        }
        let (rnw, fc1w, fc1b, fc2w, fc2b, outw) = (
            ramp(rh, 0.03),
            ramp(rh * rh, 0.05),
            ramp(rh, 0.02),
            ramp(rh * rh, 0.045),
            ramp(rh, 0.025),
            ramp(rh * cls, 0.05),
        );
        let gemm_ref = |x: &[f32], m: usize, k: usize, wgt: &[f32], n: usize| -> Vec<f32> {
            (0..m * n)
                .map(|i| {
                    let (r, c) = (i / n, i % n);
                    (0..k).map(|l| x[r * k + l] * wgt[l * n + c]).sum()
                })
                .collect()
        };
        let mlp_in = rms_ref(&eda[3], tt, rh, &rnw);
        let fc1 = run(
            &ops::bgemm(false, false, false, TileSchedule::default()),
            &[
                ("batch", 1),
                ("m", tt as u32),
                ("n", rh as u32),
                ("k", rh as u32),
            ],
            &[1.0],
            vec![mlp_in.clone(), fc1w.clone(), vec![0.0; tt * rh]],
            none(3),
        );
        let g1 = run(
            &ops::cca_gelu(),
            &[("seq", tt as u32), ("cols", rh as u32)],
            &[],
            vec![fc1[2].clone(), fc1b.clone(), vec![0.0; tt * rh]],
            none(3),
        );
        let fc2 = run(
            &ops::bgemm(false, false, false, TileSchedule::default()),
            &[
                ("batch", 1),
                ("m", tt as u32),
                ("n", rh as u32),
                ("k", rh as u32),
            ],
            &[1.0],
            vec![g1[2].clone(), fc2w.clone(), vec![0.0; tt * rh]],
            none(3),
        );
        let g2 = run(
            &ops::cca_gelu(),
            &[("seq", tt as u32), ("cols", rh as u32)],
            &[],
            vec![fc2[2].clone(), fc2b.clone(), vec![0.0; tt * rh]],
            none(3),
        );
        let lout = run(
            &ops::bgemm(false, false, false, TileSchedule::default()),
            &[
                ("batch", 1),
                ("m", tt as u32),
                ("n", cls as u32),
                ("k", rh as u32),
            ],
            &[1.0],
            vec![g2[2].clone(), outw.clone(), vec![0.0; tt * cls]],
            none(3),
        );
        let mx = run(
            &ops::cca_smax(),
            &[("seq", tt as u32), ("cols", cls as u32)],
            &[],
            vec![lout[2].clone(), vec![0.0; tt]],
            none(2),
        );
        let sm = run(
            &ops::cca_soft(),
            &[("seq", tt as u32), ("cols", cls as u32)],
            &[],
            vec![
                lout[2].clone(),
                mx[1].clone(),
                vec![0.0; tt],
                vec![0.0; tt * cls],
            ],
            none(4),
        );
        let bal = vec![0.0f32, 0.0, -1.0];
        let biased = run(
            &ops::add_bias(),
            &[("seq", tt as u32), ("cols", cls as u32)],
            &[],
            vec![sm[3].clone(), bal.clone(), vec![0.0; tt * cls]],
            none(3),
        );
        let topk = run(
            &super::super::super::bo::bo_topk(true),
            &[("rows", tt as u32), ("cols", cls as u32), ("k", 1)],
            &[],
            vec![biased[2].clone(), vec![0.0; tt], vec![0.0; tt]],
            none(3),
        );
        let rg = run(
            &ops::cca_rgate((cls - 1) as u32),
            &[("seq", tt as u32), ("cols", cls as u32)],
            &[],
            vec![sm[3].clone(), topk[2].clone(), vec![0.0; tt], vec![0.0; tt]],
            none(4),
        );
        // Reference router.
        let mut h1 = gemm_ref(&mlp_in, tt, rh, &fc1w, rh);
        for (i, v) in h1.iter_mut().enumerate() {
            *v = gelu(*v + fc1b[i % rh]);
        }
        let mut h2 = gemm_ref(&h1, tt, rh, &fc2w, rh);
        for (i, v) in h2.iter_mut().enumerate() {
            *v = gelu(*v + fc2b[i % rh]);
        }
        let logits_r = gemm_ref(&h2, tt, rh, &outw, cls);
        let mut probs_r = vec![0.0f32; tt * cls];
        let mut midx_r = vec![0.0f32; tt];
        let mut mprob_r = vec![0.0f32; tt];
        for t in 0..tt {
            let row = &logits_r[t * cls..(t + 1) * cls];
            let mxv = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - mxv).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for c in 0..cls {
                probs_r[t * cls + c] = exps[c] / sum;
            }
            let mut best = 0usize;
            let mut bv = f32::NEG_INFINITY;
            for c in 0..cls {
                let v = probs_r[t * cls + c] + bal[c];
                if v > bv {
                    bv = v;
                    best = c;
                }
            }
            if best < cls - 1 {
                midx_r[t] = best as f32;
                mprob_r[t] = probs_r[t * cls + best];
            }
        }
        for (i, (a, b)) in rg[2].iter().zip(midx_r.iter()).enumerate() {
            assert_eq!(*a, *b, "midx {i}");
        }
        for (i, (a, b)) in rg[3].iter().zip(mprob_r.iter()).enumerate() {
            assert!(close(*a, *b), "mprob {i}: {a} vs {b}");
        }
        // Experts: host sort by expert (skip excluded), ragged gate/up + down.
        let nexp = cls - 1;
        let mut packed: Vec<usize> = Vec::new();
        let mut pos = vec![-1.0f32; tt];
        for e in 0..nexp {
            for t in 0..tt {
                if midx_r[t] as usize == e {
                    pos[t] = packed.len() as f32;
                    packed.push(t);
                }
            }
        }
        let p = packed.len();
        let mut offs = vec![0u32; nexp + 1];
        for e in 0..nexp {
            offs[e + 1] = offs[e] + (0..tt).filter(|&t| midx_r[t] as usize == e).count() as u32;
        }
        let (wgu, wdn_e) = (ramp(nexp * hh * 2 * iw, 0.01), ramp(nexp * iw * hh, 0.011));
        let gu = run(
            &ops::ragged_gemm(false, false, TileSchedule::default()),
            &[
                ("experts", nexp as u32),
                ("experts_p1", (nexp + 1) as u32),
                ("rows", tt as u32),
                ("tokens", p as u32),
                ("n", (2 * iw) as u32),
                ("k", hh as u32),
            ],
            &[1.0],
            vec![
                pn[3].clone(),
                wgu.clone(),
                vec![0.0; p * 2 * iw],
                vec![],
                vec![],
            ],
            vec![
                vec![],
                vec![],
                vec![],
                offs.clone(),
                packed.iter().map(|&v| v as u32).collect(),
            ],
        );
        let silu = run(
            &ops::cca_silu(),
            &[
                ("rows", p as u32),
                ("iw", iw as u32),
                ("guw", (2 * iw) as u32),
            ],
            &[],
            vec![gu[2].clone(), vec![0.0; p * iw]],
            none(2),
        );
        let dn = run(
            &ops::ragged_gemm(false, false, TileSchedule::default()),
            &[
                ("experts", nexp as u32),
                ("experts_p1", (nexp + 1) as u32),
                ("rows", p as u32),
                ("tokens", p as u32),
                ("n", hh as u32),
                ("k", iw as u32),
            ],
            &[1.0],
            vec![
                silu[1].clone(),
                wdn_e.clone(),
                vec![0.0; p * hh],
                vec![],
                vec![],
            ],
            vec![
                vec![],
                vec![],
                vec![],
                offs.clone(),
                (0..p as u32).collect(),
            ],
        );
        let comb = run(
            &ops::cca_combine(),
            &[
                ("seq", tt as u32),
                ("hidden", hh as u32),
                ("packed", p as u32),
            ],
            &[],
            vec![
                dn[2].clone(),
                pos.clone(),
                rg[3].clone(),
                vec![0.0; tt * hh],
            ],
            none(4),
        );
        let (sh2, bh2, sr2, br2) = (
            ramp(hh, 0.03),
            ramp(hh, 0.02),
            ramp(hh, 0.025),
            ramp(hh, 0.015),
        );
        let fin = run(
            &ops::cca_rscale(),
            &[("seq", tt as u32), ("hidden", hh as u32)],
            &[],
            vec![
                comb[3].clone(),
                rs[6].clone(),
                sh2.clone(),
                bh2.clone(),
                sr2.clone(),
                br2.clone(),
                vec![0.0; tt * hh],
            ],
            none(7),
        );
        // Reference experts + combine + final scale.
        let mut moe_ref = vec![0.0f32; tt * hh];
        for t in 0..tt {
            let e = midx_r[t] as usize;
            if mprob_r[t] == 0.0 {
                continue;
            }
            for j in 0..hh {
                let mut acc = 0.0f32;
                for l in 0..iw {
                    let g = (0..hh)
                        .map(|i| post_ref[t * hh + i] * wgu[(e * hh + i) * 2 * iw + l])
                        .sum::<f32>();
                    let u = (0..hh)
                        .map(|i| post_ref[t * hh + i] * wgu[(e * hh + i) * 2 * iw + iw + l])
                        .sum::<f32>();
                    let act = g / (1.0 + (-g).exp()) * u;
                    acc += act * wdn_e[(e * iw + l) * hh + j];
                }
                moe_ref[t * hh + j] = acc * mprob_r[t];
            }
        }
        for t in 0..tt {
            for i in 0..hh {
                let want =
                    (moe_ref[t * hh + i] + bh2[i]) * sh2[i] + (rs[6][t * hh + i] + br2[i]) * sr2[i];
                let got = fin[6][t * hh + i];
                assert!(close(got, want), "fin t{t} i{i}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn canvas_ref() {
        // Single-forward canvas attention vs an inline reference predicate:
        // rows < c0 causal; canvas rows see prefix + self only (anti-leak).
        let (h, sq, sk, d, c0) = (2usize, 6usize, 6usize, 4usize, 3usize);
        let env = [
            ("heads", 2),
            ("seq_q", 6),
            ("seq_kv", 6),
            ("head_dim", 4),
            ("canvas0", 3),
        ];
        let (q, k, v) = (
            ramp(h * sq * d, 0.4),
            ramp(h * sk * d, 0.3),
            ramp(h * sk * d, 0.2),
        );
        let spec = ops::flash_canvas(TileSchedule::default());
        let out = run(
            &spec,
            &env,
            &[0.5],
            vec![q.clone(), k.clone(), v.clone(), vec![0.0; h * sq * d]],
            none(4),
        );
        let visible = |qi: usize, kj: usize| -> bool {
            if qi < c0 {
                kj <= qi
            } else {
                kj < c0 || kj == qi
            }
        };
        for hh in 0..h {
            for i in 0..sq {
                let ok: Vec<usize> = (0..sk).filter(|&j| visible(i, j)).collect();
                let sc: Vec<f32> = ok
                    .iter()
                    .map(|&j| {
                        0.5 * (0..d)
                            .map(|x| q[(hh * sq + i) * d + x] * k[(hh * sk + j) * d + x])
                            .sum::<f32>()
                    })
                    .collect();
                let hi = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let den: f32 = sc.iter().map(|s| (s - hi).exp()).sum();
                for x in 0..d {
                    let mut want = 0.0f32;
                    for (idx, &j) in ok.iter().enumerate() {
                        want += (sc[idx] - hi).exp() / den * v[(hh * sk + j) * d + x];
                    }
                    let got = out[3][(hh * sq + i) * d + x];
                    assert!(close(got, want), "canvas h{hh} i{i} x{x}: {got} vs {want}");
                }
            }
        }
        // Anti-leak probe: perturbing another canvas row's K/V must not
        // change this canvas row's output, but perturbing its own must.
        let mut v2 = v.clone();
        v2[(0 * sk + 5) * d] += 10.0;
        let out2 = run(
            &spec,
            &env,
            &[0.5],
            vec![q.clone(), k.clone(), v2, vec![0.0; h * sq * d]],
            none(4),
        );
        for x in 0..d {
            assert!(close(out[3][4 * d + x], out2[3][4 * d + x]), "leak at x{x}");
        }
        assert!(!close(out[3][5 * d], out2[3][5 * d]), "self row unaffected");
        // Bottom-right alignment: queries are the trailing canvas rows
        // (sq=3 over sk=6, offset 3): qa = qi + 3, all canvas when c0=3.
        let env2 = [
            ("heads", 2),
            ("seq_q", 3),
            ("seq_kv", 6),
            ("head_dim", 4),
            ("canvas0", 3),
        ];
        let q3 = ramp(h * 3 * d, 0.4);
        let out3 = run(
            &spec,
            &env2,
            &[0.5],
            vec![q3.clone(), k.clone(), v.clone(), vec![0.0; h * 3 * d]],
            none(4),
        );
        for i in 0..3 {
            let qa = i + 3;
            let ok: Vec<usize> = (0..sk).filter(|&j| j < c0 || j == qa).collect();
            let sc: Vec<f32> = ok
                .iter()
                .map(|&j| {
                    0.5 * (0..d)
                        .map(|x| q3[(0 * 3 + i) * d + x] * k[j * d + x])
                        .sum::<f32>()
                })
                .collect();
            let hi = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let den: f32 = sc.iter().map(|s| (s - hi).exp()).sum();
            for x in 0..d {
                let mut want = 0.0f32;
                for (idx, &j) in ok.iter().enumerate() {
                    want += (sc[idx] - hi).exp() / den * v[j * d + x];
                }
                let got = out3[3][i * d + x];
                assert!(close(got, want), "aligned i{i} x{x}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn zaya_oracle() {
        // P1c: full tiny Zaya decoder layer vs HF transformers oracle dump
        // (.cache/kpop/zaya_oracle.py on Modal, seed search for router
        // margin). Skips when BAUX_ZAYA_DUMP is unset (CI without dump).
        let Ok(path) = std::env::var("BAUX_ZAYA_DUMP") else {
            return;
        };
        let text = std::fs::read_to_string(&path).expect("oracle dump read");
        let b64vals = |s: &str| -> Vec<u8> {
            let mut table = [255u8; 256];
            for (i, c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
                .iter()
                .enumerate()
            {
                table[*c as usize] = i as u8;
            }
            let mut out = Vec::new();
            let mut acc: u32 = 0;
            let mut nbits = 0u32;
            for c in s.bytes() {
                if c == b'=' {
                    break;
                }
                let v = table[c as usize];
                assert!(v != 255, "bad b64 char");
                acc = (acc << 6) | u32::from(v);
                nbits += 6;
                if nbits >= 8 {
                    nbits -= 8;
                    out.push((acc >> nbits) as u8);
                }
            }
            out
        };
        let tensor = |key: &str| -> Vec<f32> {
            let pat = format!("\"{key}\"");
            let at = text.find(&pat).unwrap_or_else(|| panic!("missing {key}"));
            let dmark = "\"data\": \"";
            let d0 = text[at..]
                .find(dmark)
                .unwrap_or_else(|| panic!("no data for {key}"))
                + at
                + dmark.len();
            let d1 = text[d0..].find('"').expect("unterminated data") + d0;
            let raw = b64vals(&text[d0..d1]);
            assert!(raw.len() % 4 == 0, "{key} byte len");
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let near = |got: &[f32], want: &[f32], tol: f32, label: &str| {
            assert_eq!(got.len(), want.len(), "{label} len");
            let mut worst = 0.0f32;
            let mut wi = 0usize;
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                let d = (g - w).abs() / (1.0 + w.abs());
                if d > worst {
                    worst = d;
                    wi = i;
                }
            }
            assert!(
                worst <= tol,
                "{label}: worst rel {worst} at {wi}: {} vs {}",
                got[wi],
                want[wi]
            );
        };
        let (tt, hh, qh, kvh, hd) = (4usize, 16usize, 4usize, 2usize, 8usize);
        let (qd, kvd, vd) = (qh * hd, kvh * hd, kvh * hd / 2);
        let (chan, grp) = ((qh + kvh) * hd, qh + kvh);
        let (rh, cls, iw) = (8usize, 3usize, 8usize);
        let qkv = qd + kvd + 2 * vd;
        let gemm = |a: &[f32], w: &[f32], m: usize, n: usize, k: usize| -> Vec<f32> {
            run(
                &ops::bgemm(false, false, false, TileSchedule::default()),
                &[
                    ("batch", 1),
                    ("m", m as u32),
                    ("n", n as u32),
                    ("k", k as u32),
                ],
                &[1.0],
                vec![a.to_vec(), w.to_vec(), vec![0.0; m * n]],
                none(3),
            )[2]
            .clone()
        };
        let rms = |x: &[f32], w: &[f32], m: usize, n: usize| -> Vec<f32> {
            run(
                &ops::rms_norm(),
                &[("m", m as u32), ("n", n as u32)],
                &[1.0 / n as f32, 1e-5],
                vec![x.to_vec(), w.to_vec(), vec![0.0; m], vec![0.0; m * n]],
                none(4),
            )[3]
            .clone()
        };
        let x = tensor("x_in");
        // Input scale: (x + in_bias) * in_scale via rscale with zeroed r-branch.
        let x1 = run(
            &ops::cca_rscale(),
            &[("seq", tt as u32), ("hidden", hh as u32)],
            &[],
            vec![
                x.clone(),
                vec![0.0; tt * hh],
                tensor("in_scale"),
                tensor("in_bias"),
                vec![0.0; hh],
                vec![0.0; hh],
                vec![0.0; tt * hh],
            ],
            none(7),
        )[6]
        .clone();
        let xn = rms(&x1, &tensor("w_innorm"), tt, hh);
        near(&xn, &tensor("s_innorm"), 2e-3, "input_layernorm");
        // Projections + CCA convs + residuals.
        let qp = gemm(&xn, &tensor("wq"), tt, qd, hh);
        let kp = gemm(&xn, &tensor("wk"), tt, kvd, hh);
        let vc = gemm(&xn, &tensor("wvc"), tt, vd, hh);
        let vdp = gemm(&xn, &tensor("wvd"), tt, vd, hh);
        let mut qkvv = vec![0.0f32; tt * qkv];
        for t in 0..tt {
            let dst = &mut qkvv[t * qkv..(t + 1) * qkv];
            dst[..qd].copy_from_slice(&qp[t * qd..(t + 1) * qd]);
            dst[qd..qd + kvd].copy_from_slice(&kp[t * kvd..(t + 1) * kvd]);
            dst[qd + kvd..qd + kvd + vd].copy_from_slice(&vc[t * vd..(t + 1) * vd]);
            dst[qd + kvd + vd..].copy_from_slice(&vdp[t * vd..(t + 1) * vd]);
        }
        let mut qkpad = vec![0.0f32; (tt + 2) * chan];
        for t in 0..tt {
            qkpad[(t + 2) * chan..(t + 3) * chan].copy_from_slice(&qkvv[t * qkv..t * qkv + chan]);
        }
        let mut wdw = tensor("dw0");
        wdw.extend_from_slice(&tensor("dw1"));
        let t1 = tt + 1;
        let dwb = run(
            &ops::cca_dconv(),
            &[
                ("grow", (grp * hd) as u32),
                ("t1", t1 as u32),
                ("chan", chan as u32),
                ("hd", hd as u32),
                ("tp", (tt + 2) as u32),
            ],
            &[],
            vec![qkpad, wdw, vec![0.0; grp * t1 * hd]],
            none(3),
        )[2]
        .clone();
        let genv = [("grp", grp as u32), ("hd", hd as u32), ("tout", tt as u32)];
        let pack_tap = |shift: usize| -> Vec<f32> {
            let mut o = vec![0.0f32; grp * hd * tt];
            for g in 0..grp {
                for c in 0..hd {
                    for t in 0..tt {
                        o[(g * hd + c) * tt + t] = dwb[(g * hd + c) * t1 + t + shift];
                    }
                }
            }
            o
        };
        let c0 = run(
            &ops::cca_gconv(false),
            &genv,
            &[],
            vec![tensor("gw0"), pack_tap(0), vec![0.0; grp * hd * tt]],
            none(3),
        );
        let cv = run(
            &ops::cca_gconv(true),
            &genv,
            &[],
            vec![tensor("gw1"), pack_tap(1), c0[2].clone()],
            none(3),
        )[2]
        .clone();
        let qr = run(
            &ops::cca_qres(2),
            &[
                ("seq", tt as u32),
                ("qdim", qd as u32),
                ("hd", hd as u32),
                ("qkv", qkv as u32),
                ("cvlen", (grp * hd * tt) as u32),
            ],
            &[],
            vec![cv.clone(), qkvv.clone(), vec![0.0; tt * qd]],
            none(3),
        )[2]
        .clone();
        let kr = run(
            &ops::cca_kres((qh / kvh) as u32),
            &[
                ("seq", tt as u32),
                ("kvdim", kvd as u32),
                ("hd", hd as u32),
                ("qdim", qd as u32),
                ("qkv", qkv as u32),
                ("cvlen", (grp * hd * tt) as u32),
            ],
            &[],
            vec![cv, qkvv.clone(), vec![0.0; tt * kvd]],
            none(3),
        )[2]
        .clone();
        near(&qr, &tensor("s_q"), 2e-3, "q_proj_conv_res");
        near(&kr, &tensor("s_k"), 2e-3, "k_proj_conv_res");
        let mut vcur = vec![0.0f32; tt * vd];
        let mut vpad = vec![0.0f32; (tt + 1) * vd];
        for t in 0..tt {
            vcur[t * vd..(t + 1) * vd]
                .copy_from_slice(&qkvv[t * qkv + qd + kvd..t * qkv + qd + kvd + vd]);
            vpad[(t + 1) * vd..(t + 2) * vd]
                .copy_from_slice(&qkvv[t * qkv + qd + kvd + vd..t * qkv + qkv]);
        }
        let vv = run(
            &ops::cca_vdel(),
            &[
                ("seq", tt as u32),
                ("kvdim", kvd as u32),
                ("hd", hd as u32),
                ("vhalf", (hd / 2) as u32),
                ("tp", (tt + 1) as u32),
                ("vdim", vd as u32),
            ],
            &[],
            vec![vcur, vpad, vec![0.0; tt * kvd]],
            none(3),
        )[2]
        .clone();
        near(&vv, &tensor("s_v"), 2e-3, "v_current_delayed");
        // QK norms (HF: sqrt(hd)/max(||x||, f32_eps); builder eps ~ same).
        let eps = f32::EPSILON;
        let qn = run(
            &ops::cca_qkn(),
            &[("rows", (tt * qh) as u32), ("hd", hd as u32)],
            &[eps],
            vec![qr.clone(), vec![0.0; tt * qh], vec![0.0; tt * qd]],
            none(3),
        )[2]
        .clone();
        let kn = run(
            &ops::cca_knn(),
            &[
                ("rows", (tt * kvh) as u32),
                ("seq", tt as u32),
                ("hd", hd as u32),
                ("kvh", kvh as u32),
            ],
            &[eps],
            vec![kr, tensor("temp"), vec![0.0; tt * kvh], vec![0.0; tt * kvd]],
            none(4),
        )[3]
        .clone();
        near(&qn, &tensor("s_qn"), 2e-3, "qk_norm_q");
        near(&kn, &tensor("s_kn"), 2e-3, "qk_norm_k_temp");
        // Rope per head: rows are (t, head); theta 5e6, rot=4 of hd=8.
        let rot = 4usize;
        let theta = 5_000_000.0f32;
        let rope_rows = |x: &[f32], heads: usize| -> Vec<f32> {
            let rows = tt * heads;
            let mut cos = vec![0.0f32; rows * hd];
            let mut sin = vec![0.0f32; rows * hd];
            for r in 0..rows {
                let t = r / heads;
                for j in 0..hd {
                    if j < rot {
                        let f = theta.powf(-2.0 * (j % (rot / 2)) as f32 / rot as f32);
                        let a = t as f32 * f;
                        cos[r * hd + j] = a.cos();
                        sin[r * hd + j] = a.sin();
                    } else {
                        cos[r * hd + j] = 1.0;
                    }
                }
            }
            run(
                &ops::cca_rope(rot as u32),
                &[("seq", rows as u32), ("cols", hd as u32)],
                &[],
                vec![x.to_vec(), cos, sin, vec![0.0; rows * hd]],
                none(4),
            )[3]
            .clone()
        };
        let qrope = rope_rows(&qn, qh);
        let krope = rope_rows(&kn, kvh);
        let hmaj = |x: &[f32], heads: usize, kv_of: &dyn Fn(usize) -> usize| -> Vec<f32> {
            let src_heads = x.len() / (tt * hd);
            let mut o = vec![0.0f32; heads * tt * hd];
            for h in 0..heads {
                for t in 0..tt {
                    for j in 0..hd {
                        o[(h * tt + t) * hd + j] = x[(t * src_heads + kv_of(h)) * hd + j];
                    }
                }
            }
            o
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let att = run(
            &ops::flash_attn(true, TileSchedule::default()),
            &[
                ("heads", qh as u32),
                ("seq_q", tt as u32),
                ("seq_kv", tt as u32),
                ("head_dim", hd as u32),
            ],
            &[scale],
            vec![
                hmaj(&qrope, qh, &|h| h),
                hmaj(&krope, qh, &|h| h / (qh / kvh)),
                hmaj(&vv, qh, &|h| h / (qh / kvh)),
                vec![0.0; qh * tt * hd],
            ],
            none(4),
        )[3]
        .clone();
        let mut attn_tm = vec![0.0f32; tt * qd];
        for h in 0..qh {
            for t in 0..tt {
                for j in 0..hd {
                    attn_tm[(t * qh + h) * hd + j] = att[(h * tt + t) * hd + j];
                }
            }
        }
        let attout = gemm(&attn_tm, &tensor("wo"), tt, hh, qd);
        near(&attout, &tensor("s_attnout"), 2e-3, "attn_o_proj");
        let rscale = |h: &[f32], r: &[f32], p: &str| -> Vec<f32> {
            run(
                &ops::cca_rscale(),
                &[("seq", tt as u32), ("hidden", hh as u32)],
                &[],
                vec![
                    h.to_vec(),
                    r.to_vec(),
                    tensor(&format!("{p}_sh")),
                    tensor(&format!("{p}_bh")),
                    tensor(&format!("{p}_sr")),
                    tensor(&format!("{p}_br")),
                    vec![0.0; tt * hh],
                ],
                none(7),
            )[6]
            .clone()
        };
        let rs1 = rscale(&attout, &x1, "rs1");
        near(&rs1, &tensor("s_rs1"), 2e-3, "post_attn_residual_scale");
        let postn = rms(&rs1, &tensor("w_postnorm"), tt, hh);
        near(
            &postn,
            &tensor("s_postnorm"),
            2e-3,
            "post_attention_layernorm",
        );
        // Router (layer 0: no EDA). GELU: builder tanh approx vs HF exact
        // erf — logits tolerance widened accordingly.
        let rdown = gemm(&postn, &tensor("wdown"), tt, rh, hh);
        let rstate = run(
            &ops::add_bias(),
            &[("seq", tt as u32), ("cols", rh as u32)],
            &[],
            vec![rdown, tensor("bdown"), vec![0.0; tt * rh]],
            none(3),
        )[2]
        .clone();
        near(&rstate, &tensor("s_rstate"), 2e-3, "router_down_state");
        let mlp_in = rms(&rstate, &tensor("w_rnorm"), tt, rh);
        let gelu_stage = |x: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
            let g = gemm(x, w, tt, rh, rh);
            run(
                &ops::cca_gelu(),
                &[("seq", tt as u32), ("cols", rh as u32)],
                &[],
                vec![g, b.to_vec(), vec![0.0; tt * rh]],
                none(3),
            )[2]
            .clone()
        };
        let h1 = gelu_stage(&mlp_in, &tensor("fc1w"), &tensor("fc1b"));
        let h2 = gelu_stage(&h1, &tensor("fc2w"), &tensor("fc2b"));
        let logits = gemm(&h2, &tensor("outw"), tt, cls, rh);
        near(
            &logits,
            &tensor("s_rlogits"),
            1e-2,
            "router_logits_geluapprox",
        );
        let mx = run(
            &ops::cca_smax(),
            &[("seq", tt as u32), ("cols", cls as u32)],
            &[],
            vec![logits.clone(), vec![0.0; tt]],
            none(2),
        )[1]
        .clone();
        let probs = run(
            &ops::cca_soft(),
            &[("seq", tt as u32), ("cols", cls as u32)],
            &[],
            vec![logits, mx, vec![0.0; tt], vec![0.0; tt * cls]],
            none(4),
        )[3]
        .clone();
        let biased = run(
            &ops::add_bias(),
            &[("seq", tt as u32), ("cols", cls as u32)],
            &[],
            vec![probs.clone(), tensor("bal"), vec![0.0; tt * cls]],
            none(3),
        )[2]
        .clone();
        let topk = run(
            &super::super::super::bo::bo_topk(true),
            &[("rows", tt as u32), ("cols", cls as u32), ("k", 1)],
            &[],
            vec![biased, vec![0.0; tt], vec![0.0; tt]],
            none(3),
        );
        let rg = run(
            &ops::cca_rgate((cls - 1) as u32),
            &[("seq", tt as u32), ("cols", cls as u32)],
            &[],
            vec![probs, topk[2].clone(), vec![0.0; tt], vec![0.0; tt]],
            none(4),
        );
        let want_idx = tensor("s_ridx");
        for t in 0..tt {
            assert_eq!(rg[2][t] as u32, want_idx[t] as u32, "router idx t{t}");
        }
        near(&rg[3], &tensor("s_rprobs"), 1e-2, "router_probs");
        // Experts (host sort mirrors HF expert loop order).
        let nexp = cls - 1;
        let mut packed: Vec<usize> = Vec::new();
        let mut pos = vec![-1.0f32; tt];
        for e in 0..nexp {
            for t in 0..tt {
                if rg[2][t] as usize == e && rg[3][t] != 0.0 {
                    pos[t] = packed.len() as f32;
                    packed.push(t);
                }
            }
        }
        let p = packed.len();
        let mut offs = vec![0u32; nexp + 1];
        for e in 0..nexp {
            offs[e + 1] = offs[e]
                + (0..tt)
                    .filter(|&t| rg[2][t] as usize == e && rg[3][t] != 0.0)
                    .count() as u32;
        }
        let gu = run(
            &ops::ragged_gemm(false, false, TileSchedule::default()),
            &[
                ("experts", nexp as u32),
                ("experts_p1", (nexp + 1) as u32),
                ("rows", tt as u32),
                ("tokens", p as u32),
                ("n", (2 * iw) as u32),
                ("k", hh as u32),
            ],
            &[1.0],
            vec![
                postn.clone(),
                tensor("wgu"),
                vec![0.0; p * 2 * iw],
                vec![],
                vec![],
            ],
            vec![
                vec![],
                vec![],
                vec![],
                offs.clone(),
                packed.iter().map(|&v| v as u32).collect(),
            ],
        )[2]
        .clone();
        let silu = run(
            &ops::cca_silu(),
            &[
                ("rows", p as u32),
                ("iw", iw as u32),
                ("guw", (2 * iw) as u32),
            ],
            &[],
            vec![gu, vec![0.0; p * iw]],
            none(2),
        )[1]
        .clone();
        let dn = run(
            &ops::ragged_gemm(false, false, TileSchedule::default()),
            &[
                ("experts", nexp as u32),
                ("experts_p1", (nexp + 1) as u32),
                ("rows", p as u32),
                ("tokens", p as u32),
                ("n", hh as u32),
                ("k", iw as u32),
            ],
            &[1.0],
            vec![silu, tensor("wdne"), vec![0.0; p * hh], vec![], vec![]],
            vec![vec![], vec![], vec![], offs, (0..p as u32).collect()],
        )[2]
        .clone();
        let comb = run(
            &ops::cca_combine(),
            &[
                ("seq", tt as u32),
                ("hidden", hh as u32),
                ("packed", p as u32),
            ],
            &[],
            vec![dn, pos, rg[3].clone(), vec![0.0; tt * hh]],
            none(4),
        )[3]
        .clone();
        near(&comb, &tensor("s_experts"), 5e-3, "moe_experts");
        let fin = rscale(&comb, &rs1, "rs2");
        near(&fin, &tensor("s_final"), 5e-3, "post_mlp_residual_scale");
        let fnorm = rms(&fin, &tensor("w_fnorm"), tt, hh);
        near(&fnorm, &tensor("s_fnorm"), 5e-3, "model_final_norm");
    }

    #[test]
    fn canvaspull() {
        // TiDAR pullback: canvas_pull vs direct masked-softmax
        // pullback reference + finite-difference gradient checks through
        // the flash_canvas forward (independent of the pull formulas).
        let (h, kvh, sq, sk, d, c0) = (2usize, 1usize, 6usize, 6usize, 4usize, 3usize);
        let scale = 0.5f32;
        let env = [
            ("heads", h as u32),
            ("kv_heads", kvh as u32),
            ("seq_q", sq as u32),
            ("seq_kv", sk as u32),
            ("head_dim", d as u32),
            ("block_size", 2),
            ("sel_k", 3),
            ("canvas0", c0 as u32),
        ];
        let (q, k, v) = (
            ramp(h * sq * d, 0.3),
            ramp(kvh * sk * d, 0.25),
            ramp(kvh * sk * d, 0.2),
        );
        let do_in = ramp(h * sq * d, 0.15);
        let visible = |qi: usize, kj: usize| -> bool {
            if qi < c0 {
                kj <= qi
            } else {
                kj < c0 || kj == qi
            }
        };
        // Forward reference: out + natural-log lse + d_dot.
        let mut out = vec![0.0f32; h * sq * d];
        let mut lse_nat = vec![0.0f32; h * sq];
        let mut ddot = vec![0.0f32; h * sq];
        let mut probs = vec![0.0f32; h * sq * sk];
        for hh in 0..h {
            let kv = hh / (h / kvh);
            for i in 0..sq {
                let ok: Vec<usize> = (0..sk).filter(|&j| visible(i, j)).collect();
                let sc: Vec<f32> = ok
                    .iter()
                    .map(|&j| {
                        scale
                            * (0..d)
                                .map(|x| q[(hh * sq + i) * d + x] * k[(kv * sk + j) * d + x])
                                .sum::<f32>()
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let den: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
                lse_nat[hh * sq + i] = mx + den.ln();
                for (idx, &j) in ok.iter().enumerate() {
                    let p = (sc[idx] - mx).exp() / den;
                    probs[(hh * sq + i) * sk + j] = p;
                    for x in 0..d {
                        out[(hh * sq + i) * d + x] += p * v[(kv * sk + j) * d + x];
                    }
                }
                ddot[hh * sq + i] = (0..d)
                    .map(|x| out[(hh * sq + i) * d + x] * do_in[(hh * sq + i) * d + x])
                    .sum();
            }
        }
        let lse_log2: Vec<f32> = lse_nat
            .iter()
            .map(|v| v / core::f32::consts::LN_2)
            .collect();
        // Direct pullback reference.
        let (mut dq_ref, mut dk_ref, mut dv_ref) = (
            vec![0.0f32; h * sq * d],
            vec![0.0f32; kvh * sk * d],
            vec![0.0f32; kvh * sk * d],
        );
        for hh in 0..h {
            let kv = hh / (h / kvh);
            for i in 0..sq {
                let di = ddot[hh * sq + i];
                for j in 0..sk {
                    if !visible(i, j) {
                        continue;
                    }
                    let p = probs[(hh * sq + i) * sk + j];
                    let dp: f32 = (0..d)
                        .map(|x| do_in[(hh * sq + i) * d + x] * v[(kv * sk + j) * d + x])
                        .sum();
                    let ds = scale * p * (dp - di);
                    for x in 0..d {
                        dq_ref[(hh * sq + i) * d + x] += ds * k[(kv * sk + j) * d + x];
                        dk_ref[(kv * sk + j) * d + x] += ds * q[(hh * sq + i) * d + x];
                        dv_ref[(kv * sk + j) * d + x] += p * do_in[(hh * sq + i) * d + x];
                    }
                }
            }
        }
        let u32s: Vec<Vec<u32>> = (0..10)
            .map(|i| if i == 4 { vec![0u32; sq] } else { Vec::new() })
            .collect();
        let res = run(
            &ops::canvas_pull(TileSchedule::default()),
            &env,
            &[scale],
            vec![
                q.clone(),
                k.clone(),
                v.clone(),
                do_in.clone(),
                vec![0.0; sq],
                vec![0.0; h * sq * d],
                vec![0.0; kvh * sk * d],
                vec![0.0; kvh * sk * d],
                lse_log2,
                ddot.clone(),
            ],
            u32s,
        );
        for (label, got, want) in [
            ("dq", &res[5], &dq_ref),
            ("dk", &res[6], &dk_ref),
            ("dv", &res[7], &dv_ref),
        ] {
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(close(*g, *w), "canvas_pull {label} {i}: {g} vs {w}");
            }
        }
        // Finite differences through flash_canvas forward: loss = <out, do>.
        let fwd_env = [
            ("heads", h as u32),
            ("seq_q", sq as u32),
            ("seq_kv", sk as u32),
            ("head_dim", d as u32),
            ("canvas0", c0 as u32),
        ];
        let loss_of = |q: &[f32], k: &[f32], v: &[f32]| -> f32 {
            let rep = |x: &[f32]| -> Vec<f32> {
                // Pre-repeat KV heads to q heads (FlashAttn layout).
                let mut o = vec![0.0f32; h * sk * d];
                for hh in 0..h {
                    let kv = hh / (h / kvh);
                    o[hh * sk * d..(hh + 1) * sk * d]
                        .copy_from_slice(&x[kv * sk * d..(kv + 1) * sk * d]);
                }
                o
            };
            let o = run(
                &ops::flash_canvas(TileSchedule::default()),
                &fwd_env,
                &[scale],
                vec![q.to_vec(), rep(k), rep(v), vec![0.0; h * sq * d]],
                none(4),
            )[3]
            .clone();
            o.iter().zip(do_in.iter()).map(|(a, b)| a * b).sum()
        };
        let eps = 1e-3f32;
        let fd = |which: u32, idx: usize| -> f32 {
            let mk = |sign: f32| -> f32 {
                let (mut q2, mut k2, mut v2) = (q.clone(), k.clone(), v.clone());
                let (tgt, off) = match which {
                    0 => (&mut q2, idx),
                    1 => (&mut k2, idx),
                    _ => (&mut v2, idx),
                };
                tgt[off] += sign * eps;
                loss_of(&q2, &k2, &v2)
            };
            (mk(1.0) - mk(-1.0)) / (2.0 * eps)
        };
        // dq at a committed query and at a canvas query (diagonal path).
        for idx in [(0 * sq + 1) * d, (1 * sq + 4) * d + 2] {
            let g = fd(0, idx);
            assert!(
                (g - res[5][idx]).abs() <= 2e-3 * (1.0 + res[5][idx].abs()),
                "fd dq {idx}: {g} vs {}",
                res[5][idx]
            );
        }
        // dk at a canvas key: only its diagonal query contributes.
        let kidx = (0 * sk + 5) * d + 1;
        let g = fd(1, kidx);
        assert!(
            (g - res[6][kidx]).abs() <= 2e-3 * (1.0 + res[6][kidx].abs()),
            "fd dk {kidx}: {g} vs {}",
            res[6][kidx]
        );
        // dv at a committed key.
        let vidx = (0 * sk + 2) * d + 3;
        let g = fd(2, vidx);
        assert!(
            (g - res[7][vidx]).abs() <= 2e-3 * (1.0 + res[7][vidx].abs()),
            "fd dv {vidx}: {g} vs {}",
            res[7][vidx]
        );
    }
}
