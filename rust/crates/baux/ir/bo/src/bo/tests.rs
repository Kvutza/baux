use super::*;
use crate::target::{Cpu, State};
use crate::{cpu, hlo, metal, tileir};
use semantics::neighbor::query::{PostModel, posterior_eval};
use semantics::neighbor::{DistanceMetric, UncertaintyLaw};

#[test]
fn bo_emit() {
    let specs = canonical_bo();
    let env = [
        ("q", 8),
        ("m", 2),
        ("qtr", 4),
        ("k", 4),
        ("qk", 32),
        ("d", 6),
        ("nobj", 3),
        ("count", 64),
        ("rows", 2),
        ("cols", 8),
        ("qm", 16),
        ("sqm", 32),
        ("ink", 8),
        ("nobs", 16),
        ("met", 2),
        ("total", 16),
        ("pairs", 16),
        ("dim", 6),
        ("tstart", 0),
        ("trows", 8),
    ];
    for spec in &specs {
        spec.validate().expect(spec.name);
        let _ = hlo::emit_hlo(spec, &env).expect(spec.name);
        for sm in [80u32, 90, 100] {
            let _ = tileir::emit_bytecode(spec, sm, tileir::TileIrVersion::V13_3).expect(spec.name);
        }
        match cpu::emit_rust(spec) {
            Ok(rs) => assert!(rs.contains(spec.name)),
            Err(_) => assert!(matches!(spec.pattern, Pattern::TopK { .. })),
        }
    }
    let prog = crate::Program {
        name: "bo_all",
        kernels: specs,
    };
    let msl = metal::emit_program(&prog).unwrap();
    assert!(msl.contains("bo_post"));
    assert!(msl.contains("bo_thompson"));
    assert!(msl.contains("bo_trbest"));
}

#[test]
fn topk_parity() {
    use semantics::neighbor::TopK;

    // Smallest-k with ties: must match host `TopK` (ascending, smaller
    // index first on ties) exactly.
    let spec = bo_topk(false);
    spec.validate().expect("bo_topk_min");
    let env = [("rows", 2), ("cols", 8), ("k", 3)];
    let inp = vec![
        3.0f32, 1.0, 1.0, 4.0, 2.0, 5.0, 0.5, 9.0, 2.0, 2.0, 0.25, 7.0, 2.0, 1.0, 8.0, 0.25,
    ];
    let mut f_bufs = vec![inp.clone(), vec![0.0f32; 6], vec![0.0f32; 6]];
    let mut u_bufs = vec![Vec::new(), Vec::new(), Vec::new()];
    cpu::eval_kernel(&spec, &env, &[], &mut f_bufs, &mut u_bufs).expect("eval min");
    for r in 0..2 {
        let mut tk = TopK::<f32, 128>::new(3);
        for c in 0..8 {
            tk = tk.push(inp[r * 8 + c], c as u32);
        }
        let host = tk.as_slice();
        for j in 0..3 {
            assert_eq!(
                f_bufs[2][r * 3 + j],
                host[j].1 as f32,
                "min idx row{r} rank{j}"
            );
            assert_eq!(
                f_bufs[1][r * 3 + j].to_bits(),
                host[j].0.to_bits(),
                "min val row{r} rank{j}"
            );
        }
    }
    assert!(metal::emit_metal(&spec).unwrap().contains("bo_topk_min"));
    let hlo_text = hlo::emit_hlo(&spec, &env).expect("hlo topk");
    assert!(hlo_text.contains("stablehlo.sort"), "{hlo_text}");
    assert!(hlo_text.contains("stablehlo.negate"), "{hlo_text}");

    // Largest-k on mixed-sign data (host TopK filters negatives; manual
    // expectation).
    let spec = bo_topk(true);
    spec.validate().expect("bo_topk_max");
    let inp2 = vec![
        1.0f32, -2.0, 3.0, 3.0, 0.5, -1.0, 2.0, 3.0, -5.0, 0.0, 0.0, 9.0, -2.0, 9.0, 1.0, 4.0,
    ];
    let mut f_bufs = vec![inp2, vec![0.0f32; 6], vec![0.0f32; 6]];
    let mut u_bufs = vec![Vec::new(), Vec::new(), Vec::new()];
    cpu::eval_kernel(&spec, &env, &[], &mut f_bufs, &mut u_bufs).expect("eval max");
    // row0 largest 3: (3,2),(3,3),(3,7); row1: (9,3),(9,5),(4,7)
    assert_eq!(f_bufs[2], vec![2.0, 3.0, 7.0, 3.0, 5.0, 7.0]);
    assert_eq!(f_bufs[1], vec![3.0, 3.0, 3.0, 9.0, 9.0, 4.0]);

    // Boundaries: k=0 empty, k=cols full order, all-NaN first-unused, k>cols
    // rejected.
    let spec = bo_topk(false);
    let mut f_bufs = vec![inp.clone(), Vec::new(), Vec::new()];
    let mut u_bufs = vec![Vec::new(), Vec::new(), Vec::new()];
    cpu::eval_kernel(
        &spec,
        &[("rows", 2), ("cols", 8), ("k", 0)],
        &[],
        &mut f_bufs,
        &mut u_bufs,
    )
    .expect("eval k=0");
    assert!(f_bufs[1].is_empty() && f_bufs[2].is_empty());

    let mut f_bufs = vec![inp.clone(), vec![0.0f32; 16], vec![0.0f32; 16]];
    cpu::eval_kernel(
        &spec,
        &[("rows", 2), ("cols", 8), ("k", 8)],
        &[],
        &mut f_bufs,
        &mut u_bufs,
    )
    .expect("eval k=cols");
    assert_eq!(f_bufs[2][..8], [6.0, 1.0, 2.0, 4.0, 0.0, 3.0, 5.0, 7.0]);

    let mut f_bufs = vec![vec![f32::NAN, f32::NAN], vec![0.0f32; 1], vec![0.0f32; 1]];
    cpu::eval_kernel(
        &spec,
        &[("rows", 1), ("cols", 2), ("k", 1)],
        &[],
        &mut f_bufs,
        &mut u_bufs,
    )
    .expect("eval all-nan");
    assert_eq!(f_bufs[2], vec![0.0]);
    assert!(f_bufs[1][0].is_nan());

    let err_env = [("rows", 2), ("cols", 8), ("k", 9)];
    let mut f_bufs = vec![inp.clone(), vec![0.0f32; 18], vec![0.0f32; 18]];
    let err = cpu::eval_kernel(&spec, &err_env, &[], &mut f_bufs, &mut u_bufs)
        .expect_err("k>cols must fail");
    assert!(err.contains("k (9) > cols (8)"), "{err}");
    assert!(metal::launch(&spec, &err_env).is_err());
}

#[test]
fn bo_parity() {
    let shape = BoShape {
        regions: 3,
        qtr: 4,
        k: 5,
        dim: 6,
    };
    for law in [
        UncertaintyLaw::InversePrecision,
        UncertaintyLaw::BiasVariance,
        UncertaintyLaw::Geometric,
    ] {
        let cfg = BoCfg {
            epistemic: 0.8,
            aleatoric: 0.05,
            law,
            aff_a: -0.25,
            aff_b: 1.4,
            aff_c: 0.9,
            beta: 1.96,
        };
        let bp = lower_bo(shape, cfg).expect("lower_bo");
        let (trid, qidx) = bo_indices(shape);
        let m = shape.regions as usize;
        let qtr = shape.qtr as usize;
        let q = shape.queries() as usize;
        let k = shape.k as usize;
        let d = shape.dim as usize;
        let qk = q * k;

        let cen: Vec<f32> = (0..m * d)
            .map(|i| ((i * 7 + 3) % 19) as f32 / 19.0)
            .collect();
        let rad: Vec<f32> = vec![0.25; m * d];
        let lo: Vec<f32> = vec![0.0; d];
        let hi: Vec<f32> = vec![1.0; d];
        let udraw: Vec<f32> = (0..q * d)
            .map(|i| ((i * 11 + 5) % 23) as f32 / 23.0)
            .collect();
        let mask: Vec<f32> = (0..q * d)
            .map(|i| if (i + 1) % 3 != 0 { 1.0 } else { 0.0 })
            .collect();
        let xs: Vec<f32> = (0..qk * d)
            .map(|i| ((i * 13 + 7) % 29) as f32 / 29.0)
            .collect();
        let ard: Vec<f32> = (0..d).map(|c_i| 0.5 + 0.25 * (c_i as f32)).collect();
        let sscale: Vec<f32> = (0..qk).map(|i| 0.8 + 0.1 * ((i % 5) as f32)).collect();
        let nvar: Vec<f32> = (0..qk).map(|i| 0.01 * ((i % 4) as f32 + 1.0)).collect();
        let ys: Vec<f32> = (0..qk)
            .map(|i| (((i * 17 + 2) % 31) as f32 / 15.5) - 1.0)
            .collect();
        let znorm: Vec<f32> = (0..qk)
            .map(|i| (((i * 19 + 1) % 37) as f32 / 18.5) - 1.0)
            .collect();

        let mut st = State::new(Cpu, bp.plan, &bp.specs, Vec::new()).expect("state");
        st.write_f32(bp.slots.cen, &cen).unwrap();
        st.write_f32(bp.slots.rad, &rad).unwrap();
        st.write_f32(bp.slots.lo, &lo).unwrap();
        st.write_f32(bp.slots.hi, &hi).unwrap();
        st.write_f32(bp.slots.udraw, &udraw).unwrap();
        st.write_f32(bp.slots.mask, &mask).unwrap();
        st.write_u32(bp.slots.trid, &trid).unwrap();
        st.write_f32(bp.slots.xs, &xs).unwrap();
        st.write_f32(bp.slots.ard, &ard).unwrap();
        st.write_f32(bp.slots.sscale, &sscale).unwrap();
        st.write_f32(bp.slots.nvar, &nvar).unwrap();
        st.write_f32(bp.slots.ys, &ys).unwrap();
        st.write_u32(bp.slots.qidx, &qidx).unwrap();
        st.write_f32(bp.slots.znorm, &znorm).unwrap();
        st = st.run().expect("run");

        let got_qs = st.read_f32(bp.slots.qs, q * d).unwrap();
        let got_mean = st.read_f32(bp.slots.mean, q).unwrap();
        let got_se = st.read_f32(bp.slots.se, q).unwrap();
        let got_l2 = st.read_f32(bp.slots.l2, q).unwrap();
        let got_ucb = st.read_f32(bp.slots.ucb, q).unwrap();
        let got_ts = st.read_f32(bp.slots.ts, q).unwrap();
        let got_trbest = st.read_f32(bp.slots.trbest, m).unwrap();

        for qi in 0..q {
            let tr = trid[qi] as usize;
            for c_i in 0..d {
                let cv = cen[tr * d + c_i];
                let rv = rad[tr * d + c_i];
                let blo = lo[c_i].max(cv - rv);
                let bhi = hi[c_i].min(cv + rv);
                let pert = blo + udraw[qi * d + c_i] * (bhi - blo);
                let want_q = cv + mask[qi * d + c_i] * (pert - cv);
                assert!(
                    (got_qs[qi * d + c_i] - want_q).abs() < 1e-5,
                    "raasp mismatch at ({qi}, {c_i})"
                );
            }

            let mut dists64 = Vec::with_capacity(k);
            let mut ys64 = Vec::with_capacity(k);
            let mut vars64 = Vec::with_capacity(k);
            for j in 0..k {
                let r = qi * k + j;
                let mut d2 = 0.0f64;
                for c_i in 0..d {
                    let df = f64::from(xs[r * d + c_i]) - f64::from(got_qs[qi * d + c_i]);
                    d2 += f64::from(ard[c_i]) * df * df;
                }
                dists64.push(d2 / f64::from(sscale[r]));
                ys64.push(f64::from(ys[r]));
                vars64.push(f64::from(nvar[r]));
            }
            let post = posterior_eval::<f64>(
                PostModel {
                    metric: DistanceMetric::Euclidean,
                    law,
                    neighbors: k,
                    epistemic: f64::from(cfg.epistemic),
                    aleatoric: f64::from(cfg.aleatoric),
                    scale: 1.0,
                    adaptive: false,
                },
                &dists64,
                None,
                1.0,
                &ys64,
                Some(&vars64),
                None,
            );
            let want_mean = f64::from(cfg.aff_a) + f64::from(cfg.aff_b) * post.mu;
            let want_se = f64::from(cfg.aff_c) * post.se_total;
            let want_ucb = want_mean + f64::from(cfg.beta) * want_se;
            assert!(
                (f64::from(got_mean[qi]) - want_mean).abs() < 1e-4,
                "law={law:?} q={qi} mean got={} want={want_mean}",
                got_mean[qi]
            );
            assert!(
                (f64::from(got_se[qi]) - want_se).abs() < 1e-4,
                "law={law:?} q={qi} se got={} want={want_se}",
                got_se[qi]
            );
            assert!(
                (f64::from(got_ucb[qi]) - want_ucb).abs() < 2e-4,
                "law={law:?} q={qi} ucb got={} want={want_ucb}",
                got_ucb[qi]
            );
            let mut z_dot = 0.0f32;
            let mut w_raw_sum = 0.0f32;
            let mut w_raw = vec![0.0f32; k];
            for j in 0..k {
                let r = qi * k + j;
                let w = 1.0
                    / (PREC_EPS + cfg.epistemic * (dists64[j] as f32) + cfg.aleatoric + nvar[r])
                        .max(NOISE_FLOOR);
                w_raw[j] = w;
                w_raw_sum += w;
            }
            for j in 0..k {
                let r = qi * k + j;
                z_dot += (w_raw[j] / w_raw_sum) * znorm[r];
            }
            let want_ts = got_mean[qi] + (got_se[qi] / got_l2[qi]) * z_dot;
            assert!(
                (got_ts[qi] - want_ts).abs() < 1e-4,
                "law={law:?} q={qi} ts got={} want={want_ts}",
                got_ts[qi]
            );
        }

        for tr in 0..m {
            let want_best = (0..qtr)
                .map(|j| got_ucb[tr * qtr + j])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                (got_trbest[tr] - want_best).abs() < 1e-5,
                "tr={tr} trbest got={} want={want_best}",
                got_trbest[tr]
            );
        }
    }
}

#[test]
fn test_cheb() {
    let env = [("q", 2u32), ("nobj", 2u32)];
    let ypred = vec![1.5f32, -0.5, 0.25, 0.75];
    let ymin = vec![0.0f32, 2.0];
    let ymax = vec![1.0f32, 2.0]; // col 1 constant range -> 0.5 convention
    let mw = vec![0.4f32, 0.6];
    let alpha = 0.1f32;
    let smin = bo_chebmin();
    let ssum = bo_chebsum();
    for &clip in &[0.0f32, 1.0f32] {
        let mut fmin = vec![
            ypred.clone(),
            ymin.clone(),
            ymax.clone(),
            mw.clone(),
            vec![0.0; 2],
        ];
        let mut umin = vec![vec![]; 5];
        cpu::eval_kernel(&smin, &env, &[clip], &mut fmin, &mut umin).expect("chebmin");
        let mut fsum = vec![
            ypred.clone(),
            ymin.clone(),
            ymax.clone(),
            mw.clone(),
            fmin[4].clone(),
            vec![0.0; 2],
            vec![0.0; 2],
        ];
        let mut usum = vec![vec![]; 7];
        cpu::eval_kernel(&ssum, &env, &[alpha, clip], &mut fsum, &mut usum).expect("chebsum");
        for r in 0..2 {
            let mut mn = f32::INFINITY;
            let mut sm = 0.0f32;
            for c_i in 0..2 {
                let rng = ymax[c_i] - ymin[c_i];
                let mut n = if rng <= 0.0 {
                    0.5
                } else {
                    (ypred[r * 2 + c_i] - ymin[c_i]) / rng
                };
                if clip > 0.0 {
                    n = n.clamp(0.0, 1.0);
                }
                let w = n * mw[c_i];
                mn = mn.min(w);
                sm += w;
            }
            let want = mn + alpha * sm;
            assert!((fsum[6][r] - want).abs() < 1e-6, "clip={clip} r={r}");
        }
    }
}

#[test]
fn test_knn() {
    let sinit = bo_knninit();
    // `ir::cpu::eval_kernel` takes read-only `u32_bufs` and writes all store
    // outputs into `bufs[dst]` as `f32`, whereas Metal writes exact `uint` bits
    // (verified by `knn_metal_test::test_split`).
    let mut f_init = vec![vec![0.0f32; 5], vec![0.0f32; 5], Vec::new()];
    let mut u_init = vec![Vec::new(), vec![0u32; 5], vec![u32::MAX]];
    cpu::eval_kernel(
        &sinit,
        &[("total", 5u32)],
        &[f32::INFINITY],
        &mut f_init,
        &mut u_init,
    )
    .expect("knninit cpu");
    assert!(
        f_init[0]
            .iter()
            .all(|v| v.is_infinite() && v.is_sign_positive())
    );
    assert!(f_init[1].iter().all(|&v| v == (u32::MAX as f32)));

    let sl2 = bo_knnl2();
    let rows = vec![
        0.0f32, 0.0, // row 0 (skipped via tstart=1)
        1.0, 2.0, // row 1 -> t=0
        4.0, 6.0, // row 2 -> t=1
    ];
    let queries = vec![1.0f32, 2.0, 0.0, 0.0];
    let qids = vec![0u32, 0, 0, 1, 1, 1];
    let tids = vec![0u32, 1, 2, 0, 1, 2]; // t=2 clamps to trows-1=1
    let mut f_l2 = vec![rows, queries, Vec::new(), Vec::new(), vec![0.0f32; 6]];
    let mut u_l2 = vec![Vec::new(), Vec::new(), qids, tids, Vec::new()];
    cpu::eval_kernel(
        &sl2,
        &[
            ("pairs", 6u32),
            ("dim", 2u32),
            ("tstart", 1u32),
            ("trows", 2u32),
        ],
        &[],
        &mut f_l2,
        &mut u_l2,
    )
    .expect("knnl2 cpu");
    let want = [0.0f32, 25.0, 25.0, 5.0, 52.0, 52.0];
    for (i, (&got, &w)) in f_l2[4].iter().zip(&want).enumerate() {
        assert!((got - w).abs() < 1e-6, "l2[{i}]: got={got} want={w}");
    }
}
