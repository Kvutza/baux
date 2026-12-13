use alloc::vec;
use alloc::vec::Vec;

use super::*;
use crate::target::{Cpu, State};
use crate::uop::TileSchedule;
use crate::{hlo, metal, tileir};
use baux_semantics::optimizer::krig::{KrigKernel, LocalKrig};

#[test]
fn krig_parity() {
    let shape = KrigShape {
        queries: 4,
        k: 8,
        dim: 6,
    };
    let cfg = KrigCfg {
        kernel: KrigKernel::Matern52,
        lengthscale: 1.5,
        nugget: 1.0e-3,
        lip: 2.0,
        spd_steps: 96,
        spd_tol: 1.0e-6,
    };
    let kp = lower_krig(shape, cfg, TileSchedule::default()).expect("lower_krig");
    let (qidx, pi, pj) = krig_indices(shape.queries, shape.k);
    let qn = shape.queries as usize;
    let kn = shape.k as usize;
    let dn = shape.dim as usize;
    let mut xs = vec![0.0f32; qn * kn * dn];
    let mut qs = vec![0.0f32; qn * dn];
    let mut ys = vec![0.0f32; qn * kn];
    for q in 0..qn {
        for c_i in 0..dn {
            let base = if q == 3 { 1000.0f32 } else { 0.0f32 };
            qs[q * dn + c_i] = base + ((q * 11 + c_i * 3) as f32 * 0.23).sin();
        }
        for i in 0..kn {
            for c_i in 0..dn {
                let base = if q == 3 { 1000.0f32 } else { 0.0f32 };
                let src_i = if q == 1 && i == 1 { 0 } else { i };
                xs[(q * kn + i) * dn + c_i] =
                    base + ((q * 17 + src_i * 7 + c_i * 5) as f32 * 0.37).cos() * 0.8;
            }
            let src_i = if q == 1 && i == 1 { 0 } else { i };
            let y_off = if q == 3 { 5000.0f32 } else { 0.0f32 };
            ys[q * kn + i] = y_off + ((q * 13 + src_i * 5) as f32 * 0.41).sin() * 1.5;
        }
    }
    let mut st = State::new(Cpu, kp.plan, &kp.specs, Vec::new()).expect("state");
    st.write_f32(kp.slots.xs, &xs).expect("xs");
    st.write_f32(kp.slots.qs, &qs).expect("qs");
    st.write_f32(kp.slots.ys, &ys).expect("ys");
    st.write_u32(kp.slots.qidx, &qidx).expect("qidx");
    st.write_u32(kp.slots.pi, &pi).expect("pi");
    st.write_u32(kp.slots.pj, &pj).expect("pj");
    st = st.run().expect("run");
    let got_m = st.read_f32(kp.slots.mean, qn).expect("mean");
    let got_v = st.read_f32(kp.slots.var, qn).expect("var");
    let got_s = st.read_f32(kp.slots.std, qn).expect("std");
    let got_c = st.read_f32(kp.slots.cone, qn).expect("cone");
    for q in 0..qn {
        let x64: Vec<f64> = xs[q * kn * dn..(q + 1) * kn * dn]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let q64: Vec<f64> = qs[q * dn..(q + 1) * dn]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let y64: Vec<f64> = ys[q * kn..(q + 1) * kn]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let lk = LocalKrig::fit_flat(
            &x64,
            dn,
            kn,
            &y64,
            cfg.kernel,
            f64::from(cfg.lengthscale),
            f64::from(cfg.nugget),
        )
        .expect("LocalKrig");
        let pred = lk.predict_point(&x64, dn, &q64);
        let em = (f64::from(got_m[q]) - pred.mean).abs();
        let ev = (f64::from(got_v[q]) - pred.variance).abs();
        let es = (f64::from(got_s[q]) - pred.std).abs();
        assert!(
            em < 2e-2,
            "q={q} mean got={} want={} err={em}",
            got_m[q],
            pred.mean
        );
        assert!(
            ev < 2e-2,
            "q={q} var got={} want={} err={ev}",
            got_v[q],
            pred.variance
        );
        assert!(
            es < 2e-2,
            "q={q} std got={} want={} err={es}",
            got_s[q],
            pred.std
        );
        let mut want_c = f64::NEG_INFINITY;
        for i in 0..kn {
            let mut d2 = 0.0;
            for c_i in 0..dn {
                let df = x64[i * dn + c_i] - q64[c_i];
                d2 += df * df;
            }
            want_c = want_c.max(y64[i] - f64::from(cfg.lip) * d2.sqrt());
        }
        assert!(
            (f64::from(got_c[q]) - want_c).abs() < 1e-3,
            "q={q} cone got={} want={want_c}",
            got_c[q]
        );
    }
}

#[test]
fn krig_emit() {
    let specs = canonical_krig();
    let env = [("q", 4), ("k", 8), ("qk", 32), ("qkk", 256), ("d", 6)];
    for spec in &specs {
        spec.validate().expect(spec.name);
        let _ = hlo::emit_hlo(spec, &env).expect(spec.name);
        for sm in [80u32, 90, 100] {
            let _ = tileir::emit_bytecode(spec, sm, tileir::TileIrVersion::V13_3).expect(spec.name);
        }
    }
    let prog = crate::Program {
        name: "krig_all",
        kernels: specs,
    };
    let msl = metal::emit_program(&prog).unwrap();
    assert!(msl.contains("krig_pred"));
}

#[test]
fn krig_edges() {
    // Validation rejects bad spd_tol.
    let shape = KrigShape {
        queries: 2,
        k: 4,
        dim: 3,
    };
    for bad_tol in [f32::NAN, -1.0e-4, f32::INFINITY] {
        let cfg = KrigCfg {
            spd_tol: bad_tol,
            ..KrigCfg::default()
        };
        assert!(
            lower_krig(shape, cfg, TileSchedule::default()).is_err(),
            "spd_tol={bad_tol} must fail"
        );
    }

    // Edge regimes: k=1, k=32 (max spd_tiny dim), RBF kernel, all-duplicate
    // neighbors, and nugget=0.0.
    let cases: &[(&str, KrigShape, KrigCfg, bool)] = &[
        (
            "m52_k1",
            KrigShape {
                queries: 3,
                k: 1,
                dim: 4,
            },
            KrigCfg {
                kernel: KrigKernel::Matern52,
                lengthscale: 1.5,
                nugget: 1.0e-3,
                lip: 2.0,
                spd_steps: 32,
                spd_tol: 1.0e-5,
            },
            false,
        ),
        (
            "rbf_k16",
            KrigShape {
                queries: 3,
                k: 16,
                dim: 8,
            },
            KrigCfg {
                kernel: KrigKernel::SquaredExp,
                lengthscale: 1.8,
                nugget: 1.0e-3,
                lip: 1.0,
                spd_steps: 64,
                spd_tol: 1.0e-5,
            },
            false,
        ),
        (
            "m52_k32",
            KrigShape {
                queries: 2,
                k: 32,
                dim: 6,
            },
            KrigCfg {
                kernel: KrigKernel::Matern52,
                lengthscale: 2.2,
                nugget: 5.0e-3,
                lip: 1.5,
                spd_steps: 64,
                spd_tol: 1.0e-5,
            },
            false,
        ),
        (
            "all_dup",
            KrigShape {
                queries: 2,
                k: 8,
                dim: 4,
            },
            KrigCfg {
                kernel: KrigKernel::Matern52,
                lengthscale: 1.5,
                nugget: 1.0e-3,
                lip: 1.0,
                spd_steps: 64,
                spd_tol: 1.0e-5,
            },
            true,
        ),
        (
            "nug0",
            KrigShape {
                queries: 2,
                k: 8,
                dim: 4,
            },
            KrigCfg {
                kernel: KrigKernel::Matern52,
                lengthscale: 1.5,
                nugget: 0.0,
                lip: 1.0,
                spd_steps: 64,
                spd_tol: 1.0e-5,
            },
            false,
        ),
    ];

    for &(label, sh, cfg, all_dup) in cases {
        let kp = lower_krig(sh, cfg, TileSchedule::default()).expect(label);
        let (qidx, pi, pj) = krig_indices(sh.queries, sh.k);
        let (qn, kn, dn) = (sh.queries as usize, sh.k as usize, sh.dim as usize);
        let mut xs = vec![0.0f32; qn * kn * dn];
        let mut qs = vec![0.0f32; qn * dn];
        let mut ys = vec![0.0f32; qn * kn];
        for q in 0..qn {
            for c_i in 0..dn {
                qs[q * dn + c_i] = ((q * 13 + c_i * 5) as f32 * 0.31).sin();
            }
            for i in 0..kn {
                let si = if all_dup { 0 } else { i };
                for c_i in 0..dn {
                    xs[(q * kn + i) * dn + c_i] =
                        ((q * 19 + si * 7 + c_i * 3) as f32 * 0.43).cos() * 0.8;
                }
                ys[q * kn + i] = ((q * 11 + si * 5) as f32 * 0.37).sin() * 1.5;
            }
        }
        let mut st = State::new(Cpu, kp.plan, &kp.specs, Vec::new()).expect(label);
        st.write_f32(kp.slots.xs, &xs).unwrap();
        st.write_f32(kp.slots.qs, &qs).unwrap();
        st.write_f32(kp.slots.ys, &ys).unwrap();
        st.write_u32(kp.slots.qidx, &qidx).unwrap();
        st.write_u32(kp.slots.pi, &pi).unwrap();
        st.write_u32(kp.slots.pj, &pj).unwrap();
        st = st.run().expect(label);
        let got_m = st.read_f32(kp.slots.mean, qn).unwrap();
        let got_v = st.read_f32(kp.slots.var, qn).unwrap();
        let got_s = st.read_f32(kp.slots.std, qn).unwrap();
        for q in 0..qn {
            assert!(got_m[q].is_finite(), "{label} q={q} non-finite mean");
            assert!(
                got_v[q].is_finite() && got_v[q] >= 0.0,
                "{label} q={q} bad var={}",
                got_v[q]
            );
            assert!(
                got_s[q].is_finite() && got_s[q] >= 0.0,
                "{label} q={q} bad std={}",
                got_s[q]
            );
            let x64: Vec<f64> = xs[q * kn * dn..(q + 1) * kn * dn]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let y64: Vec<f64> = ys[q * kn..(q + 1) * kn]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let q64: Vec<f64> = qs[q * dn..(q + 1) * dn]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let lk = LocalKrig::fit_flat(
                &x64,
                dn,
                kn,
                &y64,
                cfg.kernel,
                f64::from(cfg.lengthscale),
                f64::from(cfg.nugget),
            )
            .expect(label);
            let pred = lk.predict_point(&x64, dn, &q64);
            let em = (f64::from(got_m[q]) - pred.mean).abs();
            let ev = (f64::from(got_v[q]) - pred.variance).abs();
            let rv = ev / (1.0 + pred.variance.abs());
            assert!(
                em < 5.0e-2,
                "{label} q={q} mean got={} want={} err={em}",
                got_m[q],
                pred.mean
            );
            assert!(
                rv < 1.0e-2,
                "{label} q={q} var got={} want={} abs={ev} rel={rv}",
                got_v[q],
                pred.variance
            );
        }
    }
}
